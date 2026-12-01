"""Compare the existing PaddleOCR parser with adaptive orientation handling.

This script does NOT alter classifier.py or paddle_test.py.  It uses the same
postprocessing functions and the same seeded 30-image sample as paddle_test.py.

From python-service, with the annotation ZIP in the same folder:
    python adaptive_ocr_benchmark.py --truth "Infromation Extraction Json.zip"

Outputs distinct predictions_*.json and ocr_debug_*.json files for both modes.
To test only the new strategy: --mode adaptive
To replay the previous 15 selected errors: --subset errors
Use --resume to continue a previously interrupted run from saved JSON results.

Requires the existing v3 files: classifier.py, paddle_test.py,
replay_ocr_debug.py, evaluate_receipts.py, plus PaddleOCR and Pillow.
"""

import argparse
import csv
import gc
import json
import random
import statistics
import tempfile
from decimal import Decimal
from pathlib import Path

from classifier import find_item_pairs
from evaluate_receipts import evaluate, load_ground_truth, normalize_money
from replay_ocr_debug import _load_postprocessing_functions


IMAGE_TYPES = {".jpg", ".jpeg", ".png"}
FALLBACK_ANGLES = (45, -45, 90, -90, 180, 35, -35)


def ocr_entries(payload):
    """Make the same basic entry format as paddle_test.py."""
    entries = []
    for text, score, box in zip(
        payload.get("rec_texts", []),
        payload.get("rec_scores", []),
        payload.get("rec_boxes", []),
    ):
        if not str(text).strip():
            continue
        x1, y1, x2, y2 = map(int, box)
        entries.append({
            "text": str(text), "confidence": float(score),
            "x1": x1, "y1": y1, "x2": x2, "y2": y2,
            "center_y": (y1 + y2) / 2,
        })
    entries.sort(key=lambda entry: entry["center_y"])
    return entries


def rotate_entry_boxes(entries, direction):
    """Project OCR rectangles into horizontal reading coordinates.

    This changes coordinates ONLY: text/recognition confidence stay unchanged.
    Any positive translation is immaterial for the relative geometry.
    """
    if direction == "none" or not entries:
        return [entry.copy() for entry in entries]

    max_x = max(entry["x2"] for entry in entries)
    max_y = max(entry["y2"] for entry in entries)
    result = []
    for entry in entries:
        old = entry
        if direction == "clockwise":
            x1, y1, x2, y2 = (
                old["y1"], max_x - old["x2"],
                old["y2"], max_x - old["x1"],
            )
        elif direction == "counterclockwise":
            x1, y1, x2, y2 = (
                max_y - old["y2"], old["x1"],
                max_y - old["y1"], old["x2"],
            )
        else:
            raise ValueError(f"Unsupported box projection: {direction}")
        projected = entry.copy()
        projected.update(x1=x1, y1=y1, x2=x2, y2=y2,
                         center_y=(y1 + y2) / 2)
        result.append(projected)

    result.sort(key=lambda entry: entry["center_y"])
    return result


def text_is_vertical(entries):
    """Inspect OCR box geometry, not text content or a receipt ID.

    Long text fragments are preferable: single characters can be taller than
    they are wide even in a correctly oriented document.
    """
    ratios = [
        (e["x2"] - e["x1"]) / max(e["y2"] - e["y1"], 1)
        for e in entries if len(e["text"].strip()) >= 4
    ]
    return len(ratios) >= 3 and statistics.median(ratios) < 1.0


def assess(entries, image_path, extract_summary, build_receipt_json):
    summary = extract_summary(entries)
    pairs = find_item_pairs(entries, summary)
    prediction = build_receipt_json(image_path, summary, pairs)

    total = normalize_money(prediction["total"])
    vat = normalize_money(prediction["vat"])
    amounts = [normalize_money(item["amount"]) for item in prediction["items"]]
    amounts = [value for value in amounts if value is not None]
    valid_total = total is not None and total > 0
    valid_vat = vat is not None and vat >= 0 and (not valid_total or vat <= total)
    full_item_sum = bool(amounts) and valid_total and abs(sum(amounts) - total) <= Decimal("0.02")
    mean_conf = statistics.mean(e["confidence"] for e in entries) if entries else 0.0

    # This is an unlabeled, weak candidate ranking, NOT a confidence probability.
    # Field presence/financial consistency dominate mean OCR confidence.
    score = (
        8.0 * valid_total
        + 2.0 * valid_vat
        + 5.0 * (valid_total and valid_vat)
        + 4.0 * bool(full_item_sum)
        + min(len(amounts), 6) * 1.5
        + 2.0 * mean_conf
        - min(len(prediction["unmatched_amounts"]), 8) * 0.4
    )
    if valid_total and amounts and not full_item_sum:
        score -= 2.0
    if vat is not None and valid_total and vat > total:
        score -= 5.0
    return {
        "entries": entries, "summary": summary, "pairs": pairs,
        "prediction": prediction, "score": round(score, 4),
        "mean_confidence": round(mean_conf, 4),
        "strong": bool(valid_total and valid_vat and full_item_sum),
    }


def assess_layouts(entries, image_path, extract_summary, build_receipt_json):
    layouts = ["none"]
    if text_is_vertical(entries):
        layouts += ["clockwise", "counterclockwise"]

    candidates = []
    for layout in layouts:
        result = assess(
            rotate_entry_boxes(entries, layout), image_path,
            extract_summary, build_receipt_json,
        )
        result["box_transform"] = layout
        candidates.append(result)
    # Prefer the original geometry unless a projection makes a substantial
    # improvement. A VAT value without a readable total is weak evidence.
    original = candidates[0]
    best = max(candidates, key=lambda result: result["score"])
    if best is not original and best["score"] < original["score"] + 3.0:
        best = original
    return best, candidates


def ocr_data(ocr, image_path):
    result = ocr.predict(str(image_path))
    if not result:
        raise RuntimeError(f"PaddleOCR returned no page for {image_path}")
    return result[0].json["res"]


def candidate_record(candidate, image_variant):
    """Keep the decision audit trail small and JSON serializable."""
    return {
        "image_variant": image_variant,
        "box_transform": candidate["box_transform"],
        "candidate_score": candidate["score"],
        "mean_confidence": candidate["mean_confidence"],
        "total": candidate["prediction"]["total"],
        "vat": candidate["prediction"]["vat"],
        "item_count": len(candidate["prediction"]["items"]),
        "strong": candidate["strong"],
    }


def adaptive_recognize(ocr, image_path, extract_summary, build_receipt_json,
                       max_fallbacks=7, max_image_side=2400):
    """Prefer one OCR call; retry only if summary/line-item evidence is weak."""
    original = ocr_entries(ocr_data(ocr, image_path))
    best, variants = assess_layouts(
        original, image_path, extract_summary, build_receipt_json,
    )
    best["image_variant"] = "original"
    decisions = [candidate_record(c, "original") for c in variants]

    if not best["strong"] and max_fallbacks:
        from PIL import Image

        with tempfile.TemporaryDirectory(prefix="receipt_orientation_") as temp_path:
            with Image.open(image_path) as original_image:
                rgb = original_image.convert("RGB")
                # Rotating a large image with expand=True can produce a much
                # larger square image and exhaust native PaddleOCR CPU memory.
                # Resize only fallback candidates; retain the original OCR pass.
                if max(rgb.size) > max_image_side:
                    rgb.thumbnail((max_image_side, max_image_side), Image.Resampling.LANCZOS)
                for angle in FALLBACK_ANGLES[:max_fallbacks]:
                    name = f"rotate_ccw_{angle}" if angle >= 0 else f"rotate_cw_{-angle}"
                    rotated_path = Path(temp_path) / f"{image_path.stem}_{name}.png"
                    try:
                        rotated = rgb.rotate(angle, expand=True, fillcolor=(255, 255, 255))
                        rotated.save(rotated_path)
                        del rotated
                        rotated_entries = ocr_entries(ocr_data(ocr, rotated_path))
                    except (RuntimeError, MemoryError, OSError) as exc:
                        # A bad variant should not abort the whole benchmark.
                        message = f"{type(exc).__name__}: {exc}"
                        print(f"  warning: {name} failed ({message}); trying next angle", flush=True)
                        decisions.append({"image_variant": name, "error": message})
                        gc.collect()
                        continue
                    variant, layouts = assess_layouts(
                        rotated_entries, image_path, extract_summary, build_receipt_json,
                    )
                    decisions.extend(candidate_record(c, name) for c in layouts)
                    if variant["score"] > best["score"]:
                        best = variant
                        best["image_variant"] = name
                    # Do not continue expensive OCR calls after finding a
                    # coherent result with good text recognition.
                    if best["strong"] and best["mean_confidence"] >= 0.85:
                        break

    return best, decisions


def select_images(folder, subset, count, errors_file):
    if not folder.is_dir():
        raise FileNotFoundError(f"Missing image folder: {folder}")
    paths = sorted(p for p in folder.iterdir()
                   if p.is_file() and p.suffix.lower() in IMAGE_TYPES)
    if not paths:
        raise ValueError(f"No images found in {folder}")
    if subset == "sample":
        # Identical selection to the original paddle_test.py v3 sample mode.
        return random.Random(42).sample(paths, k=min(count, len(paths)))
    with errors_file.open(encoding="utf-8-sig", newline="") as stream:
        names = {row["file_name"].strip() for row in csv.DictReader(stream)}
    result = [p for p in paths if p.stem in names]
    if not result:
        raise ValueError("No error-list filenames matched the image folder")
    return result


def save_progress(output_folder, mode, subset, predictions, debug):
    """Write valid JSON after EVERY receipt; replace each file atomically."""
    output_folder.mkdir(parents=True, exist_ok=True)
    for prefix, value in (("predictions", predictions), ("ocr_debug", debug)):
        path = output_folder / f"{prefix}_{mode}_{subset}.json"
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(path)


def previous_progress(output_folder, mode, subset, images):
    pred_file = output_folder / f"predictions_{mode}_{subset}.json"
    debug_file = output_folder / f"ocr_debug_{mode}_{subset}.json"
    if not pred_file.exists() and not debug_file.exists():
        return [], []
    if not pred_file.exists() or not debug_file.exists():
        raise ValueError("Cannot resume: one of the two checkpoint JSON files is missing")
    predictions = json.loads(pred_file.read_text(encoding="utf-8"))
    debug = json.loads(debug_file.read_text(encoding="utf-8"))
    # If interrupted between two writes, repeat the last incomplete receipt.
    count = min(len(predictions), len(debug))
    predictions, debug = predictions[:count], debug[:count]
    expected_names = [image.name for image in images[:count]]
    if ([p["file_name"] for p in predictions] != expected_names
            or [d["file_name"] for d in debug] != expected_names):
        raise ValueError("Cannot resume: checkpoint uses a different image order/sample")
    print(f"Resuming {mode}: {count}/{len(images)} receipts already saved", flush=True)
    return predictions, debug


def process_mode(images, mode, output_folder, subset, device, max_fallbacks,
                 extract_summary, build_receipt_json, max_image_side=2400,
                 resume=False):
    from paddleocr import PaddleOCR

    predictions, debug = previous_progress(output_folder, mode, subset, images) if resume else ([], [])
    if len(predictions) == len(images):
        print(f"[{mode}] all {len(images)} receipts already completed", flush=True)
        return predictions

    # The previous baseline used auto-orientation=True. Adaptive handling
    # intentionally disables it, since it can make the wrong 180/270 choice.
    ocr = PaddleOCR(
        ocr_version="PP-OCRv6", lang="tr", device=device,
        use_doc_orientation_classify=(mode == "baseline"),
        use_doc_unwarping=False, use_textline_orientation=False,
    )
    try:
        for number, image_path in enumerate(images[len(predictions):], start=len(predictions) + 1):
            print(f"[{mode} {number}/{len(images)}] {image_path.name}", flush=True)
            try:
                if mode == "adaptive":
                    chosen, decisions = adaptive_recognize(
                        ocr, image_path, extract_summary, build_receipt_json,
                        max_fallbacks, max_image_side,
                    )
                else:
                    entries = ocr_entries(ocr_data(ocr, image_path))
                    chosen = assess(entries, image_path, extract_summary, build_receipt_json)
                    chosen["box_transform"] = "none"
                    chosen["image_variant"] = "original_auto_orientation"
                    decisions = [candidate_record(chosen, chosen["image_variant"])]
            except (RuntimeError, MemoryError, OSError) as exc:
                # Even if the original image fails, keep the receipt as a
                # missing prediction, preserve its position, and continue.
                message = f"{type(exc).__name__}: {exc}"
                print(f"  warning: OCR failed for {image_path.name}: {message}", flush=True)
                chosen = {
                    "entries": [], "summary": {}, "pairs": [],
                    "prediction": {
                        "file_name": image_path.name, "vat": None, "total": None,
                        "items": [], "unmatched_amounts": [],
                    },
                    "box_transform": "none", "image_variant": "ocr_failed",
                }
                decisions = [{"image_variant": "original", "error": message}]

            predictions.append(chosen["prediction"])
            debug.append({
                "file_name": image_path.name, "entries": chosen["entries"],
                "summary": chosen["summary"], "pairs": chosen["pairs"],
                "prediction": chosen["prediction"],
                "selected_image_variant": chosen["image_variant"],
                "selected_box_transform": chosen["box_transform"],
                "candidates": decisions,
            })
            save_progress(output_folder, mode, subset, predictions, debug)
            print("  chosen", chosen["image_variant"], chosen["box_transform"],
                  "total", chosen["prediction"]["total"],
                  "VAT", chosen["prediction"]["vat"],
                  "items", len(chosen["prediction"]["items"]), flush=True)
    finally:
        del ocr
        gc.collect()

    print("Saved:", output_folder / f"predictions_{mode}_{subset}.json")
    print("Saved:", output_folder / f"ocr_debug_{mode}_{subset}.json")
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    current = Path(__file__).resolve().parent
    parser.add_argument("--images-dir", type=Path, default=current.parent / "sample-data")
    parser.add_argument("--subset", choices=("sample", "errors"), default="sample")
    parser.add_argument("--sample-size", type=int, default=30)
    parser.add_argument("--errors-file", type=Path, default=current / "receipt_errors.csv")
    parser.add_argument("--mode", choices=("compare", "baseline", "adaptive"), default="compare")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-fallbacks", type=int, default=5,
                        help="Maximum extra OCR image angles per uncertain receipt (0-7)")
    parser.add_argument("--max-image-side", type=int, default=2400,
                        help="Maximum side of rotated fallback input images (default: 2400)")
    parser.add_argument("--resume", action="store_true",
                        help="Continue from per-receipt checkpoint files when present")
    parser.add_argument("--output-dir", type=Path, default=current)
    parser.add_argument("--truth", type=Path, help="Annotation ZIP for accuracy evaluation")
    args = parser.parse_args()
    if not 0 <= args.max_fallbacks <= len(FALLBACK_ANGLES):
        parser.error(f"--max-fallbacks must be 0-{len(FALLBACK_ANGLES)}")
    if args.sample_size < 1:
        parser.error("--sample-size must be positive")
    if not 500 <= args.max_image_side <= 4000:
        parser.error("--max-image-side must be in the range 500-4000")
    images = select_images(args.images_dir, args.subset, args.sample_size, args.errors_file)
    extract_summary, build_receipt_json = _load_postprocessing_functions(current / "paddle_test.py")
    modes = ("baseline", "adaptive") if args.mode == "compare" else (args.mode,)
    truth = load_ground_truth(args.truth) if args.truth else None

    for mode in modes:
        predictions = process_mode(
            images, mode, args.output_dir, args.subset, args.device,
            args.max_fallbacks, extract_summary, build_receipt_json,
            max_image_side=args.max_image_side, resume=args.resume,
        )
        if truth:
            stats, issues, _ = evaluate(
                truth, {Path(r["file_name"]).stem: r for r in predictions},
            )
            matched = stats["item_pairs_fuzzy"]
            predicted = stats["predicted_items"]
            expected = stats["expected_items"]
            precision = matched / predicted if predicted else 0.0
            recall = matched / expected if expected else 0.0
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            print(
                f"\n[{mode}] {stats['evaluated_receipts']} receipts | "
                f"total {stats['total_correct']}/{stats['total_labeled']} | "
                f"VAT {stats['vat_correct']}/{stats['vat_labeled']} | "
                f"fuzzy items P={precision:.1%}, R={recall:.1%}, F1={f1:.1%} | "
                f"receipts with errors {len(issues)}\n", flush=True,
            )
        else:
            print("Pass --truth <annotation-zip> to obtain accuracy metrics.", flush=True)


if __name__ == "__main__":
    main()
