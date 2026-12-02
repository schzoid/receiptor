"""Incrementally cache PaddleOCR text and bounding boxes for ML training.

Run from python-service, where classifier.py / ml_pair_baseline.py live:

    python collect_ocr_for_ml.py --images ../sample-data \
        --output ocr_debug_ml_full.json \
        --exclude-debug ocr_debug_adaptive_sample.json

The 30 receipts used in earlier experiments can be kept out of training with
--exclude-debug. Unlike paddle_test.py, this does not run the rule-based parser.
It stores only the OCR observation, not a reference label or a prediction.

It uses the installed PaddleOCR v6 on CPU or GPU and requires no external API.
Existing output is loaded and resumed; a temporary file is atomically renamed
at each checkpoint. Interrupting with Ctrl+C saves the current progress.
"""

import argparse
import json
import sys
from pathlib import Path


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".bmp"}


def make_entries(payload):
    entries = []
    for raw_text, raw_conf, raw_box in zip(
        payload.get("rec_texts", []),
        payload.get("rec_scores", []),
        payload.get("rec_boxes", []),
    ):
        text = str(raw_text).strip()
        if not text:
            continue
        x1, y1, x2, y2 = map(int, raw_box)
        entries.append({
            "text": text,
            "confidence": float(raw_conf),
            "x1": x1, "y1": y1, "x2": x2, "y2": y2,
            "center_y": (y1 + y2) / 2,
        })
    entries.sort(key=lambda entry: (entry["center_y"], entry["x1"]))
    return entries


def save_atomic(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(records, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary.replace(path)


def debug_ids(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "records" in data:
        data = data["records"]
    return {Path(item["file_name"]).stem for item in data}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=Path(__file__).resolve().parent.parent / "sample-data")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "ocr_debug_ml_full.json")
    parser.add_argument("--exclude-debug", type=Path, action="append", default=[],
                        help="One or more OCR debug JSON files whose receipt IDs must be skipped")
    parser.add_argument("--max-images", type=int, default=None,
                        help="Optional smoke-test cap; omit for the full dataset")
    parser.add_argument("--checkpoint-every", type=int, default=10)
    parser.add_argument("--doc-orientation", choices=["on", "off"], default="on")
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    if args.checkpoint_every < 1:
        parser.error("--checkpoint-every must be positive")
    if args.max_images is not None and args.max_images < 1:
        parser.error("--max-images must be positive")
    if not args.images.is_dir():
        parser.error(f"Image directory not found: {args.images}")

    paths = sorted(path for path in args.images.iterdir()
                   if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)
    if not paths:
        parser.error(f"No receipt images found in {args.images}")

    excluded = set()
    for path in args.exclude_debug:
        if not path.is_file():
            parser.error(f"Cannot find excluded debug file: {path}")
        excluded.update(debug_ids(path))

    records = []
    if args.output.exists():
        records = json.loads(args.output.read_text(encoding="utf-8"))
        if not isinstance(records, list):
            parser.error("Existing OCR debug output must contain a JSON list")
    already = {Path(rec["file_name"]).stem for rec in records}
    if len(already) != len(records):
        parser.error("Existing output has duplicate receipt IDs; fix it before resuming")
    overlap = already.intersection(excluded)
    if overlap:
        parser.error(
            f"Existing output already contains {len(overlap)} excluded receipts. "
            "Choose another output path to maintain a clean holdout."
        )

    remaining = [p for p in paths if p.stem not in excluded and p.stem not in already]
    if args.max_images is not None:
        remaining = remaining[:args.max_images]
    print(f"Images: {len(paths)} | excluded: {len(excluded)} | already cached: "
          f"{len(already)} | to process: {len(remaining)}", flush=True)
    if not remaining:
        return

    # Import lazily: merely asking for --help should not initialize native OCR.
    from paddleocr import PaddleOCR

    ocr = PaddleOCR(
        ocr_version="PP-OCRv6",
        lang="tr",
        device=args.device,
        use_doc_orientation_classify=args.doc_orientation == "on",
        use_doc_unwarping=False,
        use_textline_orientation=False,
    )

    processed = 0
    failures = 0
    try:
        for index, image_path in enumerate(remaining, start=1):
            try:
                pages = ocr.predict(str(image_path))
                if not pages:
                    raise ValueError("PaddleOCR returned no pages")
                entries = make_entries(pages[0].json["res"])
                records.append({
                    "file_name": image_path.name,
                    "entries": entries,
                    "prediction": None,
                    "ocr_engine": "PP-OCRv6",
                    "doc_orientation": args.doc_orientation,
                })
                processed += 1
                print(f"[{index}/{len(remaining)}] {image_path.name}: "
                      f"{len(entries)} OCR boxes", flush=True)
            except Exception as exc:
                failures += 1
                print(f"[{index}/{len(remaining)}] ERROR {image_path.name}: {exc}",
                      file=sys.stderr, flush=True)

            if (processed + failures) % args.checkpoint_every == 0:
                save_atomic(args.output, records)
                print(f"Checkpoint: {len(records)} receipts -> {args.output}", flush=True)
    finally:
        save_atomic(args.output, records)
        print(f"Saved {len(records)} receipts. New: {processed}; failed: {failures}.",
              flush=True)


if __name__ == "__main__":
    main()
