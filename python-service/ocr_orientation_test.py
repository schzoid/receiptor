"""Isolated PaddleOCR experiment for receipts 1013, 1480, and 1868.

Keep classifier.py and paddle_test.py unchanged while testing whether their
upstream OCR output improves with orientation or simple image preprocessing.

Run from python-service (the script's folder):
    python ocr_orientation_test.py

By default, receipt images are in ../sample-data, as in paddle_test.py.
Override this if needed:
    python ocr_orientation_test.py --images-dir "C:/path/to/sample-data"

Output: ocr_orientation_results.json (OCR text and comparisons per variant).
This does NOT measure final extraction accuracy or replace evaluation on the
unchanged 30-image benchmark set.
"""

import argparse
import gc
import json
import re
import statistics
import tempfile
from datetime import datetime, timezone
from pathlib import Path


# These are only reference values for OCR diagnosis, not parser rules.
# Amounts are stored in kuruş to avoid floating-point comparisons.
EXPECTED = {
    "1013": {"total_kurus": 2175, "vat_kurus": 22},
    "1480": {"total_kurus": 2995, "vat_kurus": 457},
    "1868": {"total_kurus": 135500, "vat_kurus": 12318},
}

# PIL rotates counterclockwise. Each OCR experiment is deliberately limited
# to plausible, general-purpose preprocessing, not receipt-specific parsing.
EXPERIMENTS = {
    "1013": [
        ("original_no_auto", 0, "original"),
        ("rotate_ccw_35", 35, "original"),
        ("rotate_cw_35", -35, "original"),
        ("rotate_ccw_45", 45, "original"),
        ("rotate_cw_45", -45, "original"),
    ],
    "1480": [
        ("original_no_auto", 0, "original"),
        ("contrast_1_6", 0, "contrast"),
        ("grayscale_contrast_1_6", 0, "gray_contrast"),
    ],
    "1868": [
        ("original_no_auto", 0, "original"),
        ("rotate_ccw_90", 90, "original"),
        ("rotate_cw_90", -90, "original"),
    ],
}


def image_for_id(image_dir, receipt_id):
    """Find an original by exact stem, with '(1)' copies as a fallback."""
    allowed = {".png", ".jpg", ".jpeg"}
    files = [p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in allowed]
    exact = [p for p in files if p.stem == receipt_id]
    copies = [p for p in files if re.fullmatch(re.escape(receipt_id) + r"\s*\(\d+\)", p.stem)]
    matches = sorted(exact) or sorted(copies)
    if not matches:
        raise FileNotFoundError(f"Receipt {receipt_id} not found in {image_dir}")
    return matches[0]


def amount_to_kurus(text):
    """Parse a matched Turkish/decimal amount such as 1.355,00 or 29.95."""
    separator_at = max(text.rfind(","), text.rfind("."))
    integer = re.sub(r"[.,]", "", text[:separator_at])
    fraction = text[separator_at + 1 :]
    if not integer or len(fraction) != 2 or not fraction.isdigit():
        return None
    return int(integer) * 100 + int(fraction)


MONEY_RE = re.compile(
    r"(?<![\d.,])(?:\d{1,3}(?:[.,]\d{3})+[.,]\d{2}|\d+[.,]\d{2})(?![\d.,])"
)


def seen_amounts(texts):
    """A deliberately weak check: OCR saw a number somewhere, not its label."""
    values = set()
    for line in texts:
        for match in MONEY_RE.finditer(line):
            parsed = amount_to_kurus(match.group())
            if parsed is not None:
                values.add(parsed)
    return values


def preprocess_image(original_path, destination, angle, treatment):
    from PIL import Image, ImageEnhance, ImageOps

    with Image.open(original_path) as source:
        image = source.convert("RGB")
        if treatment == "contrast":
            image = ImageEnhance.Contrast(image).enhance(1.6)
        elif treatment == "gray_contrast":
            image = ImageOps.grayscale(image)
            image = ImageEnhance.Contrast(image).enhance(1.6)
            image = image.convert("RGB")
        if angle:
            image = image.rotate(angle, expand=True, fillcolor=(255, 255, 255))
        image.save(destination)


def extract_ocr(result, receipt_id, variant, source_path):
    if not result:
        raise ValueError(f"PaddleOCR returned no results for {receipt_id} / {variant}")
    payload = result[0].json["res"]
    texts = [str(x) for x in payload.get("rec_texts", [])]
    scores = [float(x) for x in payload.get("rec_scores", [])]
    boxes = payload.get("rec_boxes", [])
    if hasattr(boxes, "tolist"):
        boxes = boxes.tolist()
    # The document angle may be absent when auto-orientation is disabled.
    preprocessing = payload.get("doc_preprocessor_res") or {}
    detected_angle = preprocessing.get("angle") if isinstance(preprocessing, dict) else None
    amounts = seen_amounts(texts)
    expected = EXPECTED[receipt_id]
    return {
        "file_name": source_path.name,
        "receipt_id": receipt_id,
        "variant": variant,
        "orientation_angle_reported": detected_angle,
        "text_count": len(texts),
        "mean_confidence": round(statistics.mean(scores), 4) if scores else None,
        "total_amount_seen_anywhere": expected["total_kurus"] in amounts,
        "vat_amount_seen_anywhere": expected["vat_kurus"] in amounts,
        "rec_texts": texts,
        "rec_scores": scores,
        "rec_boxes": boxes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--images-dir", type=Path,
        default=Path(__file__).resolve().parent.parent / "sample-data",
        help="Folder containing 1013, 1480, and 1868 image files",
    )
    parser.add_argument(
        "--output", type=Path,
        default=Path(__file__).resolve().with_name("ocr_orientation_results.json"),
    )
    parser.add_argument("--device", default="cpu", help="PaddleOCR device (default: cpu)")
    args = parser.parse_args()

    if not args.images_dir.is_dir():
        parser.error(f"Image folder does not exist: {args.images_dir}")

    images = {receipt_id: image_for_id(args.images_dir, receipt_id) for receipt_id in EXPECTED}
    from paddleocr import PaddleOCR

    kwargs = {
        "ocr_version": "PP-OCRv6", "lang": "tr", "device": args.device,
        "use_doc_unwarping": False, "use_textline_orientation": False,
    }
    records = []

    # One run with PaddleOCR's document orientation classifier, no manual edit.
    print("\n=== Original images, automatic document orientation ON ===", flush=True)
    ocr = PaddleOCR(**kwargs, use_doc_orientation_classify=True)
    for receipt_id, image_path in images.items():
        variant = "original_auto_orientation"
        print(f"Running {receipt_id}: {variant}", flush=True)
        records.append(extract_ocr(ocr.predict(str(image_path)), receipt_id, variant, image_path))
    del ocr
    gc.collect()

    print("\n=== Automatic document orientation OFF ===", flush=True)
    ocr = PaddleOCR(**kwargs, use_doc_orientation_classify=False)
    with tempfile.TemporaryDirectory(prefix="receipt_ocr_variants_") as scratch:
        temp_dir = Path(scratch)
        for receipt_id, image_path in images.items():
            for variant, angle, treatment in EXPERIMENTS[receipt_id]:
                print(f"Running {receipt_id}: {variant}", flush=True)
                if angle == 0 and treatment == "original":
                    input_path = image_path
                else:
                    input_path = temp_dir / f"{receipt_id}_{variant}.png"
                    preprocess_image(image_path, input_path, angle, treatment)
                records.append(extract_ocr(ocr.predict(str(input_path)), receipt_id, variant, image_path))

    output = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "ocr_version": "PP-OCRv6", "lang": "tr", "device": args.device,
        "expected_kurus": EXPECTED,
        "note": "Amount seen anywhere does not establish correct total/VAT extraction.",
        "experiments": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== Comparison (true means the amount appeared somewhere in raw OCR) ===")
    print(f"{'ID':5} {'Variant':30} {'Angle':>5} {'Lines':>5} {'Mean conf.':>10} {'Total':>6} {'VAT':>6}")
    for record in records:
        confidence = record["mean_confidence"]
        print(
            f"{record['receipt_id']:5} {record['variant']:30} "
            f"{str(record['orientation_angle_reported']):>5} {record['text_count']:5} "
            f"{confidence if confidence is not None else '-':>10} "
            f"{str(record['total_amount_seen_anywhere']):>6} "
            f"{str(record['vat_amount_seen_anywhere']):>6}"
        )
    print(f"\nSaved full OCR texts and boxes: {args.output}")
    print("Next: compare whether both amounts AND their labels/positions are correct.")


if __name__ == "__main__":
    main()
