from pathlib import Path
from paddleocr import PaddleOCR
from classifier import find_item_pairs, estimate_receipt_slope

import re
import random
import json
import csv

from statistics import median
from decimal import Decimal

DEBUG_OCR = False
# --------------------------------------------------
# TEXT CLASSIFICATION
# --------------------------------------------------

def classify_text(text):

    text = text.strip()

    normalized = text.upper()

    normalized = normalized.translate(str.maketrans({
        "İ": "I",
        "Ş": "S",
        "Ğ": "G",
        "Ü": "U",
        "Ö": "O",
        "Ç": "C"
    }))

    normalized = re.sub(r"[^A-Z0-9]", "", normalized)

    keywords = {
        "TARIH": "date_keyword",
        "SAAT": "time_keyword",
        "TOPLAM": "total_keyword",
        "TOP": "total_keyword",
        "TOPKDV": "vat_keyword",
        "KDV": "vat_keyword"
    }

    if normalized in keywords:
        return keywords[normalized]

    if re.fullmatch(
        r"\d{2}[./-]\d{2}[./-]\d{4}",
        text
    ):
        return "date"

    if re.fullmatch(
        r"\d{2}:\d{2}(:\d{2})?",
        text
    ):
        return "time"

    if re.fullmatch(
            r"[*₺]?\s*(?:\d+(?:\.\d{3})*,\d{2}|\d+\.\d{2})\s*(?:TL|₺)?",
            text,
            re.IGNORECASE
    ):
        return "amount"

    return "other"


# --------------------------------------------------
# RECEIPT SUMMARY EXTRACTION
# --------------------------------------------------

def extract_summary(entries):

    translation = str.maketrans({
        "İ": "I",
        "Ş": "S",
        "Ğ": "G",
        "Ü": "U",
        "Ö": "O",
        "Ç": "C"
    })

    def get_keyword_type(text):

        normalized = text.upper().translate(translation)
        normalized = normalized.strip(" :*-")

        if re.match(r"^TOP\s*KDV\b", normalized):
            return "strong_vat"

        if re.match(r"^TOPLAM\b", normalized):
            return "strong_total"

        if re.match(r"^TOP\b", normalized):
            return "total"

        if re.match(r"^KDV\b", normalized):

            if not re.match(
                r"^KDV\s+(?:ORAN|DAHIL|TUTAR)",
                normalized
            ):
                return "vat"

        return None

    # Find summary keywords
    keywords = []

    for entry in entries:

        keyword_type = get_keyword_type(entry["text"])

        if keyword_type is not None:
            keywords.append((entry, keyword_type))

    # Payment-terminal copies often repeat TOPLAM much further down the page.
    # Only consider summary labels before the first payment line following the
    # earliest summary keyword.
    earliest_summary_y = min(
        (entry["center_y"] for entry, _ in keywords),
        default=float("inf")
    )
    first_payment_y = min(
        (
            entry["center_y"] for entry in entries
            if entry["center_y"] > earliest_summary_y
            and re.match(
                r"^\s*(NAKIT|KREDI|ODEME)\b",
                entry["text"].upper().translate(translation)
            )
        ),
        default=float("inf")
    )

    def find_keyword(types, before=None, last=False):

        candidates = []

        for entry, keyword_type in keywords:

            if keyword_type not in types:
                continue

            if before is not None:

                if entry["center_y"] >= before:
                    continue

            candidates.append(entry)

        if not candidates:
            return None

        selection = max if last else min
        return selection(
            candidates,
            key=lambda entry: entry["center_y"]
        )

    # Prefer stronger keywords
    total = (
        find_keyword(("strong_total",), before=first_payment_y, last=True)
        or find_keyword(("total",), before=first_payment_y, last=True)
    )

    vat = (
        find_keyword(("strong_vat",))
        or find_keyword(
            ("vat",),
            before=total["center_y"] if total else None
        )
    )

    if total is None and vat is None:
        return {}

    # Calculate median text height
    heights = [
        entry["y2"] - entry["y1"]
        for entry in entries
        if entry["y2"] > entry["y1"]
    ]

    median_height = median(heights) if heights else 20

    money_pattern = re.compile(
        r"(?<![\d.,])(?:\d{1,3}(?:,\d{3})+\.\d{1,2}|"
        r"\d+(?:\.\d{3})*,\d{1,2}|\d+\.\d{1,2})(?![\d.,])"
    )

    standalone_amount_pattern = re.compile(
        r"^\s*[*₺+×÷米]?\s*-?\s*"
        r"(?:\d{1,3}(?:,\d{3})+\.\d{1,2}|\d+(?:\.\d{3})*,\d{1,2}|\d+\.\d{1,2})"
        r"\s*\.?\s*(?:TL|₺)?\s*$",
        re.IGNORECASE
    )

    amounts = [
        entry
        for entry in entries
        if standalone_amount_pattern.fullmatch(entry["text"])
    ]

    # Summary section start
    start_y = min(
        entry["center_y"]
        for entry in (vat, total)
        if entry is not None
    )

    # Find payment section
    payment_positions = []

    for entry in entries:

        normalized = entry["text"].upper().translate(
            translation
        )

        if re.match(
            r"^\s*(NAKIT|KREDI|ODEME)\b",
            normalized
        ):

            if entry["center_y"] > start_y:
                payment_positions.append(
                    entry["center_y"]
                )

    end_y = (
        min(payment_positions)
        if payment_positions
        else float("inf")
    )

    # Find amounts related to a keyword
    def find_possible_amounts(keyword):

        if keyword is None:
            return []

        candidates = []

        for amount in amounts:

            if amount is keyword:
                continue

            # Amount should be on the right
            if amount["x1"] <= keyword["x1"]:
                continue

            dy = (
                amount["center_y"]
                - keyword["center_y"]
            )

            if not (
                -1.2 * median_height
                <= dy
                <= 5 * median_height
            ):
                continue

            # Ignore payment section
            if amount["center_y"] >= end_y:
                continue

            candidates.append(amount)

        return candidates

    vat_amounts = find_possible_amounts(vat)
    total_amounts = find_possible_amounts(total)

    summary = {}

    def save_amount(field, keyword, amount):

        if keyword is None:
            return

        # Amount might be inside the same OCR text
        embedded_amount = money_pattern.search(keyword["text"].rstrip("."))

        if embedded_amount:

            summary[field] = embedded_amount.group()

        elif amount is not None:

            summary[field] = amount["text"]

    # Match VAT and total amounts together
    if (
        vat is not None
        and total is not None
        and vat_amounts
        and total_amounts
    ):

        possible_pairs = []

        for vat_amount in vat_amounts:

            for total_amount in total_amounts:

                if vat_amount is total_amount:
                    continue

                # A tax amount cannot be as large as (or larger than) the
                # amount including tax. This prevents both labels from
                # choosing the same 1,355.00 on receipt 1863.
                vat_value = normalize_amount(vat_amount["text"])
                total_value = normalize_amount(total_amount["text"])
                if vat_value is None or total_value is None:
                    continue
                if Decimal(vat_value) >= Decimal(total_value):
                    continue

                if (
                    vat_amount["center_y"]
                    >= total_amount["center_y"]
                ):
                    continue

                vat_dy = (
                    vat_amount["center_y"]
                    - vat["center_y"]
                )

                total_dy = (
                    total_amount["center_y"]
                    - total["center_y"]
                )

                vat_dx = (
                    vat_amount["x1"]
                    - vat["x1"]
                )

                total_dx = (
                    total_amount["x1"]
                    - total["x1"]
                )

                cost = (
                    abs(vat_dy - total_dy)
                    + 0.12 * abs(vat_dx - total_dx)
                    + 0.02 * (
                        abs(vat_dy) + abs(total_dy)
                    )
                )

                possible_pairs.append((
                    cost,
                    vat_amount,
                    total_amount
                ))

        if possible_pairs:

            _, best_vat, best_total = min(
                possible_pairs,
                key=lambda pair: pair[0]
            )

            save_amount(
                "vat_keyword",
                vat,
                best_vat
            )

            save_amount(
                "total_keyword",
                total,
                best_total
            )

    # Fallback for unmatched fields
    for field, keyword, candidates in [
        ("vat_keyword", vat, vat_amounts),
        ("total_keyword", total, total_amounts)
    ]:

        if field in summary or keyword is None:
            continue

        best_amount = None

        if candidates:

            best_amount = min(
                candidates,
                key=lambda amount: abs(
                    amount["center_y"]
                    - keyword["center_y"]
                )
            )

        save_amount(
            field,
            keyword,
            best_amount
        )

    # If the total keyword itself was misrecognized but a VAT label is present,
    # a single monetary amount immediately below the VAT section can be a
    # total. Avoid guessing when several such candidates exist.
    if total is None and vat is not None and "total_keyword" not in summary:
        after_vat = [
            amount for amount in amounts
            if vat["center_y"] + 0.3 * median_height < amount["center_y"]
            <= vat["center_y"] + 2.0 * median_height
            and amount["center_y"] < end_y
        ]
        if len(after_vat) == 1:
            summary["total_keyword"] = after_vat[0]["text"]

    # Logical validation: VAT should not exceed total
    if (
        "vat_keyword" in summary
        and "total_keyword" in summary
    ):

        def to_decimal(text):

            value = money_pattern.search(text.rstrip("."))

            if value is None:
                return None

            number = value.group()

            if "," in number and "." in number:
                if number.rfind(".") > number.rfind(","):
                    number = number.replace(",", "")
                else:
                    number = number.replace(".", "").replace(",", ".")
            elif "," in number:
                number = number.replace(",", ".")

            return Decimal(number)

        vat_amount = to_decimal(
            summary["vat_keyword"]
        )

        total_amount = to_decimal(
            summary["total_keyword"]
        )

        if (
            vat_amount is not None
            and total_amount is not None
        ):

            if vat_amount > total_amount:

                summary["vat_keyword"], summary["total_keyword"] = (
                    summary["total_keyword"],
                    summary["vat_keyword"]
                )

    return summary

def normalize_amount(text):

    if text is None:
        return None

    match = re.search(
        r"(?<![\d.,])(?:\d{1,3}(?:,\d{3})+\.\d{1,2}|"
        r"\d+(?:\.\d{3})*,\d{1,2}|\d+\.\d{1,2})(?![\d.,])",
        str(text).strip().rstrip(".")
    )

    if match is None:
        return None

    number = match.group()

    if "," in number and "." in number:
        if number.rfind(".") > number.rfind(","):
            number = number.replace(",", "")
        else:
            number = number.replace(".", "").replace(",", ".")
    elif "," in number:
        number = number.replace(",", ".")

    return f"{Decimal(number):.2f}"


def build_receipt_json(image_path, summary, pairs):

    items = []
    unmatched_amounts = []

    for pair in pairs:

        amount = normalize_amount(pair["item_amount"])

        if pair["item_name"] is None:

            unmatched_amounts.append({
                "amount": amount,
                "raw_text": pair["item_amount"]
            })

            continue

        items.append({
            "name": pair["item_name"],
            "amount": amount,
            "match_cost": pair["match_cost"]
        })

    return {
        "file_name": image_path.name,
        "vat": normalize_amount(
            summary.get("vat_keyword")
        ),
        "total": normalize_amount(
            summary.get("total_keyword")
        ),
        "items": items,
        "unmatched_amounts": unmatched_amounts
    }

# --------------------------------------------------
# DATASET SELECTION
# --------------------------------------------------

# Dataset directory
image_dir = (
    Path(__file__).resolve().parent.parent
    / "sample-data"
)

# Find all images
image_paths = sorted(
    path
    for path in image_dir.iterdir()
    if path.is_file()
    and path.suffix.lower() in (
        ".png",
        ".jpg",
        ".jpeg"
    )
)

if not image_paths:
    raise FileNotFoundError(
        "No images found in sample-data."
    )

# Diagnostic mode: examine only the receipts listed in receipt_errors.csv.
# Set to False when benchmarking the original, reproducible 30-image sample.
ERRORS_ONLY = True
SAMPLE_SIZE = 30

if ERRORS_ONLY:
    errors_path = Path(__file__).resolve().parent / "receipt_errors.csv"
    if not errors_path.is_file():
        raise FileNotFoundError(
            "receipt_errors.csv not found next to paddle_test.py. "
            "Either copy it here or set ERRORS_ONLY = False."
        )
    with errors_path.open("r", encoding="utf-8-sig", newline="") as error_file:
        reader = csv.DictReader(error_file)
        error_ids = {row["file_name"].strip() for row in reader}
    selected_images = [path for path in image_paths if path.stem in error_ids]
    if not selected_images:
        raise ValueError("No sample-data images matched the error report filenames.")
else:
    random_generator = random.Random(42)
    selected_images = random_generator.sample(
        image_paths,
        k=min(SAMPLE_SIZE, len(image_paths))
    )


# --------------------------------------------------
# INITIALIZE PADDLEOCR
# --------------------------------------------------

ocr = PaddleOCR(
    ocr_version="PP-OCRv6",
    lang="tr",
    device="cpu",
    use_doc_orientation_classify=True,
    use_doc_unwarping=False,
    use_textline_orientation=False
)


# --------------------------------------------------
# PROCESS RECEIPTS
# --------------------------------------------------

all_predictions = []
all_ocr_debug = []

for image_path in selected_images:

    print(f"\n{'=' * 50}")
    print(f"PROCESSING: {image_path.name}")
    print(f"{'=' * 50}")

    # Run OCR
    results = ocr.predict(str(image_path))

    for result in results:

        data = result.json["res"]

        texts = data["rec_texts"]
        scores = data["rec_scores"]
        boxes = data["rec_boxes"]

        # ------------------------------------------
        # CREATE ENTRIES
        # ------------------------------------------

        entries = []

        for text, score, box in zip(
            texts,
            scores,
            boxes
        ):

            if not text.strip():
                continue

            x1, y1, x2, y2 = map(int, box)

            entries.append({
                "text": text,
                "confidence": float(score),
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "center_y": (y1 + y2) / 2
            })

        # Sort entries by vertical position
        entries.sort(
            key=lambda entry: entry["center_y"]
        )

        # ------------------------------------------
        # CLASSIFY ENTRIES
        # ------------------------------------------

        for entry in entries:

            entry["type"] = classify_text(
                entry["text"]
            )

        print(
            f"\nDetected texts: {len(entries)}"
        )

        # ------------------------------------------
        # PRINT ALL OCR ENTRIES
        # ------------------------------------------

        if DEBUG_OCR:

            print("\n--- ALL OCR ENTRIES ---")

            for entry in entries:

                print(
                    f"Text: {entry['text']:<35} "
                    f"| Confidence: {entry['confidence']:.3f} "
                    f"| X: {entry['x1']:<5} "
                    f"| Y: {entry['center_y']:<8} "
                    f"| Type: {entry['type']}"
                )

        # ------------------------------------------
        # EXTRACT RECEIPT SUMMARY
        # ------------------------------------------

        summary = extract_summary(entries)

        print("\n--- RECEIPT SUMMARY ---")
        print(summary)

        # ------------------------------------------
        # ESTIMATE RECEIPT SLOPE
        # ------------------------------------------

        if entries:

            slope = estimate_receipt_slope(
                entries,
                summary
            )

        else:

            slope = 0.0

        print("\n--- RECEIPT SLOPE ---")
        print("Estimated slope:", round(slope, 4))

        # ------------------------------------------
        # MATCH PRODUCTS AND PRICES
        # ------------------------------------------

        print("\n--- PRODUCT-PRICE MATCHING ---")

        if entries:

            pairs = find_item_pairs(
                entries,
                summary
            )

            for pair in pairs:
                print(pair)

            receipt_json = build_receipt_json(
                image_path,
                summary,
                pairs
            )

            all_predictions.append(receipt_json)
            all_ocr_debug.append({
                "file_name": image_path.name,
                "entries": entries,
                "summary": summary,
                "pairs": pairs,
                "prediction": receipt_json
            })

            print("\n--- FINAL JSON ---")

            print(
                json.dumps(
                    receipt_json,
                    ensure_ascii=False,
                    indent=2
                )
            )

        else:

            print("No text detected.")
            all_ocr_debug.append({
                "file_name": image_path.name,
                "entries": [],
                "summary": {},
                "pairs": [],
                "prediction": None
            })

# Save predictions so they can be compared to the labeled dataset.
# This file contains our algorithm's predictions, NOT ground truth labels.
output_name = "predictions_errors.json" if ERRORS_ONLY else "predictions.json"
output_path = Path(__file__).resolve().parent / output_name
output_path.write_text(
    json.dumps(all_predictions, ensure_ascii=False, indent=2),
    encoding="utf-8"
)
print(f"\nSaved {len(all_predictions)} predictions to: {output_path}")

# Diagnostic data: the complete OCR entries and geometry are needed to tell
# whether a failure came from OCR, field classification, or item matching.
debug_name = "ocr_debug_errors.json" if ERRORS_ONLY else "ocr_debug.json"
debug_path = Path(__file__).resolve().parent / debug_name
debug_path.write_text(
    json.dumps(all_ocr_debug, ensure_ascii=False, indent=2),
    encoding="utf-8"
)
print(f"Saved {len(all_ocr_debug)} OCR diagnostic records to: {debug_path}")
