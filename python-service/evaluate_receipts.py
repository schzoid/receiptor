"""Compare OCR extraction JSON to the 1,068 SCU-CENG reference annotations.

Usage:
    python evaluate_receipts.py --truth "Infromation Extraction Json.zip" \
        --predictions predictions.json

Predictions are the list of JSON dictionaries from build_receipt_json().
This program never reads image files and uses only Python standard libraries.
"""

import argparse
import csv
import json
import re
import unicodedata
import zipfile
from collections import Counter
from decimal import Decimal, InvalidOperation
from difflib import SequenceMatcher
from pathlib import Path


def normalize_money(value):
    if value is None or not str(value).strip():
        return None
    value = str(value).strip().replace("₺", "").replace("TL", "").strip()
    value = value.lstrip("*").strip()
    if "," in value:
        value = value.replace(".", "").replace(",", ".")
    try:
        return Decimal(value).quantize(Decimal("0.01"))
    except InvalidOperation:
        return None


def normalize_name(text):
    text = str(text or "").replace("ı", "i").upper()
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return re.sub(r"[^A-Z0-9]", "", text)


def load_ground_truth(path):
    dataset = {}
    with zipfile.ZipFile(path) as archive:
        for name in archive.namelist():
            if not name.lower().endswith(".json"):
                continue
            file_name = Path(name).stem
            if file_name in dataset:
                raise ValueError(f"Duplicate ground truth filename: {file_name}")
            dataset[file_name] = json.loads(archive.read(name))
    return dataset


def load_predictions(path):
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "predictions" in raw:
        raw = raw["predictions"]
    if isinstance(raw, dict) and "file_name" in raw:
        raw = [raw]
    if not isinstance(raw, list):
        raise ValueError("predictions.json must contain a list of receipt objects")
    result = {}
    for prediction in raw:
        name = Path(prediction["file_name"]).stem
        if name in result:
            raise ValueError(f"Duplicate prediction filename: {name}")
        result[name] = prediction
    return result


def valid_item(item):
    return normalize_name(item.get("name", "")), normalize_money(
        item.get("amount", item.get("price"))
    )


def _matched_count(expected, predicted, fuzzy):
    """Maximum one-to-one matching; same amount required in all modes."""
    candidates = []
    for pred_name, pred_amount in predicted:
        row = []
        for idx, (true_name, true_amount) in enumerate(expected):
            if pred_amount is None or true_amount is None or pred_amount != true_amount:
                continue
            if pred_name == true_name and pred_name:
                row.append(idx)
            elif fuzzy and pred_name and true_name:
                if SequenceMatcher(None, pred_name, true_name).ratio() >= 0.80:
                    row.append(idx)
        candidates.append(row)

    # Rearrange candidates so hard-to-match outputs are considered first.
    assignments = {}

    def search(pred_idx, visited):
        for expected_idx in candidates[pred_idx]:
            if expected_idx in visited:
                continue
            visited.add(expected_idx)
            if expected_idx not in assignments or search(assignments[expected_idx], visited):
                assignments[expected_idx] = pred_idx
                return True
        return False

    order = sorted(range(len(predicted)), key=lambda i: len(candidates[i]))
    for pred_idx in order:
        search(pred_idx, set())
    return len(assignments)


def evaluate(ground_truth, predictions):
    stats = Counter()
    issues = []
    unknown_files = []

    for name, pred in sorted(predictions.items()):
        if name not in ground_truth:
            unknown_files.append(name)
            continue

        truth = ground_truth[name]
        stats["evaluated_receipts"] += 1
        field_errors = []

        for pred_key, truth_key in (("total", "total_amount"), ("vat", "total_tax")):
            expected_value = normalize_money(truth.get(truth_key))
            predicted_value = normalize_money(pred.get(pred_key))
            if expected_value is None:
                stats[f"{pred_key}_unlabeled"] += 1
                continue
            stats[f"{pred_key}_labeled"] += 1
            if predicted_value is not None:
                stats[f"{pred_key}_found"] += 1
            if predicted_value == expected_value:
                stats[f"{pred_key}_correct"] += 1
            else:
                field_errors.append(f"{pred_key}: expected {expected_value}, got {predicted_value}")

        expected_items = [valid_item(item) for item in truth.get("item_list", [])]
        predicted_items = [valid_item(item) for item in pred.get("items", [])]
        stats["expected_items"] += len(expected_items)
        stats["predicted_items"] += len(predicted_items)
        stats["item_pairs_exact"] += _matched_count(expected_items, predicted_items, fuzzy=False)
        fuzzy_matches = _matched_count(expected_items, predicted_items, fuzzy=True)
        stats["item_pairs_fuzzy"] += fuzzy_matches

        if fuzzy_matches < len(expected_items) or fuzzy_matches < len(predicted_items):
            field_errors.append(
                f"item pairs: {fuzzy_matches}/{len(expected_items)} reference pairs "
                f"matched out of {len(predicted_items)} predicted"
            )

        if field_errors:
            issues.append({
                "file_name": name,
                "errors": " | ".join(field_errors),
                "expected_items": json.dumps(truth.get("item_list", []), ensure_ascii=False),
                "predicted_items": json.dumps(pred.get("items", []), ensure_ascii=False),
            })

    return stats, issues, unknown_files


def percentage(numerator, denominator):
    return f"{numerator / denominator * 100:.1f}%" if denominator else "n/a"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--truth", required=True, type=Path, help="ZIP of ground truth JSON files")
    parser.add_argument("--predictions", required=True, type=Path, help="JSON list of predictions")
    parser.add_argument("--errors", type=Path, default=Path("receipt_errors.csv"))
    args = parser.parse_args()

    stats, issues, unknown = evaluate(
        load_ground_truth(args.truth),
        load_predictions(args.predictions),
    )

    print(f"Fiş sayısı: {stats['evaluated_receipts']}")
    for key, label in (("total", "Genel toplam"), ("vat", "Toplam KDV")):
        labeled = stats[f"{key}_labeled"]
        found = stats[f"{key}_found"]
        correct = stats[f"{key}_correct"]
        print(f"{label}: {correct}/{labeled} doğru ({percentage(correct, labeled)}); "
              f"{found}/{labeled} dolu ({percentage(found, labeled)})")

    for mode, label in (("exact", "Tam ad + doğru tutar"),
                        ("fuzzy", "Benzer ad + doğru tutar (>= 0.80)")):
        matched = stats[f"item_pairs_{mode}"]
        precision = matched / stats["predicted_items"] if stats["predicted_items"] else 0
        recall = matched / stats["expected_items"] if stats["expected_items"] else 0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
        print(f"Ürün eşleşmesi ({label}): P={precision:.1%}, R={recall:.1%}, F1={f1:.1%}")

    if unknown:
        print(f"Etiketi bulunmayan tahminler: {len(unknown)} ({', '.join(unknown[:8])})")
    with args.errors.open("w", newline="", encoding="utf-8-sig") as output:
        writer = csv.DictWriter(output, fieldnames=[
            "file_name", "errors", "expected_items", "predicted_items"
        ])
        writer.writeheader()
        writer.writerows(issues)
    print(f"Hata raporu: {args.errors} ({len(issues)} fiş)")


if __name__ == "__main__":
    main()
