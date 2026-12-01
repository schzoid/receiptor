"""Re-run current receipt rules on already saved PaddleOCR entries (no OCR call).

Example:
    python replay_ocr_debug.py --input ocr_debug.json \
        --output predictions_replayed.json \
        --truth "Infromation Extraction Json.zip"

The script loads only pure post-processing functions from the local
paddle_test.py, so importing the PaddleOCR module cannot accidentally start
model initialization or process images again.
"""

import argparse
import ast
import json
import re
from decimal import Decimal
from pathlib import Path
from statistics import median

from classifier import find_item_pairs
from evaluate_receipts import evaluate, load_ground_truth


def _load_postprocessing_functions(path):
    """Load named, trusted function declarations without top-level OCR code."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    required = {"extract_summary", "normalize_amount", "build_receipt_json"}
    nodes = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in required
    ]
    if {node.name for node in nodes} != required:
        raise ValueError(f"Could not find all post-processing functions in {path}")
    isolated = ast.Module(body=nodes, type_ignores=[])
    scope = {"re": re, "median": median, "Decimal": Decimal}
    exec(compile(isolated, str(path), "exec"), scope)
    return (scope["extract_summary"], scope["build_receipt_json"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Saved ocr_debug.json")
    parser.add_argument("--output", type=Path, default=Path("predictions_replayed.json"))
    parser.add_argument("--paddle-script", type=Path, default=Path(__file__).with_name("paddle_test.py"))
    parser.add_argument("--truth", type=Path, help="Optional original annotation ZIP")
    args = parser.parse_args()

    extract_summary, build_receipt_json = _load_postprocessing_functions(args.paddle_script)
    debug_records = json.loads(args.input.read_text(encoding="utf-8"))
    predictions = []

    for record in debug_records:
        entries = record["entries"]
        summary = extract_summary(entries)
        pairs = find_item_pairs(entries, summary)
        predictions.append(build_receipt_json(Path(record["file_name"]), summary, pairs))

    args.output.write_text(json.dumps(predictions, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Replayed {len(predictions)} receipts without PaddleOCR: {args.output}")

    if args.truth:
        ground_truth = load_ground_truth(args.truth)
        baseline = {
            Path(r["file_name"]).stem: r["prediction"]
            for r in debug_records if r.get("prediction") is not None
        }
        latest = {Path(r["file_name"]).stem: r for r in predictions}
        for title, predictions_by_name in (("Recorded baseline", baseline), ("Current rules", latest)):
            stats, _, _ = evaluate(ground_truth, predictions_by_name)
            print(
                f"{title}: total {stats['total_correct']}/{stats['total_labeled']}, "
                f"VAT {stats['vat_correct']}/{stats['vat_labeled']}, "
                f"fuzzy item pairs {stats['item_pairs_fuzzy']}/{stats['expected_items']}"
            )
        print("Note: These are previously selected problem receipts, not an unbiased test set.")


if __name__ == "__main__":
    main()
