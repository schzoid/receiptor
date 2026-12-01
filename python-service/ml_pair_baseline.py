"""First supervised product-price relationship baseline for Turkish receipts.

This experiment uses SAVED PaddleOCR entries, not receipt images or cloud APIs.
It learns whether a candidate product text and a candidate amount belong
together, using spatial and OCR features (not ground-truth labels as features).

Requirements: numpy, scipy, scikit-learn, classifier.py, evaluate_receipts.py.

Example (from python-service):
    python ml_pair_baseline.py --debug ocr_debug_adaptive_sample.json \
        --truth "Infromation Extraction Json.zip"

The 5-fold evaluation splits BY RECEIPT, never by individual text pair.
Only trustworthy OCR<->annotation links become positive training examples.
The current 30-receipt set is a PROTOTYPE, not a generalization benchmark;
evaluate on new, held-out receipts before making production claims.
"""

import argparse
import json
import re
import statistics
from collections import Counter
from decimal import Decimal
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from classifier import is_product_name_candidate
from evaluate_receipts import (
    evaluate, load_ground_truth, normalize_money, normalize_name,
)


AMOUNT_PATTERN = re.compile(
    r"^\s*[*₺+×÷米]?\s*-?\s*"
    r"(?:\d{1,3}(?:[.,]\d{3})+[.,]\d{2}|\d+[.,]\d{2})"
    r"\s*(?:TL|₺)?\s*$",
    re.IGNORECASE,
)

FEATURE_NAMES = [
    "vertical_distance_in_text_heights",
    "signed_vertical_distance_in_text_heights",
    "horizontal_gap_in_text_heights",
    "center_horizontal_distance_in_text_heights",
    "row_overlap_fraction",
    "name_is_left_of_amount",
    "name_starts_before_amount",
    "name_relative_y",
    "amount_relative_y",
    "amount_relative_x",
    "name_box_width_in_heights",
    "name_text_length",
    "name_digit_fraction",
    "name_ocr_confidence",
    "amount_ocr_confidence",
    "amount_is_negative",
]


def money_value(text):
    """Accept only standalone receipt amounts, not prices inside a paragraph."""
    if not AMOUNT_PATTERN.fullmatch(str(text)):
        return None
    raw = str(text).strip()
    negative = bool(re.search(r"^-", raw.lstrip("*₺+×÷米 ")))
    raw = raw.replace("米", "").replace("×", "").replace("÷", "")
    raw = raw.lstrip("*₺+ ")
    raw = re.sub(r"(?:TL|₺)\s*$", "", raw, flags=re.I).strip()
    if "," in raw and "." in raw:
        if raw.rfind(".") > raw.rfind(","):
            raw = raw.replace(",", "")
        else:
            raw = raw.replace(".", "").replace(",", ".")
    elif "," in raw:
        raw = raw.replace(",", ".")
    try:
        value = Decimal(raw).quantize(Decimal("0.01"))
        return -abs(value) if negative else value
    except Exception:
        return None


def make_candidates(entries, max_vertical_heights=3.5):
    """Candidate generation is deliberately simple and independent of truth.

    It is *not* yet a document-level detector. A candidate recall below 100%
    places an upper bound on what the learned matcher can recover.
    """
    if not entries:
        return []
    h = [max(e["y2"] - e["y1"], 1) for e in entries]
    median_height = max(statistics.median(h), 1)
    x_min = min(e["x1"] for e in entries)
    x_max = max(e["x2"] for e in entries)
    y_min = min(e["y1"] for e in entries)
    y_max = max(e["y2"] for e in entries)
    width = max(x_max - x_min, 1)
    height = max(y_max - y_min, 1)

    names = [i for i,e in enumerate(entries) if is_product_name_candidate(e)]
    amounts = [(j, money_value(e["text"])) for j,e in enumerate(entries)]
    amounts = [(j,v) for j,v in amounts if v is not None]
    candidates = []
    for j,value in amounts:
        price = entries[j]
        for i in names:
            if i == j:
                continue
            name = entries[i]
            name_y = (name["y1"] + name["y2"]) / 2
            amount_y = (price["y1"] + price["y2"]) / 2
            dy = name_y - amount_y
            if abs(dy) > max_vertical_heights * median_height:
                continue
            # Favor ordinary product-left/amount-right receipts, while still
            # admitting slightly overlapping OCR boxes.
            if name["x1"] > price["x1"] + 1.5 * median_height:
                continue
            overlap = max(0, min(name["y2"],price["y2"]) - max(name["y1"],price["y1"]))
            min_h = max(min(name["y2"]-name["y1"],price["y2"]-price["y1"]), 1)
            raw_name = name["text"]
            digits = sum(ch.isdigit() for ch in raw_name)
            features = [
                abs(dy) / median_height,
                dy / median_height,
                (price["x1"] - name["x2"]) / median_height,
                (price["x1"] + price["x2"] - name["x1"] - name["x2"]) / (2 * median_height),
                overlap / min_h,
                float(name["x2"] <= price["x1"]),
                float(name["x1"] < price["x1"]),
                (name_y-y_min) / height,
                (amount_y-y_min) / height,
                (price["x1"]-x_min) / width,
                (name["x2"]-name["x1"]) / median_height,
                min(len(raw_name), 100),
                digits / max(len(raw_name), 1),
                float(name.get("confidence", 0.0)),
                float(price.get("confidence", 0.0)),
                float(value < 0),
            ]
            candidates.append({
                "name_idx": i, "amount_idx": j, "amount": value,
                "features": features,
            })
    return candidates


def label_candidates(entries, candidates, ground_truth, min_similarity=0.8):
    """Conservatively align annotated items with OCR text+amount pairs.

    A price with an annotation but no recoverable OCR name remains unlabeled;
    its candidate pairs are excluded from training, not assumed negative.
    """
    items = ground_truth.get("item_list", [])
    used = set()
    positives = set()
    matched_gold = 0
    unmatched_amounts = set()
    for item in items:
        gt_name = normalize_name(item.get("name"))
        gt_amount = normalize_money(item.get("amount"))
        if not gt_name or gt_amount is None:
            continue
        compatible = []
        for k,c in enumerate(candidates):
            if k in used or c["amount"] != gt_amount:
                continue
            sim = SequenceMatcher(None, gt_name,
                                  normalize_name(entries[c["name_idx"]]["text"])).ratio()
            if sim < min_similarity:
                continue
            distance = c["features"][0]
            compatible.append((sim - 0.02 * distance,k))
        if compatible:
            _,winner=max(compatible)
            positives.add(winner)
            used.add(winner)
            matched_gold+=1
        else:
            unmatched_amounts.add(gt_amount)

    # Negative examples can include a price that is not an annotated item.
    # But do not call unknown OCR pairings negative if their labeled item was
    # unalignable (e.g., a product name split across several OCR fragments).
    labeled = []
    for k,c in enumerate(candidates):
        if k in positives:
            labeled.append((k,1))
        elif c["amount"] not in unmatched_amounts:
            labeled.append((k,0))
    return labeled, matched_gold


def choose_pairs(entries, candidates, probabilities, threshold=0.5):
    """Greedy one-to-one matching; each OCR name and amount used at most once."""
    used_names, used_amounts = set(),set()
    selected = []
    for idx in sorted(range(len(candidates)), key=lambda i: probabilities[i], reverse=True):
        c=candidates[idx]
        if probabilities[idx] < threshold:
            break
        if c["name_idx"] in used_names or c["amount_idx"] in used_amounts:
            continue
        used_names.add(c["name_idx"])
        used_amounts.add(c["amount_idx"])
        selected.append({
            "name": entries[c["name_idx"]]["text"],
            "amount": f"{c['amount']:.2f}",
            "match_cost": round(1-float(probabilities[idx]),4),
        })
    return selected


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    here=Path(__file__).resolve().parent
    parser.add_argument("--debug",type=Path,default=here/"ocr_debug_adaptive_sample.json")
    parser.add_argument("--truth",type=Path,required=True)
    parser.add_argument("--output",type=Path,default=here/"ml_pair_cv_predictions.json")
    parser.add_argument("--folds",type=int,default=5)
    parser.add_argument("--threshold",type=float,default=0.5)
    args=parser.parse_args()
    if args.folds<2:parser.error("At least 2 folds required")
    if not 0<=args.threshold<=1:parser.error("Threshold must be between 0 and 1")
    records=json.loads(args.debug.read_text(encoding="utf-8"))
    truth=load_ground_truth(args.truth)
    data=[]
    seen_ids=set()
    for rec in records:
        rid=Path(rec["file_name"]).stem
        if rid not in truth:
            continue
        if rid in seen_ids:
            raise ValueError(f"Repeated receipt ID in OCR debug data: {rid}")
        seen_ids.add(rid)
        entries=rec["entries"]
        candidates=make_candidates(entries)
        labeled,aligned=label_candidates(entries,candidates,truth[rid])
        data.append({"id":rid,"record":rec,"candidates":candidates,
                     "labeled":labeled,"aligned":aligned})
    if len(data)<args.folds:parser.error("Too few receipts for the requested number of folds")

    references=sum(len(truth[d["id"]].get("item_list",[])) for d in data)
    aligned=sum(d["aligned"] for d in data)
    positives=sum(sum(label for _,label in d["labeled"]) for d in data)
    negatives=sum(sum(not label for _,label in d["labeled"]) for d in data)
    print(f"Dataset: {len(data)} receipts, {references} annotated items")
    print(f"Automatic positive labels: {aligned}/{references}; labeled pairs: +{positives} / -{negatives}")
    if positives<args.folds*2:
        raise RuntimeError("Too few trustworthy positive OCR/annotation links to train")

    ids=np.arange(len(data))
    groups=np.array([d["id"] for d in data])
    cv=GroupKFold(n_splits=args.folds)
    heldout={}
    for fold,(train_ids,test_ids) in enumerate(cv.split(ids,groups=groups),1):
        X=[];y=[]
        for index in train_ids:
            sample=data[index]
            for candidate_idx,label in sample["labeled"]:
                X.append(sample["candidates"][candidate_idx]["features"])
                y.append(label)
        if len(set(y))<2:
            raise RuntimeError(f"Fold {fold} cannot train: only one class in training data")
        model=make_pipeline(StandardScaler(),LogisticRegression(
            class_weight="balanced",max_iter=2000,random_state=42,
        ))
        model.fit(np.asarray(X,dtype=float),np.asarray(y,dtype=int))
        fold_predictions={}
        for index in test_ids:
            sample=data[index]
            pairs=sample["candidates"]
            confidence=(model.predict_proba(np.asarray([c["features"] for c in pairs],dtype=float))[:,1]
                        if pairs else np.array([]))
            old=sample["record"].get("prediction") or {}
            pred={"file_name":sample["record"]["file_name"],
                  "total":old.get("total"),"vat":old.get("vat"),
                  "items":choose_pairs(sample["record"]["entries"],pairs,confidence,args.threshold),
                  "unmatched_amounts":[]}
            fold_predictions[sample["id"]]=pred
            heldout[sample["id"]]=pred
        stats,_,_=evaluate(truth,fold_predictions)
        print(f"Fold {fold}: {len(test_ids)} receipts | item pairs "
              f"{stats['item_pairs_fuzzy']}/{stats['expected_items']} | "
              f"predicted {stats['predicted_items']}")

    results=[heldout[d["id"]] for d in data]
    stats,issues,_=evaluate(truth,heldout)
    old_predictions={
        d["id"]:d["record"]["prediction"] for d in data
        if isinstance(d["record"].get("prediction"),dict)
    }
    old,_,_=evaluate(truth,old_predictions) if old_predictions else (None,[],[])
    print("\n=== Out-of-fold relationship extraction ===")
    for label,s in (("Current rules",old),("ML (held-out)",stats)):
        if s is None:
            continue
        matched=s["item_pairs_fuzzy"]
        p=matched/s["predicted_items"] if s["predicted_items"] else 0
        r=matched/s["expected_items"] if s["expected_items"] else 0
        f1=2*p*r/(p+r) if p+r else 0
        print(f"{label}: P={p:.1%}, R={r:.1%}, F1={f1:.1%}; "
              f"{matched}/{s['expected_items']} reference pairs found")
    item_issues=sum("item pairs:" in issue["errors"] for issue in issues)
    print(f"Held-out receipts with an item-pair error: {item_issues}")
    if len(old_predictions) < len(data):
        print("Note: OCR-only records lack total/VAT predictions; "
              "this experiment evaluates learned item matching only.")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding="utf-8")
    print("Saved:",args.output)


if __name__=="__main__":
    main()
