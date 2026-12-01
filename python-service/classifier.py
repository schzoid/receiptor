"""Rule-based receipt field classification and product/amount matching.

Drop-in replacement for the classifier.py used by paddle_test.py.
No external dependencies are required.
"""

import re
import unicodedata
from statistics import median


_AMOUNT_BODY = (
    r"(?:\d{1,3}(?:,\d{3})+\.\d{1,2}|"  # 1,355.00
    r"\d+(?:\.\d{3})*,\d{1,2}|"          # 1.355,00 or 120,9
    r"\d+\.\d{1,2})"                     # 120.90
)
_STANDALONE_AMOUNT = re.compile(
    rf"^\s*[*₺+×÷米]?\s*-?\s*{_AMOUNT_BODY}\s*\.?\s*(?:TL|₺)?\s*$",
    re.IGNORECASE,
)
_MONEY_IN_TEXT = re.compile(rf"(?<![\d.,]){_AMOUNT_BODY}(?![\d.,])")


def normalize_text(text):
    text = unicodedata.normalize("NFKD", str(text).upper())
    return "".join(ch for ch in text if not unicodedata.combining(ch))


def _compact(text):
    return re.sub(r"[^A-Z0-9]", "", normalize_text(text))


def detect_candidates(text):
    normalized = normalize_text(text)
    result = []
    if re.search(r"\b\d{1,2}[./-]\d{1,2}[./-]\d{2,4}\b", normalized):
        result.append("DATE")
    if re.search(r"\b\d{1,2}:\d{2}(?::\d{2})?\b", normalized):
        result.append("TIME")
    if _MONEY_IN_TEXT.search(normalized):
        result.append("MONEY")
    if re.search(r"%\s*\d+\b", normalized):
        result.append("PERCENTAGE")
    if "TOPLAM" in normalized:
        result.append("TOTAL_KEYWORD")
    if "KDV" in normalized:
        result.append("TAX_KEYWORD")
    return result or ["TEXT"]


def get_center_y(entry):
    return (entry["y1"] + entry["y2"]) / 2


def get_median_height(entries):
    heights = [e["y2"] - e["y1"] for e in entries if e["y2"] > e["y1"]]
    return median(heights) if heights else 20.0


def get_corrected_y(entry, slope):
    return get_center_y(entry) - slope * entry["x1"]


def is_standalone_amount(text):
    return _STANDALONE_AMOUNT.fullmatch(str(text)) is not None


def find_left_neighbors(target, entries, tolerance, slope=0.0):
    """Nearby OCR fragments to the left, sorted closest-first."""
    y = get_corrected_y(target, slope)
    neighbors = [
        e
        for e in entries
        if e is not target
        and e["x1"] < target["x1"]
        and abs(get_corrected_y(e, slope) - y) <= tolerance
    ]
    return sorted(neighbors, key=lambda e: e["x2"], reverse=True)


def classify_amount(target, entries, slope=0.0):
    """Assign a semantic type to an OCR amount; uncertain values stay unclassified.

    This is deliberately conservative: product prices are not assigned using a
    keyword guess. find_item_pairs considers only UNCLASSIFIED_AMOUNT values.
    """
    if not is_standalone_amount(target["text"]):
        return None

    if re.match(r"^\s*[*₺+×÷米]?\s*-", str(target["text"])):
        return "DISCOUNT_AMOUNT"

    tolerance = get_median_height(entries) * 0.70
    # Taking a few nearest left fragments preserves split labels like TOP + KDV.
    nearby = find_left_neighbors(target, entries, tolerance, slope)[:4]
    context = " ".join(e["text"] for e in reversed(nearby))
    context = normalize_text(context)
    compact = _compact(context)

    # Specific semantic labels MUST precede the generic TOTAL rule.
    if "ARATOPLAM" in compact or "ARATOP" in compact:
        return "SUBTOTAL"
    if "KDV" in compact and "KDVORAN" not in compact and "KDVDAHIL" not in compact:
        return "TOTAL_TAX"
    if any(word in compact for word in ("INDIRIM", "ISKONTO", "KAMPANYAINDIRIM")):
        return "DISCOUNT_AMOUNT"
    if "PARAUSTU" in compact:
        return "CHANGE_AMOUNT"
    if any(word in compact for word in (
        "NAKIT", "KREDIKART", "BANKAKART", "KARTILE", "ODEME", "ODENEN"
    )):
        return "PAYMENT_AMOUNT"
    if any(word in compact for word in ("TOPLAM", "GENELTOP", "ODENECEK")):
        return "TOTAL_AMOUNT"
    # TOP is used as a total label on some receipts, but don't match TOP within
    # an arbitrary word like TOPTAN.
    if re.search(r"\bTOP\b", context):
        return "TOTAL_AMOUNT"
    return "UNCLASSIFIED_AMOUNT"


def is_product_name_candidate(entry):
    # A product may include a unit price ("EKMEK 1.50TL") or VAT rate
    # ("BENZIN %18") inside its recognized name.
    text_types = detect_candidates(entry["text"])
    if is_standalone_amount(entry["text"]):
        return False
    if "DATE" in text_types or "TIME" in text_types:
        return False

    normalized = normalize_text(entry["text"]).strip()
    compact = _compact(normalized)
    if not any(ch.isalpha() for ch in normalized):
        return False

    # Item tax-rate markers such as x18 / x20 are not product names.
    # Case 1286 in the first benchmark exposed this false-positive.
    if re.fullmatch(r"X\s*\d{1,2}", normalized):
        return False
    # Quantity / unit-price notation should not count as a product name.
    if re.match(r"^\d+(?:[.,]\d+)?\s*(?:ADET|KG|LT|X|×)\b", normalized):
        return False

    # Exclude known receipt labels and metadata. Keep this list conservative so
    # product names that happen to contain a common word are not lost.
    exact_labels = {
        "TOP", "TOPLAM", "TOPKDV", "KDV", "ARATOPLAM", "KDVORANI",
        "INDIRIM", "ISKONTO", "NAKIT", "KREDIKARTI", "ODEME",
        "PARAUSTU", "TARIH", "SAAT", "TUTAR", "URUN", "MIKTAR",
        "BIRIMFIYAT", "SATIRTOPLAM", "TESSEKKURLER", "TESEKKURLER",
    }
    if compact in exact_labels:
        return False

    prefixes = (
        "FISNO", "BELGENO", "ISLEMNO", "KASIYER", "VERGINO",
        "VERGIDAIRESI", "MUSTERI", "POSNO", "TERMINALNO", "TOPKDV",
        "TOPLAM", "ARATOPLAM", "PARAUSTU", "KREDIKARTI",
        "KDVORAN", "KDVDAHIL", "ODENECEK", "BANKAKARTI",
    )
    if compact.startswith(prefixes):
        return False
    if any(phrase in normalized for phrase in ("TESEKKUR", "TESSEKKUR")):
        return False
    return True


def _amount_value(text):
    match = _MONEY_IN_TEXT.search(str(text))
    if not match:
        return None
    value = match.group()
    if "," in value and "." in value:
        if value.rfind(".") > value.rfind(","):
            return value.replace(",", "")
        return value.replace(".", "").replace(",", ".")
    return value.replace(",", ".")


def estimate_receipt_slope(entries, summary):
    """Estimate skew from two independent summary label/value pairs."""
    if not summary or not entries:
        return 0.0

    keyword_fields = (
        ("TOPKDV", "vat_keyword"),
        ("TOPLAM", "total_keyword"),
        ("TOP", "total_keyword"),
        ("KDV", "vat_keyword"),
    )
    med = get_median_height(entries)
    slopes = {}

    for keyword_text, field in keyword_fields:
        if field in slopes:
            continue
        expected = _amount_value(summary.get(field))
        if expected is None:
            continue
        labels = [e for e in entries if _compact(e["text"]) == keyword_text]
        if not labels:
            continue
        label = min(labels, key=get_center_y)
        amounts = [
            e for e in entries
            if is_standalone_amount(e["text"])
            and _amount_value(e["text"]) == expected
            and e["x1"] > label["x1"]
            and abs(get_center_y(e) - get_center_y(label)) <= med * 6
        ]
        if not amounts:
            continue
        amount = min(amounts, key=lambda e: abs(get_center_y(e) - get_center_y(label)))
        dx = amount["x1"] - label["x1"]
        if dx == 0:
            continue
        slope = (get_center_y(amount) - get_center_y(label)) / dx
        if abs(slope) <= 0.25:
            slopes[field] = slope

    if len(slopes) < 2:
        return 0.0
    values = list(slopes.values())
    return median(values) if max(values) - min(values) <= 0.06 else 0.0


def _summary_start(entries, med):
    """Locate the receipt summary without treating early KDV table headers as it."""
    total_positions = []
    vat_positions = []
    for entry in entries:
        label = _compact(entry["text"])
        y = get_center_y(entry)
        if label in {"TOP", "TOPLAM"} or label.startswith("TOPLAM"):
            total_positions.append(y)
        elif label in {"TOPKDV", "KDV"}:
            vat_positions.append(y)

    if total_positions:
        total_y = min(total_positions)
        nearby_vat = [y for y in vat_positions if abs(total_y - y) <= med * 8]
        return min([total_y, *nearby_vat])
    # If only a VAT label is seen, cut at VAT rather than including footer rows.
    return min(vat_positions, default=float("inf"))


def find_item_pairs(entries, summary=None):
    if not entries:
        return []

    med = max(get_median_height(entries), 1)
    slope = estimate_receipt_slope(entries, summary or {})
    summary_start = _summary_start(entries, med)
    pairs = []
    used_names = set()

    for price in entries:
        if get_center_y(price) >= summary_start:
            continue
        # Previous implementation classified all monetary values without
        # recognizing split KDV labels; the classifier now blocks summary,
        # discount and payment amounts from entering item matching.
        if classify_amount(price, entries, slope) != "UNCLASSIFIED_AMOUNT":
            continue

        possible_names = []
        for idx, name in enumerate(entries):
            if idx in used_names or not is_product_name_candidate(name):
                continue
            if name["x1"] >= price["x1"]:
                continue
            if get_center_y(name) >= summary_start:
                continue

            dy = abs(get_corrected_y(name, slope) - get_corrected_y(price, slope))
            if dy > med * 1.25:
                continue
            dx = max(0, price["x1"] - name["x2"])
            # Corrected vertical alignment must dominate name width.
            cost = dy / med + 0.04 * dx / med
            possible_names.append((cost, idx, name))

        if possible_names:
            cost, idx, name = min(possible_names, key=lambda c: c[0])
            used_names.add(idx)
            pairs.append({
                "item_name": name["text"],
                "item_amount": price["text"],
                "match_cost": round(cost, 2),
            })
        else:
            pairs.append({
                "item_name": None,
                "item_amount": price["text"],
                "match_cost": None,
            })

    return pairs
