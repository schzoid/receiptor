"""Fast regression tests for classifier.py and evaluate_receipts.py.

Run: python -m unittest -v test_receipt_rules.py
"""

import unittest

from classifier import (
    classify_amount, find_item_pairs, is_product_name_candidate,
    is_standalone_amount,
)
from evaluate_receipts import evaluate


def entry(text, x1, y1, x2=None, y2=None):
    return {
        "text": text, "x1": x1, "y1": y1,
        "x2": x1 + 80 if x2 is None else x2,
        "y2": y1 + 20 if y2 is None else y2,
    }


class ReceiptRuleTests(unittest.TestCase):
    def test_amount_types(self):
        cases = [
            ("TOP KDV", "9,91", "TOTAL_TAX"),
            ("KDV", "8,07", "TOTAL_TAX"),
            ("ARA TOPLAM", "150,00", "SUBTOTAL"),
            ("INDIRIM", "15,00", "DISCOUNT_AMOUNT"),
            ("NAKIT", "109,00", "PAYMENT_AMOUNT"),
            ("PARA USTU", "5,00", "CHANGE_AMOUNT"),
            ("TOPLAM", "109,00", "TOTAL_AMOUNT"),
            ("CAFFE LATTE", "75,00", "UNCLASSIFIED_AMOUNT"),
        ]
        for label, amount, expected in cases:
            with self.subTest(label=label):
                a = entry(amount, 300, 200)
                self.assertEqual(classify_amount(a, [entry(label, 20, 200), a]), expected)

    def test_product_metadata_rejected(self):
        self.assertTrue(is_product_name_candidate(entry("CAFFE LATTE", 20, 200)))
        self.assertFalse(is_product_name_candidate(entry("KASİYER AHMET", 20, 200)))
        self.assertFalse(is_product_name_candidate(entry("TOPKDV", 20, 200)))
        self.assertFalse(is_product_name_candidate(entry("x18", 20, 200)))
        self.assertFalse(is_product_name_candidate(entry("1 ADET X 393.50", 20, 200)))
        self.assertTrue(is_product_name_candidate(entry("FRN-EKMEK 1.50TL (SO", 20, 200)))
        self.assertTrue(is_product_name_candidate(entry("K.BENZIN 95 SVP %18", 20, 200)))

    def test_money_variants_from_real_ocr(self):
        for amount in ("+0,64", "米0.00", "1,355.00", "*120,9", "*8,7.", "×58,00", "÷2,74"):
            with self.subTest(amount=amount):
                self.assertTrue(is_standalone_amount(amount))

    def test_dont_pair_tax_or_payment_as_product(self):
        entries = [
            entry("CAFFE LATTE", 20, 200, 180),
            entry("75,00", 300, 200, 380),
            entry("CROISSANT", 20, 240, 180),
            entry("34,00", 300, 240, 380),
            entry("TOP KDV", 20, 300, 180),
            entry("9,91", 300, 300, 380),
            entry("TOPLAM", 20, 330, 180),
            entry("109,00", 300, 330, 380),
            entry("NAKIT", 20, 360, 180),
            entry("109,00", 300, 360, 380),
        ]
        pairs = find_item_pairs(entries)
        self.assertEqual([(x["item_name"], x["item_amount"]) for x in pairs], [
            ("CAFFE LATTE", "75,00"),
            ("CROISSANT", "34,00"),
        ])

    def test_evaluator_counts_both_fields_and_items(self):
        truth = {
            "1004": {
                "total_amount": "109.00",
                "total_tax": "8.07",
                "item_list": [
                    {"name": "Pıke Misto Grande", "amount": "43.00"},
                    {"name": "Hindi Füm. Jam.", "amount": "66.00"},
                ],
            }
        }
        predictions = {
            "1004": {
                "file_name": "1004.png",
                "total": "109.00",
                "vat": "8.07",
                "items": [
                    {"name": "Pike Misto Grande", "amount": "43.00"},
                    {"name": "Hindi Fum. Jam.", "amount": "66.00"},
                ],
            }
        }
        stats, problems, unknown = evaluate(truth, predictions)
        self.assertEqual(stats["total_correct"], 1)
        self.assertEqual(stats["vat_correct"], 1)
        self.assertEqual(stats["item_pairs_exact"], 2)
        self.assertEqual(stats["item_pairs_fuzzy"], 2)
        self.assertEqual(problems, [])
        self.assertEqual(unknown, [])


if __name__ == "__main__":
    unittest.main()
