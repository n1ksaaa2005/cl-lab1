from __future__ import annotations

import csv
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pipeline import analyse_text, load_rows, tokenize


class TokenizerTests(unittest.TestCase):
    def test_normal_case(self):
        self.assertEqual(tokenize("Кошка и кот"), ["кошка", "и", "кот"])

    def test_blank_input(self):
        self.assertEqual(tokenize("   "), [])

    def test_punctuation_only(self):
        self.assertEqual(tokenize("...?!"), [])

    def test_keep_hyphenated(self):
        self.assertEqual(
            tokenize("научно-исследовательский", keep_hyphenated=True),
            ["научно-исследовательский"],
        )

    def test_min_token_length(self):
        self.assertEqual(
            tokenize("я и кот", min_token_length=2),
            ["кот"],
        )

    def test_lowercase_changes_unique_count(self):
        lower = analyse_text("Кошка кошка", lowercase=True)
        original_case = analyse_text("Кошка кошка", lowercase=False)
        self.assertEqual(lower["unique_token_count"], 1)
        self.assertEqual(original_case["unique_token_count"], 2)


class InputContractTests(unittest.TestCase):
    def test_missing_text_column(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.csv"
            with path.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=["document_id"])
                writer.writeheader()
                writer.writerow({"document_id": "x1"})
            with self.assertRaises(ValueError):
                load_rows(path)

    def test_blank_document_id(self):
        for value in ("", "   "):
            with self.subTest(value=value), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "blank.csv"
                with path.open("w", encoding="utf-8", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=["document_id", "text"])
                    writer.writeheader(); writer.writerow({"document_id": value, "text": "текст"})
                with self.assertRaisesRegex(ValueError, "Пустой document_id"):
                    load_rows(path)

    def test_malformed_csv_rows(self):
        cases = [("x1", None, False), ("x1", "текст", True)]
        for doc_id, text, extra in cases:
            with self.subTest(extra=extra), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "bad.csv"
                with path.open("w", encoding="utf-8", newline="") as f:
                    f.write("document_id,text\n")
                    f.write("x1\n" if not extra else "x1,текст,лишнее\n")
                with self.assertRaisesRegex(ValueError, "Некорректная строка"):
                    load_rows(path)

    def test_empty_text_is_valid(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "emptytext.csv"
            with path.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=["document_id", "text"])
                writer.writeheader(); writer.writerow({"document_id": "x1", "text": ""})
            self.assertEqual(load_rows(path)[0]["text"], "")

    def test_duplicate_document_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dup.csv"
            with path.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=["document_id", "text"])
                writer.writeheader()
                writer.writerow({"document_id": "x1", "text": "один"})
                writer.writerow({"document_id": "x1", "text": "два"})
            with self.assertRaises(ValueError):
                load_rows(path)


if __name__ == "__main__":
    unittest.main()
