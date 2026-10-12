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
    
    def test_my_empty_string(self):
        """Пустая строка даёт ноль токенов."""
        self.assertEqual(tokenize(""), [])

    def test_my_latin_only(self):
        """Латинские слова распознаются."""
        self.assertEqual(tokenize("Hello world"), ["hello", "world"])

    def test_my_numbers_ignored(self):
        """Числа не считаются токенами."""
        self.assertEqual(tokenize("test 123 text"), ["test", "text"])

    def test_my_emoji_ignored(self):
        """Эмодзи не считаются токенами."""
        self.assertEqual(tokenize("текст 🙂 и числа"), ["текст", "и", "числа"])

    def test_min_token_length_excludes_short(self):
        """При min_token_length=2 односимвольные токены исчезают."""
        self.assertEqual(tokenize("я и кот", min_token_length=2), ["кот"])
            # ===== Тесты для уровня «5» =====

    def test_long_dash_not_kept(self):
        """Длинное тире «—» не считается частью токена, даже при keep_hyphenated=True."""
        self.assertEqual(
            tokenize("Москва—Рига", keep_hyphenated=True),
            ["москва", "рига"],
        )

    def test_letter_digit_hyphen_splits(self):
        """Дефис между буквой и цифрой разрывает токен: остаётся буквенная часть."""
        self.assertEqual(
            tokenize("COVID-19", keep_hyphenated=True),
            ["covid"],
        )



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
