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



    def test_configuration_interaction(self):
        """Различие конфигураций на односимвольной части дефисного токена."""
        text = "E-mail и email"
        self.assertEqual(tokenize(text, keep_hyphenated=False, min_token_length=1), ["e", "mail", "и", "email"])
        self.assertEqual(tokenize(text, keep_hyphenated=True, min_token_length=1), ["e-mail", "и", "email"])
        self.assertEqual(tokenize(text, keep_hyphenated=False, min_token_length=2), ["mail", "email"])
        self.assertEqual(tokenize(text, keep_hyphenated=True, min_token_length=2), ["e-mail", "email"])

    def test_unicode_hyphen_boundary(self):
        self.assertEqual(tokenize("север‐юг", keep_hyphenated=True), ["север", "юг"])

    def test_multiple_hyphens(self):
        self.assertEqual(tokenize("мама-мыла-раму", keep_hyphenated=True), ["мама-мыла-раму"])

    def test_only_numbers_and_emoji(self):
        self.assertEqual(tokenize("123 🙂 456"), [])

    def test_invalid_min_token_length(self):
        with self.assertRaises(ValueError):
            tokenize("текст", min_token_length=0)

    def test_homework_h013(self):
        rows = load_rows(ROOT / "data" / "raw" / "homework_texts.csv")
        text = next(row["text"] for row in rows if row["document_id"] == "h013")
        stats = analyse_text(text, min_token_length=2)
        self.assertEqual((stats["token_count"], stats["unique_token_count"]), (2, 2))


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
                    writer.writeheader()
                    writer.writerow({"document_id": value, "text": "текст"})
                with self.assertRaisesRegex(ValueError, "Пустой document_id"):
                    load_rows(path)

    def test_malformed_csv_rows(self):
        for row in ("x1\n", "x1,текст,лишнее\n"):
            with self.subTest(row=row), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "bad.csv"
                path.write_text("document_id,text\n" + row, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "Некорректная строка"):
                    load_rows(path)

    def test_empty_text_is_valid(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "empty.csv"
            path.write_text("document_id,text\nx1,\n", encoding="utf-8")
            self.assertEqual(load_rows(path)[0]["text"], "")

    def test_malformed_second_row_regression(self):
        """Корректная первая строка не должна скрывать дефект второй."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.csv"
            path.write_text("document_id,text\nx1,текст\nx2\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Некорректная строка CSV 3"):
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
