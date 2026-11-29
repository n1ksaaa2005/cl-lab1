import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pipeline import analyse_text, load_rows, tokenize


class StudentTests(unittest.TestCase):
    def test_my_empty_string(self):
        self.assertEqual(tokenize(""), [])

    def test_my_latin_only(self):
        self.assertEqual(tokenize("Hello world"), ["hello", "world"])

    def test_my_numbers_ignored(self):
        self.assertEqual(tokenize("test 123 text"), ["test", "text"])

    def test_my_emoji_ignored(self):
        self.assertEqual(tokenize("текст 🙂 и числа"), ["текст", "и", "числа"])

    def test_long_dash_not_kept(self):
        self.assertEqual(tokenize("Москва—Рига", keep_hyphenated=True), ["москва", "рига"])

    def test_letter_digit_hyphen_splits(self):
        self.assertEqual(tokenize("COVID-19", keep_hyphenated=True), ["covid"])

    def test_configuration_interaction(self):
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

    def test_malformed_second_row_regression(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.csv"
            path.write_text("document_id,text\nx1,текст\nx2\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Некорректная строка CSV 3"):
                load_rows(path)


if __name__ == "__main__":
    unittest.main()
