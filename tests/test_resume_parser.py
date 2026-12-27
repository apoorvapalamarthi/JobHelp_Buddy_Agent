import unittest
from unittest.mock import patch

from resume_parser import extract_resume_skills, extract_resume_text


class FakePage:
    def __init__(self, text: str) -> None:
        self.text = text

    def extract_text(self) -> str:
        return self.text


class FakeReader:
    def __init__(self, _pdf, strict: bool = False) -> None:
        self.is_encrypted = False
        self.pages = [FakePage("Resume skills: Python, SQL")]


class ResumeParserTests(unittest.TestCase):
    def test_extracts_only_supported_explicit_skill_terms_in_resume_order(self) -> None:
        skills = extract_resume_skills(
            "Skills: JavaScript, C++, machine learning, SQL. "
            "I like to go hiking."
        )

        self.assertEqual(skills, ["JavaScript", "C++", "Machine Learning", "SQL"])

    def test_extracts_text_locally_from_pdf_pages(self) -> None:
        with patch("resume_parser.PdfReader", FakeReader):
            text = extract_resume_text(b"%PDF test bytes")

        self.assertEqual(text, "Resume skills: Python, SQL")

    def test_rejects_empty_pdf_bytes_before_parsing(self) -> None:
        with self.assertRaises(ValueError):
            extract_resume_text(b"")


if __name__ == "__main__":
    unittest.main()
