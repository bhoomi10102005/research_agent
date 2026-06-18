"""Acceptance checks for fetched-page text extraction."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.extractor import (
    ExtractedPage,
    clean_text,
    extract_text_from_page,
    extract_text_from_pages,
    extract_with_beautifulsoup,
    is_meaningful_text,
    looks_like_html,
    trim_text,
)
from src.fetcher import FetchedPage


def make_page(
    content: str,
    *,
    content_type: str = "text/html",
    url: str = "https://example.com/page",
    final_url: str = "https://example.com/page",
    title: str | None = "Example Page",
) -> FetchedPage:
    return FetchedPage(
        url=url,
        final_url=final_url,
        status_code=200,
        content_type=content_type,
        title=title,
        content=content,
    )


class ExtractorTests(unittest.TestCase):
    def test_clean_text_normalizes_whitespace(self) -> None:
        self.assertEqual(
            clean_text("  First   line \n\n Second\tline  "),
            "First line\nSecond line",
        )

    def test_extract_text_from_page_prefers_trafilatura(self) -> None:
        page = make_page("<html><body>Fallback text</body></html>")
        trafilatura_text = "Main article paragraph. " * 8

        with patch("src.extractor.trafilatura.extract", return_value=trafilatura_text):
            extracted = extract_text_from_page(page, min_text_chars=20)

        self.assertIsInstance(extracted, ExtractedPage)
        self.assertEqual(extracted.extraction_method, "trafilatura")
        self.assertIn("Main article paragraph", extracted.text)

    def test_beautifulsoup_fallback_removes_page_chrome(self) -> None:
        page = make_page(
            """
            <html>
              <body>
                <nav>Menu text should go away</nav>
                <script>console.log("hidden")</script>
                <main>
                  <h1>Company Overview</h1>
                  <p>Meaningful customer-facing content for extraction.</p>
                  <p>More details about operations, locations, and offerings.</p>
                </main>
                <footer>Footer should go away</footer>
              </body>
            </html>
            """
        )

        with patch("src.extractor.trafilatura.extract", return_value=None):
            extracted = extract_text_from_page(page, min_text_chars=40)

        self.assertIsNotNone(extracted)
        self.assertEqual(extracted.extraction_method, "beautifulsoup")
        self.assertIn("Company Overview", extracted.text)
        self.assertNotIn("Menu text", extracted.text)
        self.assertNotIn("Footer should go away", extracted.text)
        self.assertNotIn("console.log", extracted.text)

    def test_beautifulsoup_fallback_handles_plain_text(self) -> None:
        page = make_page(
            "Plain text page with enough meaningful words for the extraction step.",
            content_type="text/plain",
        )

        extracted_text = extract_with_beautifulsoup(page)

        self.assertIn("Plain text page", extracted_text)

    def test_html_is_detected_when_content_type_is_missing(self) -> None:
        self.assertTrue(
            looks_like_html(
                "<html><body>HTML without content type</body></html>",
                "",
            )
        )

    def test_thin_pages_are_skipped(self) -> None:
        page = make_page("<html><body><main>Too short</main></body></html>")

        with patch("src.extractor.trafilatura.extract", return_value=None):
            extracted = extract_text_from_page(page, min_text_chars=50)

        self.assertIsNone(extracted)

    def test_trafilatura_exception_falls_back_to_beautifulsoup(self) -> None:
        page = make_page(
            "<html><body><main>Fallback content is long enough to keep.</main></body></html>"
        )

        with patch(
            "src.extractor.trafilatura.extract",
            side_effect=RuntimeError("parser failed"),
        ):
            extracted = extract_text_from_page(page, min_text_chars=20)

        self.assertIsNotNone(extracted)
        self.assertEqual(extracted.extraction_method, "beautifulsoup")

    def test_long_text_is_trimmed(self) -> None:
        text = "Sentence one.\nSentence two.\nSentence three."

        trimmed = trim_text(text, max_chars=25)

        self.assertTrue(trimmed.endswith("[Text trimmed]"))
        self.assertLess(len(trimmed), len(text) + len("\n[Text trimmed]"))

    def test_is_meaningful_text_uses_cleaned_length(self) -> None:
        self.assertTrue(is_meaningful_text("Useful text " * 6, min_chars=40))
        self.assertFalse(is_meaningful_text(" tiny ", min_chars=40))

    def test_extract_text_from_pages_skips_duplicates_and_thin_pages(self) -> None:
        pages = [
            make_page(
                "<html><body><main>First page has enough meaningful content.</main></body></html>",
                final_url="https://example.com/one",
            ),
            make_page(
                "<html><body><main>Duplicate page content.</main></body></html>",
                final_url="https://example.com/one",
            ),
            make_page(
                "<html><body><main>Second page has enough meaningful content.</main></body></html>",
                final_url="https://example.com/two",
            ),
            make_page(
                "<html><body><main>Thin</main></body></html>",
                final_url="https://example.com/three",
            ),
        ]

        with patch("src.extractor.trafilatura.extract", return_value=None):
            extracted_pages = extract_text_from_pages(pages, min_text_chars=25)

        self.assertEqual(len(extracted_pages), 2)
        self.assertEqual(
            [page.final_url for page in extracted_pages],
            ["https://example.com/one", "https://example.com/two"],
        )


if __name__ == "__main__":
    unittest.main()
