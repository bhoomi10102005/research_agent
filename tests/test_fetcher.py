"""Acceptance checks for web page fetching."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.fetcher import (
    BROWSER_USER_AGENT,
    FetchedPage,
    extract_title,
    fetch_pages,
    fetch_search_results,
    fetch_url,
    is_fetchable_url,
)
from src.search import SearchResult


class FakeResponse:
    def __init__(
        self,
        *,
        url: str = "https://example.com/final",
        status_code: int = 200,
        content_type: str = "text/html; charset=utf-8",
        text: str = "<html><title>Example Title</title><body>Hello</body></html>",
    ) -> None:
        self.url = url
        self.status_code = status_code
        self.headers = {"Content-Type": content_type}
        self.text = text

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")


class FakeSession:
    def __init__(self, responses: list[FakeResponse | Exception]) -> None:
        self.responses = responses
        self.calls: list[dict[str, object]] = []

    def get(
        self,
        url: str,
        *,
        headers: dict[str, str],
        timeout: int,
        allow_redirects: bool,
    ) -> FakeResponse:
        self.calls.append(
            {
                "url": url,
                "headers": headers,
                "timeout": timeout,
                "allow_redirects": allow_redirects,
            }
        )
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


class FetcherTests(unittest.TestCase):
    def test_fetch_url_returns_page_with_title_and_browser_headers(self) -> None:
        session = FakeSession([FakeResponse()])

        page = fetch_url(
            "https://example.com/about",
            timeout_seconds=7,
            session=session,
        )

        self.assertIsInstance(page, FetchedPage)
        self.assertEqual(page.title, "Example Title")
        self.assertEqual(page.final_url, "https://example.com/final")
        self.assertEqual(page.status_code, 200)
        self.assertEqual(page.content_type, "text/html")
        self.assertIn("Hello", page.content)
        self.assertEqual(session.calls[0]["timeout"], 7)
        self.assertTrue(session.calls[0]["allow_redirects"])
        headers = session.calls[0]["headers"]
        self.assertEqual(headers["User-Agent"], BROWSER_USER_AGENT)

    def test_fetch_url_returns_none_for_http_failure(self) -> None:
        session = FakeSession([FakeResponse(status_code=404)])

        self.assertIsNone(fetch_url("https://example.com/missing", session=session))

    def test_fetch_url_returns_none_for_timeout(self) -> None:
        session = FakeSession([requests.Timeout("too slow")])

        self.assertIsNone(fetch_url("https://example.com/slow", session=session))

    def test_fetch_url_rejects_invalid_urls_without_calling_session(self) -> None:
        session = FakeSession([FakeResponse()])

        self.assertIsNone(fetch_url("not-a-url", session=session))
        self.assertEqual(session.calls, [])

    def test_fetch_pages_skips_failed_pages(self) -> None:
        session = FakeSession(
            [
                FakeResponse(text="<html><title>First</title></html>"),
                requests.ConnectionError("blocked"),
                FakeResponse(text="<html><title>Third</title></html>"),
            ]
        )

        pages = fetch_pages(
            [
                "https://example.com/one",
                "https://example.com/two",
                "https://example.com/three",
            ],
            session=session,
        )

        self.assertEqual([page.title for page in pages], ["First", "Third"])

    def test_fetch_pages_respects_max_pages(self) -> None:
        session = FakeSession(
            [
                FakeResponse(text="<html><title>First</title></html>"),
                FakeResponse(text="<html><title>Second</title></html>"),
            ]
        )

        pages = fetch_pages(
            ["https://example.com/one", "https://example.com/two"],
            session=session,
            max_pages=1,
        )

        self.assertEqual(len(pages), 1)
        self.assertEqual(len(session.calls), 1)

    def test_extract_title_uses_h1_fallback(self) -> None:
        title = extract_title(
            "<html><body><h1>Fallback Heading</h1></body></html>",
            "text/html",
        )

        self.assertEqual(title, "Fallback Heading")

    def test_extract_title_ignores_plain_text(self) -> None:
        self.assertIsNone(extract_title("Plain text", "text/plain"))

    def test_is_fetchable_url_only_allows_http_and_https(self) -> None:
        self.assertTrue(is_fetchable_url("https://example.com"))
        self.assertTrue(is_fetchable_url("http://example.com"))
        self.assertFalse(is_fetchable_url("ftp://example.com"))
        self.assertFalse(is_fetchable_url("example.com"))

    def test_fetch_search_results_uses_url_attributes(self) -> None:
        search_results = [
            SearchResult(
                title="Example",
                url="https://example.com",
                snippet="Example snippet",
                query="example query",
                rank=1,
            )
        ]
        session = FakeSession([FakeResponse()])

        pages = fetch_search_results(search_results, session=session)

        self.assertEqual(len(pages), 1)
        self.assertEqual(session.calls[0]["url"], "https://example.com")


if __name__ == "__main__":
    unittest.main()
