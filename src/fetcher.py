"""Web page fetching utilities."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Protocol
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup

from src.config import DEFAULT_FETCH_TIMEOUT_SECONDS


BROWSER_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0 Safari/537.36"
)

DEFAULT_HEADERS = {
    "User-Agent": BROWSER_USER_AGENT,
    "Accept": (
        "text/html,application/xhtml+xml,application/xml;q=0.9,"
        "text/plain;q=0.8,*/*;q=0.7"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}

MAX_CONTENT_CHARS = 1_000_000


class SupportsGet(Protocol):
    """Minimal protocol used by requests.Session and fetcher tests."""

    def get(
        self,
        url: str,
        *,
        headers: dict[str, str],
        timeout: int,
        allow_redirects: bool,
    ) -> requests.Response:
        """Fetch a URL."""


@dataclass(frozen=True)
class FetchedPage:
    """Fetched page content and lightweight response metadata."""

    url: str
    final_url: str
    status_code: int
    content_type: str
    title: str | None
    content: str


def is_fetchable_url(url: str) -> bool:
    """Return whether a URL can be fetched by this module."""

    parsed_url = urlparse(url.strip())
    return parsed_url.scheme in {"http", "https"} and bool(parsed_url.netloc)


def extract_title(content: str, content_type: str) -> str | None:
    """Extract an HTML title when available."""

    if "html" not in content_type.lower():
        return None

    soup = BeautifulSoup(content, "html.parser")
    if soup.title and soup.title.string:
        title = " ".join(soup.title.string.split())
        return title or None

    heading = soup.find("h1")
    if heading:
        title = " ".join(heading.get_text(" ", strip=True).split())
        return title or None

    return None


def _trim_content(content: str, max_content_chars: int) -> str:
    if max_content_chars <= 0:
        return content
    return content[:max_content_chars]


def fetch_url(
    url: str,
    *,
    timeout_seconds: int = DEFAULT_FETCH_TIMEOUT_SECONDS,
    session: SupportsGet | None = None,
    headers: dict[str, str] | None = None,
    max_content_chars: int = MAX_CONTENT_CHARS,
) -> FetchedPage | None:
    """Fetch one URL and return page content, or None for failed pages."""

    clean_url = url.strip()
    if not is_fetchable_url(clean_url):
        return None

    request_headers = {**DEFAULT_HEADERS, **(headers or {})}
    http_client = session or requests.Session()

    try:
        response = http_client.get(
            clean_url,
            headers=request_headers,
            timeout=timeout_seconds,
            allow_redirects=True,
        )
        response.raise_for_status()
    except requests.RequestException:
        return None

    content_type = response.headers.get("Content-Type", "").split(";")[0].strip()
    content = _trim_content(response.text or "", max_content_chars)
    if not content.strip():
        return None

    return FetchedPage(
        url=clean_url,
        final_url=response.url,
        status_code=response.status_code,
        content_type=content_type,
        title=extract_title(content, content_type),
        content=content,
    )


def fetch_pages(
    urls: Iterable[str],
    *,
    timeout_seconds: int = DEFAULT_FETCH_TIMEOUT_SECONDS,
    session: SupportsGet | None = None,
    max_pages: int | None = None,
) -> list[FetchedPage]:
    """Fetch many URLs, skipping failures without raising."""

    fetched_pages: list[FetchedPage] = []
    seen_urls: set[str] = set()
    http_client = session or requests.Session()

    try:
        for url in urls:
            if max_pages is not None and len(fetched_pages) >= max_pages:
                break

            clean_url = url.strip()
            if clean_url in seen_urls:
                continue
            seen_urls.add(clean_url)

            page = fetch_url(
                clean_url,
                timeout_seconds=timeout_seconds,
                session=http_client,
            )
            if page is not None:
                fetched_pages.append(page)
    finally:
        if session is None:
            http_client.close()

    return fetched_pages


def fetch_search_results(
    search_results: Sequence[object],
    *,
    timeout_seconds: int = DEFAULT_FETCH_TIMEOUT_SECONDS,
    session: SupportsGet | None = None,
    max_pages: int | None = None,
) -> list[FetchedPage]:
    """Fetch pages from objects with a `url` attribute, such as SearchResult."""

    urls = [
        str(getattr(result, "url"))
        for result in search_results
        if hasattr(result, "url")
    ]
    return fetch_pages(
        urls,
        timeout_seconds=timeout_seconds,
        session=session,
        max_pages=max_pages,
    )


__all__ = [
    "BROWSER_USER_AGENT",
    "DEFAULT_HEADERS",
    "FetchedPage",
    "fetch_pages",
    "fetch_search_results",
    "fetch_url",
    "extract_title",
    "is_fetchable_url",
]
