"""Text extraction utilities for fetched web pages."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
import re

from bs4 import BeautifulSoup
import trafilatura

from src.fetcher import FetchedPage


MAX_EXTRACTED_TEXT_CHARS = 30_000
MIN_EXTRACTED_TEXT_CHARS = 120
REMOVED_TAGS = (
    "script",
    "style",
    "nav",
    "footer",
    "header",
    "aside",
    "noscript",
    "svg",
    "form",
)


def looks_like_html(content: str, content_type: str) -> bool:
    """Return whether content should be parsed as HTML."""

    if "html" in content_type.lower():
        return True

    stripped_content = content.lstrip().lower()
    return stripped_content.startswith(("<!doctype html", "<html", "<body"))


@dataclass(frozen=True)
class ExtractedPage:
    """Readable text extracted from a fetched page."""

    url: str
    final_url: str
    title: str | None
    text: str
    extraction_method: str


def clean_text(text: str) -> str:
    """Normalize whitespace while preserving paragraph breaks."""

    normalized_lines = []
    for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        clean_line = re.sub(r"[ \t]+", " ", line).strip()
        if clean_line:
            normalized_lines.append(clean_line)

    return "\n".join(normalized_lines)


def trim_text(text: str, max_chars: int = MAX_EXTRACTED_TEXT_CHARS) -> str:
    """Trim text to a safe length for downstream LLM prompts."""

    if max_chars <= 0 or len(text) <= max_chars:
        return text

    trimmed_text = text[:max_chars].rstrip()
    last_break = trimmed_text.rfind("\n")
    if last_break > max_chars * 0.75:
        trimmed_text = trimmed_text[:last_break].rstrip()

    return f"{trimmed_text}\n[Text trimmed]"


def is_meaningful_text(text: str, min_chars: int = MIN_EXTRACTED_TEXT_CHARS) -> bool:
    """Return whether extracted text is long enough to keep."""

    return len(clean_text(text)) >= min_chars


def extract_with_trafilatura(page: FetchedPage) -> str | None:
    """Extract main content using trafilatura."""

    if not looks_like_html(page.content, page.content_type):
        return None

    extracted_text = trafilatura.extract(
        page.content,
        url=page.final_url or page.url,
        include_comments=False,
        include_tables=True,
        deduplicate=True,
        favor_recall=True,
    )
    if not extracted_text:
        return None

    return clean_text(extracted_text)


def extract_with_beautifulsoup(page: FetchedPage) -> str | None:
    """Fallback extraction that removes noisy page chrome."""

    if not looks_like_html(page.content, page.content_type):
        text = clean_text(page.content)
        return text or None

    soup = BeautifulSoup(page.content, "html.parser")
    for tag in soup(REMOVED_TAGS):
        tag.decompose()

    main_content = soup.find("main") or soup.find("article") or soup.body or soup
    extracted_text = main_content.get_text("\n", strip=True)
    cleaned_text = clean_text(extracted_text)
    return cleaned_text or None


def extract_text_from_page(
    page: FetchedPage,
    *,
    min_text_chars: int = MIN_EXTRACTED_TEXT_CHARS,
    max_text_chars: int = MAX_EXTRACTED_TEXT_CHARS,
) -> ExtractedPage | None:
    """Extract readable text from a fetched page, skipping thin pages."""

    extraction_attempts = (
        ("trafilatura", extract_with_trafilatura),
        ("beautifulsoup", extract_with_beautifulsoup),
    )

    for method_name, extractor in extraction_attempts:
        try:
            extracted_text = extractor(page)
        except Exception:
            continue
        if not extracted_text:
            continue

        cleaned_text = trim_text(clean_text(extracted_text), max_text_chars)
        if not is_meaningful_text(cleaned_text, min_text_chars):
            continue

        return ExtractedPage(
            url=page.url,
            final_url=page.final_url,
            title=page.title,
            text=cleaned_text,
            extraction_method=method_name,
        )

    return None


def extract_text_from_pages(
    pages: Iterable[FetchedPage],
    *,
    min_text_chars: int = MIN_EXTRACTED_TEXT_CHARS,
    max_text_chars: int = MAX_EXTRACTED_TEXT_CHARS,
) -> list[ExtractedPage]:
    """Extract readable text from many fetched pages."""

    extracted_pages: list[ExtractedPage] = []
    seen_final_urls: set[str] = set()

    for page in pages:
        dedupe_key = page.final_url or page.url
        if dedupe_key in seen_final_urls:
            continue
        seen_final_urls.add(dedupe_key)

        extracted_page = extract_text_from_page(
            page,
            min_text_chars=min_text_chars,
            max_text_chars=max_text_chars,
        )
        if extracted_page is not None:
            extracted_pages.append(extracted_page)

    return extracted_pages


__all__ = [
    "ExtractedPage",
    "MAX_EXTRACTED_TEXT_CHARS",
    "MIN_EXTRACTED_TEXT_CHARS",
    "clean_text",
    "extract_text_from_page",
    "extract_text_from_pages",
    "extract_with_beautifulsoup",
    "extract_with_trafilatura",
    "is_meaningful_text",
    "looks_like_html",
    "trim_text",
]
