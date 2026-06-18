"""Search query planning and source discovery."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from ddgs import DDGS

from src.extractor import ExtractedPage
from src.models import Source


QUERY_TEMPLATES = (
    "{company} official website about",
    "{company} business overview locations",
    "{company} projects offerings",
    "{company} recent developments expansion plans",
    "{company} annual report investor presentation",
    "{company} customer reviews complaints",
    "{company} sales customer experience challenges",
    "{company} news expansion",
)

CURATED_SOURCE_URLS = {
    "adani realty": (
        "https://www.adanirealty.com/",
        "https://www.adanirealty.com/about-us",
        "https://www.adanirealty.com/residential",
        "https://www.adanirealty.com/commercial",
    ),
    "sobha": (
        "https://www.sobha.com/",
        "https://www.sobha.com/about-us/",
        "https://www.sobha.com/investor-relations/",
        "https://www.sobha.com/residential/",
    ),
    "prestige group": (
        "https://www.prestigeconstructions.com/",
        "https://www.prestigeconstructions.com/about-us",
        "https://www.prestigeconstructions.com/residential",
        "https://www.prestigeconstructions.com/investors",
    ),
    "brigade group": (
        "https://www.brigadegroup.com/",
        "https://www.brigadegroup.com/about-us",
        "https://www.brigadegroup.com/residential",
        "https://www.brigadegroup.com/investors",
    ),
    "puravankara": (
        "https://www.puravankara.com/",
        "https://www.puravankara.com/about-us/",
        "https://www.puravankara.com/residential-projects/",
        "https://www.puravankara.com/investors/",
    ),
}

TRACKING_QUERY_PREFIXES = ("utm_",)
TRACKING_QUERY_KEYS = {
    "fbclid",
    "gclid",
    "mc_cid",
    "mc_eid",
    "msclkid",
    "ref",
}

REPUTABLE_NEWS_DOMAINS = {
    "bloomberg.com",
    "business-standard.com",
    "economictimes.indiatimes.com",
    "financialexpress.com",
    "forbes.com",
    "livemint.com",
    "moneycontrol.com",
    "reuters.com",
    "thehindubusinessline.com",
}

LOW_VALUE_DOMAINS = {
    "facebook.com",
    "instagram.com",
    "linkedin.com",
    "pinterest.com",
    "quora.com",
    "reddit.com",
    "tiktok.com",
    "x.com",
    "youtube.com",
}

SOURCE_MIN_TEXT_CHARS = 250
SOURCE_DEFAULT_MIN_RESULTS = 5
SOURCE_DEFAULT_MAX_RESULTS = 10

DIRECT_RELEVANCE_KEYWORDS = {
    "about": 12,
    "overview": 10,
    "location": 8,
    "locations": 8,
    "project": 10,
    "projects": 10,
    "offering": 10,
    "offerings": 10,
    "service": 6,
    "services": 6,
    "annual report": 18,
    "investor presentation": 18,
    "investor": 14,
    "press release": 12,
    "newsroom": 12,
    "expansion": 10,
    "launch": 8,
    "customer": 8,
    "review": 6,
    "complaint": 6,
    "sales": 6,
}

LOW_VALUE_PAGE_KEYWORDS = {
    "directory",
    "login",
    "signup",
    "sign-up",
    "privacy policy",
    "terms of use",
    "cookie policy",
    "sitemap",
}


@dataclass(frozen=True)
class SearchResult:
    """Normalized search result returned by the source discovery step."""

    title: str
    url: str
    snippet: str
    query: str
    rank: int
    score: int = 0
    source_type: str = "general"


@dataclass(frozen=True)
class RankedSource:
    """A source selected after fetched-page quality and relevance scoring."""

    source: Source
    score: int
    source_type: str
    reasons: tuple[str, ...]
    text_length: int


class SearchError(RuntimeError):
    """Raised when a search provider fails unexpectedly."""


SearchProvider = Callable[[str, int], list[dict[str, str]]]



def normalize_company_name(company_name: str) -> str:
    """Return a clean company name or raise a readable validation error."""

    normalized = " ".join(company_name.split())
    if not normalized:
        raise ValueError("company_name is required.")
    return normalized


def generate_search_queries(company_name: str) -> list[str]:
    """Generate targeted source-discovery queries for a company."""

    clean_company = normalize_company_name(company_name)
    return [template.format(company=clean_company) for template in QUERY_TEMPLATES]


def curated_source_urls(company_name: str) -> tuple[str, ...]:
    """Return known official source URLs for assignment sample companies."""

    clean_company = normalize_company_name(company_name).lower()
    return CURATED_SOURCE_URLS.get(clean_company, ())


def normalize_url(url: str) -> str:
    """Normalize a result URL for comparison and display."""

    parsed_url = urlparse(url.strip())
    if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
        return ""

    query_items = []
    for key, value in parse_qsl(parsed_url.query, keep_blank_values=True):
        lower_key = key.lower()
        if lower_key in TRACKING_QUERY_KEYS:
            continue
        if any(lower_key.startswith(prefix) for prefix in TRACKING_QUERY_PREFIXES):
            continue
        query_items.append((key, value))

    normalized_path = parsed_url.path.rstrip("/") or "/"
    normalized_url = urlunparse(
        (
            parsed_url.scheme.lower(),
            parsed_url.netloc.lower(),
            normalized_path,
            "",
            urlencode(query_items, doseq=True),
            "",
        )
    )
    return normalized_url


def result_domain(url: str) -> str:
    """Return a normalized hostname for a URL."""

    hostname = urlparse(url).hostname or ""
    if hostname.startswith("www."):
        hostname = hostname[4:]
    return hostname.lower()


def _domain_root(domain: str) -> str:
    parts = domain.split(".")
    if len(parts) <= 2:
        return domain
    return ".".join(parts[-2:])


def _company_tokens(company_name: str) -> set[str]:
    clean_company = normalize_company_name(company_name).lower()
    tokens = {
        "".join(character for character in token if character.isalnum())
        for token in clean_company.split()
    }
    ignored_tokens = {"and", "group", "limited", "ltd", "pvt", "private", "the"}
    return {token for token in tokens if token and token not in ignored_tokens}


def _compact_domain(domain: str) -> str:
    return "".join(character for character in domain if character.isalnum())


def _domain_matches_company(domain: str, company_name: str) -> bool:
    tokens = _company_tokens(company_name)
    if not tokens:
        return False

    compact_domain = _compact_domain(domain)
    if len(tokens) == 1:
        return next(iter(tokens)) in compact_domain

    return all(token in compact_domain for token in tokens)


def _text_mentions_company(text: str, company_name: str) -> bool:
    tokens = _company_tokens(company_name)
    compact_text = "".join(character.lower() for character in text if character.isalnum())
    return bool(tokens) and all(token in compact_text for token in tokens)


def _normalize_optional_url(value: str | None) -> str:
    if not value:
        return ""

    clean_value = value.strip()
    if "://" not in clean_value:
        clean_value = f"https://{clean_value}"

    return normalize_url(clean_value)


def classify_source(url: str, title: str, snippet: str, company_name: str) -> str:
    """Classify a result into a broad source type used for ranking."""

    domain = result_domain(url)
    combined_text = f"{title} {snippet} {url}".lower()

    if domain in LOW_VALUE_DOMAINS or _domain_root(domain) in LOW_VALUE_DOMAINS:
        return "low_value"

    if _domain_matches_company(domain, company_name):
        return "official"

    if any(keyword in combined_text for keyword in ("investor", "annual report")):
        return "investor"

    if any(keyword in combined_text for keyword in ("press release", "newsroom")):
        return "press_release"

    if domain in REPUTABLE_NEWS_DOMAINS or _domain_root(domain) in REPUTABLE_NEWS_DOMAINS:
        return "reputable_news"

    return "general"


def score_search_result(
    result: SearchResult,
    company_name: str,
    preferred_domain: str | None = None,
) -> int:
    """Score a result so official and credible sources rank higher."""

    score = max(0, 50 - result.rank)
    title = result.title.lower()
    snippet = result.snippet.lower()
    url = result.url.lower()
    domain = result_domain(result.url)
    combined_text = f"{title} {snippet} {url}"

    company_tokens = _company_tokens(company_name)
    if _domain_matches_company(domain, company_name):
        score += 45
    elif company_tokens and any(token in domain for token in company_tokens):
        score += 12

    if _text_mentions_company(combined_text, company_name):
        score += 15

    normalized_preferred_domain = _normalize_optional_url(preferred_domain)
    if (
        normalized_preferred_domain
        and result_domain(normalized_preferred_domain) == domain
    ):
        score += 50

    keyword_weights = {
        "official": 18,
        "about": 12,
        "investor": 16,
        "annual report": 18,
        "presentation": 12,
        "press release": 14,
        "newsroom": 14,
        "projects": 10,
        "offerings": 10,
        "locations": 8,
        "expansion": 8,
    }
    for keyword, weight in keyword_weights.items():
        if keyword in combined_text:
            score += weight

    source_type = classify_source(
        result.url,
        result.title,
        result.snippet,
        company_name,
    )
    source_type_weights = {
        "official": 40,
        "investor": 30,
        "press_release": 25,
        "reputable_news": 20,
        "general": 0,
        "low_value": -35,
    }
    score += source_type_weights[source_type]

    return score


def _score_text_length(text_length: int) -> tuple[int, str | None]:
    if text_length >= 2_500:
        return 20, "substantial extracted text"
    if text_length >= 1_000:
        return 14, "useful extracted text"
    if text_length >= SOURCE_MIN_TEXT_CHARS:
        return 6, "minimum useful text"
    return -40, "thin extracted text"


def _publisher_from_domain(url: str) -> str | None:
    domain = result_domain(url)
    if not domain:
        return None

    parts = domain.split(".")
    if len(parts) >= 2:
        return parts[-2].replace("-", " ").title()
    return domain.replace("-", " ").title()


def _source_relevance_reason(reasons: Iterable[str], source_type: str) -> str:
    unique_reasons = []
    for reason in reasons:
        if reason and reason not in unique_reasons:
            unique_reasons.append(reason)

    reason_text = "; ".join(unique_reasons[:4])
    if reason_text:
        return f"{source_type.replace('_', ' ').title()} source: {reason_text}."
    return f"{source_type.replace('_', ' ').title()} source selected for review."


def score_extracted_source(
    page: ExtractedPage,
    company_name: str,
    preferred_domain: str | None = None,
) -> tuple[int, str, tuple[str, ...]]:
    """Score an extracted page for final source selection."""

    clean_company = normalize_company_name(company_name)
    title = page.title or page.final_url or page.url
    text = page.text
    combined_text = f"{title} {page.final_url} {text}".lower()
    url = normalize_url(page.final_url or page.url)
    domain = result_domain(url)
    source_type = classify_source(url, title, text[:1_000], clean_company)
    reasons: list[str] = []
    score = 0

    source_type_weights = {
        "official": 65,
        "investor": 55,
        "press_release": 45,
        "reputable_news": 35,
        "general": 0,
        "low_value": -80,
    }
    score += source_type_weights[source_type]
    if source_type != "general":
        reasons.append(source_type.replace("_", " "))

    if _text_mentions_company(combined_text, clean_company):
        score += 30
        reasons.append("mentions the company directly")
    else:
        score -= 30
        reasons.append("weak company-name match")

    normalized_preferred_domain = _normalize_optional_url(preferred_domain)
    if (
        normalized_preferred_domain
        and result_domain(normalized_preferred_domain) == domain
    ):
        score += 45
        reasons.append("matches the provided company website")

    text_score, text_reason = _score_text_length(len(text))
    score += text_score
    if text_reason:
        reasons.append(text_reason)

    for keyword, weight in DIRECT_RELEVANCE_KEYWORDS.items():
        if keyword in combined_text:
            score += weight
            reasons.append(f"contains `{keyword}` context")

    for keyword in LOW_VALUE_PAGE_KEYWORDS:
        if keyword in combined_text:
            score -= 20
            reasons.append(f"possible low-value `{keyword}` page")

    if "trafilatura" == page.extraction_method:
        score += 8
        reasons.append("main-content extraction succeeded")

    return score, source_type, tuple(reasons)


def extracted_page_to_source(
    page: ExtractedPage,
    *,
    relevance_reason: str,
) -> Source:
    """Convert an extracted page into the structured Source model."""

    title = page.title or _publisher_from_domain(page.final_url) or page.final_url
    return Source(
        title=title,
        url=normalize_url(page.final_url or page.url),
        publisher=_publisher_from_domain(page.final_url or page.url),
        published_date=None,
        extracted_text=page.text,
        relevance_reason=relevance_reason,
    )


def rank_extracted_sources(
    pages: Iterable[ExtractedPage],
    company_name: str,
    preferred_domain: str | None = None,
    min_text_chars: int = SOURCE_MIN_TEXT_CHARS,
) -> list[RankedSource]:
    """Rank extracted pages by source quality, relevance, and text usefulness."""

    ranked_sources: dict[str, RankedSource] = {}
    for page in pages:
        normalized_url = normalize_url(page.final_url or page.url)
        if not normalized_url:
            continue
        if len(page.text) < min_text_chars:
            continue

        score, source_type, reasons = score_extracted_source(
            page,
            company_name,
            preferred_domain=preferred_domain,
        )
        if source_type == "low_value" or score <= 0:
            continue

        source = extracted_page_to_source(
            page,
            relevance_reason=_source_relevance_reason(reasons, source_type),
        )
        ranked_source = RankedSource(
            source=source,
            score=score,
            source_type=source_type,
            reasons=reasons,
            text_length=len(page.text),
        )

        existing_source = ranked_sources.get(normalized_url)
        if existing_source is None or ranked_source.score > existing_source.score:
            ranked_sources[normalized_url] = ranked_source

    return sorted(
        ranked_sources.values(),
        key=lambda item: (-item.score, -item.text_length, item.source.url),
    )


def select_top_sources(
    pages: Iterable[ExtractedPage],
    company_name: str,
    preferred_domain: str | None = None,
    min_sources: int = SOURCE_DEFAULT_MIN_RESULTS,
    max_sources: int = SOURCE_DEFAULT_MAX_RESULTS,
    min_text_chars: int = SOURCE_MIN_TEXT_CHARS,
) -> list[Source]:
    """Return the best structured sources for report generation."""

    if max_sources <= 0:
        return []
    if min_sources < 0:
        raise ValueError("min_sources must be zero or greater.")
    if min_sources > max_sources:
        raise ValueError("min_sources cannot be greater than max_sources.")

    ranked_sources = rank_extracted_sources(
        pages,
        company_name,
        preferred_domain=preferred_domain,
        min_text_chars=min_text_chars,
    )
    selected_sources = ranked_sources[:max_sources]

    if len(selected_sources) < min_sources:
        return [ranked_source.source for ranked_source in selected_sources]

    return [ranked_source.source for ranked_source in selected_sources[:max_sources]]


def normalize_provider_result(
    raw_result: dict[str, str],
    query: str,
    rank: int,
) -> SearchResult | None:
    """Convert a provider-specific result dictionary into SearchResult."""

    raw_url = raw_result.get("href") or raw_result.get("url") or ""
    url = normalize_url(raw_url)
    if not url:
        return None

    title = (raw_result.get("title") or url).strip()
    snippet = (
        raw_result.get("body")
        or raw_result.get("snippet")
        or raw_result.get("description")
        or ""
    ).strip()

    return SearchResult(
        title=title,
        url=url,
        snippet=snippet,
        query=query,
        rank=rank,
    )


def dedupe_results(results: Iterable[SearchResult]) -> list[SearchResult]:
    """Remove duplicate URLs while preserving the best-ranked first result."""

    deduped: dict[str, SearchResult] = {}
    for result in results:
        key = normalize_url(result.url)
        if not key:
            continue

        existing_result = deduped.get(key)
        if existing_result is None or result.rank < existing_result.rank:
            deduped[key] = result

    return list(deduped.values())


def rank_results(
    results: Iterable[SearchResult],
    company_name: str,
    preferred_domain: str | None = None,
) -> list[SearchResult]:
    """Return results ordered by relevance score."""

    scored_results = []
    for result in dedupe_results(results):
        normalized_result_url = normalize_url(result.url)
        source_type = classify_source(
            normalized_result_url,
            result.title,
            result.snippet,
            company_name,
        )
        normalized_result = SearchResult(
            title=result.title,
            url=normalized_result_url,
            snippet=result.snippet,
            query=result.query,
            rank=result.rank,
        )
        score = score_search_result(
            normalized_result,
            company_name,
            preferred_domain,
        )
        scored_results.append(
            SearchResult(
                title=result.title,
                url=normalized_result_url,
                snippet=result.snippet,
                query=result.query,
                rank=result.rank,
                score=score,
                source_type=source_type,
            )
        )

    return sorted(scored_results, key=lambda item: (-item.score, item.rank, item.url))


def duckduckgo_search_provider(
    query: str,
    max_results: int,
    timeout_seconds: int = 10,
) -> list[dict[str, str]]:
    """Search DuckDuckGo and return raw provider dictionaries."""

    try:
        ddgs = DDGS(timeout=timeout_seconds)
        return ddgs.text(
            query,
            region="wt-wt",
            safesearch="moderate",
            max_results=max_results,
        )
    except Exception as exc:  # pragma: no cover - provider failures are external.
        raise SearchError(f"Search provider failed for query `{query}`.") from exc


def discover_sources(
    company_name: str,
    max_results: int = 8,
    per_query_results: int = 5,
    preferred_domain: str | None = None,
    search_provider: SearchProvider = duckduckgo_search_provider,
) -> list[SearchResult]:
    """Search for candidate source URLs and return prioritized results."""

    clean_company = normalize_company_name(company_name)
    collected_results: list[SearchResult] = []
    search_errors: list[SearchError] = []

    for rank, url in enumerate(curated_source_urls(clean_company), start=1):
        collected_results.append(
            SearchResult(
                title=f"{clean_company} official source",
                url=url,
                snippet="Curated official source for the sample company.",
                query="curated source",
                rank=rank,
                score=10_000 - rank,
                source_type="official",
            )
        )

    for query in generate_search_queries(clean_company):
        try:
            raw_results = search_provider(query, per_query_results)
        except SearchError as exc:
            search_errors.append(exc)
            continue

        for rank, raw_result in enumerate(raw_results, start=1):
            result = normalize_provider_result(raw_result, query, rank)
            if result is not None:
                collected_results.append(result)

    if not collected_results and search_errors:
        raise SearchError("Search provider failed for every generated query.")

    ranked_results = rank_results(
        collected_results,
        clean_company,
        preferred_domain=preferred_domain,
    )
    return ranked_results[:max_results]


__all__ = [
    "QUERY_TEMPLATES",
    "SearchError",
    "SearchResult",
    "RankedSource",
    "classify_source",
    "curated_source_urls",
    "dedupe_results",
    "discover_sources",
    "duckduckgo_search_provider",
    "generate_search_queries",
    "normalize_provider_result",
    "normalize_url",
    "rank_results",
    "rank_extracted_sources",
    "result_domain",
    "score_search_result",
    "score_extracted_source",
    "select_top_sources",
]
