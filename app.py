"""Streamlit entry point for the research agent."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass

import streamlit as st

from src.analyzer import (
    LLMProviderError,
    LMStudioConnectionError,
    LMStudioModelError,
    create_lm_studio_client,
    ensure_lm_studio_ready,
    extract_evidence,
)
from src.cache import CacheHit, make_cache_key, read_latest_cache, write_cache_entry
from src.config import ConfigurationError, Settings, get_lm_studio_status, get_settings
from src.exporter import markdown_to_pdf, report_to_json, report_to_markdown
from src.extractor import ExtractedPage, extract_text_from_pages
from src.fetcher import FetchedPage, fetch_search_results
from src.mock_report import DEPTH_OPTIONS
from src.models import CompanyReport, Source
from src.report_writer import ReportWriterError, generate_company_report
from src.search import (
    SearchError,
    SearchResult,
    discover_sources,
    normalize_url as normalize_search_url,
    select_top_sources,
)


CITATION_PATTERN = re.compile(r"\[S(\d+)\]")

EMPTY_TAB_MESSAGES = {
    "Overview": "The company summary will appear here after you generate a report.",
    "Business Information": "Offerings, recent developments, and public information will appear here.",
    "Challenges": "Potential business challenges and supporting reasoning will appear here.",
    "AI Opportunities": "AI recommendations, fit, impact, and complexity will appear here.",
    "CEO Pitch": "The personalized CEO pitch will appear here.",
    "Sources": "Source citations and confidence notes will appear here.",
}

CACHE_STAGE_SEARCH_RESULTS = "search-results"
CACHE_STAGE_FETCHED_PAGES = "fetched-pages"
CACHE_STAGE_EXTRACTED_TEXT = "extracted-text"
CACHE_STAGE_GENERATED_REPORT = "generated-report"


@dataclass(frozen=True)
class DepthConfig:
    """Runtime limits for a live research run."""

    max_search_results: int
    per_query_results: int
    max_pages: int
    min_sources: int
    max_sources: int


class LiveReportGenerationError(RuntimeError):
    """Raised when the live report pipeline has no usable material."""


def slugify(value: str) -> str:
    clean_value = "".join(
        character.lower() if character.isalnum() else "-"
        for character in value.strip()
    )
    return "-".join(part for part in clean_value.split("-") if part) or "report"


def search_results_to_payload(results: list[SearchResult]) -> list[dict[str, object]]:
    return [asdict(result) for result in results]


def search_results_from_payload(payload: object) -> list[SearchResult]:
    if not isinstance(payload, list):
        raise ValueError("Cached search results must be a list.")

    results = [
        SearchResult(**item)
        for item in payload
        if isinstance(item, dict)
    ]
    if not results:
        raise ValueError("Cached search results are empty.")
    return results


def fetched_pages_to_payload(pages: list[FetchedPage]) -> list[dict[str, object]]:
    return [asdict(page) for page in pages]


def fetched_pages_from_payload(payload: object) -> list[FetchedPage]:
    if not isinstance(payload, list):
        raise ValueError("Cached fetched pages must be a list.")

    pages = [
        FetchedPage(**item)
        for item in payload
        if isinstance(item, dict)
    ]
    if not pages:
        raise ValueError("Cached fetched pages are empty.")
    return pages


def extracted_pages_to_payload(pages: list[ExtractedPage]) -> list[dict[str, object]]:
    return [asdict(page) for page in pages]


def extracted_pages_from_payload(payload: object) -> list[ExtractedPage]:
    if not isinstance(payload, list):
        raise ValueError("Cached extracted pages must be a list.")

    pages = [
        ExtractedPage(**item)
        for item in payload
        if isinstance(item, dict)
    ]
    if not pages:
        raise ValueError("Cached extracted pages are empty.")
    return pages


def report_from_payload(payload: object) -> CompanyReport:
    if not isinstance(payload, dict):
        raise ValueError("Cached report must be a JSON object.")

    return CompanyReport.model_validate(payload)


def cache_hit_label(hit: CacheHit[object]) -> str:
    return hit.created_at or hit.path.name


def write_pipeline_cache(
    *,
    stage: str,
    company_name: str,
    cache_key: str,
    data: object,
    progress_callback: Callable[[str], None],
) -> None:
    try:
        write_cache_entry(stage, company_name, cache_key, data)
    except (OSError, TypeError, ValueError) as exc:
        progress_callback(f"Could not write {stage} cache: {exc}")


def source_label(index: int) -> str:
    return f"S{index}"


def clean_optional_text(value: str | None) -> str | None:
    if value is None:
        return None
    clean_value = value.strip()
    return clean_value or None


def normalize_optional_website(value: str | None) -> str | None:
    clean_value = clean_optional_text(value)
    if clean_value is None:
        return None
    if "://" not in clean_value:
        clean_value = f"https://{clean_value}"

    normalized_url = normalize_search_url(clean_value)
    return normalized_url or None


def depth_config_for(research_depth: str, settings: Settings) -> DepthConfig:
    configured_results = max(1, settings.search_max_results)

    if research_depth == "Quick scan":
        max_search_results = min(configured_results, 5)
        return DepthConfig(
            max_search_results=max_search_results,
            per_query_results=3,
            max_pages=max_search_results,
            min_sources=2,
            max_sources=5,
        )

    if research_depth == "Deep dive":
        max_search_results = max(configured_results, 12)
        return DepthConfig(
            max_search_results=max_search_results,
            per_query_results=6,
            max_pages=max_search_results,
            min_sources=4,
            max_sources=10,
        )

    return DepthConfig(
        max_search_results=configured_results,
        per_query_results=5,
        max_pages=configured_results,
        min_sources=3,
        max_sources=8,
    )


def add_provided_website_result(
    results: list[SearchResult],
    *,
    company_name: str,
    website: str | None,
) -> list[SearchResult]:
    normalized_website = normalize_optional_website(website)
    if normalized_website is None:
        return results

    website_result = SearchResult(
        title=f"{company_name} official website",
        url=normalized_website,
        snippet="User-provided company website.",
        query="provided website",
        rank=0,
        score=10_000,
        source_type="official",
    )

    seen_website = normalize_search_url(normalized_website)
    filtered_results = [
        result
        for result in results
        if normalize_search_url(result.url) != seen_website
    ]
    return [website_result, *filtered_results]


def evidence_has_findings(evidence: list[dict]) -> bool:
    for source_evidence in evidence:
        if not isinstance(source_evidence, dict):
            continue
        if source_evidence.get("facts") or source_evidence.get("inferences"):
            return True
    return False


def evidence_failure_summary(evidence: list[dict]) -> str:
    summaries: list[str] = []

    for index, source_evidence in enumerate(evidence, start=1):
        if not isinstance(source_evidence, dict):
            continue

        source_title = (
            source_evidence.get("source_title")
            or source_evidence.get("source_url")
            or f"Source {index}"
        )
        notes = source_evidence.get("confidence_notes") or [
            "No facts or inferences were returned."
        ]
        note_text = "; ".join(str(note) for note in notes[:2] if note)
        summaries.append(f"{source_label(index)} {source_title}: {note_text}")

    if not summaries:
        return "No per-source extraction details were returned."

    return " ".join(summaries[:3])


def build_live_report(
    *,
    company_name: str,
    website: str | None,
    market_context: str | None,
    research_depth: str,
    settings: Settings,
    progress_callback: Callable[[str], None],
    bypass_cache: bool = False,
) -> CompanyReport:
    clean_company = " ".join(company_name.split())
    if not clean_company:
        raise ValueError("Company name is required.")

    clean_website = normalize_optional_website(website)
    clean_market_context = clean_optional_text(market_context)
    depth_config = depth_config_for(research_depth, settings)
    report_cache_key = make_cache_key(
        "generated-report-v1",
        clean_company,
        clean_website,
        clean_market_context,
        research_depth,
        settings.llm_model,
        settings.search_max_results,
        settings.fetch_timeout_seconds,
    )

    if not bypass_cache:
        report_hit = read_latest_cache(
            CACHE_STAGE_GENERATED_REPORT,
            clean_company,
            report_cache_key,
            report_from_payload,
        )
        if report_hit is not None:
            progress_callback(
                "Loaded generated report from cache "
                f"({cache_hit_label(report_hit)})."
            )
            return report_hit.value

    if clean_market_context:
        progress_callback(f"Using context hint: {clean_market_context}")

    progress_callback("Checking LM Studio and loaded model...")
    ensure_lm_studio_ready(settings)
    llm_client = create_lm_studio_client(settings)

    search_cache_key = make_cache_key(
        "search-results-v1",
        clean_company,
        clean_website,
        depth_config.max_search_results,
        depth_config.per_query_results,
    )
    search_results: list[SearchResult] | None = None
    search_results_generated = False
    if not bypass_cache:
        search_hit = read_latest_cache(
            CACHE_STAGE_SEARCH_RESULTS,
            clean_company,
            search_cache_key,
            search_results_from_payload,
        )
        if search_hit is not None:
            search_results = search_hit.value
            progress_callback(
                "Loaded search results from cache "
                f"({cache_hit_label(search_hit)})."
            )

    if search_results is None:
        progress_callback("Searching for source candidates...")
        search_results = []
        try:
            search_results = discover_sources(
                clean_company,
                max_results=depth_config.max_search_results,
                per_query_results=depth_config.per_query_results,
                preferred_domain=clean_website,
            )
        except SearchError:
            if clean_website is None:
                raise
            progress_callback(
                "Search provider failed; continuing with the provided website."
            )

        search_results = add_provided_website_result(
            search_results,
            company_name=clean_company,
            website=clean_website,
        )
        search_results_generated = True

    if not search_results:
        raise LiveReportGenerationError(
            "No source candidates were found. Try adding the company website."
        )
    if search_results_generated:
        write_pipeline_cache(
            stage=CACHE_STAGE_SEARCH_RESULTS,
            company_name=clean_company,
            cache_key=search_cache_key,
            data=search_results_to_payload(search_results),
            progress_callback=progress_callback,
        )
    progress_callback(f"Found {len(search_results)} source candidates.")

    fetch_cache_key = make_cache_key(
        "fetched-pages-v1",
        [result.url for result in search_results],
        settings.fetch_timeout_seconds,
        depth_config.max_pages,
    )
    fetched_pages: list[FetchedPage] | None = None
    fetched_pages_generated = False
    if not bypass_cache:
        fetch_hit = read_latest_cache(
            CACHE_STAGE_FETCHED_PAGES,
            clean_company,
            fetch_cache_key,
            fetched_pages_from_payload,
        )
        if fetch_hit is not None:
            fetched_pages = fetch_hit.value
            progress_callback(
                "Loaded fetched pages from cache "
                f"({cache_hit_label(fetch_hit)})."
            )

    if fetched_pages is None:
        progress_callback("Fetching candidate pages...")
        fetched_pages = fetch_search_results(
            search_results,
            timeout_seconds=settings.fetch_timeout_seconds,
            max_pages=depth_config.max_pages,
        )
        fetched_pages_generated = True

    if not fetched_pages:
        raise LiveReportGenerationError(
            "No candidate pages could be fetched. The sites may be blocking automated access."
        )
    if fetched_pages_generated:
        write_pipeline_cache(
            stage=CACHE_STAGE_FETCHED_PAGES,
            company_name=clean_company,
            cache_key=fetch_cache_key,
            data=fetched_pages_to_payload(fetched_pages),
            progress_callback=progress_callback,
        )
    progress_callback(f"Fetched {len(fetched_pages)} pages.")

    extracted_cache_key = make_cache_key("extracted-text-v1", fetch_cache_key)
    extracted_pages: list[ExtractedPage] | None = None
    extracted_pages_generated = False
    if not bypass_cache:
        extracted_hit = read_latest_cache(
            CACHE_STAGE_EXTRACTED_TEXT,
            clean_company,
            extracted_cache_key,
            extracted_pages_from_payload,
        )
        if extracted_hit is not None:
            extracted_pages = extracted_hit.value
            progress_callback(
                "Loaded extracted text from cache "
                f"({cache_hit_label(extracted_hit)})."
            )

    if extracted_pages is None:
        progress_callback("Extracting readable page text...")
        extracted_pages = extract_text_from_pages(fetched_pages)
        extracted_pages_generated = True

    if not extracted_pages:
        raise LiveReportGenerationError(
            "Fetched pages did not contain enough readable text to analyze."
        )
    if extracted_pages_generated:
        write_pipeline_cache(
            stage=CACHE_STAGE_EXTRACTED_TEXT,
            company_name=clean_company,
            cache_key=extracted_cache_key,
            data=extracted_pages_to_payload(extracted_pages),
            progress_callback=progress_callback,
        )
    progress_callback(f"Extracted readable text from {len(extracted_pages)} pages.")

    progress_callback("Ranking sources for report quality...")
    sources = select_top_sources(
        extracted_pages,
        clean_company,
        preferred_domain=clean_website,
        min_sources=depth_config.min_sources,
        max_sources=depth_config.max_sources,
    )
    if not sources:
        raise LiveReportGenerationError(
            "No fetched pages were relevant enough to use as report sources."
        )
    progress_callback(f"Selected {len(sources)} sources for evidence extraction.")

    progress_callback("Extracting evidence from selected sources...")
    evidence = extract_evidence(
        clean_company,
        sources,
        settings=settings,
        client=llm_client,
        validate_server=False,
    )
    if not evidence_has_findings(evidence):
        failure_summary = evidence_failure_summary(evidence)
        raise LiveReportGenerationError(
            "LM Studio did not extract usable evidence from the selected sources. "
            f"Details: {failure_summary}"
        )

    progress_callback("Synthesizing and validating the final report...")
    report = generate_company_report(
        clean_company,
        evidence,
        sources,
        settings=settings,
        client=llm_client,
        validate_server=False,
    )
    write_pipeline_cache(
        stage=CACHE_STAGE_GENERATED_REPORT,
        company_name=clean_company,
        cache_key=report_cache_key,
        data=report.model_dump(mode="json"),
        progress_callback=progress_callback,
    )
    return report


def citation_indexes_from_value(value: object) -> list[int]:
    if isinstance(value, str):
        return [int(match.group(1)) for match in CITATION_PATTERN.finditer(value)]

    if isinstance(value, (list, tuple, set)):
        indexes: list[int] = []
        for item in value:
            indexes.extend(citation_indexes_from_value(item))
        return indexes

    return []


def strip_citation_markers(text: str) -> str:
    return " ".join(CITATION_PATTERN.sub("", text).split())


def render_citations(report: CompanyReport, indexes: Iterable[int]) -> None:
    citation_links = []
    seen_indexes: set[int] = set()

    for index in indexes:
        if index in seen_indexes or index < 1 or index > len(report.sources):
            continue
        seen_indexes.add(index)
        source = report.sources[index - 1]
        citation_links.append(f"[{source_label(index)}]({source.url})")

    if citation_links:
        st.caption("Sources: " + ", ".join(citation_links))


def render_text_with_citations(report: CompanyReport, text: str) -> None:
    st.write(strip_citation_markers(text))
    render_citations(report, citation_indexes_from_value(text))


def render_list(items: Iterable[str], report: CompanyReport | None = None) -> None:
    for item in items:
        st.markdown(f"- {strip_citation_markers(item)}")
        if report is not None:
            render_citations(report, citation_indexes_from_value(item))


def render_overview(report: CompanyReport) -> None:
    st.subheader(report.company_name)
    render_text_with_citations(report, report.overview.summary)

    col_industry, col_scale = st.columns(2)
    with col_industry:
        st.markdown("**Industry**")
        render_text_with_citations(report, report.overview.industry)
    with col_scale:
        st.markdown("**Scale**")
        render_text_with_citations(report, report.overview.scale)

    col_geo, col_offerings = st.columns(2)
    with col_geo:
        st.markdown("**Geography**")
        render_list(report.overview.geography, report)

    with col_offerings:
        st.markdown("**Offerings**")
        render_list(report.overview.offerings, report)


def render_business_information(report: CompanyReport) -> None:
    sections = (
        ("Major Offerings", report.business_information.major_offerings),
        ("Recent Developments", report.business_information.recent_developments),
        ("Expansion Plans", report.business_information.expansion_plans),
        (
            "Important Public Information",
            report.business_information.important_public_info,
        ),
    )

    for title, items in sections:
        st.markdown(f"**{title}**")
        render_list(items, report)


def render_challenges(report: CompanyReport) -> None:
    for challenge in report.challenges:
        with st.expander(challenge.title, expanded=True):
            render_text_with_citations(report, challenge.description)
            st.markdown("**Evidence**")
            render_list(challenge.evidence, report)
            st.markdown("**Reasoning**")
            render_text_with_citations(report, challenge.reasoning)
            st.markdown("**Impact**")
            render_text_with_citations(report, challenge.impact)


def render_ai_opportunities(report: CompanyReport) -> None:
    for opportunity in report.ai_opportunities:
        with st.expander(opportunity.title, expanded=True):
            col_area, col_complexity = st.columns(2)
            with col_area:
                st.markdown("**Business Area**")
                render_text_with_citations(report, opportunity.business_area)
            with col_complexity:
                st.markdown("**Complexity**")
                st.write(opportunity.implementation_complexity)
            st.markdown("**Recommendation**")
            render_text_with_citations(report, opportunity.recommendation)
            st.markdown("**Why It Fits**")
            render_text_with_citations(report, opportunity.why_it_fits)
            st.markdown("**Expected Impact**")
            render_text_with_citations(report, opportunity.expected_impact)


def render_source(source: Source, index: int) -> None:
    st.markdown(f"**{source_label(index)}. [{source.title}]({source.url})**")

    metadata = []
    if source.publisher:
        metadata.append(source.publisher)
    if source.published_date:
        metadata.append(source.published_date)
    if metadata:
        st.caption(" | ".join(metadata))

    st.write(source.relevance_reason)
    with st.expander("Extracted text preview", expanded=False):
        st.write(source.extracted_text)


def render_sources(report: CompanyReport) -> None:
    for index, source in enumerate(report.sources, start=1):
        render_source(source, index)

    st.markdown("**Confidence Notes**")
    render_list(report.confidence_notes)


def render_downloads(report: CompanyReport) -> None:
    report_slug = slugify(report.company_name)
    markdown_report = report_to_markdown(report)
    pdf_report = markdown_to_pdf(
        markdown_report,
        title=f"Company Intelligence Report: {report.company_name}",
    )
    json_report = report_to_json(report)
    col_markdown, col_pdf, col_json = st.columns(3)

    with col_markdown:
        st.download_button(
            "Download Markdown",
            data=markdown_report,
            file_name=f"{report_slug}-report.md",
            mime="text/markdown",
        )

    with col_pdf:
        st.download_button(
            "Download PDF",
            data=pdf_report,
            file_name=f"{report_slug}-report.pdf",
            mime="application/pdf",
        )

    with col_json:
        st.download_button(
            "Download JSON",
            data=json_report,
            file_name=f"{report_slug}-report.json",
            mime="application/json",
        )


def render_report(report: CompanyReport) -> None:
    st.divider()
    st.subheader("Company Intelligence Report")
    render_downloads(report)

    tabs = st.tabs(
        [
            "Overview",
            "Business Information",
            "Challenges",
            "AI Opportunities",
            "CEO Pitch",
            "Sources",
        ]
    )

    with tabs[0]:
        render_overview(report)

    with tabs[1]:
        render_business_information(report)

    with tabs[2]:
        render_challenges(report)

    with tabs[3]:
        render_ai_opportunities(report)

    with tabs[4]:
        render_text_with_citations(report, report.ceo_pitch)

    with tabs[5]:
        render_sources(report)


def render_empty_report_tabs() -> None:
    tab_names = list(EMPTY_TAB_MESSAGES)
    tabs = st.tabs(tab_names)

    for tab_name, tab in zip(tab_names, tabs):
        with tab:
            st.info(EMPTY_TAB_MESSAGES[tab_name])


def friendly_error_message(exc: Exception) -> str:
    if isinstance(exc, LMStudioConnectionError):
        return "LM Studio is not reachable. Start the local server and keep the model loaded, then try again."
    if isinstance(exc, LMStudioModelError):
        return "LM Studio is running, but the configured model is not available. Load the model or update LLM_MODEL."
    if isinstance(exc, SearchError):
        return "Search failed for this company. Add the official website and try again."
    if isinstance(exc, LiveReportGenerationError):
        return str(exc)
    if isinstance(exc, ReportWriterError):
        return f"The report could not be generated cleanly: {exc}"
    if isinstance(exc, LLMProviderError):
        return f"LM Studio could not complete the request: {exc}"
    if isinstance(exc, ValueError):
        return str(exc)
    return f"Something went wrong while generating the report: {exc}"


st.set_page_config(
    page_title="Research Agent",
    layout="wide",
)

st.title("AI-Powered Research and Recommendation Agent")

try:
    settings = get_settings()
except ConfigurationError as exc:
    st.error(str(exc))
    st.stop()

with st.sidebar:
    st.subheader("Environment")
    st.caption(f"LM Studio URL: {settings.lm_studio_base_url}")
    st.caption(f"Model: {settings.llm_model}")
    st.caption(f"Search results: {settings.search_max_results}")
    st.caption(f"Fetch timeout: {settings.fetch_timeout_seconds}s")

    lm_status = get_lm_studio_status(settings)
    if lm_status.is_available:
        st.success("LM Studio ready")
        with st.expander("Available local models", expanded=False):
            for model_id in lm_status.available_models:
                st.write(model_id)
    else:
        st.warning("LM Studio unavailable")
        st.caption(lm_status.message)

with st.form("research_request_form"):
    company_name = st.text_input(
        "Company name",
        placeholder="Adani Realty",
    )

    col_website, col_context = st.columns(2)
    with col_website:
        website = st.text_input(
            "Website",
            placeholder="https://www.example.com",
        )
    with col_context:
        market_context = st.text_input(
            "Industry or country",
            placeholder="Real estate, India",
        )

    research_depth = st.selectbox(
        "Research depth",
        DEPTH_OPTIONS,
        index=1,
    )
    bypass_cache = st.checkbox(
        "Bypass cache for this run",
        value=False,
        help="Run fresh search, fetching, extraction, and report generation.",
    )

    submitted = st.form_submit_button("Generate Report", type="primary")

if submitted:
    st.session_state.pop("generation_error", None)

    if not company_name.strip():
        st.session_state["generation_error"] = "Company name is required."
    else:
        try:
            with st.status("Generating live report...", expanded=True) as status:
                report = build_live_report(
                    company_name=company_name,
                    website=clean_optional_text(website),
                    market_context=clean_optional_text(market_context),
                    research_depth=research_depth,
                    settings=settings,
                    progress_callback=st.write,
                    bypass_cache=bypass_cache,
                )
                status.update(
                    label="Report generated successfully.",
                    state="complete",
                    expanded=False,
                )

            st.session_state["report"] = report
            st.session_state["report_inputs"] = {
                "company_name": company_name.strip(),
                "website": website.strip(),
                "market_context": market_context.strip(),
                "research_depth": research_depth,
                "bypass_cache": bypass_cache,
            }
        except Exception as exc:
            st.session_state["generation_error"] = friendly_error_message(exc)
            try:
                status.update(
                    label="Report generation stopped.",
                    state="error",
                    expanded=True,
                )
            except NameError:
                pass

generation_error = st.session_state.get("generation_error")
if generation_error:
    st.error(generation_error)

report = st.session_state.get("report")

if report:
    render_report(report)
else:
    render_empty_report_tabs()
