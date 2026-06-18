"""Run live Step 19 checks against the sample company list."""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.analyzer import create_lm_studio_client, ensure_lm_studio_ready, extract_evidence
from src.config import get_settings
from src.exporter import report_to_json, report_to_markdown
from src.extractor import extract_text_from_pages
from src.fetcher import fetch_search_results
from src.models import CompanyReport
from src.report_writer import generate_company_report
from src.search import discover_sources, select_top_sources


SAMPLE_COMPANIES = (
    "Adani Realty",
    "Sobha",
    "Prestige Group",
    "Brigade Group",
    "Puravankara",
)


@dataclass(frozen=True)
class DepthConfig:
    max_search_results: int
    per_query_results: int
    max_pages: int
    min_sources: int
    max_sources: int


@dataclass(frozen=True)
class CompanyCheckResult:
    company_name: str
    ok: bool
    message: str
    search_results: int = 0
    fetched_pages: int = 0
    extracted_pages: int = 0
    selected_sources: int = 0
    challenges: int = 0
    ai_opportunities: int = 0
    report_path: Path | None = None


def slugify(value: str) -> str:
    clean_value = "".join(
        character.lower() if character.isalnum() else "-"
        for character in value.strip()
    )
    return "-".join(part for part in clean_value.split("-") if part) or "report"


def depth_config_for(research_depth: str, configured_results: int) -> DepthConfig:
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

        title = (
            source_evidence.get("source_title")
            or source_evidence.get("source_url")
            or f"source {index}"
        )
        notes = source_evidence.get("confidence_notes") or [
            "no facts or inferences returned"
        ]
        note_text = "; ".join(str(note) for note in notes[:2] if note)
        summaries.append(f"S{index} {title}: {note_text}")

    return " | ".join(summaries[:3]) or "no evidence details returned"


def validate_report_content(report: CompanyReport) -> list[str]:
    issues: list[str] = []

    if not report.overview.summary:
        issues.append("missing overview summary")
    if not report.business_information.major_offerings:
        issues.append("missing major offerings")
    if not report.challenges:
        issues.append("missing challenges")
    if not report.ai_opportunities:
        issues.append("missing AI opportunities")
    if not report.ceo_pitch:
        issues.append("missing CEO pitch")
    if not report.sources:
        issues.append("missing sources")
    if not report.confidence_notes:
        issues.append("missing confidence notes")

    combined_report_text = " ".join(
        [
            report.overview.summary,
            report.overview.industry,
            report.overview.scale,
            " ".join(report.overview.geography),
            " ".join(report.overview.offerings),
            " ".join(report.business_information.major_offerings),
            " ".join(report.business_information.recent_developments),
            " ".join(report.business_information.expansion_plans),
            " ".join(report.business_information.important_public_info),
            " ".join(challenge.description for challenge in report.challenges),
            " ".join(opportunity.why_it_fits for opportunity in report.ai_opportunities),
        ]
    )
    if "[S" not in combined_report_text:
        issues.append("no source citation markers found in generated sections")

    return issues


def save_report(report: CompanyReport, reports_dir: Path) -> Path:
    reports_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    report_slug = slugify(report.company_name)
    json_path = reports_dir / f"{report_slug}-{timestamp}.json"
    markdown_path = reports_dir / f"{report_slug}-{timestamp}.md"
    json_path.write_text(report_to_json(report), encoding="utf-8")
    markdown_path.write_text(report_to_markdown(report), encoding="utf-8")
    return json_path


def check_company(
    company_name: str,
    *,
    research_depth: str,
    save_reports: bool,
) -> CompanyCheckResult:
    settings = get_settings()
    depth_config = depth_config_for(research_depth, settings.search_max_results)
    client = create_lm_studio_client(settings)

    print("  Searching source candidates...", flush=True)
    search_results = discover_sources(
        company_name,
        max_results=depth_config.max_search_results,
        per_query_results=depth_config.per_query_results,
    )
    if not search_results:
        return CompanyCheckResult(company_name, False, "no search results")

    print(f"  Fetching {len(search_results)} candidate pages...", flush=True)
    fetched_pages = fetch_search_results(
        search_results,
        timeout_seconds=settings.fetch_timeout_seconds,
        max_pages=depth_config.max_pages,
    )
    if not fetched_pages:
        return CompanyCheckResult(
            company_name,
            False,
            "no fetched pages",
            search_results=len(search_results),
        )

    print(f"  Extracting text from {len(fetched_pages)} pages...", flush=True)
    extracted_pages = extract_text_from_pages(fetched_pages)
    if not extracted_pages:
        return CompanyCheckResult(
            company_name,
            False,
            "no extracted text",
            search_results=len(search_results),
            fetched_pages=len(fetched_pages),
        )

    print(f"  Ranking {len(extracted_pages)} extracted pages...", flush=True)
    sources = select_top_sources(
        extracted_pages,
        company_name,
        min_sources=depth_config.min_sources,
        max_sources=depth_config.max_sources,
    )
    if not sources:
        return CompanyCheckResult(
            company_name,
            False,
            "no selected sources",
            search_results=len(search_results),
            fetched_pages=len(fetched_pages),
            extracted_pages=len(extracted_pages),
        )

    print(f"  Extracting evidence from {len(sources)} selected sources...", flush=True)
    evidence = extract_evidence(
        company_name,
        sources,
        settings=settings,
        client=client,
        validate_server=False,
    )
    if not evidence_has_findings(evidence):
        selected_titles = "; ".join(source.title for source in sources[:3])
        return CompanyCheckResult(
            company_name,
            False,
            (
                "LM Studio returned no usable evidence. "
                f"Selected sources: {selected_titles}. "
                f"Details: {evidence_failure_summary(evidence)}"
            ),
            search_results=len(search_results),
            fetched_pages=len(fetched_pages),
            extracted_pages=len(extracted_pages),
            selected_sources=len(sources),
        )

    print("  Generating final report sections...", flush=True)
    report = generate_company_report(
        company_name,
        evidence,
        sources,
        settings=settings,
        client=client,
        validate_server=False,
    )
    issues = validate_report_content(report)
    report_path = save_report(report, PROJECT_ROOT / "data" / "reports") if save_reports else None

    return CompanyCheckResult(
        company_name=company_name,
        ok=not issues,
        message="ok" if not issues else "; ".join(issues),
        search_results=len(search_results),
        fetched_pages=len(fetched_pages),
        extracted_pages=len(extracted_pages),
        selected_sources=len(sources),
        challenges=len(report.challenges),
        ai_opportunities=len(report.ai_opportunities),
        report_path=report_path,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "companies",
        nargs="*",
        help="Optional company names. Defaults to the Step 19 sample list.",
    )
    parser.add_argument(
        "--depth",
        choices=("Quick scan", "Standard research", "Deep dive"),
        default="Quick scan",
        help="Research depth to use for the live check.",
    )
    parser.add_argument(
        "--save-reports",
        action="store_true",
        help="Save generated Markdown and JSON reports under data/reports.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    settings = get_settings()
    model_ids = ensure_lm_studio_ready(settings)
    company_names = tuple(args.companies) or SAMPLE_COMPANIES

    print(f"LM Studio ready: {settings.lm_studio_base_url}", flush=True)
    print(f"Configured model: {settings.llm_model}", flush=True)
    print(f"Available models: {', '.join(model_ids)}", flush=True)
    print(f"Research depth: {args.depth}", flush=True)

    results: list[CompanyCheckResult] = []
    for company_name in company_names:
        print(f"\nChecking {company_name}...", flush=True)
        try:
            result = check_company(
                company_name,
                research_depth=args.depth,
                save_reports=args.save_reports,
            )
        except Exception as exc:
            result = CompanyCheckResult(company_name, False, f"failed: {exc}")

        results.append(result)
        status = "PASS" if result.ok else "FAIL"
        print(
            f"{status} {result.company_name}: {result.message} | "
            f"search={result.search_results}, fetched={result.fetched_pages}, "
            f"extracted={result.extracted_pages}, sources={result.selected_sources}, "
            f"challenges={result.challenges}, ai={result.ai_opportunities}",
            flush=True,
        )
        if result.report_path:
            print(f"Saved report: {result.report_path}", flush=True)

    passed = sum(1 for result in results if result.ok)
    print(f"\nSummary: {passed}/{len(results)} companies passed.", flush=True)
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
