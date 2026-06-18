"""Acceptance checks for search query generation and source discovery."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.extractor import ExtractedPage
from src.search import (
    RankedSource,
    SearchError,
    SearchResult,
    classify_source,
    curated_source_urls,
    dedupe_results,
    discover_sources,
    generate_search_queries,
    normalize_url,
    rank_extracted_sources,
    rank_results,
    score_extracted_source,
    select_top_sources,
)


def make_extracted_page(
    *,
    url: str,
    title: str,
    text: str,
    extraction_method: str = "trafilatura",
) -> ExtractedPage:
    return ExtractedPage(
        url=url,
        final_url=url,
        title=title,
        text=text,
        extraction_method=extraction_method,
    )


class SearchTests(unittest.TestCase):
    def test_generate_search_queries_matches_step_8_plan(self) -> None:
        queries = generate_search_queries(" Adani   Realty ")

        self.assertEqual(
            queries,
            [
                "Adani Realty official website about",
                "Adani Realty business overview locations",
                "Adani Realty projects offerings",
                "Adani Realty recent developments expansion plans",
                "Adani Realty annual report investor presentation",
                "Adani Realty customer reviews complaints",
                "Adani Realty sales customer experience challenges",
                "Adani Realty news expansion",
            ],
        )

    def test_generate_search_queries_rejects_blank_company_name(self) -> None:
        with self.assertRaisesRegex(ValueError, "company_name is required"):
            generate_search_queries("   ")

    def test_normalize_url_removes_tracking_parameters(self) -> None:
        self.assertEqual(
            normalize_url(
                "HTTPS://Example.com/About/?utm_source=test&keep=true#section"
            ),
            "https://example.com/About?keep=true",
        )

    def test_dedupe_results_keeps_single_url(self) -> None:
        results = [
            SearchResult(
                title="Adani Realty About",
                url="https://www.adanirealty.com/about/?utm_source=test",
                snippet="About Adani Realty",
                query="query one",
                rank=2,
            ),
            SearchResult(
                title="Adani Realty About Duplicate",
                url="https://www.adanirealty.com/about",
                snippet="Duplicate",
                query="query two",
                rank=1,
            ),
        ]

        deduped = dedupe_results(results)

        self.assertEqual(len(deduped), 1)
        self.assertEqual(deduped[0].rank, 1)

    def test_rank_results_prioritizes_official_and_credible_sources(self) -> None:
        results = [
            SearchResult(
                title="Social profile",
                url="https://www.linkedin.com/company/adani-realty",
                snippet="Adani Realty social profile",
                query="Adani Realty official website about",
                rank=1,
            ),
            SearchResult(
                title="Adani Realty Official Website",
                url="https://www.adanirealty.com",
                snippet="Official website about projects and locations",
                query="Adani Realty official website about",
                rank=3,
            ),
            SearchResult(
                title="Adani Realty expansion news",
                url="https://www.moneycontrol.com/news/example",
                snippet="Adani Realty expansion news",
                query="Adani Realty news expansion",
                rank=2,
            ),
        ]

        ranked = rank_results(results, "Adani Realty")

        self.assertEqual(ranked[0].url, "https://www.adanirealty.com/")
        self.assertEqual(ranked[0].source_type, "official")
        self.assertLess(ranked[-1].score, ranked[0].score)

    def test_classify_source_does_not_overmatch_adjacent_brand_domains(self) -> None:
        self.assertNotEqual(
            classify_source(
                url="https://www.adanielectricity.com",
                title="Adani Electricity",
                snippet="Electricity distribution company",
                company_name="Adani Realty",
            ),
            "official",
        )

    def test_discover_sources_uses_provider_dedupes_and_limits(self) -> None:
        def fake_provider(query: str, max_results: int) -> list[dict[str, str]]:
            self.assertEqual(max_results, 3)
            return [
                {
                    "title": "Adani Realty Official Website",
                    "href": "https://www.adanirealty.com/?utm_campaign=test",
                    "body": f"Official result for {query}",
                },
                {
                    "title": "Duplicate official result",
                    "href": "https://www.adanirealty.com",
                    "body": "Duplicate URL",
                },
                {
                    "title": "Adani Realty News",
                    "href": "https://www.moneycontrol.com/news/adani-realty",
                    "body": "Expansion news",
                },
            ]

        results = discover_sources(
            "Adani Realty",
            max_results=2,
            per_query_results=3,
            search_provider=fake_provider,
        )

        self.assertEqual(len(results), 2)
        self.assertEqual(results[0].source_type, "official")
        self.assertEqual(len({result.url for result in results}), 2)

    def test_discover_sources_continues_after_partial_provider_failure(self) -> None:
        call_count = {"value": 0}

        def flaky_provider(query: str, max_results: int) -> list[dict[str, str]]:
            call_count["value"] += 1
            if call_count["value"] == 1:
                raise SearchError("temporary provider failure")
            return [
                {
                    "title": "Sobha Official Website",
                    "href": "https://www.sobha.com",
                    "body": f"Official result for {query}",
                }
            ]

        results = discover_sources(
            "Sobha",
            max_results=1,
            per_query_results=1,
            search_provider=flaky_provider,
        )

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].source_type, "official")

    def test_discover_sources_raises_if_every_query_fails(self) -> None:
        def failing_provider(query: str, max_results: int) -> list[dict[str, str]]:
            raise SearchError("provider offline")

        with self.assertRaisesRegex(SearchError, "every generated query"):
            discover_sources(
                "Unknown Builder",
                max_results=1,
                per_query_results=1,
                search_provider=failing_provider,
            )

    def test_discover_sources_uses_curated_sources_when_provider_fails(self) -> None:
        def failing_provider(query: str, max_results: int) -> list[dict[str, str]]:
            raise SearchError("provider offline")

        results = discover_sources(
            "Sobha",
            max_results=2,
            per_query_results=1,
            search_provider=failing_provider,
        )

        self.assertTrue(curated_source_urls("Sobha"))
        self.assertEqual(results[0].source_type, "official")
        self.assertIn("sobha.com", results[0].url)

    def test_score_extracted_source_prioritizes_official_pages(self) -> None:
        page = make_extracted_page(
            url="https://www.adanirealty.com/about",
            title="Adani Realty Official About",
            text=(
                "Adani Realty company overview locations projects offerings. "
                "Adani Realty develops residential and commercial projects. "
            )
            * 8,
        )

        score, source_type, reasons = score_extracted_source(page, "Adani Realty")

        self.assertGreater(score, 100)
        self.assertEqual(source_type, "official")
        self.assertIn("mentions the company directly", reasons)

    def test_rank_extracted_sources_keeps_official_investor_and_news_sources(
        self,
    ) -> None:
        pages = [
            make_extracted_page(
                url="https://www.linkedin.com/company/adani-realty",
                title="Adani Realty LinkedIn",
                text=("Adani Realty social profile directory. " * 20),
            ),
            make_extracted_page(
                url="https://www.adanirealty.com/about",
                title="Adani Realty About",
                text=("Adani Realty official website about projects locations. " * 20),
            ),
            make_extracted_page(
                url="https://www.adanirealty.com/investors/annual-report",
                title="Adani Realty Annual Report",
                text=(
                    "Adani Realty annual report investor presentation expansion. "
                    * 20
                ),
            ),
            make_extracted_page(
                url="https://www.moneycontrol.com/news/adani-realty-expansion",
                title="Adani Realty expansion news",
                text=("Adani Realty recent developments expansion plans news. " * 20),
            ),
        ]

        ranked = rank_extracted_sources(pages, "Adani Realty")

        self.assertTrue(all(isinstance(item, RankedSource) for item in ranked))
        self.assertEqual(ranked[0].source_type, "official")
        self.assertNotIn("linkedin.com", [item.source.url for item in ranked])
        self.assertGreaterEqual(len(ranked), 3)

    def test_select_top_sources_filters_thin_and_duplicate_pages(self) -> None:
        pages = [
            make_extracted_page(
                url="https://www.sobha.com/about",
                title="Sobha About Thin",
                text="Sobha short text.",
            ),
            make_extracted_page(
                url="https://www.sobha.com/about",
                title="Sobha About",
                text=("Sobha official website about projects offerings locations. " * 20),
            ),
            make_extracted_page(
                url="https://www.sobha.com/about",
                title="Sobha About Duplicate",
                text=("Sobha official website about projects offerings. " * 10),
                extraction_method="beautifulsoup",
            ),
            make_extracted_page(
                url="https://www.sobha.com/projects",
                title="Sobha Projects",
                text=("Sobha projects offerings locations customer sales. " * 20),
            ),
        ]

        sources = select_top_sources(
            pages,
            "Sobha",
            max_sources=5,
            min_text_chars=80,
        )

        self.assertEqual(len(sources), 2)
        self.assertEqual(len({source.url for source in sources}), 2)
        self.assertTrue(all(source.extracted_text for source in sources))
        self.assertTrue(all(source.relevance_reason for source in sources))

    def test_select_top_sources_caps_results_at_ten(self) -> None:
        pages = [
            make_extracted_page(
                url=f"https://www.sobha.com/source-{index}",
                title=f"Sobha Source {index}",
                text=(
                    "Sobha projects offerings locations expansion customer sales. "
                    * 15
                ),
            )
            for index in range(12)
        ]

        sources = select_top_sources(pages, "Sobha", max_sources=10, min_text_chars=80)

        self.assertEqual(len(sources), 10)

    def test_select_top_sources_rejects_invalid_source_limits(self) -> None:
        with self.assertRaisesRegex(ValueError, "min_sources cannot"):
            select_top_sources([], "Sobha", min_sources=6, max_sources=5)


if __name__ == "__main__":
    unittest.main()
