"""Acceptance checks for the Step 6 mock report shell."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.mock_report import build_mock_report, normalize_url
from src.models import CompanyReport


class MockReportTests(unittest.TestCase):
    def test_mock_report_is_schema_valid(self) -> None:
        report = build_mock_report(
            company_name="Adani Realty",
            website="adani-realty.com",
            market_context="Real estate, India",
            research_depth="Standard research",
        )

        self.assertIsInstance(report, CompanyReport)
        self.assertEqual(report.company_name, "Adani Realty")
        self.assertEqual(report.overview.industry, "Real estate, India")
        self.assertEqual(report.sources[0].url, "https://adani-realty.com")
        self.assertGreaterEqual(len(report.sources), 5)
        self.assertGreaterEqual(len(report.challenges), 3)
        self.assertGreaterEqual(len(report.ai_opportunities), 3)
        self.assertIn("ceo_pitch", report.model_dump())

    def test_missing_website_uses_placeholder_source(self) -> None:
        report = build_mock_report(
            company_name="Sobha",
            website=None,
            market_context=None,
            research_depth="Quick scan",
        )

        self.assertEqual(
            report.sources[0].url,
            "https://example.com/company-profile",
        )

    def test_mock_report_includes_step_7_sections(self) -> None:
        report = build_mock_report(
            company_name="Prestige Group",
            website="https://example.com",
            market_context="Real estate",
            research_depth="Deep dive",
        )

        self.assertTrue(report.overview.summary)
        self.assertTrue(report.business_information.major_offerings)
        self.assertTrue(report.business_information.recent_developments)
        self.assertTrue(report.business_information.expansion_plans)
        self.assertTrue(report.challenges)
        self.assertTrue(report.ai_opportunities)
        self.assertTrue(report.ceo_pitch)
        self.assertTrue(report.sources)
        self.assertTrue(report.confidence_notes)

    def test_normalize_url_keeps_https_urls(self) -> None:
        self.assertEqual(
            normalize_url("https://example.com/about"),
            "https://example.com/about",
        )

    def test_normalize_url_falls_back_for_invalid_input(self) -> None:
        self.assertEqual(
            normalize_url("not a usable URL"),
            "https://example.com/company-profile",
        )


if __name__ == "__main__":
    unittest.main()
