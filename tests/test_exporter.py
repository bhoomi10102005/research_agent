"""Acceptance checks for mock report download exports."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.exporter import markdown_to_pdf, report_to_json, report_to_markdown
from src.mock_report import build_mock_report


class ExporterTests(unittest.TestCase):
    def setUp(self) -> None:
        self.report = build_mock_report(
            company_name="Brigade Group",
            website="https://example.com",
            market_context="Real estate, India",
            research_depth="Standard research",
        )

    def test_markdown_export_contains_required_sections(self) -> None:
        markdown = report_to_markdown(self.report)

        required_sections = [
            "# Company Intelligence Report: Brigade Group",
            "## Company Overview",
            "## Key Business Information",
            "## Potential Business Challenges",
            "## AI Opportunities",
            "## Personalized CEO Pitch",
            "## Sources",
            "## Confidence Notes",
        ]

        for section in required_sections:
            self.assertIn(section, markdown)

        self.assertIn("S1. [", markdown)

    def test_json_export_round_trips(self) -> None:
        exported_json = report_to_json(self.report)
        payload = json.loads(exported_json)

        self.assertEqual(payload["company_name"], "Brigade Group")
        self.assertEqual(len(payload["sources"]), len(self.report.sources))

    def test_pdf_export_converts_markdown_to_pdf_bytes(self) -> None:
        markdown = report_to_markdown(self.report)
        pdf_bytes = markdown_to_pdf(
            markdown,
            title="Company Intelligence Report: Brigade Group",
        )

        self.assertTrue(pdf_bytes.startswith(b"%PDF"))
        self.assertIn(b"%%EOF", pdf_bytes[-1024:])
        self.assertGreater(len(pdf_bytes), 1_000)


if __name__ == "__main__":
    unittest.main()
