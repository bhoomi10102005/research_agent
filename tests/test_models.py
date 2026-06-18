"""Acceptance checks for the structured report models."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

from pydantic import ValidationError

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.models import (
    AIOpportunity,
    BusinessInformation,
    Challenge,
    CompanyOverview,
    CompanyReport,
    Source,
)


def build_sample_report() -> CompanyReport:
    return CompanyReport(
        company_name="Example Realty",
        overview=CompanyOverview(
            summary="Example Realty develops residential and mixed-use projects.",
            industry="Real estate",
            scale="Regional developer with multiple active projects.",
            geography=["Bengaluru", "Mumbai"],
            offerings=["Residential apartments", "Commercial spaces"],
        ),
        business_information=BusinessInformation(
            major_offerings=["Premium residential communities"],
            recent_developments=["Launched a new mixed-use project."],
            expansion_plans=["Evaluating new micro-markets in tier-one cities."],
            important_public_info=["Promotes digital customer engagement."],
        ),
        challenges=[
            Challenge(
                title="Lead qualification pressure",
                description="Sales teams may need to prioritize high-intent buyers faster.",
                evidence=["Multiple projects create a larger inbound enquiry pool."],
                reasoning="A broader project portfolio usually increases lead volume.",
                impact="Slow qualification can reduce conversion and sales productivity.",
            )
        ],
        ai_opportunities=[
            AIOpportunity(
                title="AI lead scoring",
                business_area="Sales",
                recommendation="Score inbound enquiries using source, budget, and behavior signals.",
                why_it_fits="The company has multiple offerings and digital engagement signals.",
                expected_impact="Higher sales productivity and faster follow-up.",
                implementation_complexity="Medium",
            )
        ],
        ceo_pitch=(
            "A focused AI lead-scoring pilot can help Example Realty improve "
            "buyer follow-up across active projects."
        ),
        sources=[
            Source(
                title="Example Realty About",
                url="https://example.com/about",
                publisher="Example Realty",
                published_date=None,
                extracted_text="Example Realty develops residential communities.",
                relevance_reason="Official page describing company offerings.",
            )
        ],
        confidence_notes=["Sample report used for schema validation."],
    )


class ModelAcceptanceTests(unittest.TestCase):
    def test_sample_report_validates(self) -> None:
        report = build_sample_report()

        self.assertEqual(report.company_name, "Example Realty")
        self.assertEqual(report.sources[0].url, "https://example.com/about")
        self.assertEqual(
            report.ai_opportunities[0].implementation_complexity,
            "Medium",
        )

    def test_missing_required_field_is_readable(self) -> None:
        report_data = build_sample_report().model_dump()
        del report_data["overview"]["summary"]

        with self.assertRaises(ValidationError) as error_context:
            CompanyReport.model_validate(report_data)

        errors = error_context.exception.errors()
        self.assertEqual(errors[0]["loc"], ("overview", "summary"))
        self.assertEqual(errors[0]["type"], "missing")

    def test_invalid_source_url_is_rejected(self) -> None:
        with self.assertRaises(ValidationError) as error_context:
            Source(
                title="Bad source",
                url="not-a-url",
                publisher=None,
                published_date=None,
                extracted_text="Some extracted text.",
                relevance_reason="Testing invalid URL validation.",
            )

        self.assertIn("valid http or https URL", str(error_context.exception))


if __name__ == "__main__":
    unittest.main()
