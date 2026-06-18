"""Acceptance checks for final report generation."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.models import CompanyReport, Source
from src.prompts import PromptPair
from src.report_writer import add_source_references_to_evidence, generate_company_report


def make_sources() -> list[Source]:
    return [
        Source(
            title="Adani Realty official profile",
            url="https://example.com/adani-profile",
            publisher="Adani Realty",
            published_date=None,
            extracted_text=(
                "Adani Realty develops residential and commercial real estate "
                "projects in Mumbai."
            ),
            relevance_reason="Official profile for offerings and location.",
        ),
        Source(
            title="Adani Realty launch announcement",
            url="https://example.com/adani-launch",
            publisher="Example Business",
            published_date="2026-05-20",
            extracted_text=(
                "The company announced a new luxury housing launch and expanded "
                "sales operations."
            ),
            relevance_reason="Announcement supporting recent development and expansion.",
        ),
    ]


def make_evidence() -> list[dict]:
    return [
        {
            "source_url": "https://example.com/adani-profile",
            "source_title": "Adani Realty official profile",
            "publisher": "Adani Realty",
            "facts": [
                {
                    "claim": "Adani Realty develops real estate projects.",
                    "category": "overview",
                    "source_snippet": "develops residential and commercial",
                },
                {
                    "claim": "The company has residential and commercial offerings.",
                    "category": "offering",
                    "source_snippet": "residential and commercial",
                },
                {
                    "claim": "The company operates in Mumbai.",
                    "category": "location",
                    "source_snippet": "in Mumbai",
                },
            ],
            "inferences": [],
            "confidence_notes": ["S1 has no publication date."],
        },
        {
            "source_url": "https://example.com/adani-launch",
            "source_title": "Adani Realty launch announcement",
            "publisher": "Example Business",
            "facts": [
                {
                    "claim": "The company announced a luxury housing launch.",
                    "category": "recent_development",
                    "source_snippet": "announced a new luxury housing launch",
                },
                {
                    "claim": "The company expanded sales operations.",
                    "category": "expansion",
                    "source_snippet": "expanded sales operations",
                },
                {
                    "claim": "Sales growth can increase lead handling needs.",
                    "category": "challenge_signal",
                    "source_snippet": "expanded sales operations",
                },
            ],
            "inferences": [
                {
                    "inference": "Expansion may increase lead qualification pressure.",
                    "reasoning": "Sales operations are expanding.",
                    "confidence": "medium",
                }
            ],
            "confidence_notes": ["Launch announcement needs corroboration."],
        },
    ]


def fake_report_json_caller(prompt: PromptPair) -> dict:
    user_prompt = prompt.user_prompt

    if "Synthesize a company overview" in user_prompt:
        return {
            "summary": (
                "Adani Realty is a real estate developer with residential and "
                "commercial projects."
            ),
            "industry": "Real estate",
            "scale": "Project-led developer with active launch activity.",
            "geography": ["Mumbai"],
            "offerings": ["Residential projects", "Commercial projects"],
            "confidence_notes": ["Overview generated from two sources."],
        }

    if "Extract key business information" in user_prompt:
        return {
            "major_offerings": ["Residential and commercial real estate projects"],
            "recent_developments": ["Announced a luxury housing launch"],
            "expansion_plans": ["Expanded sales operations"],
            "important_public_info": ["Mumbai is a cited operating market"],
            "confidence_notes": ["Business details are concise."],
        }

    if "Identify 3-5 potential business challenges" in user_prompt:
        return {
            "challenges": [
                {
                    "title": "Lead qualification pressure",
                    "description": (
                        "Launch and sales expansion may increase inbound lead volume."
                    ),
                    "evidence": ["The company expanded sales operations."],
                    "reasoning": (
                        "Expanded sales activity can create more enquiries to qualify."
                    ),
                    "impact": "Slow prioritization can reduce conversion efficiency.",
                }
            ],
            "confidence_notes": ["Challenge is partly inferential."],
        }

    if "Recommend 3-5 practical AI opportunities" in user_prompt:
        return {
            "ai_opportunities": [
                {
                    "title": "Lead scoring assistant",
                    "business_area": "Sales",
                    "recommendation": (
                        "Score enquiries by location interest, budget, and source."
                    ),
                    "why_it_fits": (
                        "The company has launch activity and sales expansion signals."
                    ),
                    "expected_impact": "Faster follow-up and better sales focus.",
                    "implementation_complexity": "Medium",
                }
            ],
            "confidence_notes": ["Opportunity depends on available lead data."],
        }

    if "Write a concise personalized CEO pitch" in user_prompt:
        return {
            "ceo_pitch": (
                "Adani Realty can start with a focused AI lead-scoring pilot that "
                "helps sales teams prioritize enquiries from new launch activity."
            ),
            "confidence_notes": ["Pitch avoids unverified financial claims."],
        }

    raise AssertionError(f"Unexpected prompt: {user_prompt[:120]}")


class ReportWriterTests(unittest.TestCase):
    def test_generate_company_report_validates_all_sections(self) -> None:
        report = generate_company_report(
            "Adani Realty",
            make_evidence(),
            make_sources(),
            json_caller=fake_report_json_caller,
        )

        self.assertIsInstance(report, CompanyReport)
        self.assertEqual(report.company_name, "Adani Realty")
        self.assertTrue(report.overview.summary)
        self.assertTrue(report.business_information.major_offerings)
        self.assertTrue(report.challenges)
        self.assertTrue(report.ai_opportunities)
        self.assertTrue(report.ceo_pitch)
        self.assertEqual(len(report.sources), 2)
        self.assertIn("Overview generated from two sources.", report.confidence_notes)

    def test_generate_company_report_adds_source_references_to_factual_claims(
        self,
    ) -> None:
        report = generate_company_report(
            "Adani Realty",
            make_evidence(),
            make_sources(),
            json_caller=fake_report_json_caller,
        )

        self.assertIn("[S1]", report.overview.summary)
        self.assertIn("[S1]", report.overview.offerings[0])
        self.assertIn("[S2]", report.business_information.recent_developments[0])
        self.assertIn("[S2]", report.business_information.expansion_plans[0])
        self.assertIn("[S2]", report.challenges[0].evidence[0])
        self.assertIn("[S2]", report.ai_opportunities[0].why_it_fits)

    def test_evidence_source_references_are_added_before_prompting(self) -> None:
        captured_prompts: list[PromptPair] = []

        def capturing_json_caller(prompt: PromptPair) -> dict:
            captured_prompts.append(prompt)
            return fake_report_json_caller(prompt)

        generate_company_report(
            "Adani Realty",
            make_evidence(),
            make_sources(),
            json_caller=capturing_json_caller,
        )

        first_user_prompt = captured_prompts[0].user_prompt
        self.assertIn('"source_ref": "S1"', first_user_prompt)
        self.assertIn('"source_ref": "S2"', first_user_prompt)

    def test_add_source_references_to_evidence_does_not_mutate_input(self) -> None:
        evidence = make_evidence()
        enriched = add_source_references_to_evidence(evidence, make_sources())

        self.assertNotIn("source_ref", evidence[0])
        self.assertEqual(enriched[0]["source_ref"], "S1")
        self.assertEqual(enriched[1]["facts"][0]["source_ref"], "S2")

    def test_generate_company_report_requires_sources(self) -> None:
        with self.assertRaisesRegex(ValueError, "sources must include"):
            generate_company_report(
                "Adani Realty",
                make_evidence(),
                [],
                json_caller=fake_report_json_caller,
            )

    def test_invalid_generated_section_uses_fallback_with_confidence_note(self) -> None:
        def invalid_json_caller(prompt: PromptPair) -> dict:
            if "Synthesize a company overview" in prompt.user_prompt:
                return {"summary": "Missing required fields."}
            return fake_report_json_caller(prompt)

        report = generate_company_report(
            "Adani Realty",
            make_evidence(),
            make_sources(),
            json_caller=invalid_json_caller,
        )

        self.assertIsInstance(report, CompanyReport)
        self.assertIn("[S1]", report.overview.summary)
        self.assertTrue(
            any("Company overview used fallback" in note for note in report.confidence_notes)
        )


if __name__ == "__main__":
    unittest.main()
