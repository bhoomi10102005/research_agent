"""Acceptance checks for prompt templates."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.models import Source
from src.prompts import (
    BASE_SYSTEM_PROMPT,
    MAX_SOURCE_TEXT_CHARS,
    PromptPair,
    build_ai_opportunity_prompt,
    build_business_information_prompt,
    build_ceo_pitch_prompt,
    build_challenge_reasoning_prompt,
    build_company_overview_prompt,
    build_evidence_extraction_prompt,
    build_json_repair_prompt,
    evidence_to_prompt_text,
    source_to_prompt_dict,
    sources_to_prompt_json,
)


def make_source(text: str = "Adani Realty develops projects in India.") -> Source:
    return Source(
        title="Adani Realty About",
        url="https://www.adanirealty.com/about",
        publisher="Adani Realty",
        published_date=None,
        extracted_text=text,
        relevance_reason="Official company page.",
    )


class PromptTests(unittest.TestCase):
    def test_base_system_prompt_contains_core_rules(self) -> None:
        self.assertIn("Use only the provided source material", BASE_SYSTEM_PROMPT)
        self.assertIn("Separate facts from inference", BASE_SYSTEM_PROMPT)
        self.assertIn("Return strict JSON only", BASE_SYSTEM_PROMPT)
        self.assertIn("confidence_notes", BASE_SYSTEM_PROMPT)

    def test_source_context_is_trimmed_and_serializable(self) -> None:
        source = make_source("A" * (MAX_SOURCE_TEXT_CHARS + 500))

        prompt_source = source_to_prompt_dict(source)

        self.assertLess(
            len(prompt_source["extracted_text"]),
            MAX_SOURCE_TEXT_CHARS + 50,
        )
        self.assertTrue(prompt_source["extracted_text"].endswith("[trimmed]"))

    def test_sources_to_prompt_json_limits_sources(self) -> None:
        sources = [
            Source(
                title=f"Source {index}",
                url=f"https://example.com/{index}",
                publisher="Example",
                published_date=None,
                extracted_text="Useful source text.",
                relevance_reason="Test source.",
            )
            for index in range(3)
        ]

        payload = json.loads(sources_to_prompt_json(sources, max_sources=2))

        self.assertEqual(len(payload), 2)
        self.assertEqual(payload[0]["title"], "Source 0")

    def test_evidence_extraction_prompt_has_expected_schema(self) -> None:
        prompt = build_evidence_extraction_prompt("Adani Realty", make_source())

        self.assertIsInstance(prompt, PromptPair)
        self.assertIn("facts", prompt.user_prompt)
        self.assertIn("inferences", prompt.user_prompt)
        self.assertIn("source_snippet", prompt.user_prompt)
        self.assertIn("Return JSON matching this schema", prompt.user_prompt)

    def test_overview_prompt_keeps_facts_source_backed(self) -> None:
        prompt = build_company_overview_prompt(
            "Adani Realty",
            [{"claim": "Adani Realty develops residential projects."}],
        )

        self.assertIn("Use only source-backed facts", prompt.user_prompt)
        self.assertIn("summary", prompt.user_prompt)
        self.assertIn("geography", prompt.user_prompt)
        self.assertIn("offerings", prompt.user_prompt)

    def test_business_information_prompt_mentions_required_fields(self) -> None:
        prompt = build_business_information_prompt("Sobha", "Evidence text")

        for field_name in (
            "major_offerings",
            "recent_developments",
            "expansion_plans",
            "important_public_info",
        ):
            self.assertIn(field_name, prompt.user_prompt)

    def test_challenge_prompt_requires_inference_reasoning(self) -> None:
        prompt = build_challenge_reasoning_prompt("Prestige Group", "Evidence text")

        self.assertIn("Challenges may include inference", prompt.user_prompt)
        self.assertIn(
            "reasoning must cite observed company context",
            prompt.user_prompt,
        )
        self.assertIn("Do not present inference as fact", prompt.user_prompt)
        self.assertIn("evidence", prompt.user_prompt)

    def test_ai_opportunity_prompt_rejects_generic_recommendations(self) -> None:
        prompt = build_ai_opportunity_prompt(
            "Brigade Group",
            "Evidence text",
            [{"title": "Lead follow-up pressure"}],
        )

        self.assertIn("specific to this company", prompt.user_prompt)
        self.assertIn("Avoid generic", prompt.user_prompt)
        self.assertIn("expected_impact", prompt.user_prompt)
        self.assertIn("implementation_complexity", prompt.user_prompt)

    def test_ceo_pitch_prompt_is_personalized_and_bounded(self) -> None:
        prompt = build_ceo_pitch_prompt(
            "Puravankara",
            {"summary": "Real estate developer"},
            {"major_offerings": ["Residential projects"]},
            [{"title": "Customer follow-up"}],
            [{"title": "AI lead scoring"}],
        )

        self.assertIn("personalized CEO pitch", prompt.user_prompt)
        self.assertIn("120-180 words", prompt.user_prompt)
        self.assertIn("Do not add facts", prompt.user_prompt)

    def test_json_repair_prompt_returns_only_corrected_json(self) -> None:
        prompt = build_json_repair_prompt(
            raw_response="```json\n{bad json}\n```",
            validation_error="field required",
            expected_schema={"summary": "string"},
        )

        self.assertIn("Return valid JSON only", prompt.system_prompt)
        self.assertIn("field required", prompt.user_prompt)
        self.assertIn("Return only corrected JSON", prompt.user_prompt)

    def test_blank_company_name_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "company_name is required"):
            build_company_overview_prompt(" ", "Evidence")

    def test_evidence_to_prompt_text_trims_large_context(self) -> None:
        text = "A" * 20_000

        result = evidence_to_prompt_text(text)

        self.assertLess(len(result), 15_000)
        self.assertTrue(result.endswith("[trimmed]"))


if __name__ == "__main__":
    unittest.main()
