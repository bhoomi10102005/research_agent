"""Acceptance checks for the LM Studio LLM provider wrapper."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.analyzer import (
    DEFAULT_LLM_TEMPERATURE,
    LLMProviderError,
    LLMResponseError,
    LMStudioConnectionError,
    LMStudioModelError,
    build_chat_messages,
    call_llm,
    call_llm_json,
    ensure_lm_studio_ready,
    extract_evidence,
    parse_json_response,
)
from src.config import ConfigurationError, Settings
from src.models import Source


class FakeMessage:
    def __init__(self, content: object) -> None:
        self.content = content


class FakeChoice:
    def __init__(self, content: object) -> None:
        self.message = FakeMessage(content)


class FakeResponse:
    def __init__(
        self,
        content: object | None = "ok",
        choices: list[object] | None = None,
    ) -> None:
        self.choices = choices if choices is not None else [FakeChoice(content)]


class FakeCompletions:
    def __init__(
        self,
        response: object | None = None,
        error: Exception | None = None,
    ) -> None:
        self.response = response or FakeResponse()
        self.error = error
        self.calls: list[dict[str, object]] = []

    def create(self, **kwargs: object) -> object:
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return self.response


class FakeChat:
    def __init__(self, completions: FakeCompletions) -> None:
        self.completions = completions


class FakeClient:
    def __init__(self, completions: FakeCompletions) -> None:
        self.chat = FakeChat(completions)


def make_source(
    *,
    title: str = "Adani Realty launches new homes in Mumbai",
    url: str = "https://example.com/adani-realty-news",
    publisher: str | None = "Example Business",
    extracted_text: str = (
        "Adani Realty develops residential and commercial real estate projects "
        "in Mumbai. The company announced a new luxury housing launch and is "
        "expanding its sales operations."
    ),
    relevance_reason: str = "Mentions Adani Realty offerings and expansion signals.",
) -> Source:
    return Source(
        title=title,
        url=url,
        publisher=publisher,
        extracted_text=extracted_text,
        relevance_reason=relevance_reason,
    )


class AnalyzerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = Settings(
            lm_studio_base_url="http://localhost:1234/v1",
            lm_studio_api_key="lm-studio",
            llm_model="meta-llama-3-8b-instruct",
            search_max_results=8,
            fetch_timeout_seconds=15,
        )

    def test_build_chat_messages_validates_prompts(self) -> None:
        messages = build_chat_messages(" System ", " User ")

        self.assertEqual(
            messages,
            [
                {"role": "system", "content": "System"},
                {"role": "user", "content": "User"},
            ],
        )

        with self.assertRaisesRegex(ValueError, "system_prompt is required"):
            build_chat_messages(" ", "User")

    def test_call_llm_sends_openai_compatible_payload(self) -> None:
        completions = FakeCompletions(FakeResponse("Model answer"))
        client = FakeClient(completions)

        result = call_llm(
            "You are concise.",
            "Say hello.",
            settings=self.settings,
            client=client,
            temperature=0.1,
            max_tokens=32,
            validate_server=False,
        )

        self.assertEqual(result, "Model answer")
        self.assertEqual(completions.calls[0]["model"], self.settings.llm_model)
        self.assertEqual(completions.calls[0]["temperature"], 0.1)
        self.assertEqual(completions.calls[0]["max_tokens"], 32)
        self.assertEqual(
            completions.calls[0]["messages"],
            [
                {"role": "system", "content": "You are concise."},
                {"role": "user", "content": "Say hello."},
            ],
        )

    def test_call_llm_uses_low_default_temperature(self) -> None:
        completions = FakeCompletions(FakeResponse("Answer"))
        client = FakeClient(completions)

        call_llm(
            "System",
            "User",
            settings=self.settings,
            client=client,
            validate_server=False,
        )

        self.assertEqual(
            completions.calls[0]["temperature"],
            DEFAULT_LLM_TEMPERATURE,
        )

    def test_call_llm_supports_list_content_parts(self) -> None:
        completions = FakeCompletions(
            FakeResponse([{"text": "Part one"}, {"text": "Part two"}])
        )
        client = FakeClient(completions)

        result = call_llm(
            "System",
            "User",
            settings=self.settings,
            client=client,
            validate_server=False,
        )

        self.assertEqual(result, "Part one\nPart two")

    def test_call_llm_rejects_empty_response(self) -> None:
        completions = FakeCompletions(FakeResponse(choices=[]))
        client = FakeClient(completions)

        with self.assertRaisesRegex(LLMResponseError, "no completion choices"):
            call_llm(
                "System",
                "User",
                settings=self.settings,
                client=client,
                validate_server=False,
            )

    def test_call_llm_maps_model_errors(self) -> None:
        completions = FakeCompletions(error=RuntimeError("model not loaded"))
        client = FakeClient(completions)

        with self.assertRaisesRegex(LMStudioModelError, "Confirm the model is loaded"):
            call_llm(
                "System",
                "User",
                settings=self.settings,
                client=client,
                validate_server=False,
            )

    def test_call_llm_maps_generic_provider_errors(self) -> None:
        completions = FakeCompletions(error=RuntimeError("unexpected failure"))
        client = FakeClient(completions)

        with self.assertRaisesRegex(LLMProviderError, "unexpected failure"):
            call_llm(
                "System",
                "User",
                settings=self.settings,
                client=client,
                validate_server=False,
            )

    def test_ensure_lm_studio_ready_maps_connection_error(self) -> None:
        with patch(
            "src.analyzer.validate_lm_studio_server",
            side_effect=ConfigurationError("LM Studio server is not reachable."),
        ):
            with self.assertRaises(LMStudioConnectionError):
                ensure_lm_studio_ready(self.settings)

    def test_ensure_lm_studio_ready_maps_model_error(self) -> None:
        with patch(
            "src.analyzer.validate_lm_studio_server",
            side_effect=ConfigurationError(
                "`bad-model` is not listed by LM Studio. Available model IDs: other."
            ),
        ):
            with self.assertRaises(LMStudioModelError):
                ensure_lm_studio_ready(self.settings)

    def test_parse_json_response_accepts_fenced_json(self) -> None:
        payload = parse_json_response(
            """```json
            {"answer": "yes", "score": 1}
            ```"""
        )

        self.assertEqual(payload, {"answer": "yes", "score": 1})

    def test_parse_json_response_extracts_json_from_text(self) -> None:
        payload = parse_json_response('Here is JSON: {"ok": true}')

        self.assertEqual(payload, {"ok": True})

    def test_parse_json_response_rejects_invalid_json(self) -> None:
        with self.assertRaisesRegex(LLMResponseError, "not valid JSON"):
            parse_json_response("not json")

    def test_call_llm_json_parses_model_output(self) -> None:
        completions = FakeCompletions(FakeResponse('{"items": [1, 2]}'))
        client = FakeClient(completions)

        payload = call_llm_json(
            "Return JSON.",
            "Give items.",
            settings=self.settings,
            client=client,
            validate_server=False,
        )

        self.assertEqual(payload, {"items": [1, 2]})

    def test_extract_evidence_normalizes_concise_source_payload(self) -> None:
        source = make_source()
        calls = []

        def fake_json_caller(prompt: object) -> dict:
            calls.append(prompt)
            return {
                "source_url": "https://wrong.example/ignored",
                "facts": [
                    {
                        "claim": (
                            "Adani Realty develops residential and commercial "
                            "real estate projects."
                        ),
                        "category": "offerings",
                        "source_snippet": (
                            "develops residential and commercial real estate "
                            "projects"
                        ),
                    },
                    {
                        "claim": "The company announced a new luxury housing launch.",
                        "category": "recent_developments",
                        "source_snippet": "announced a new luxury housing launch",
                    },
                    {
                        "claim": "Adani Realty operates in Mumbai.",
                        "category": "locations",
                        "source_snippet": "in Mumbai",
                    },
                    {
                        "claim": "Adani Realty operates in Mumbai.",
                        "category": "locations",
                        "source_snippet": "duplicate should be removed",
                    },
                ],
                "inferences": [
                    {
                        "inference": (
                            "The new launch and sales hiring suggest expansion."
                        ),
                        "reasoning": "The source mentions a launch and expansion.",
                        "confidence": "High",
                    }
                ],
                "confidence_notes": ["Only one source was reviewed."],
            }

        evidence = extract_evidence(
            "Adani Realty",
            [source],
            json_caller=fake_json_caller,
        )

        self.assertEqual(len(calls), 1)
        self.assertEqual(evidence[0]["source_url"], source.url)
        self.assertEqual(evidence[0]["source_title"], source.title)
        self.assertEqual(
            [fact["category"] for fact in evidence[0]["facts"]],
            ["offering", "recent_development", "location"],
        )
        self.assertEqual(len(evidence[0]["facts"]), 3)
        self.assertEqual(evidence[0]["inferences"][0]["confidence"], "high")
        self.assertEqual(
            evidence[0]["confidence_notes"],
            ["Only one source was reviewed."],
        )

    def test_extract_evidence_maps_business_signal_categories(self) -> None:
        source = make_source()

        def fake_json_caller(prompt: object) -> dict:
            return {
                "facts": [
                    {
                        "claim": "Adani Realty is expanding sales operations.",
                        "category": "expansion_signal",
                        "source_snippet": "expanding its sales operations",
                    },
                    {
                        "claim": (
                            "Sales operations growth may create follow-up "
                            "workflow pressure."
                        ),
                        "category": "operational_challenge",
                        "source_snippet": "expanding its sales operations",
                    },
                    {
                        "claim": "Luxury buyers are a customer segment.",
                        "category": "customer",
                        "source_snippet": "luxury housing launch",
                    },
                ]
            }

        evidence = extract_evidence(
            "Adani Realty",
            [source],
            json_caller=fake_json_caller,
        )

        self.assertEqual(
            [fact["category"] for fact in evidence[0]["facts"]],
            ["expansion", "challenge_signal", "customer_signal"],
        )

    def test_extract_evidence_accepts_common_model_output_aliases(self) -> None:
        source = make_source()

        def fake_json_caller(prompt: object) -> dict:
            return {
                "company_facts": ["Adani Realty develops real estate projects."],
                "offerings": ["Residential projects"],
                "locations": ["Mumbai"],
                "recent_developments": [
                    {
                        "text": "Adani Realty announced a new housing launch.",
                        "source_quote": "announced a new luxury housing launch",
                    }
                ],
                "expansion_signals": ["Sales operations are expanding."],
                "challenge_signals": ["Lead handling may become more complex."],
                "signals": [
                    {
                        "signal": "Expansion could increase qualification needs.",
                        "confidence": "medium",
                    }
                ],
            }

        evidence = extract_evidence(
            "Adani Realty",
            [source],
            json_caller=fake_json_caller,
        )

        self.assertEqual(
            [fact["category"] for fact in evidence[0]["facts"]],
            [
                "overview",
                "offering",
                "location",
                "recent_development",
                "expansion",
                "challenge_signal",
            ],
        )
        self.assertEqual(evidence[0]["inferences"][0]["confidence"], "medium")

    def test_extract_evidence_skips_clearly_irrelevant_sources(self) -> None:
        source = make_source(
            title="Coffee brewing tips",
            url="https://example.com/coffee-brewing",
            publisher="Example Lifestyle",
            extracted_text=(
                "This article compares pour-over filters, grinder settings, "
                "and water temperature for home coffee brewing."
            ),
            relevance_reason="Broad search result with no company overlap.",
        )
        calls = []

        def fake_json_caller(prompt: object) -> dict:
            calls.append(prompt)
            return {"facts": [{"claim": "Should not be used", "category": "overview"}]}

        evidence = extract_evidence(
            "Adani Realty",
            [source],
            json_caller=fake_json_caller,
        )

        self.assertEqual(calls, [])
        self.assertEqual(evidence[0]["facts"], [])
        self.assertEqual(evidence[0]["inferences"], [])
        self.assertIn("likely irrelevant", evidence[0]["confidence_notes"][0])

    def test_extract_evidence_filters_malformed_model_items(self) -> None:
        source = make_source()

        def fake_json_caller(prompt: object) -> dict:
            return {
                "facts": [
                    {"claim": "", "category": "overview"},
                    {"claim": "Unsupported category is ignored.", "category": "noise"},
                    {
                        "claim": "Adani Realty offers residential projects.",
                        "category": "service",
                    },
                ],
                "inferences": [
                    {"inference": "", "confidence": "high"},
                    {
                        "inference": "Expansion may increase lead handling needs.",
                        "reasoning": "Launch and sales expansion are mentioned.",
                        "confidence": "certain",
                    },
                ],
                "confidence_notes": "Category confidence is limited.",
            }

        evidence = extract_evidence(
            "Adani Realty",
            [source],
            json_caller=fake_json_caller,
        )

        self.assertEqual(
            evidence[0]["facts"],
            [
                {
                    "claim": "Adani Realty offers residential projects.",
                    "category": "offering",
                    "source_snippet": "",
                }
            ],
        )
        self.assertEqual(evidence[0]["inferences"][0]["confidence"], "low")
        self.assertEqual(
            evidence[0]["confidence_notes"],
            ["Category confidence is limited."],
        )

    def test_extract_evidence_keeps_processing_after_source_failure(self) -> None:
        failing_source = make_source(url="https://example.com/adani-failing")
        successful_source = make_source(url="https://example.com/adani-success")

        def fake_json_caller(prompt: object) -> dict:
            user_prompt = getattr(prompt, "user_prompt")
            if "adani-failing" in user_prompt:
                raise LLMProviderError("temporary local model failure")
            return {
                "facts": [
                    {
                        "claim": "Adani Realty has a source-backed company fact.",
                        "category": "overview",
                        "source_snippet": "source-backed company fact",
                    }
                ]
            }

        evidence = extract_evidence(
            "Adani Realty",
            [failing_source, successful_source],
            json_caller=fake_json_caller,
        )

        self.assertTrue(evidence[0]["facts"])
        self.assertIn(
            "fallback",
            evidence[0]["confidence_notes"][0],
        )
        self.assertIn(
            "temporary local model failure",
            evidence[0]["confidence_notes"][0],
        )
        self.assertEqual(
            evidence[1]["facts"][0]["claim"],
            "Adani Realty has a source-backed company fact.",
        )


if __name__ == "__main__":
    unittest.main()
