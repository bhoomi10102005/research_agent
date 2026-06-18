"""LM Studio LLM provider wrapper and analysis helpers."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable
from itertools import islice
from typing import Any, Protocol

from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI

from src.config import (
    ConfigurationError,
    Settings,
    get_settings,
    validate_lm_studio_server,
)
from src.models import Source
from src.prompts import PromptPair, build_evidence_extraction_prompt


DEFAULT_LLM_TEMPERATURE = 0.2
DEFAULT_LLM_TIMEOUT_SECONDS = 180.0
EVIDENCE_EXTRACTION_TEMPERATURE = 0.1
MAX_FACTS_PER_SOURCE = 10
MAX_INFERENCES_PER_SOURCE = 5
MAX_CONFIDENCE_NOTES_PER_SOURCE = 5
MAX_CLAIM_CHARS = 350
MAX_SNIPPET_CHARS = 260
MAX_NOTE_CHARS = 260
FALLBACK_MAX_SENTENCES = 8

EVIDENCE_CATEGORIES = frozenset(
    {
        "overview",
        "offering",
        "location",
        "recent_development",
        "expansion",
        "challenge_signal",
        "customer_signal",
    }
)
CONFIDENCE_LEVELS = frozenset({"low", "medium", "high"})

EvidenceJsonCaller = Callable[[PromptPair], Any]


class LLMProviderError(RuntimeError):
    """Raised when the local LLM provider cannot complete a request."""


class LMStudioConnectionError(LLMProviderError):
    """Raised when LM Studio is not reachable or times out."""


class LMStudioModelError(LLMProviderError):
    """Raised when LM Studio is reachable but the configured model is unavailable."""


class LLMResponseError(LLMProviderError):
    """Raised when the model response is empty or malformed."""


class SupportsChatCompletions(Protocol):
    """Minimal protocol for OpenAI-compatible clients used in tests."""

    chat: object


def _ensure_non_empty(value: str, field_name: str) -> str:
    clean_value = value.strip()
    if not clean_value:
        raise ValueError(f"{field_name} is required.")
    return clean_value


def build_chat_messages(system_prompt: str, user_prompt: str) -> list[dict[str, str]]:
    """Build OpenAI-compatible chat messages with basic validation."""

    return [
        {
            "role": "system",
            "content": _ensure_non_empty(system_prompt, "system_prompt"),
        },
        {"role": "user", "content": _ensure_non_empty(user_prompt, "user_prompt")},
    ]


def create_lm_studio_client(
    settings: Settings | None = None,
    *,
    timeout_seconds: float = DEFAULT_LLM_TIMEOUT_SECONDS,
) -> OpenAI:
    """Create an OpenAI-compatible client pointed at LM Studio."""

    runtime_settings = settings or get_settings()
    return OpenAI(
        base_url=runtime_settings.lm_studio_base_url,
        api_key=runtime_settings.lm_studio_api_key,
        timeout=timeout_seconds,
    )


def ensure_lm_studio_ready(settings: Settings) -> tuple[str, ...]:
    """Validate local LM Studio availability and map config errors to LLM errors."""

    try:
        return validate_lm_studio_server(settings)
    except ConfigurationError as exc:
        message = str(exc)
        if _looks_like_model_error(message):
            raise LMStudioModelError(message) from exc
        raise LMStudioConnectionError(message) from exc


def _looks_like_model_error(error: object) -> bool:
    message = str(error).lower()
    model_terms = ("model", "llm_model")
    unavailable_terms = (
        "not found",
        "not listed",
        "not loaded",
        "unavailable",
        "unknown",
        "does not exist",
        "no loaded models",
    )
    return any(term in message for term in model_terms) and any(
        term in message for term in unavailable_terms
    )


def _message_content_to_text(content: object) -> str:
    if isinstance(content, str):
        return content.strip()

    if isinstance(content, list):
        text_parts = []
        for item in content:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                text_parts.append(item["text"])
            elif hasattr(item, "text") and isinstance(item.text, str):
                text_parts.append(item.text)
        return "\n".join(text_parts).strip()

    return ""


def _extract_response_text(response: object) -> str:
    choices = getattr(response, "choices", None)
    if not choices:
        raise LLMResponseError("LM Studio returned no completion choices.")

    first_choice = choices[0]
    message = getattr(first_choice, "message", None)
    content = getattr(message, "content", None)
    text = _message_content_to_text(content)

    if not text:
        raise LLMResponseError("LM Studio returned an empty completion.")

    return text


def _raise_readable_provider_error(exc: Exception, settings: Settings) -> None:
    if isinstance(exc, (APIConnectionError, APITimeoutError)):
        raise LMStudioConnectionError(
            "LM Studio request failed. Confirm the local server is running at "
            f"{settings.lm_studio_base_url}."
        ) from exc

    if isinstance(exc, APIStatusError):
        status_code = getattr(exc, "status_code", None)
        if _looks_like_model_error(exc) or status_code in {400, 404}:
            raise LMStudioModelError(
                f"LM Studio could not use model `{settings.llm_model}`. "
                "Confirm the model is loaded or update LLM_MODEL."
            ) from exc
        raise LLMProviderError(
            f"LM Studio API returned status {status_code}: {exc}"
        ) from exc

    if _looks_like_model_error(exc):
        raise LMStudioModelError(
            f"LM Studio could not use model `{settings.llm_model}`. "
            "Confirm the model is loaded or update LLM_MODEL."
        ) from exc

    raise LLMProviderError(f"LM Studio request failed: {exc}") from exc


def call_llm(
    system_prompt: str,
    user_prompt: str,
    *,
    settings: Settings | None = None,
    client: SupportsChatCompletions | None = None,
    temperature: float = DEFAULT_LLM_TEMPERATURE,
    max_tokens: int | None = None,
    validate_server: bool = True,
) -> str:
    """Call LM Studio through the OpenAI-compatible chat completions API."""

    runtime_settings = settings or get_settings()
    messages = build_chat_messages(system_prompt, user_prompt)

    if validate_server and client is None:
        ensure_lm_studio_ready(runtime_settings)

    llm_client = client or create_lm_studio_client(runtime_settings)
    request_payload: dict[str, object] = {
        "model": runtime_settings.llm_model,
        "messages": messages,
        "temperature": temperature,
    }
    if max_tokens is not None:
        request_payload["max_tokens"] = max_tokens

    try:
        response = llm_client.chat.completions.create(**request_payload)
    except Exception as exc:
        _raise_readable_provider_error(exc, runtime_settings)

    return _extract_response_text(response)


def parse_json_response(raw_text: str) -> Any:
    """Parse JSON returned by an LLM, accepting fenced code blocks."""

    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        object_start = text.find("{")
        object_end = text.rfind("}")
        array_start = text.find("[")
        array_end = text.rfind("]")

        candidates = []
        if object_start != -1 and object_end > object_start:
            candidates.append(text[object_start : object_end + 1])
        if array_start != -1 and array_end > array_start:
            candidates.append(text[array_start : array_end + 1])

        for candidate in candidates:
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                continue

    raise LLMResponseError("LM Studio returned text that is not valid JSON.")


def call_llm_json(
    system_prompt: str,
    user_prompt: str,
    *,
    settings: Settings | None = None,
    client: SupportsChatCompletions | None = None,
    temperature: float = DEFAULT_LLM_TEMPERATURE,
    max_tokens: int | None = None,
    validate_server: bool = True,
) -> Any:
    """Call LM Studio and parse the response as JSON."""

    raw_text = call_llm(
        system_prompt,
        user_prompt,
        settings=settings,
        client=client,
        temperature=temperature,
        max_tokens=max_tokens,
        validate_server=validate_server,
    )
    return parse_json_response(raw_text)


def _clean_short_text(value: object, max_chars: int) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        text = value
    elif isinstance(value, (int, float, bool)):
        text = str(value)
    else:
        return ""

    clean_text = " ".join(text.split())
    if len(clean_text) <= max_chars:
        return clean_text

    trimmed = clean_text[:max_chars].rstrip()
    sentence_break = max(trimmed.rfind(". "), trimmed.rfind("; "), trimmed.rfind(", "))
    if sentence_break > max_chars * 0.65:
        trimmed = trimmed[: sentence_break + 1].rstrip()
    return f"{trimmed}..."


def _as_payload_items(value: object) -> list[object]:
    if isinstance(value, list):
        return value
    if value:
        return [value]
    return []


def _iter_payload_items(payload: object, key: str) -> Iterable[object]:
    if isinstance(payload, dict):
        if key == "facts":
            fact_items: list[object] = []
            for payload_key in (
                "facts",
                "company_facts",
                "evidence",
                "claims",
                "findings",
            ):
                fact_items.extend(_as_payload_items(payload.get(payload_key)))

            category_payloads = {
                "offerings": "offering",
                "products": "offering",
                "services": "offering",
                "locations": "location",
                "geography": "location",
                "recent_developments": "recent_development",
                "recent_news": "recent_development",
                "expansion_signals": "expansion",
                "expansion_plans": "expansion",
                "challenge_signals": "challenge_signal",
                "operational_challenges": "challenge_signal",
                "customer_signals": "customer_signal",
                "customer_challenges": "customer_signal",
            }
            for payload_key, category in category_payloads.items():
                for item in _as_payload_items(payload.get(payload_key)):
                    if isinstance(item, dict):
                        enriched_item = dict(item)
                        enriched_item.setdefault("category", category)
                        fact_items.append(enriched_item)
                    else:
                        fact_items.append({"claim": item, "category": category})

            return fact_items

        if key == "inferences":
            inference_items: list[object] = []
            for payload_key in (
                "inferences",
                "signals",
                "business_signals",
                "challenge_inferences",
                "operational_signals",
            ):
                inference_items.extend(_as_payload_items(payload.get(payload_key)))
            return inference_items

        value = payload.get(key, [])
        if isinstance(value, list):
            return value
        if value:
            return [value]

    if key == "facts" and isinstance(payload, list):
        return payload

    return []


def _normalize_category(value: object) -> str | None:
    clean_value = _clean_short_text(value, 80).lower()
    normalized = re.sub(r"[^a-z0-9]+", "_", clean_value).strip("_")
    aliases = {
        "company_fact": "overview",
        "fact": "overview",
        "facts": "overview",
        "profile": "overview",
        "company_overview": "overview",
        "offerings": "offering",
        "product": "offering",
        "products": "offering",
        "service": "offering",
        "services": "offering",
        "solution": "offering",
        "solutions": "offering",
        "geography": "location",
        "locations": "location",
        "market": "location",
        "markets": "location",
        "recent_developments": "recent_development",
        "news": "recent_development",
        "announcement": "recent_development",
        "announcements": "recent_development",
        "expansion_signal": "expansion",
        "expansion_plan": "expansion",
        "expansion_plans": "expansion",
        "growth": "expansion",
        "growth_signal": "expansion",
        "challenge": "challenge_signal",
        "challenges": "challenge_signal",
        "operational_challenge": "challenge_signal",
        "operational_challenge_signal": "challenge_signal",
        "customer": "customer_signal",
        "customers": "customer_signal",
        "customer_challenge": "customer_signal",
    }

    if normalized in EVIDENCE_CATEGORIES:
        return normalized
    return aliases.get(normalized)


def _normalize_fact(item: object) -> dict[str, str] | None:
    if isinstance(item, str):
        item = {"claim": item, "category": "overview"}

    if not isinstance(item, dict):
        return None

    claim = _clean_short_text(
        item.get("claim")
        or item.get("fact")
        or item.get("text")
        or item.get("evidence")
        or item.get("finding"),
        MAX_CLAIM_CHARS,
    )
    category = _normalize_category(
        item.get("category") or item.get("type") or item.get("label") or "overview"
    )
    if not claim or category is None:
        return None

    return {
        "claim": claim,
        "category": category,
        "source_snippet": _clean_short_text(
            item.get("source_snippet")
            or item.get("snippet")
            or item.get("quote")
            or item.get("source_quote"),
            MAX_SNIPPET_CHARS,
        ),
    }


def _normalize_inference(item: object) -> dict[str, str] | None:
    if isinstance(item, str):
        item = {"inference": item, "confidence": "low"}

    if not isinstance(item, dict):
        return None

    inference = _clean_short_text(
        item.get("inference")
        or item.get("signal")
        or item.get("challenge")
        or item.get("finding"),
        MAX_CLAIM_CHARS,
    )
    if not inference:
        return None

    confidence = _clean_short_text(item.get("confidence"), 20).lower()
    if confidence not in CONFIDENCE_LEVELS:
        confidence = "low"

    return {
        "inference": inference,
        "reasoning": _clean_short_text(item.get("reasoning"), MAX_CLAIM_CHARS),
        "confidence": confidence,
    }


def _normalize_notes(value: object) -> list[str]:
    raw_notes = value if isinstance(value, list) else [value]
    notes: list[str] = []
    seen: set[str] = set()

    for item in raw_notes:
        note = _clean_short_text(item, MAX_NOTE_CHARS)
        note_key = note.lower()
        if note and note_key not in seen:
            notes.append(note)
            seen.add(note_key)
        if len(notes) >= MAX_CONFIDENCE_NOTES_PER_SOURCE:
            break

    return notes


def _dedupe_limited_dicts(
    items: Iterable[dict[str, str] | None],
    *,
    key: str,
    limit: int,
) -> list[dict[str, str]]:
    clean_items: list[dict[str, str]] = []
    seen: set[str] = set()

    for item in items:
        if item is None:
            continue
        item_key = item[key].lower()
        if item_key in seen:
            continue
        clean_items.append(item)
        seen.add(item_key)
        if len(clean_items) >= limit:
            break

    return clean_items


def _empty_evidence(source: Source, confidence_notes: list[str] | None = None) -> dict:
    return {
        "source_url": source.url,
        "source_title": source.title,
        "publisher": source.publisher,
        "facts": [],
        "inferences": [],
        "confidence_notes": confidence_notes or [],
    }


def _sentences_from_text(text: str) -> list[str]:
    clean_lines = [
        " ".join(line.split())
        for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    ]
    clean_text = " ".join(line for line in clean_lines if line)
    candidates = re.split(r"(?<=[.!?])\s+", clean_text)
    return [
        sentence.strip()
        for sentence in candidates
        if 40 <= len(sentence.strip()) <= 500
    ]


def _fallback_category(sentence: str) -> str:
    lower_sentence = sentence.lower()
    keyword_categories = (
        ("recent_development", ("announced", "launched", "launch", "news", "new")),
        ("expansion", ("expansion", "expanded", "growth", "pipeline", "new city")),
        (
            "offering",
            (
                "residential",
                "commercial",
                "project",
                "projects",
                "apartments",
                "homes",
                "villas",
                "office",
                "retail",
            ),
        ),
        (
            "location",
            (
                "mumbai",
                "bangalore",
                "bengaluru",
                "pune",
                "chennai",
                "hyderabad",
                "delhi",
                "ncr",
                "india",
            ),
        ),
    )

    for category, keywords in keyword_categories:
        if any(keyword in lower_sentence for keyword in keywords):
            return category
    return "overview"


def _fallback_evidence_from_source(
    company_name: str,
    source: Source,
    confidence_note: str,
) -> dict:
    evidence = _empty_evidence(source, [confidence_note])
    tokens = _meaningful_company_tokens(company_name)
    source_sentences = _sentences_from_text(source.extracted_text)

    relevant_sentences = [
        sentence
        for sentence in source_sentences
        if not tokens
        or any(token in sentence.lower() for token in tokens)
        or any(
            keyword in sentence.lower()
            for keyword in (
                "residential",
                "commercial",
                "project",
                "projects",
                "real estate",
                "developer",
                "apartments",
                "homes",
            )
        )
    ]
    if not relevant_sentences and source_sentences:
        relevant_sentences = source_sentences[:3]

    facts = []
    for sentence in islice(relevant_sentences, FALLBACK_MAX_SENTENCES):
        claim = _clean_short_text(sentence, MAX_CLAIM_CHARS)
        if not claim:
            continue
        facts.append(
            {
                "claim": claim,
                "category": _fallback_category(sentence),
                "source_snippet": _clean_short_text(sentence, MAX_SNIPPET_CHARS),
            }
        )

    if not facts and source.title:
        facts.append(
            {
                "claim": f"{company_name} is referenced by the source `{source.title}`.",
                "category": "overview",
                "source_snippet": _clean_short_text(source.title, MAX_SNIPPET_CHARS),
            }
        )

    evidence["facts"] = _dedupe_limited_dicts(
        (_normalize_fact(fact) for fact in facts),
        key="claim",
        limit=MAX_FACTS_PER_SOURCE,
    )
    if evidence["facts"]:
        evidence["inferences"] = [
            {
                "inference": (
                    "The source-backed company context may indicate sales, "
                    "customer engagement, or operational workflows that can be "
                    "improved with targeted AI."
                ),
                "reasoning": "Fallback extraction found company-related source text.",
                "confidence": "low",
            }
        ]

    return evidence


def _normalize_evidence_payload(payload: object, source: Source) -> dict:
    evidence = _empty_evidence(source)
    evidence["facts"] = _dedupe_limited_dicts(
        (_normalize_fact(item) for item in _iter_payload_items(payload, "facts")),
        key="claim",
        limit=MAX_FACTS_PER_SOURCE,
    )
    evidence["inferences"] = _dedupe_limited_dicts(
        (
            _normalize_inference(item)
            for item in _iter_payload_items(payload, "inferences")
        ),
        key="inference",
        limit=MAX_INFERENCES_PER_SOURCE,
    )

    confidence_notes = []
    if isinstance(payload, dict):
        confidence_notes = _normalize_notes(payload.get("confidence_notes", []))
    evidence["confidence_notes"] = confidence_notes
    return evidence


def _meaningful_company_tokens(company_name: str) -> set[str]:
    generic_tokens = {
        "and",
        "the",
        "inc",
        "llc",
        "ltd",
        "limited",
        "company",
        "co",
        "corp",
        "corporation",
        "group",
        "holdings",
        "holding",
        "technologies",
        "technology",
        "solutions",
        "services",
        "labs",
        "lab",
    }
    tokens = {
        token
        for token in re.findall(r"[a-z0-9]+", company_name.lower())
        if len(token) >= 3 and token not in generic_tokens
    }
    return tokens


def _source_mentions_company(company_name: str, source: Source) -> bool:
    tokens = _meaningful_company_tokens(company_name)
    if not tokens:
        return True

    searchable_text = " ".join(
        filter(
            None,
            [
                source.title,
                source.url,
                source.publisher or "",
                source.relevance_reason,
                source.extracted_text,
            ],
        )
    ).lower()
    return any(token in searchable_text for token in tokens)


def _call_evidence_llm(
    prompt: PromptPair,
    *,
    settings: Settings | None,
    client: SupportsChatCompletions | None,
    validate_server: bool,
) -> Any:
    return call_llm_json(
        prompt.system_prompt,
        prompt.user_prompt,
        settings=settings,
        client=client,
        temperature=EVIDENCE_EXTRACTION_TEMPERATURE,
        validate_server=validate_server,
    )


def extract_evidence_from_source(
    company_name: str,
    source: Source,
    *,
    settings: Settings | None = None,
    client: SupportsChatCompletions | None = None,
    validate_server: bool = True,
    json_caller: EvidenceJsonCaller | None = None,
) -> dict:
    """Extract concise, source-backed evidence from a single source."""

    clean_company = _ensure_non_empty(company_name, "company_name")

    if not _source_mentions_company(clean_company, source):
        return _empty_evidence(
            source,
            [
                (
                    "Source does not appear to mention the company; skipped as "
                    "likely irrelevant."
                )
            ],
        )

    prompt = build_evidence_extraction_prompt(clean_company, source)

    try:
        payload = (
            json_caller(prompt)
            if json_caller is not None
            else _call_evidence_llm(
                prompt,
                settings=settings,
                client=client,
                validate_server=validate_server,
            )
        )
    except Exception as exc:
        return _fallback_evidence_from_source(
            clean_company,
            source,
            f"Evidence extraction used fallback because LM Studio failed: {exc}",
        )

    evidence = _normalize_evidence_payload(payload, source)
    if not evidence["facts"] and not evidence["inferences"]:
        return _fallback_evidence_from_source(
            clean_company,
            source,
            "Evidence extraction used fallback because LM Studio returned no usable facts.",
        )

    return evidence


def extract_evidence(
    company_name: str,
    sources: list[Source],
    *,
    settings: Settings | None = None,
    client: SupportsChatCompletions | None = None,
    validate_server: bool = True,
    json_caller: EvidenceJsonCaller | None = None,
) -> list[dict]:
    """Extract concise evidence from all selected sources."""

    clean_company = _ensure_non_empty(company_name, "company_name")
    return [
        extract_evidence_from_source(
            clean_company,
            source,
            settings=settings,
            client=client,
            validate_server=validate_server,
            json_caller=json_caller,
        )
        for source in sources
    ]


__all__ = [
    "DEFAULT_LLM_TEMPERATURE",
    "DEFAULT_LLM_TIMEOUT_SECONDS",
    "EVIDENCE_CATEGORIES",
    "EVIDENCE_EXTRACTION_TEMPERATURE",
    "EvidenceJsonCaller",
    "LLMProviderError",
    "LLMResponseError",
    "LMStudioConnectionError",
    "LMStudioModelError",
    "build_chat_messages",
    "call_llm",
    "call_llm_json",
    "create_lm_studio_client",
    "ensure_lm_studio_ready",
    "extract_evidence",
    "extract_evidence_from_source",
    "parse_json_response",
]
