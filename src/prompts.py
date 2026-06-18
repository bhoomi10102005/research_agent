"""Prompt templates for research, analysis, and report generation."""

from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any

from src.models import Source


MAX_SOURCE_TEXT_CHARS = 3_500
MAX_EVIDENCE_CHARS = 14_000
DEFAULT_MAX_SOURCES = 8


@dataclass(frozen=True)
class PromptPair:
    """System and user prompts ready for the LM Studio wrapper."""

    system_prompt: str
    user_prompt: str


BASE_SYSTEM_PROMPT = """You are a careful company research analyst.
Use only the provided source material.
Separate facts from inference.
If evidence is weak or missing, say so in confidence_notes.
Do not invent names, numbers, dates, locations, products, customers, or claims.
Return strict JSON only. Do not wrap JSON in markdown."""


def _require_text(value: str, field_name: str) -> str:
    clean_value = " ".join(value.split())
    if not clean_value:
        raise ValueError(f"{field_name} is required.")
    return clean_value


def _trim(value: str, max_chars: int) -> str:
    clean_value = value.strip()
    if max_chars <= 0 or len(clean_value) <= max_chars:
        return clean_value

    trimmed = clean_value[:max_chars].rstrip()
    last_break = max(trimmed.rfind("\n"), trimmed.rfind(". "))
    if last_break > max_chars * 0.7:
        trimmed = trimmed[: last_break + 1].rstrip()
    return f"{trimmed}\n[trimmed]"


def _json_dumps(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=True, indent=2)


def source_to_prompt_dict(
    source: Source,
    max_text_chars: int = MAX_SOURCE_TEXT_CHARS,
) -> dict[str, Any]:
    """Convert a Source into compact prompt context."""

    return {
        "title": source.title,
        "url": source.url,
        "publisher": source.publisher,
        "published_date": source.published_date,
        "relevance_reason": source.relevance_reason,
        "extracted_text": _trim(source.extracted_text, max_text_chars),
    }


def sources_to_prompt_json(
    sources: list[Source],
    *,
    max_sources: int = DEFAULT_MAX_SOURCES,
    max_text_chars: int = MAX_SOURCE_TEXT_CHARS,
) -> str:
    """Format source objects as bounded JSON prompt context."""

    limited_sources = sources[:max_sources]
    return _json_dumps(
        [
            source_to_prompt_dict(source, max_text_chars=max_text_chars)
            for source in limited_sources
        ]
    )


def evidence_to_prompt_text(evidence: Any) -> str:
    """Format extracted evidence for synthesis prompts."""

    if isinstance(evidence, str):
        return _trim(evidence, MAX_EVIDENCE_CHARS)
    return _trim(_json_dumps(evidence), MAX_EVIDENCE_CHARS)


def build_evidence_extraction_prompt(company_name: str, source: Source) -> PromptPair:
    """Prompt for extracting concise evidence from one source."""

    clean_company = _require_text(company_name, "company_name")
    schema = {
        "source_url": source.url,
        "facts": [
            {
                "claim": "source-backed factual claim",
                "category": (
                    "overview|offering|location|recent_development|"
                    "expansion|challenge_signal|customer_signal"
                ),
                "source_snippet": "short exact or near-exact snippet from source",
            }
        ],
        "inferences": [
            {
                "inference": "careful inference, if any",
                "reasoning": "why the source supports this inference",
                "confidence": "low|medium|high",
            }
        ],
        "confidence_notes": ["what is missing, weak, dated, or unclear"],
    }

    return PromptPair(
        system_prompt=BASE_SYSTEM_PROMPT,
        user_prompt=f"""Company: {clean_company}

Task: Extract useful evidence from this single source.
Rules:
- Keep facts source-backed.
- Use inferences only for likely challenges or business signals.
- Ignore unrelated content.
- Keep snippets short.
- Return JSON matching this schema:
{_json_dumps(schema)}

Source:
{sources_to_prompt_json([source], max_sources=1)}""",
    )


def build_company_overview_prompt(
    company_name: str,
    evidence: Any,
) -> PromptPair:
    """Prompt for synthesizing CompanyOverview fields."""

    clean_company = _require_text(company_name, "company_name")
    schema = {
        "summary": "concise company summary based on evidence",
        "industry": "primary industry or unknown",
        "scale": "operating scale or unknown",
        "geography": ["markets, cities, countries, or regions"],
        "offerings": ["products, services, projects, or business lines"],
        "confidence_notes": ["weak or missing evidence notes"],
    }

    return PromptPair(
        system_prompt=BASE_SYSTEM_PROMPT,
        user_prompt=f"""Company: {clean_company}

Task: Synthesize a company overview from the evidence.
Rules:
- Use only source-backed facts.
- If a field is unclear, use "Unknown" or an empty list and explain in confidence_notes.
- Keep the summary to 2-4 sentences.
- Return JSON matching this schema:
{_json_dumps(schema)}

Evidence:
{evidence_to_prompt_text(evidence)}""",
    )


def build_business_information_prompt(
    company_name: str,
    evidence: Any,
) -> PromptPair:
    """Prompt for key business information synthesis."""

    clean_company = _require_text(company_name, "company_name")
    schema = {
        "major_offerings": ["source-backed offerings"],
        "recent_developments": ["recent source-backed developments"],
        "expansion_plans": ["source-backed or clearly inferred expansion signals"],
        "important_public_info": ["other useful public facts"],
        "confidence_notes": ["weak or missing evidence notes"],
    }

    return PromptPair(
        system_prompt=BASE_SYSTEM_PROMPT,
        user_prompt=f"""Company: {clean_company}

Task: Extract key business information.
Rules:
- Facts must come from evidence.
- Label expansion as a signal only when the evidence supports it.
- Prefer specific offerings, locations, launches, reports, and public announcements.
- Return JSON matching this schema:
{_json_dumps(schema)}

Evidence:
{evidence_to_prompt_text(evidence)}""",
    )


def build_challenge_reasoning_prompt(
    company_name: str,
    evidence: Any,
) -> PromptPair:
    """Prompt for identifying potential business challenges."""

    clean_company = _require_text(company_name, "company_name")
    schema = {
        "challenges": [
            {
                "title": "short challenge title",
                "description": "what the challenge is",
                "evidence": ["source-backed observations"],
                "reasoning": "why the evidence suggests this challenge",
                "impact": "likely business impact",
            }
        ],
        "confidence_notes": ["where reasoning is inferential or weak"],
    }

    return PromptPair(
        system_prompt=BASE_SYSTEM_PROMPT,
        user_prompt=f"""Company: {clean_company}

Task: Identify 3-5 potential business challenges.
Rules:
- Challenges may include inference, but reasoning must cite observed company context.
- Do not present inference as fact.
- Avoid generic challenges unless tied to the provided evidence.
- Include evidence bullets for every challenge.
- Return JSON matching this schema:
{_json_dumps(schema)}

Evidence:
{evidence_to_prompt_text(evidence)}""",
    )


def build_ai_opportunity_prompt(
    company_name: str,
    evidence: Any,
    challenges: Any,
) -> PromptPair:
    """Prompt for generating company-specific AI opportunities."""

    clean_company = _require_text(company_name, "company_name")
    schema = {
        "ai_opportunities": [
            {
                "title": "short opportunity title",
                "business_area": "business function or workflow",
                "recommendation": "specific AI recommendation",
                "why_it_fits": "link to company evidence or challenge",
                "expected_impact": "practical business impact",
                "implementation_complexity": "Low|Medium|High",
            }
        ],
        "confidence_notes": ["weak or missing evidence notes"],
    }

    return PromptPair(
        system_prompt=BASE_SYSTEM_PROMPT,
        user_prompt=f"""Company: {clean_company}

Task: Recommend 3-5 practical AI opportunities.
Rules:
- Make every recommendation specific to this company.
- Avoid generic "use AI" recommendations.
- Each opportunity must connect to evidence or a challenge.
- Explain what problem it solves, why it fits, expected impact, and complexity.
- Return JSON matching this schema:
{_json_dumps(schema)}

Evidence:
{evidence_to_prompt_text(evidence)}

Challenges:
{evidence_to_prompt_text(challenges)}""",
    )


def build_ceo_pitch_prompt(
    company_name: str,
    overview: Any,
    business_information: Any,
    challenges: Any,
    ai_opportunities: Any,
) -> PromptPair:
    """Prompt for a personalized CEO pitch."""

    clean_company = _require_text(company_name, "company_name")
    schema = {
        "ceo_pitch": "personalized pitch written for the CEO",
        "confidence_notes": ["weak or missing evidence notes"],
    }

    return PromptPair(
        system_prompt=BASE_SYSTEM_PROMPT,
        user_prompt=f"""Company: {clean_company}

Task: Write a concise personalized CEO pitch.
Rules:
- Address strategic business value, not technical hype.
- Tie the pitch to the overview, business information, challenges, and AI opportunities.
- Do not add facts that are not present in the inputs.
- Keep the pitch to 120-180 words.
- Return JSON matching this schema:
{_json_dumps(schema)}

Overview:
{evidence_to_prompt_text(overview)}

Business information:
{evidence_to_prompt_text(business_information)}

Challenges:
{evidence_to_prompt_text(challenges)}

AI opportunities:
{evidence_to_prompt_text(ai_opportunities)}""",
    )


def build_json_repair_prompt(
    raw_response: str,
    validation_error: str,
    expected_schema: dict[str, Any] | str,
) -> PromptPair:
    """Prompt for repairing invalid JSON returned by the model."""

    schema_text = (
        evidence_to_prompt_text(expected_schema)
        if isinstance(expected_schema, str)
        else _json_dumps(expected_schema)
    )

    return PromptPair(
        system_prompt="""You repair invalid JSON.
Return valid JSON only.
Do not add new facts, commentary, markdown, or explanations.""",
        user_prompt=f"""The previous response was invalid JSON or failed validation.

Validation error:
{_trim(validation_error, 4_000)}

Expected schema:
{schema_text}

Invalid response:
{_trim(raw_response, MAX_EVIDENCE_CHARS)}

Return only corrected JSON.""",
    )


__all__ = [
    "BASE_SYSTEM_PROMPT",
    "DEFAULT_MAX_SOURCES",
    "MAX_EVIDENCE_CHARS",
    "MAX_SOURCE_TEXT_CHARS",
    "PromptPair",
    "build_ai_opportunity_prompt",
    "build_business_information_prompt",
    "build_ceo_pitch_prompt",
    "build_challenge_reasoning_prompt",
    "build_company_overview_prompt",
    "build_evidence_extraction_prompt",
    "build_json_repair_prompt",
    "evidence_to_prompt_text",
    "source_to_prompt_dict",
    "sources_to_prompt_json",
]
