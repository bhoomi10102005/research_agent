"""Final report synthesis from extracted evidence."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from typing import Any

from pydantic import BaseModel, ValidationError

from src.analyzer import (
    DEFAULT_LLM_TEMPERATURE,
    SupportsChatCompletions,
    call_llm_json,
)
from src.config import Settings
from src.models import (
    AIOpportunity,
    BusinessInformation,
    Challenge,
    CompanyOverview,
    CompanyReport,
    Source,
)
from src.prompts import (
    PromptPair,
    build_ai_opportunity_prompt,
    build_business_information_prompt,
    build_ceo_pitch_prompt,
    build_challenge_reasoning_prompt,
    build_company_overview_prompt,
)


REPORT_SYNTHESIS_TEMPERATURE = DEFAULT_LLM_TEMPERATURE
MAX_SOURCE_REFS_PER_ITEM = 3

ReportJsonCaller = Callable[[PromptPair], Any]


class ReportWriterError(RuntimeError):
    """Raised when the final report cannot be generated."""


class ReportSectionValidationError(ReportWriterError):
    """Raised when one generated section does not match the report schema."""


def _ensure_non_empty(value: str, field_name: str) -> str:
    clean_value = " ".join(value.split())
    if not clean_value:
        raise ValueError(f"{field_name} is required.")
    return clean_value


def _clean_text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return " ".join(value.split())
    if isinstance(value, (int, float, bool)):
        return str(value)
    return ""


def _clean_list(value: object) -> list[str]:
    if isinstance(value, (list, tuple)):
        raw_items = value
    else:
        raw_items = [value]

    clean_items: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        clean_item = _clean_text(item)
        item_key = clean_item.lower()
        if clean_item and item_key not in seen:
            clean_items.append(clean_item)
            seen.add(item_key)

    return clean_items


def _payload_dict(payload: object, section_name: str) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ReportSectionValidationError(
            f"{section_name} response must be a JSON object."
        )
    return dict(payload)


def _payload_list(payload: object, key: str, section_name: str) -> list[Any]:
    if isinstance(payload, dict):
        value = payload.get(key, [])
    else:
        value = payload

    if isinstance(value, list):
        return value

    if isinstance(value, dict):
        return [value]

    raise ReportSectionValidationError(
        f"{section_name} response must include a `{key}` list."
    )


def _filter_model_fields(
    payload: dict[str, Any],
    model_type: type[BaseModel],
) -> dict[str, Any]:
    return {
        field_name: payload[field_name]
        for field_name in model_type.model_fields
        if field_name in payload
    }


def _validate_model(
    model_type: type[BaseModel],
    payload: dict[str, Any],
    section_name: str,
) -> Any:
    try:
        return model_type.model_validate(_filter_model_fields(payload, model_type))
    except ValidationError as exc:
        raise ReportSectionValidationError(
            f"{section_name} failed schema validation: {exc}"
        ) from exc


def _call_report_llm(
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
        temperature=REPORT_SYNTHESIS_TEMPERATURE,
        validate_server=validate_server,
    )


def _generate_json(
    prompt: PromptPair,
    *,
    section_name: str,
    settings: Settings | None,
    client: SupportsChatCompletions | None,
    validate_server: bool,
    json_caller: ReportJsonCaller | None,
) -> Any:
    try:
        if json_caller is not None:
            return json_caller(prompt)
        return _call_report_llm(
            prompt,
            settings=settings,
            client=client,
            validate_server=validate_server,
        )
    except ReportWriterError:
        raise
    except Exception as exc:
        raise ReportWriterError(f"{section_name} generation failed: {exc}") from exc


def _source_reference_map(sources: list[Source]) -> dict[str, str]:
    return {source.url: f"S{index}" for index, source in enumerate(sources, start=1)}


def _unique_refs(refs: Iterable[str]) -> list[str]:
    unique: list[str] = []
    seen: set[str] = set()
    for ref in refs:
        clean_ref = _clean_text(ref).strip("[]")
        if not clean_ref or clean_ref in seen:
            continue
        unique.append(clean_ref)
        seen.add(clean_ref)
    return unique


def add_source_references_to_evidence(
    evidence: list[dict],
    sources: list[Source],
) -> list[dict]:
    """Return evidence with stable S1/S2 source references attached."""

    refs_by_url = _source_reference_map(sources)
    enriched_evidence: list[dict] = []

    for source_evidence in evidence:
        if not isinstance(source_evidence, dict):
            continue

        enriched_source = dict(source_evidence)
        source_url = _clean_text(enriched_source.get("source_url"))
        source_ref = refs_by_url.get(source_url)
        if source_ref:
            enriched_source["source_ref"] = source_ref

        facts = []
        for fact in enriched_source.get("facts", []):
            if isinstance(fact, dict):
                enriched_fact = dict(fact)
                if source_ref:
                    enriched_fact["source_ref"] = source_ref
                facts.append(enriched_fact)
        enriched_source["facts"] = facts

        inferences = []
        for inference in enriched_source.get("inferences", []):
            if isinstance(inference, dict):
                enriched_inference = dict(inference)
                if source_ref:
                    enriched_inference["source_ref"] = source_ref
                inferences.append(enriched_inference)
        enriched_source["inferences"] = inferences

        enriched_evidence.append(enriched_source)

    return enriched_evidence


def _refs_for_categories(
    evidence: list[dict],
    categories: set[str],
    fallback_refs: list[str],
) -> list[str]:
    refs: list[str] = []

    for source_evidence in evidence:
        if not isinstance(source_evidence, dict):
            continue
        source_ref = _clean_text(source_evidence.get("source_ref"))
        if not source_ref:
            continue

        for fact in source_evidence.get("facts", []):
            if not isinstance(fact, dict):
                continue
            if _clean_text(fact.get("category")) in categories:
                refs.append(source_ref)
                break

    return _unique_refs(refs) or fallback_refs[:MAX_SOURCE_REFS_PER_ITEM]


def _refs_for_challenges(evidence: list[dict], fallback_refs: list[str]) -> list[str]:
    challenge_categories = {"challenge_signal", "customer_signal", "expansion"}
    refs = _refs_for_categories(evidence, challenge_categories, [])
    if refs:
        return refs

    inferred_refs = []
    for source_evidence in evidence:
        if isinstance(source_evidence, dict) and source_evidence.get("inferences"):
            inferred_refs.append(_clean_text(source_evidence.get("source_ref")))
    return _unique_refs(inferred_refs) or fallback_refs[:MAX_SOURCE_REFS_PER_ITEM]


def _has_source_ref(text: str) -> bool:
    return bool(re.search(r"\[S\d+\]", text))


def _append_refs(text: object, refs: list[str]) -> str:
    clean_text = _clean_text(text)
    if not clean_text:
        return clean_text

    if _has_source_ref(clean_text) or clean_text.lower() in {"unknown", "n/a"}:
        return clean_text

    clean_refs = _unique_refs(refs)[:MAX_SOURCE_REFS_PER_ITEM]
    if not clean_refs:
        return clean_text

    return f"{clean_text} {' '.join(f'[{ref}]' for ref in clean_refs)}"


def _append_refs_to_list(value: object, refs: list[str]) -> list[str]:
    return [_append_refs(item, refs) for item in _clean_list(value)]


def _confidence_notes_from_payload(payload: object) -> list[str]:
    if not isinstance(payload, dict):
        return []
    return _clean_list(payload.get("confidence_notes", []))


def _confidence_notes_from_evidence(evidence: list[dict]) -> list[str]:
    notes: list[str] = []
    for source_evidence in evidence:
        if isinstance(source_evidence, dict):
            source_ref = _clean_text(source_evidence.get("source_ref"))
            for note in _clean_list(source_evidence.get("confidence_notes", [])):
                prefix = f"{source_ref}: " if source_ref else ""
                notes.append(f"{prefix}{note}")
    return notes


def _merge_confidence_notes(*note_groups: Iterable[str]) -> list[str]:
    merged: list[str] = []
    seen: set[str] = set()
    for group in note_groups:
        for note in group:
            clean_note = _clean_text(note)
            note_key = clean_note.lower()
            if clean_note and note_key not in seen:
                merged.append(clean_note)
                seen.add(note_key)
    return merged or ["Generated from source-backed evidence with no extra caveats."]


def _facts_for_categories(
    evidence: list[dict],
    categories: set[str],
    fallback_refs: list[str],
    *,
    limit: int = 5,
) -> list[str]:
    facts: list[str] = []
    seen: set[str] = set()

    for source_evidence in evidence:
        if not isinstance(source_evidence, dict):
            continue
        source_ref = _clean_text(source_evidence.get("source_ref"))
        refs = [source_ref] if source_ref else fallback_refs

        for fact in source_evidence.get("facts", []):
            if not isinstance(fact, dict):
                continue
            if _clean_text(fact.get("category")) not in categories:
                continue

            claim = _append_refs(fact.get("claim"), refs)
            claim_key = claim.lower()
            if claim and claim_key not in seen:
                facts.append(claim)
                seen.add(claim_key)
            if len(facts) >= limit:
                return facts

    return facts


def _first_non_empty(items: Iterable[str], fallback: str) -> str:
    for item in items:
        clean_item = _clean_text(item)
        if clean_item:
            return clean_item
    return fallback


def _fallback_overview(
    company_name: str,
    evidence: list[dict],
    source_refs: list[str],
) -> CompanyOverview:
    overview_facts = _facts_for_categories(
        evidence,
        {"overview", "offering", "location", "recent_development", "expansion"},
        source_refs,
        limit=3,
    )
    offering_facts = _facts_for_categories(
        evidence,
        {"offering"},
        source_refs,
        limit=4,
    )
    location_facts = _facts_for_categories(
        evidence,
        {"location"},
        source_refs,
        limit=4,
    )

    summary = _first_non_empty(
        overview_facts,
        _append_refs(
            f"{company_name} was researched from the selected public sources.",
            source_refs,
        ),
    )
    evidence_text = " ".join(overview_facts + offering_facts).lower()
    industry = "Real estate" if any(
        keyword in evidence_text
        for keyword in ("real estate", "residential", "commercial", "apartments")
    ) else _append_refs("Unknown from available public evidence", source_refs)

    return CompanyOverview(
        summary=summary,
        industry=industry,
        scale=_append_refs(
            f"Assessed from {len(source_refs)} selected public source(s).",
            source_refs,
        ),
        geography=location_facts
        or [_append_refs("Geography was not clearly identified in selected sources.", source_refs)],
        offerings=offering_facts
        or [_append_refs("Offerings were not clearly identified in selected sources.", source_refs)],
    )


def _fallback_business_information(
    evidence: list[dict],
    source_refs: list[str],
) -> BusinessInformation:
    offerings = _facts_for_categories(evidence, {"offering"}, source_refs, limit=5)
    recent = _facts_for_categories(
        evidence,
        {"recent_development"},
        source_refs,
        limit=5,
    )
    expansion = _facts_for_categories(evidence, {"expansion"}, source_refs, limit=5)
    public_info = _facts_for_categories(
        evidence,
        {"overview", "location", "customer_signal", "challenge_signal"},
        source_refs,
        limit=5,
    )

    return BusinessInformation(
        major_offerings=offerings
        or [_append_refs("Major offerings were not clearly identified in selected sources.", source_refs)],
        recent_developments=recent
        or [_append_refs("No specific recent developments were confirmed in selected sources.", source_refs)],
        expansion_plans=expansion
        or [_append_refs("No specific expansion plans were confirmed in selected sources.", source_refs)],
        important_public_info=public_info
        or [_append_refs("Selected sources provide limited public business detail.", source_refs)],
    )


def _fallback_challenges(evidence: list[dict], source_refs: list[str]) -> list[Challenge]:
    signals = _facts_for_categories(
        evidence,
        {"challenge_signal", "customer_signal", "expansion", "recent_development"},
        source_refs,
        limit=4,
    )
    evidence_items = signals or [
        _append_refs("Selected public sources provide limited operational detail.", source_refs)
    ]

    return [
        Challenge(
            title="Evidence depth and customer workflow visibility",
            description=(
                "The available public sources give limited direct evidence about "
                "internal operations and customer workflows."
            ),
            evidence=evidence_items,
            reasoning=(
                "When public evidence is thin, recommendations should start with "
                "discovery around sales, customer enquiry, project, and service data."
            ),
            impact=(
                "Weak operational visibility can make it harder to prioritize the "
                "highest-impact AI use cases without a short diagnostic phase."
            ),
        )
    ]


def _fallback_ai_opportunities(
    company_name: str,
    challenges: list[Challenge],
    source_refs: list[str],
) -> list[AIOpportunity]:
    challenge_context = challenges[0].title if challenges else "available evidence"
    return [
        AIOpportunity(
            title="Sales and enquiry intelligence pilot",
            business_area="Sales and customer engagement",
            recommendation=(
                "Start with an AI-assisted lead triage and enquiry summarization "
                "pilot using website, campaign, call-centre, and CRM data."
            ),
            why_it_fits=_append_refs(
                f"This is a practical first step for {company_name} because it can be scoped around {challenge_context}.",
                source_refs,
            ),
            expected_impact=(
                "Faster follow-up, better lead prioritization, and clearer insight "
                "into customer demand patterns."
            ),
            implementation_complexity="Medium",
        )
    ]


def _fallback_ceo_pitch(
    company_name: str,
    overview: CompanyOverview,
    challenges: list[Challenge],
    ai_opportunities: list[AIOpportunity],
) -> str:
    challenge_title = challenges[0].title if challenges else "the current business context"
    opportunity_title = (
        ai_opportunities[0].title if ai_opportunities else "a focused AI pilot"
    )
    return (
        f"{company_name} can start with a focused, low-risk AI initiative tied to "
        f"the evidence reviewed: {overview.summary} The immediate opportunity is "
        f"{opportunity_title}, aimed at improving sales and customer engagement "
        f"while learning from real operating data. Because {challenge_title.lower()} "
        "is visible from the current analysis, the best next step is a short "
        "diagnostic followed by a pilot with clear measures for response speed, "
        "lead quality, and customer experience."
    )


def _overview_with_refs(
    payload: dict[str, Any],
    evidence: list[dict],
    fallback_refs: list[str],
) -> CompanyOverview:
    overview_refs = _refs_for_categories(
        evidence,
        {"overview", "offering", "location", "recent_development", "expansion"},
        fallback_refs,
    )
    offering_refs = _refs_for_categories(evidence, {"offering"}, overview_refs)
    location_refs = _refs_for_categories(evidence, {"location"}, overview_refs)

    normalized_payload = {
        "summary": _append_refs(payload.get("summary"), overview_refs),
        "industry": _append_refs(payload.get("industry"), overview_refs),
        "scale": _append_refs(payload.get("scale"), overview_refs),
        "geography": _append_refs_to_list(payload.get("geography", []), location_refs),
        "offerings": _append_refs_to_list(payload.get("offerings", []), offering_refs),
    }
    return _validate_model(CompanyOverview, normalized_payload, "Company overview")


def _business_information_with_refs(
    payload: dict[str, Any],
    evidence: list[dict],
    fallback_refs: list[str],
) -> BusinessInformation:
    offering_refs = _refs_for_categories(evidence, {"offering"}, fallback_refs)
    recent_refs = _refs_for_categories(
        evidence,
        {"recent_development"},
        fallback_refs,
    )
    expansion_refs = _refs_for_categories(evidence, {"expansion"}, fallback_refs)
    public_info_refs = _refs_for_categories(
        evidence,
        {"overview", "location", "customer_signal", "challenge_signal"},
        fallback_refs,
    )

    normalized_payload = {
        "major_offerings": _append_refs_to_list(
            payload.get("major_offerings", []),
            offering_refs,
        ),
        "recent_developments": _append_refs_to_list(
            payload.get("recent_developments", []),
            recent_refs,
        ),
        "expansion_plans": _append_refs_to_list(
            payload.get("expansion_plans", []),
            expansion_refs,
        ),
        "important_public_info": _append_refs_to_list(
            payload.get("important_public_info", []),
            public_info_refs,
        ),
    }
    return _validate_model(
        BusinessInformation,
        normalized_payload,
        "Business information",
    )


def _challenges_with_refs(
    payload: object,
    evidence: list[dict],
    fallback_refs: list[str],
) -> list[Challenge]:
    challenge_refs = _refs_for_challenges(evidence, fallback_refs)
    challenges = []

    for item in _payload_list(payload, "challenges", "Challenges"):
        if not isinstance(item, dict):
            continue
        normalized_item = {
            "title": _clean_text(item.get("title")),
            "description": _clean_text(item.get("description")),
            "evidence": _append_refs_to_list(item.get("evidence", []), challenge_refs),
            "reasoning": _clean_text(item.get("reasoning")),
            "impact": _clean_text(item.get("impact")),
        }
        challenges.append(_validate_model(Challenge, normalized_item, "Challenge"))

    if not challenges:
        raise ReportSectionValidationError(
            "Challenges failed schema validation: at least one challenge is required."
        )

    return challenges


def _ai_opportunities_with_refs(
    payload: object,
    evidence: list[dict],
    fallback_refs: list[str],
) -> list[AIOpportunity]:
    opportunity_refs = _refs_for_challenges(evidence, fallback_refs)
    opportunities = []

    for item in _payload_list(payload, "ai_opportunities", "AI opportunities"):
        if not isinstance(item, dict):
            continue
        normalized_item = {
            "title": _clean_text(item.get("title")),
            "business_area": _clean_text(item.get("business_area")),
            "recommendation": _clean_text(item.get("recommendation")),
            "why_it_fits": _append_refs(item.get("why_it_fits"), opportunity_refs),
            "expected_impact": _clean_text(item.get("expected_impact")),
            "implementation_complexity": _clean_text(
                item.get("implementation_complexity")
            ),
        }
        opportunities.append(
            _validate_model(AIOpportunity, normalized_item, "AI opportunity")
        )

    if not opportunities:
        raise ReportSectionValidationError(
            "AI opportunities failed schema validation: at least one opportunity is required."
        )

    return opportunities


def _ceo_pitch_from_payload(payload: object) -> str:
    if isinstance(payload, dict):
        return _clean_text(payload.get("ceo_pitch"))
    return _clean_text(payload)


def generate_company_report(
    company_name: str,
    evidence: list[dict],
    sources: list[Source],
    *,
    settings: Settings | None = None,
    client: SupportsChatCompletions | None = None,
    validate_server: bool = True,
    json_caller: ReportJsonCaller | None = None,
) -> CompanyReport:
    """Generate and validate a complete company report from extracted evidence."""

    clean_company = _ensure_non_empty(company_name, "company_name")
    if not sources:
        raise ValueError("sources must include at least one source.")

    source_refs = _unique_refs(_source_reference_map(sources).values())
    referenced_evidence = add_source_references_to_evidence(evidence, sources)
    fallback_notes: list[str] = []

    overview_prompt = build_company_overview_prompt(clean_company, referenced_evidence)
    try:
        overview_payload = _payload_dict(
            _generate_json(
                overview_prompt,
                section_name="Company overview",
                settings=settings,
                client=client,
                validate_server=validate_server,
                json_caller=json_caller,
            ),
            "Company overview",
        )
        overview = _overview_with_refs(overview_payload, referenced_evidence, source_refs)
    except ReportWriterError as exc:
        overview_payload = {}
        overview = _fallback_overview(clean_company, referenced_evidence, source_refs)
        fallback_notes.append(f"Company overview used fallback synthesis: {exc}")

    business_prompt = build_business_information_prompt(
        clean_company,
        referenced_evidence,
    )
    try:
        business_payload = _payload_dict(
            _generate_json(
                business_prompt,
                section_name="Business information",
                settings=settings,
                client=client,
                validate_server=validate_server,
                json_caller=json_caller,
            ),
            "Business information",
        )
        business_information = _business_information_with_refs(
            business_payload,
            referenced_evidence,
            source_refs,
        )
    except ReportWriterError as exc:
        business_payload = {}
        business_information = _fallback_business_information(
            referenced_evidence,
            source_refs,
        )
        fallback_notes.append(f"Business information used fallback synthesis: {exc}")

    challenge_prompt = build_challenge_reasoning_prompt(
        clean_company,
        referenced_evidence,
    )
    try:
        challenge_payload = _generate_json(
            challenge_prompt,
            section_name="Challenges",
            settings=settings,
            client=client,
            validate_server=validate_server,
            json_caller=json_caller,
        )
        challenges = _challenges_with_refs(
            challenge_payload,
            referenced_evidence,
            source_refs,
        )
    except ReportWriterError as exc:
        challenge_payload = {}
        challenges = _fallback_challenges(referenced_evidence, source_refs)
        fallback_notes.append(f"Challenges used fallback synthesis: {exc}")

    ai_prompt = build_ai_opportunity_prompt(
        clean_company,
        referenced_evidence,
        [challenge.model_dump() for challenge in challenges],
    )
    try:
        ai_payload = _generate_json(
            ai_prompt,
            section_name="AI opportunities",
            settings=settings,
            client=client,
            validate_server=validate_server,
            json_caller=json_caller,
        )
        ai_opportunities = _ai_opportunities_with_refs(
            ai_payload,
            referenced_evidence,
            source_refs,
        )
    except ReportWriterError as exc:
        ai_payload = {}
        ai_opportunities = _fallback_ai_opportunities(
            clean_company,
            challenges,
            source_refs,
        )
        fallback_notes.append(f"AI opportunities used fallback synthesis: {exc}")

    pitch_prompt = build_ceo_pitch_prompt(
        clean_company,
        overview.model_dump(),
        business_information.model_dump(),
        [challenge.model_dump() for challenge in challenges],
        [opportunity.model_dump() for opportunity in ai_opportunities],
    )
    try:
        pitch_payload = _generate_json(
            pitch_prompt,
            section_name="CEO pitch",
            settings=settings,
            client=client,
            validate_server=validate_server,
            json_caller=json_caller,
        )
        ceo_pitch = _ceo_pitch_from_payload(pitch_payload)
        if not ceo_pitch:
            raise ReportSectionValidationError("CEO pitch was empty.")
    except ReportWriterError as exc:
        pitch_payload = {}
        ceo_pitch = _fallback_ceo_pitch(
            clean_company,
            overview,
            challenges,
            ai_opportunities,
        )
        fallback_notes.append(f"CEO pitch used fallback synthesis: {exc}")

    confidence_notes = _merge_confidence_notes(
        _confidence_notes_from_evidence(referenced_evidence),
        _confidence_notes_from_payload(overview_payload),
        _confidence_notes_from_payload(business_payload),
        _confidence_notes_from_payload(challenge_payload),
        _confidence_notes_from_payload(ai_payload),
        _confidence_notes_from_payload(pitch_payload),
        fallback_notes,
    )

    try:
        return CompanyReport(
            company_name=clean_company,
            overview=overview,
            business_information=business_information,
            challenges=challenges,
            ai_opportunities=ai_opportunities,
            ceo_pitch=ceo_pitch,
            sources=sources,
            confidence_notes=confidence_notes,
        )
    except ValidationError as exc:
        raise ReportSectionValidationError(
            f"Company report failed schema validation: {exc}"
        ) from exc


__all__ = [
    "REPORT_SYNTHESIS_TEMPERATURE",
    "ReportJsonCaller",
    "ReportSectionValidationError",
    "ReportWriterError",
    "add_source_references_to_evidence",
    "generate_company_report",
]
