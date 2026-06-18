"""Structured data models for reports and sources."""

from __future__ import annotations

from typing import Annotated
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, field_validator


NonEmptyString = Annotated[str, Field(min_length=1)]


class ResearchAgentModel(BaseModel):
    """Base model with shared validation behavior."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )


class Source(ResearchAgentModel):
    """Webpage or document used as report evidence."""

    title: NonEmptyString = Field(
        ...,
        description="Human-readable source title.",
    )
    url: NonEmptyString = Field(
        ...,
        description="HTTP or HTTPS URL for the source.",
    )
    publisher: NonEmptyString | None = Field(
        default=None,
        description="Publisher, organization, or website name when known.",
    )
    published_date: NonEmptyString | None = Field(
        default=None,
        description="Publication date when available.",
    )
    extracted_text: NonEmptyString = Field(
        ...,
        description="Relevant text extracted from the source.",
    )
    relevance_reason: NonEmptyString = Field(
        ...,
        description="Why this source is useful for the company report.",
    )

    @field_validator("url")
    @classmethod
    def validate_http_url(cls, value: str) -> str:
        parsed_url = urlparse(value)
        if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
            raise ValueError("url must be a valid http or https URL.")
        return value


class CompanyOverview(ResearchAgentModel):
    """High-level description of the researched company."""

    summary: NonEmptyString = Field(
        ...,
        description="Concise, source-backed company summary.",
    )
    industry: NonEmptyString = Field(
        ...,
        description="Primary industry or sector.",
    )
    scale: NonEmptyString = Field(
        ...,
        description="Company size, footprint, or operating scale.",
    )
    geography: list[NonEmptyString] = Field(
        ...,
        min_length=1,
        description="Important markets, regions, cities, or countries.",
    )
    offerings: list[NonEmptyString] = Field(
        ...,
        min_length=1,
        description="Core products, services, or business lines.",
    )


class BusinessInformation(ResearchAgentModel):
    """Business details collected during research."""

    major_offerings: list[NonEmptyString] = Field(
        ...,
        min_length=1,
        description="Main products, services, or project categories.",
    )
    recent_developments: list[NonEmptyString] = Field(
        ...,
        description="Recent company news, launches, partnerships, or changes.",
    )
    expansion_plans: list[NonEmptyString] = Field(
        ...,
        description="Known or inferred expansion plans and growth signals.",
    )
    important_public_info: list[NonEmptyString] = Field(
        ...,
        description="Other relevant public information for recommendations.",
    )


class Challenge(ResearchAgentModel):
    """Potential business challenge with evidence and reasoning."""

    title: NonEmptyString = Field(
        ...,
        description="Short challenge title.",
    )
    description: NonEmptyString = Field(
        ...,
        description="Plain-language explanation of the challenge.",
    )
    evidence: list[NonEmptyString] = Field(
        ...,
        min_length=1,
        description="Evidence snippets or source-backed observations.",
    )
    reasoning: NonEmptyString = Field(
        ...,
        description="Why the evidence suggests this challenge may matter.",
    )
    impact: NonEmptyString = Field(
        ...,
        description="Likely operational, customer, revenue, or strategic impact.",
    )


class AIOpportunity(ResearchAgentModel):
    """Company-specific AI recommendation."""

    title: NonEmptyString = Field(
        ...,
        description="Short AI opportunity title.",
    )
    business_area: NonEmptyString = Field(
        ...,
        description="Business function or workflow affected.",
    )
    recommendation: NonEmptyString = Field(
        ...,
        description="Specific AI solution or intervention.",
    )
    why_it_fits: NonEmptyString = Field(
        ...,
        description="Why this recommendation fits the researched company.",
    )
    expected_impact: NonEmptyString = Field(
        ...,
        description="Expected practical business impact.",
    )
    implementation_complexity: NonEmptyString = Field(
        ...,
        description=(
            "Estimated implementation complexity, such as Low, Medium, or High."
        ),
    )


class CompanyReport(ResearchAgentModel):
    """Complete research and recommendation report."""

    company_name: NonEmptyString = Field(
        ...,
        description="Name of the researched company.",
    )
    overview: CompanyOverview
    business_information: BusinessInformation
    challenges: list[Challenge] = Field(
        ...,
        min_length=1,
        description="Potential business challenges identified from research.",
    )
    ai_opportunities: list[AIOpportunity] = Field(
        ...,
        min_length=1,
        description="AI recommendations tailored to the company.",
    )
    ceo_pitch: NonEmptyString = Field(
        ...,
        description="Personalized pitch written for the company's CEO.",
    )
    sources: list[Source] = Field(
        ...,
        min_length=1,
        description="Sources used to create the report.",
    )
    confidence_notes: list[NonEmptyString] = Field(
        ...,
        description="Caveats, weak-evidence notes, or validation warnings.",
    )


__all__ = [
    "AIOpportunity",
    "BusinessInformation",
    "Challenge",
    "CompanyOverview",
    "CompanyReport",
    "Source",
]
