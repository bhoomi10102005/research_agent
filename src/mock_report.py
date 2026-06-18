"""Mock report data used before the live research pipeline is connected."""

from __future__ import annotations

from urllib.parse import urljoin, urlparse

from src.models import (
    AIOpportunity,
    BusinessInformation,
    Challenge,
    CompanyOverview,
    CompanyReport,
    Source,
)


DEPTH_OPTIONS = ("Quick scan", "Standard research", "Deep dive")
DEFAULT_SOURCE_URL = "https://example.com/company-profile"


def normalize_url(value: str | None) -> str:
    """Return a source URL suitable for placeholder report validation."""

    if not value or not value.strip():
        return DEFAULT_SOURCE_URL

    clean_value = value.strip()
    if "://" not in clean_value:
        clean_value = f"https://{clean_value}"

    parsed_url = urlparse(clean_value)
    if " " in parsed_url.netloc:
        return DEFAULT_SOURCE_URL

    if parsed_url.scheme in {"http", "https"} and parsed_url.netloc:
        return clean_value

    if parsed_url.netloc:
        return f"https://{parsed_url.netloc}{parsed_url.path}"

    return DEFAULT_SOURCE_URL


def _source_url(base_url: str, path: str) -> str:
    parsed_url = urlparse(base_url)
    root_url = f"{parsed_url.scheme}://{parsed_url.netloc}/"
    return urljoin(root_url, path)


def build_mock_sources(company_name: str, website: str | None) -> list[Source]:
    """Return hardcoded source records for UI and citation testing."""

    base_url = normalize_url(website)
    return [
        Source(
            title=f"{company_name} official website",
            url=base_url,
            publisher=company_name,
            published_date=None,
            extracted_text=(
                f"Mock official profile for {company_name} describing the "
                "company, offerings, market presence, and customer channels."
            ),
            relevance_reason=(
                "Primary source for company positioning, offerings, and contact "
                "journey assumptions."
            ),
        ),
        Source(
            title=f"{company_name} project and offering pages",
            url=_source_url(base_url, "projects"),
            publisher=company_name,
            published_date=None,
            extracted_text=(
                "Mock portfolio pages indicating multiple customer-facing "
                "offerings and a need to compare projects, prices, locations, "
                "and buyer preferences."
            ),
            relevance_reason=(
                "Used to support the mock overview, major offerings, and sales "
                "workflow opportunities."
            ),
        ),
        Source(
            title=f"{company_name} news and announcements",
            url=_source_url(base_url, "news"),
            publisher=company_name,
            published_date="Mock date",
            extracted_text=(
                "Mock announcement feed used to represent launches, campaigns, "
                "partnerships, or expansion signals."
            ),
            relevance_reason=(
                "Used to demonstrate recent development and expansion-plan "
                "formatting before live search is connected."
            ),
        ),
        Source(
            title=f"{company_name} customer enquiry journey",
            url=_source_url(base_url, "contact"),
            publisher=company_name,
            published_date=None,
            extracted_text=(
                "Mock enquiry journey covering website forms, calls, walk-ins, "
                "brochure requests, and follow-up touchpoints."
            ),
            relevance_reason=(
                "Used to support mock challenges around lead qualification and "
                "customer follow-up."
            ),
        ),
        Source(
            title="Industry AI adoption benchmark",
            url="https://example.com/industry-ai-benchmark",
            publisher="Industry research placeholder",
            published_date="Mock date",
            extracted_text=(
                "Mock benchmark suggesting real estate and customer-intensive "
                "businesses can apply AI to search, service, forecasting, and "
                "document workflows."
            ),
            relevance_reason=(
                "Used to ground the mock AI opportunity structure and expected "
                "impact fields."
            ),
        ),
    ]


def build_mock_report(
    company_name: str,
    website: str | None,
    market_context: str | None,
    research_depth: str,
) -> CompanyReport:
    """Create a schema-valid placeholder report for the UI shell."""

    clean_company = company_name.strip()
    clean_context = market_context.strip() if market_context else "Real estate"
    sources = build_mock_sources(clean_company, website)

    return CompanyReport(
        company_name=clean_company,
        overview=CompanyOverview(
            summary=(
                f"{clean_company} is a mock-profiled {clean_context} company "
                "with a portfolio-led customer journey, multiple buyer touchpoints, "
                "and opportunities to improve sales, service, and planning workflows "
                "with AI. This report is hardcoded for UI validation and will be "
                "replaced by source-backed research in later steps."
            ),
            industry=clean_context,
            scale=(
                "Mock mid-to-large operating footprint with multiple active "
                "customer-facing offerings."
            ),
            geography=[
                "Primary market to be confirmed",
                "Expansion markets to be validated through live research",
            ],
            offerings=[
                "Residential or customer-facing flagship offerings",
                "Commercial, service, or portfolio extensions",
                "Digital enquiry and customer support channels",
            ],
        ),
        business_information=BusinessInformation(
            major_offerings=[
                "Flagship offerings presented through official digital channels.",
                "Location or segment-based portfolio options for different customers.",
                "Post-enquiry sales support, site visits, and documentation workflows.",
            ],
            recent_developments=[
                "Mock launch pipeline used to test recent-development formatting.",
                "Mock digital campaign activity used to test citation display.",
                "Mock partnership or channel update used to test source grouping.",
            ],
            expansion_plans=[
                "Potential expansion into additional micro-markets or customer segments.",
                "Potential improvement of digital lead capture and service automation.",
                "Potential analytics layer for demand, inventory, and campaign planning.",
            ],
            important_public_info=[
                f"Selected research depth: {research_depth}.",
                "Mock report mode is active; every claim is illustrative.",
                "The final pipeline should replace these bullets with cited evidence.",
            ],
        ),
        challenges=[
            Challenge(
                title="Lead prioritization across channels",
                description=(
                    "The company may receive enquiries from website forms, phone "
                    "calls, campaigns, walk-ins, and partner channels, making it "
                    "hard to identify high-intent customers quickly."
                ),
                evidence=[
                    "Mock source set includes multiple enquiry and portfolio touchpoints.",
                    "Mock project pages imply customers compare locations, prices, and timelines.",
                ],
                reasoning=(
                    "When lead context is spread across channels, sales teams can "
                    "spend too much time on low-fit enquiries and respond slowly "
                    "to high-value buyers."
                ),
                impact=(
                    "Lower conversion efficiency, slower follow-up, and weaker "
                    "campaign attribution."
                ),
            ),
            Challenge(
                title="Consistent customer answers",
                description=(
                    "Customers may ask repeated questions about offerings, pricing, "
                    "availability, documents, appointments, and next steps."
                ),
                evidence=[
                    "Mock customer journey includes brochure requests and follow-up touchpoints.",
                    "Mock offering pages imply repeated product and eligibility questions.",
                ],
                reasoning=(
                    "Repeated high-volume questions can overload sales and service "
                    "teams unless information is structured and easy to retrieve."
                ),
                impact=(
                    "Inconsistent answers can reduce trust and increase manual "
                    "coordination between sales, service, and operations."
                ),
            ),
            Challenge(
                title="Planning with scattered demand signals",
                description=(
                    "Campaign response, location interest, inventory movement, and "
                    "customer preferences may sit in separate tools or reports."
                ),
                evidence=[
                    "Mock report includes campaign, portfolio, and enquiry signals.",
                    "Mock expansion bullets depend on understanding demand by segment.",
                ],
                reasoning=(
                    "Disconnected demand data makes it harder to decide where to "
                    "focus campaigns, sales capacity, and future expansion."
                ),
                impact=(
                    "Planning cycles can become slower and more reactive, with less "
                    "confidence in market-level decisions."
                ),
            )
        ],
        ai_opportunities=[
            AIOpportunity(
                title="Lead scoring and next-best-action assistant",
                business_area="Sales and marketing",
                recommendation=(
                    "Use enquiry source, budget, location, and behavior data to "
                    "score leads and recommend next-best follow-up actions."
                ),
                why_it_fits=(
                    f"{clean_company} has a mock customer journey with multiple "
                    "touchpoints, so sales teams need quick prioritization and "
                    "context-aware follow-up prompts."
                ),
                expected_impact=(
                    "Faster response times, improved sales focus, and better "
                    "conversion tracking."
                ),
                implementation_complexity="Medium",
            ),
            AIOpportunity(
                title="Customer FAQ and document copilot",
                business_area="Customer experience",
                recommendation=(
                    "Create a retrieval-based assistant that answers approved "
                    "questions from brochures, offering pages, policies, and "
                    "sales enablement documents."
                ),
                why_it_fits=(
                    "The mock report includes repeated customer questions and "
                    "document-heavy follow-up workflows."
                ),
                expected_impact=(
                    "More consistent customer answers, reduced manual repetition, "
                    "and faster onboarding for sales teams."
                ),
                implementation_complexity="Medium",
            ),
            AIOpportunity(
                title="Demand and campaign intelligence dashboard",
                business_area="Strategy and operations",
                recommendation=(
                    "Combine enquiry, campaign, location, inventory, and conversion "
                    "signals into an AI-assisted dashboard for market planning."
                ),
                why_it_fits=(
                    "The mock expansion and planning challenges require a clearer "
                    "view of demand signals across customer segments."
                ),
                expected_impact=(
                    "Better campaign allocation, sharper market prioritization, "
                    "and earlier visibility into demand shifts."
                ),
                implementation_complexity="High",
            )
        ],
        ceo_pitch=(
            f"{clean_company} can begin with a focused AI pilot that improves "
            "lead prioritization and customer response quality without requiring "
            "a full platform rebuild. In the first phase, we would connect existing "
            "enquiry and content sources, launch a controlled assistant for sales "
            "teams, and measure speed-to-lead, answer consistency, and conversion "
            "movement. Once the pilot proves value, the same data foundation can "
            "support demand intelligence and expansion planning."
        ),
        sources=sources,
        confidence_notes=[
            "This is a hardcoded mock report for Step 7 UI validation.",
            "Citations point to placeholder sources and should not be treated as verified facts.",
            "Live search, extraction, and LM Studio synthesis will replace this content later.",
        ],
    )
