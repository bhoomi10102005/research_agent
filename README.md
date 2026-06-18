# AI-Powered Research and Recommendation Agent

A Streamlit application that researches a company from public web sources, extracts source-backed evidence, and generates a structured company intelligence report with AI recommendations.

The app is designed for local execution with LM Studio. It uses search results and the user-provided company website to find source candidates, fetches readable pages, extracts relevant text, asks a local LLM to extract facts and inferences, and then synthesizes a final report.

## Contents

- [Features](#features)
- [Architecture Flow](#architecture-flow)
- [Quick Start](#quick-start)
- [Configuration](#configuration)
- [Valid Test Inputs](#valid-test-inputs)
- [Implementation Walkthrough](#implementation-walkthrough)
- [Project Structure](#project-structure)
- [Report Output](#report-output)
- [Caching](#caching)
- [Testing](#testing)
- [Troubleshooting](#troubleshooting)
- [Known Limitations](#known-limitations)

## Features

- Streamlit UI for entering a company name, website, market context, and research depth.
- Local LM Studio integration through an OpenAI-compatible API endpoint.
- Web source discovery using DuckDuckGo search via `ddgs`.
- Optional user-provided website is prioritized as the first source candidate.
- Search result ranking by source type, company match, domain quality, and relevance keywords.
- Web page fetching with browser-like request headers.
- Readable text extraction with `trafilatura`, falling back to BeautifulSoup.
- Source ranking based on text length, company relevance, official domain match, and source type.
- Evidence extraction from each selected source using the local LLM.
- Final report synthesis into a validated Pydantic schema.
- In-app citation links such as `[S1]`, `[S2]`, etc.
- Markdown, PDF, and JSON download buttons.
- File-based cache for expensive pipeline stages.

## Architecture Flow

```mermaid
flowchart TD
    A[User fills Streamlit form] --> B[Normalize company, website, and context]
    B --> C{Generated report cache hit?}
    C -->|Yes| Z[Render cached report]
    C -->|No| D[Check LM Studio /models endpoint]
    D --> E[Discover source candidates]
    E --> F[Add provided website as priority result]
    F --> G[Rank and dedupe search results]
    G --> H[Fetch candidate pages]
    H --> I[Extract readable text]
    I --> J[Rank extracted sources]
    J --> K[Extract evidence with local LLM]
    K --> L[Generate final report with local LLM]
    L --> M[Validate report with Pydantic models]
    M --> N[Write cache]
    N --> O[Render report tabs and downloads]
```

## Quick Start

Run these commands from the repository root:

```powershell
cd research_agent
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

Then open the Streamlit URL shown in the terminal, usually:

```text
http://localhost:8501
```

Before generating a report, start LM Studio, load a chat model, and enable the local server.

## Configuration

Settings are loaded from `research_agent/.env` if present, then from process environment variables. Defaults are defined in `src/config.py`.

Create `research_agent/.env`:

```env
LM_STUDIO_BASE_URL=http://localhost:1234/v1
LM_STUDIO_API_KEY=lm-studio
LLM_MODEL=meta-llama-3-8b-instruct
SEARCH_MAX_RESULTS=8
FETCH_TIMEOUT_SECONDS=15
```

Configuration details:

| Variable | Default | Purpose |
|---|---:|---|
| `LM_STUDIO_BASE_URL` | `http://localhost:1234/v1` | OpenAI-compatible LM Studio API base URL. |
| `LM_STUDIO_API_KEY` | `lm-studio` | Placeholder API key used by the OpenAI client. |
| `LLM_MODEL` | `meta-llama-3-8b-instruct` | Model ID that must appear in LM Studio's `/models` response. |
| `SEARCH_MAX_RESULTS` | `8` | Maximum ranked search candidates used by standard research. |
| `FETCH_TIMEOUT_SECONDS` | `15` | Timeout for each web fetch request. |

If LM Studio shows a different model ID, copy the exact ID into `LLM_MODEL`.

## Valid Test Inputs

Some real company websites block automated fetches. Use test companies whose websites return normal HTML to the app.

Recommended IT-sector test:

| Field | Value |
|---|---|
| Company name | `Wipro` |
| Website | `https://www.wipro.com/` |
| Industry or country | `Information technology, India` |
| Research depth | `Standard research` |

Recommended real-estate test:

| Field | Value |
|---|---|
| Company name | `Brigade Group` |
| Website | `https://www.brigadegroup.com/` |
| Industry or country | `Real estate, India` |
| Research depth | `Standard research` |

Avoid using `https://www.infosys.com/` as a crawler test target because it can return `403 Forbidden` to automated requests. The URL is valid, but it is not reliable for this app's fetch stage.

## Implementation Walkthrough

### 1. User Input and Validation

Entry point: `app.py`

The Streamlit form collects:

- Company name
- Website
- Industry or country context
- Research depth
- Bypass cache flag

The app normalizes optional text and website values before starting the live pipeline:

- Blank strings become `None`.
- Website values without a scheme get `https://` added.
- URLs are normalized by removing tracking query parameters.

### 2. Research Depth Selection

Function: `depth_config_for()` in `app.py`

Research depth controls how many candidates and sources are used:

| Depth | Search behavior | Source requirement |
|---|---|---|
| `Quick scan` | Fewer search results and pages. | Minimum 2 sources, maximum 5. |
| `Standard research` | Uses configured `SEARCH_MAX_RESULTS`. | Minimum 3 sources, maximum 8. |
| `Deep dive` | Expands search and fetch volume. | Minimum 4 sources, maximum 10. |

### 3. LM Studio Readiness Check

Modules: `src/config.py`, `src/analyzer.py`

Before searching and report generation, the app checks:

1. LM Studio is reachable at `LM_STUDIO_BASE_URL`.
2. The `/models` endpoint returns model IDs.
3. `LLM_MODEL` matches one of the loaded models.

If any check fails, the UI shows a friendly error instead of crashing.

### 4. Source Discovery

Module: `src/search.py`

The source discovery process:

1. Adds curated official URLs for known sample companies such as Brigade Group, Prestige Group, Sobha, Puravankara, and Adani Realty.
2. Builds targeted DuckDuckGo queries, for example:
   - `{company} official website about`
   - `{company} annual report investor presentation`
   - `{company} customer reviews complaints`
   - `{company} news expansion`
3. Normalizes returned URLs.
4. Removes duplicate URLs.
5. Classifies source types:
   - `official`
   - `investor`
   - `press_release`
   - `reputable_news`
   - `general`
   - `low_value`
6. Scores sources so official and relevant pages are ranked higher.
7. Inserts the user-provided website as the top-priority candidate.

### 5. Page Fetching

Module: `src/fetcher.py`

The fetcher:

- Accepts only `http` and `https` URLs.
- Uses browser-like request headers.
- Follows redirects.
- Skips failed pages silently so one bad source does not stop the entire run.
- Keeps the first `1,000,000` characters of fetched content.
- Extracts a page title from HTML when possible.

If every candidate fails, the app stops with:

```text
No candidate pages could be fetched. The sites may be blocking automated access.
```

### 6. Text Extraction

Module: `src/extractor.py`

The extractor tries two methods:

1. `trafilatura` for main-content extraction.
2. BeautifulSoup fallback after removing noisy tags such as `script`, `style`, `nav`, `footer`, `header`, `aside`, `noscript`, `svg`, and `form`.

Extracted text is:

- Whitespace-normalized.
- Required to meet a minimum useful length.
- Trimmed to `30,000` characters for LLM prompt safety.

### 7. Source Ranking

Module: `src/search.py`

Extracted pages are converted into structured `Source` objects only if they are useful enough.

Ranking considers:

- Whether the source mentions the company directly.
- Whether the URL matches the provided website domain.
- Whether the source is official, investor-related, press/news-related, or reputable news.
- Whether extracted text is substantial.
- Whether the content includes useful terms such as `about`, `projects`, `services`, `annual report`, `investor`, `press release`, `newsroom`, `customer`, `sales`, and `expansion`.
- Whether the page looks low value, such as login, signup, privacy policy, terms, or sitemap pages.

### 8. Evidence Extraction

Modules: `src/analyzer.py`, `src/prompts.py`

For each selected source, the app builds an evidence extraction prompt and asks the local LLM to return structured JSON.

The analyzer normalizes LLM output into:

- Facts
- Inferences
- Categories
- Confidence notes
- Source metadata

If the LLM returns invalid JSON, parsing and normalization helpers try to recover usable content. If no facts or inferences are found, the run stops with a readable explanation.

### 9. Final Report Generation

Modules: `src/report_writer.py`, `src/models.py`

The final synthesis step uses extracted evidence and selected sources to produce a `CompanyReport`.

The report includes:

- Company overview
- Business information
- Potential business challenges
- AI opportunities
- Personalized CEO pitch
- Sources
- Confidence notes

Pydantic models validate the final shape. If a generated section is weak or incomplete, fallback builders create source-backed content from available evidence so the final report remains structured.

### 10. UI Rendering and Downloads

Module: `app.py`

The Streamlit UI renders the report into tabs:

- Overview
- Business Information
- Challenges
- AI Opportunities
- CEO Pitch
- Sources

Citation markers such as `[S1]` are converted into clickable source links. Users can download the report as Markdown, PDF, or JSON through `src/exporter.py`. The PDF export is rendered from the same Markdown content used by the Markdown download.

## Project Structure

```text
research_agent/
|-- app.py                         # Streamlit UI and live pipeline orchestration
|-- requirements.txt               # Runtime dependencies
|-- README.md                      # Project guide
|-- src/
|   |-- analyzer.py                # LM Studio client, LLM calls, evidence extraction
|   |-- cache.py                   # File-based cache helpers
|   |-- config.py                  # Environment configuration and LM Studio status
|   |-- exporter.py                # Markdown, PDF, and JSON report export
|   |-- extractor.py               # Readable text extraction
|   |-- fetcher.py                 # HTTP fetching utilities
|   |-- mock_report.py             # Mock/demo report helpers and depth labels
|   |-- models.py                  # Pydantic report schema
|   |-- prompts.py                 # Prompt builders
|   |-- report_writer.py           # Final report synthesis and validation
|   |-- search.py                  # Source discovery, scoring, and ranking
|   |-- utils.py                   # Shared utilities
|-- tests/                         # Unit tests
|-- scripts/
|   |-- check_step19_samples.py    # Live sample-company validation script
|-- data/
|   |-- cache/                     # Cached pipeline artifacts
|   |-- reports/                   # Saved generated reports from scripts
|-- docs/                          # Placeholder project documentation
```

## Report Output

The core schema is defined in `src/models.py`.

```mermaid
classDiagram
    class CompanyReport {
        company_name
        overview
        business_information
        challenges
        ai_opportunities
        ceo_pitch
        sources
        confidence_notes
    }
    class CompanyOverview {
        summary
        industry
        scale
        geography
        offerings
    }
    class BusinessInformation {
        major_offerings
        recent_developments
        expansion_plans
        important_public_info
    }
    class Challenge {
        title
        description
        evidence
        reasoning
        impact
    }
    class AIOpportunity {
        title
        business_area
        recommendation
        why_it_fits
        expected_impact
        implementation_complexity
    }
    class Source {
        title
        url
        publisher
        published_date
        extracted_text
        relevance_reason
    }
    CompanyReport --> CompanyOverview
    CompanyReport --> BusinessInformation
    CompanyReport --> Challenge
    CompanyReport --> AIOpportunity
    CompanyReport --> Source
```

## Caching

Module: `src/cache.py`

The app writes JSON cache files under:

```text
research_agent/data/cache/
```

Cached stages:

| Stage | What is cached |
|---|---|
| `search-results` | Ranked search candidates. |
| `fetched-pages` | Raw fetched page content and metadata. |
| `extracted-text` | Clean readable page text. |
| `generated-report` | Final validated report. |

Cache keys include inputs such as company name, website, depth, model, search count, fetch timeout, and candidate URLs. Use the "Bypass cache for this run" checkbox to force a fresh search, fetch, extraction, and generation run.

## Testing

Run unit tests from inside `research_agent`:

```powershell
cd research_agent
python -m pytest
```

If `pytest` is not installed in your environment:

```powershell
pip install pytest
python -m pytest
```

Important test areas:

| Test file | Coverage |
|---|---|
| `tests/test_search.py` | URL normalization, source classification, ranking, provider result handling. |
| `tests/test_fetcher.py` | URL validation, fetch behavior, page title extraction. |
| `tests/test_extractor.py` | HTML/text extraction and cleanup. |
| `tests/test_analyzer.py` | LLM response parsing, fallback evidence extraction, normalization. |
| `tests/test_report_writer.py` | Report generation helpers, citations, fallbacks, validation. |
| `tests/test_models.py` | Pydantic schema validation. |
| `tests/test_exporter.py` | Markdown, PDF, and JSON exports. |
| `tests/test_cache.py` | Cache key and read/write behavior. |

There is also a live validation script:

```powershell
cd research_agent
python scripts\check_step19_samples.py --depth "Quick scan" --save-reports
```

This script requires LM Studio and network access. It checks sample companies and can save generated reports under `data/reports/`.

## Troubleshooting

### LM Studio is not reachable

Check that:

- LM Studio is open.
- A model is loaded.
- The local server is enabled.
- `LM_STUDIO_BASE_URL` points to the correct server, usually `http://localhost:1234/v1`.

### Configured model is not available

The `LLM_MODEL` value must exactly match an ID returned by:

```text
http://localhost:1234/v1/models
```

Update `.env` if LM Studio uses a different model ID.

### No candidate pages could be fetched

This usually means all candidate sites blocked automated access, timed out, or returned non-2xx responses.

Try:

- Use a different official website.
- Use `Wipro` or `Brigade Group` as known working test inputs.
- Increase `FETCH_TIMEOUT_SECONDS`.
- Uncheck "Bypass cache" if a previous successful run is cached.

### Search failed

DuckDuckGo or the network provider may be temporarily unavailable. If you entered a website, the app can continue with the provided website when search fails.

### Fetched pages did not contain enough readable text

Some pages are JavaScript-heavy or render content client-side. The current fetcher does not run a browser, so it only sees server-returned HTML.

## Known Limitations

- The app does not use a headless browser, so JavaScript-rendered sites may produce little readable text.
- Some companies block automated traffic with Akamai, Cloudflare, or similar systems.
- The quality of evidence extraction depends on the local LLM model and prompt-following ability.
- Search results can change over time and may include low-value pages.
- PDF content is fetched as text only when the server response is readable through `requests`; there is no dedicated PDF parser.
- The app is optimized for research assistance, not regulated financial, legal, or investment advice.

## Suggested Demo Flow

1. Start LM Studio and load the configured model.
2. Run `streamlit run app.py`.
3. Enter the Wipro test input from this README.
4. Select `Standard research`.
5. Generate the report.
6. Review the progress log:
   - LM Studio check
   - Source discovery
   - Page fetching
   - Text extraction
   - Source ranking
   - Evidence extraction
   - Final report synthesis
7. Open the Sources tab to inspect extracted text and relevance reasons.
8. Download Markdown, PDF, or JSON.
