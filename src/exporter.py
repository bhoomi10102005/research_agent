"""Report export helpers."""

from __future__ import annotations

from html import escape
from io import BytesIO
import re

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    ListFlowable,
    ListItem,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
)

from src.models import CompanyReport


LINK_PATTERN = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
BOLD_PATTERN = re.compile(r"\*\*([^*]+)\*\*")


def _bullet_list(items: list[str]) -> str:
    return "\n".join(f"- {item}" for item in items)


def report_to_markdown(report: CompanyReport) -> str:
    """Convert a company report to Markdown for download."""

    challenge_sections = []
    for challenge in report.challenges:
        challenge_sections.append(
            "\n".join(
                [
                    f"### {challenge.title}",
                    challenge.description,
                    "",
                    "**Evidence**",
                    _bullet_list(challenge.evidence),
                    "",
                    f"**Reasoning:** {challenge.reasoning}",
                    "",
                    f"**Impact:** {challenge.impact}",
                ]
            )
        )

    opportunity_sections = []
    for opportunity in report.ai_opportunities:
        opportunity_sections.append(
            "\n".join(
                [
                    f"### {opportunity.title}",
                    f"**Business area:** {opportunity.business_area}",
                    "",
                    f"**Recommendation:** {opportunity.recommendation}",
                    "",
                    f"**Why it fits:** {opportunity.why_it_fits}",
                    "",
                    f"**Expected impact:** {opportunity.expected_impact}",
                    "",
                    f"**Implementation complexity:** {opportunity.implementation_complexity}",
                ]
            )
        )

    source_sections = []
    for index, source in enumerate(report.sources, start=1):
        metadata = [
            value
            for value in (source.publisher, source.published_date)
            if value
        ]
        metadata_text = f" ({'; '.join(metadata)})" if metadata else ""
        source_sections.append(
            "\n".join(
                [
                    f"S{index}. [{source.title}]({source.url}){metadata_text}",
                    f"   - Relevance: {source.relevance_reason}",
                ]
            )
        )

    return "\n\n".join(
        [
            f"# Company Intelligence Report: {report.company_name}",
            "## Company Overview",
            report.overview.summary,
            f"**Industry:** {report.overview.industry}",
            f"**Scale:** {report.overview.scale}",
            "**Geography**",
            _bullet_list(report.overview.geography),
            "**Offerings**",
            _bullet_list(report.overview.offerings),
            "## Key Business Information",
            "### Major Offerings",
            _bullet_list(report.business_information.major_offerings),
            "### Recent Developments",
            _bullet_list(report.business_information.recent_developments),
            "### Expansion Plans",
            _bullet_list(report.business_information.expansion_plans),
            "### Important Public Information",
            _bullet_list(report.business_information.important_public_info),
            "## Potential Business Challenges",
            "\n\n".join(challenge_sections),
            "## AI Opportunities",
            "\n\n".join(opportunity_sections),
            "## Personalized CEO Pitch",
            report.ceo_pitch,
            "## Sources",
            "\n".join(source_sections),
            "## Confidence Notes",
            _bullet_list(report.confidence_notes),
        ]
    )


def report_to_json(report: CompanyReport) -> str:
    """Convert a company report to pretty JSON for download."""

    return report.model_dump_json(indent=2)


def _pdf_styles() -> dict[str, ParagraphStyle]:
    base_styles = getSampleStyleSheet()
    return {
        "h1": ParagraphStyle(
            "ReportHeading1",
            parent=base_styles["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=18,
            leading=22,
            textColor=colors.HexColor("#111827"),
            spaceAfter=12,
        ),
        "h2": ParagraphStyle(
            "ReportHeading2",
            parent=base_styles["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=14,
            leading=18,
            textColor=colors.HexColor("#1f2937"),
            spaceBefore=12,
            spaceAfter=8,
        ),
        "h3": ParagraphStyle(
            "ReportHeading3",
            parent=base_styles["Heading3"],
            fontName="Helvetica-Bold",
            fontSize=11,
            leading=14,
            textColor=colors.HexColor("#374151"),
            spaceBefore=8,
            spaceAfter=5,
        ),
        "body": ParagraphStyle(
            "ReportBody",
            parent=base_styles["BodyText"],
            fontName="Helvetica",
            fontSize=9,
            leading=12,
            textColor=colors.HexColor("#111827"),
            spaceAfter=6,
        ),
        "bullet": ParagraphStyle(
            "ReportBullet",
            parent=base_styles["BodyText"],
            fontName="Helvetica",
            fontSize=9,
            leading=12,
            leftIndent=8,
            textColor=colors.HexColor("#111827"),
        ),
    }


def _format_inline_markdown(value: str) -> str:
    """Convert simple inline Markdown into ReportLab paragraph markup."""

    parts: list[str] = []
    current_index = 0

    for match in LINK_PATTERN.finditer(value):
        parts.append(_format_bold_text(value[current_index : match.start()]))

        label = escape(match.group(1), quote=True)
        url = escape(match.group(2), quote=True)
        parts.append(
            f'<a href="{url}"><font color="#1f5fbf">{label}</font></a>'
        )
        current_index = match.end()

    parts.append(_format_bold_text(value[current_index:]))
    return "".join(parts)


def _format_bold_text(value: str) -> str:
    escaped_value = escape(value, quote=True)
    return BOLD_PATTERN.sub(
        lambda match: f"<b>{match.group(1)}</b>",
        escaped_value,
    )


def _paragraph(value: str, style: ParagraphStyle) -> Paragraph:
    return Paragraph(_format_inline_markdown(value), style)


def _flush_bullets(
    story: list[object],
    bullet_lines: list[str],
    bullet_style: ParagraphStyle,
) -> None:
    if not bullet_lines:
        return

    story.append(
        ListFlowable(
            [
                ListItem(
                    _paragraph(line, bullet_style),
                    leftIndent=12,
                )
                for line in bullet_lines
            ],
            bulletType="bullet",
            start="circle",
            leftIndent=16,
        )
    )
    story.append(Spacer(1, 0.06 * inch))
    bullet_lines.clear()


def markdown_to_pdf(markdown_text: str, *, title: str = "Company Report") -> bytes:
    """Convert report Markdown into PDF bytes for download."""

    styles = _pdf_styles()
    story: list[object] = []
    bullet_lines: list[str] = []

    for raw_line in markdown_text.splitlines():
        line = raw_line.rstrip()
        clean_line = line.strip()

        if not clean_line:
            _flush_bullets(story, bullet_lines, styles["bullet"])
            continue

        if clean_line.startswith("- "):
            bullet_lines.append(clean_line[2:].strip())
            continue

        _flush_bullets(story, bullet_lines, styles["bullet"])

        if clean_line.startswith("### "):
            story.append(_paragraph(clean_line[4:].strip(), styles["h3"]))
        elif clean_line.startswith("## "):
            story.append(_paragraph(clean_line[3:].strip(), styles["h2"]))
        elif clean_line.startswith("# "):
            story.append(_paragraph(clean_line[2:].strip(), styles["h1"]))
        else:
            story.append(_paragraph(clean_line, styles["body"]))

    _flush_bullets(story, bullet_lines, styles["bullet"])

    buffer = BytesIO()
    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        title=title,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch,
    )
    document.build(story)
    return buffer.getvalue()


def report_to_pdf(report: CompanyReport) -> bytes:
    """Convert a company report to Markdown first, then render it as PDF."""

    return markdown_to_pdf(
        report_to_markdown(report),
        title=f"Company Intelligence Report: {report.company_name}",
    )
