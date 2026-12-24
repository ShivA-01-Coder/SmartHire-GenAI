"""Resume Builder Engine for SmartHire GenAI (43 Templates).

Supports:
- Loading the sanitized 43-template catalog (`data_seed/resume_templates/catalog.json`)
- One-click prefill from an analyzed `ResumeProfile`
- Live HTML preview matching each template's layout, palette & section order
- Crisp selectable-text PDF generation (`reportlab`) with clickable LinkedIn/GitHub links
- Editable DOCX generation (`python-docx`), using sanitized source `.docx` if present
- Optional Gemini AI summary polish protected by Module 5 guardrails
"""

from __future__ import annotations

import html
import io
import json
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

from backend.config import BASE_DIR
from backend.llm import extract_response_text, get_llm
from backend.parsing.resume_parser import ResumeProfile
from backend.safety.guardrails import check_input_safety

CATALOG_JSON = BASE_DIR / "data_seed" / "resume_templates" / "catalog.json"


class TemplateMeta(BaseModel):
    template_id: str
    name: str
    category: str = "ATS Minimal"
    layout: str = "ats_single"
    primary_color: str = "#1E293B"
    accent_color: str = "#334155"
    font_family: str = "Helvetica"
    source_format: str = "generated"
    sanitized_docx: str = ""
    required_fields: list[str] = Field(default_factory=list)
    optional_fields: list[str] = Field(default_factory=list)
    preview_image: str = ""
    description: str = ""


def load_template_catalog() -> list[TemplateMeta]:
    if not CATALOG_JSON.exists():
        return []
    raw = json.loads(CATALOG_JSON.read_text(encoding="utf-8"))
    return [TemplateMeta.model_validate(item) for item in raw]


def default_form_data() -> dict:
    return {
        "first_name": "",
        "last_name": "",
        "target_role": "",
        "email": "",
        "phone": "",
        "location": "",
        "linkedin": "",
        "github": "",
        "portfolio": "",
        "summary": "",
        "skills": "",
        "education_text": "",
        "experience_text": "",
        "projects_text": "",
        "certifications_text": "",
        "achievements_text": "",
        "languages_text": "",
    }


def prefill_from_profile(profile: ResumeProfile) -> dict:
    """Map an analyzed `ResumeProfile` cleanly into builder form fields."""
    data = default_form_data()
    full = (profile.name or "").strip()
    parts = full.split()
    if parts:
        data["first_name"] = parts[0]
        data["last_name"] = " ".join(parts[1:]) if len(parts) > 1 else ""
    data["target_role"] = profile.target_role or ""
    data["email"] = profile.email or ""
    data["phone"] = profile.phone or ""
    data["location"] = profile.location or ""
    data["summary"] = profile.summary or ""
    data["skills"] = ", ".join(profile.skills)

    edu_lines: list[str] = []
    for e in profile.education:
        header = " | ".join(x for x in [e.degree, e.institution, e.year, e.score] if x)
        if header:
            edu_lines.append(header)
    data["education_text"] = "\n".join(edu_lines)

    exp_blocks: list[str] = []
    for ex in profile.experience:
        header = " | ".join(x for x in [ex.role, ex.company, ex.duration] if x)
        lines = [header] if header else []
        for h in ex.highlights:
            lines.append(f"- {h}")
        if lines:
            exp_blocks.append("\n".join(lines))
    data["experience_text"] = "\n\n".join(exp_blocks)

    proj_blocks: list[str] = []
    for pr in profile.projects:
        header = f"{pr.name} ({', '.join(pr.tech_stack)})" if pr.tech_stack else pr.name
        lines = [header] if header else []
        for h in pr.highlights:
            lines.append(f"- {h}")
        if lines:
            proj_blocks.append("\n".join(lines))
    data["projects_text"] = "\n\n".join(proj_blocks)

    data["certifications_text"] = "\n".join(profile.certifications)
    return data


def _full_name(data: dict) -> str:
    return f"{data.get('first_name', '').strip()} {data.get('last_name', '').strip()}".strip() or "Your Name"


def _split_lines(text: str) -> list[str]:
    return [line.strip() for line in (text or "").splitlines() if line.strip()]


def _split_skills(text: str) -> list[str]:
    return [s.strip() for s in (text or "").split(",") if s.strip()]


def _esc(val: str) -> str:
    return html.escape((val or "").strip())


def _safe_url(url: str) -> str:
    u = (url or "").strip()
    if not u:
        return ""
    if u.startswith(("http://", "https://")):
        return u
    return f"https://{u}"


def _contact_items(data: dict) -> list[tuple[str, str]]:
    """Return list of `(display_text, optional_href)` contact entries."""
    items: list[tuple[str, str]] = []
    if data.get("email", "").strip():
        em = data["email"].strip()
        items.append((em, f"mailto:{em}"))
    if data.get("phone", "").strip():
        items.append((data["phone"].strip(), ""))
    if data.get("location", "").strip():
        items.append((data["location"].strip(), ""))
    if data.get("linkedin", "").strip():
        items.append(("LinkedIn", _safe_url(data["linkedin"])))
    if data.get("github", "").strip():
        items.append(("GitHub", _safe_url(data["github"])))
    if data.get("portfolio", "").strip():
        items.append(("Portfolio", _safe_url(data["portfolio"])))
    return items


def _html_section_block(title: str, lines: list[str], accent: str) -> str:
    if not lines:
        return ""
    body_parts: list[str] = []
    for line in lines:
        if line.startswith(("-", "•", "*")):
            body_parts.append(
                f'<div style="font-size:0.84rem; color:#334155; padding-left:12px; margin:2px 0;">• {_esc(line.lstrip("-•* "))}</div>'
            )
        else:
            body_parts.append(
                f'<div style="font-size:0.86rem; color:#0F172A; font-weight:600; margin-top:6px;">{_esc(line)}</div>'
            )
    return (
        f'<div style="margin-top:12px;">'
        f'<div style="font-size:0.78rem; font-weight:800; letter-spacing:0.06em; text-transform:uppercase; '
        f'color:{accent}; border-bottom:1.5px solid {accent}; padding-bottom:2px; margin-bottom:5px;">{_esc(title)}</div>'
        + "".join(body_parts)
        + "</div>"
    )


def render_resume_html_preview(meta: TemplateMeta, data: dict) -> str:
    """Render a faithful HTML live preview matching the chosen template layout & palette."""
    name = _esc(_full_name(data))
    role = _esc(data.get("target_role", ""))
    primary = meta.primary_color
    accent = meta.accent_color
    font_css = (
        "Georgia, 'Times New Roman', serif"
        if meta.font_family == "Times-Roman"
        else ("'Courier New', monospace" if meta.font_family == "Courier" else "'Segoe UI', system-ui, sans-serif")
    )

    contacts_html = " · ".join(
        f'<a href="{_esc(href)}" style="color:inherit; text-decoration:underline;">{_esc(lbl)}</a>' if href else _esc(lbl)
        for lbl, href in _contact_items(data)
    )

    summary_lines = [data["summary"].strip()] if data.get("summary", "").strip() else []
    skills_list = _split_skills(data.get("skills", ""))
    skills_html = (
        '<div style="display:flex; flex-wrap:wrap; gap:5px; margin-top:5px;">'
        + "".join(
            f'<span style="font-size:0.76rem; padding:2px 8px; border-radius:999px; background:#F1F5F9; '
            f'border:1px solid #CBD5E1; color:#0F172A;">{_esc(s)}</span>'
            for s in skills_list
        )
        + "</div>"
        if skills_list
        else ""
    )

    main_sections = "".join(
        [
            _html_section_block("Summary", summary_lines, accent) if summary_lines else "",
            _html_section_block("Experience", _split_lines(data.get("experience_text", "")), accent),
            _html_section_block("Projects", _split_lines(data.get("projects_text", "")), accent),
            _html_section_block("Education", _split_lines(data.get("education_text", "")), accent),
        ]
    )
    extra_sections = ""
    if "certifications" in meta.optional_fields:
        extra_sections += _html_section_block("Certifications", _split_lines(data.get("certifications_text", "")), accent)
    if "achievements" in meta.optional_fields:
        extra_sections += _html_section_block("Achievements", _split_lines(data.get("achievements_text", "")), accent)
    if "languages" in meta.optional_fields:
        extra_sections += _html_section_block("Languages", _split_lines(data.get("languages_text", "")), accent)

    skills_section = (
        f'<div style="margin-top:12px;">'
        f'<div style="font-size:0.78rem; font-weight:800; letter-spacing:0.06em; text-transform:uppercase; '
        f'color:{accent}; border-bottom:1.5px solid {accent}; padding-bottom:2px; margin-bottom:4px;">Skills</div>'
        f"{skills_html}</div>"
        if skills_html
        else ""
    )

    shell_style = (
        f"background:#FFFFFF; border:1px solid #CBD5E1; border-radius:10px; overflow:hidden; "
        f"font-family:{font_css}; box-shadow:0 4px 16px rgba(15,23,42,0.06); color:#0F172A;"
    )

    if meta.layout == "modern_banner":
        return (
            f'<div style="{shell_style}">'
            f'<div style="background:{primary}; color:#FFFFFF; padding:20px 24px; border-bottom:4px solid {accent};">'
            f'<div style="font-size:1.5rem; font-weight:800; line-height:1.15;">{name}</div>'
            + (f'<div style="font-size:0.92rem; color:#E2E8F0; margin-top:3px;">{role}</div>' if role else "")
            + (f'<div style="font-size:0.76rem; color:#CBD5E1; margin-top:7px;">{contacts_html}</div>' if contacts_html else "")
            + f'</div><div style="padding:14px 24px 22px 24px;">{main_sections}{skills_section}{extra_sections}</div></div>'
        )

    if meta.layout == "two_col_left":
        rail_skills = "".join(
            f'<div style="font-size:0.78rem; color:#E2E8F0; margin:3px 0;">• {_esc(s)}</div>' for s in skills_list
        )
        rail_contacts = "".join(
            f'<div style="font-size:0.75rem; color:#E2E8F0; margin:4px 0; word-break:break-word;">'
            + (f'<a href="{_esc(href)}" style="color:#FFFFFF;">{_esc(lbl)}</a>' if href else _esc(lbl))
            + "</div>"
            for lbl, href in _contact_items(data)
        )
        return (
            f'<div style="{shell_style} display:flex; flex-wrap:wrap;">'
            f'<div style="flex:0 0 32%; min-width:170px; background:{primary}; color:#FFFFFF; padding:20px 16px;">'
            f'<div style="font-size:1.22rem; font-weight:800; line-height:1.2;">{name}</div>'
            + (f'<div style="font-size:0.82rem; color:#CBD5E1; margin-top:4px;">{role}</div>' if role else "")
            + f'<div style="margin-top:14px; font-size:0.72rem; letter-spacing:0.06em; text-transform:uppercase; color:#94A3B8; font-weight:700;">Contact</div>{rail_contacts}'
            + (f'<div style="margin-top:14px; font-size:0.72rem; letter-spacing:0.06em; text-transform:uppercase; color:#94A3B8; font-weight:700;">Skills</div>{rail_skills}' if rail_skills else "")
            + f'</div><div style="flex:1 1 60%; min-width:220px; padding:16px 22px 22px 22px;">{main_sections}{extra_sections}</div></div>'
        )

    if meta.layout == "two_col_right":
        side_contacts = "".join(
            f'<div style="font-size:0.76rem; color:#334155; margin:4px 0;">'
            + (f'<a href="{_esc(href)}" style="color:{primary};">{_esc(lbl)}</a>' if href else _esc(lbl))
            + "</div>"
            for lbl, href in _contact_items(data)
        )
        return (
            f'<div style="{shell_style} display:flex; flex-wrap:wrap;">'
            f'<div style="flex:1 1 62%; min-width:220px; padding:18px 22px;">'
            f'<div style="font-size:1.45rem; font-weight:800; color:{primary};">{name}</div>'
            + (f'<div style="font-size:0.9rem; color:{accent}; font-weight:600; margin-bottom:6px;">{role}</div>' if role else "")
            + f"{main_sections}</div>"
            f'<div style="flex:0 0 32%; min-width:170px; background:#F8FAFC; border-left:2px solid {accent}; padding:18px 16px;">'
            f'<div style="font-size:0.75rem; font-weight:800; text-transform:uppercase; color:{primary}; margin-bottom:5px;">Contact</div>{side_contacts}'
            + f"{skills_section}{extra_sections}</div></div>"
        )

    if meta.layout == "executive_split":
        return (
            f'<div style="{shell_style} border-top:5px solid {primary}; padding:20px 24px;">'
            f'<div style="display:flex; justify-content:space-between; flex-wrap:wrap; gap:10px; border-bottom:2px solid {primary}; padding-bottom:10px;">'
            f'<div><div style="font-size:1.5rem; font-weight:800; color:{primary};">{name}</div>'
            + (f'<div style="font-size:0.92rem; color:{accent}; font-weight:600;">{role}</div>' if role else "")
            + f'</div><div style="text-align:right; font-size:0.76rem; color:#475569;">{contacts_html}</div></div>'
            f"{main_sections}{skills_section}{extra_sections}</div>"
        )

    # ats_single (default clean centered ATS header)
    return (
        f'<div style="{shell_style} padding:22px 26px;">'
        f'<div style="text-align:center; border-bottom:1.5px solid {primary}; padding-bottom:10px;">'
        f'<div style="font-size:1.52rem; font-weight:800; color:{primary};">{name}</div>'
        + (f'<div style="font-size:0.9rem; color:{accent}; font-weight:600; margin-top:2px;">{role}</div>' if role else "")
        + (f'<div style="font-size:0.76rem; color:#475569; margin-top:5px;">{contacts_html}</div>' if contacts_html else "")
        + f"</div>{main_sections}{skills_section}{extra_sections}</div>"
    )


def build_resume_pdf(meta: TemplateMeta, data: dict) -> bytes:
    """Build a crisp, selectable-text A4/Letter PDF matching the chosen template."""
    from reportlab.lib.colors import HexColor, white
    from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.platypus import (
        HRFlowable,
        Paragraph,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )

    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=letter,
        leftMargin=0.5 * inch,
        rightMargin=0.5 * inch,
        topMargin=0.45 * inch,
        bottomMargin=0.45 * inch,
    )

    primary = HexColor(meta.primary_color)
    accent = HexColor(meta.accent_color)
    base_font = meta.font_family if meta.font_family in {"Helvetica", "Times-Roman", "Courier"} else "Helvetica"
    bold_font = (
        "Times-Bold"
        if base_font == "Times-Roman"
        else ("Courier-Bold" if base_font == "Courier" else "Helvetica-Bold")
    )

    name = _full_name(data)
    role = (data.get("target_role") or "").strip()
    contacts = _contact_items(data)
    contact_markup = "  |  ".join(
        f'<a href="{html.escape(href)}" color="blue">{html.escape(lbl)}</a>' if href else html.escape(lbl)
        for lbl, href in contacts
    )
    contact_markup_light = "  |  ".join(
        f'<a href="{html.escape(href)}" color="#E0F2FE">{html.escape(lbl)}</a>' if href else html.escape(lbl)
        for lbl, href in contacts
    )

    h_style = ParagraphStyle(
        "SecH", fontName=bold_font, fontSize=10, textColor=accent, spaceBefore=9, spaceAfter=3
    )
    item_style = ParagraphStyle(
        "Item", fontName=bold_font, fontSize=9.3, textColor=HexColor("#0F172A"), leading=12.5, spaceBefore=3
    )
    body_style = ParagraphStyle(
        "Body", fontName=base_font, fontSize=9.0, textColor=HexColor("#334155"), leading=12.5, spaceAfter=1.5
    )

    def add_section(story: list, title: str, lines: list[str], width_rule: bool = True) -> None:
        if not lines:
            return
        story.append(Paragraph(title.upper(), h_style))
        if width_rule:
            story.append(HRFlowable(width="100%", thickness=0.9, color=accent, spaceAfter=4))
        for ln in lines:
            if ln.startswith(("-", "•", "*")):
                story.append(Paragraph(f"• {html.escape(ln.lstrip('-•* '))}", body_style))
            else:
                story.append(Paragraph(html.escape(ln), item_style))

    main_blocks: list = []
    if (data.get("summary") or "").strip():
        add_section(main_blocks, "Summary", [data["summary"].strip()])
    add_section(main_blocks, "Experience", _split_lines(data.get("experience_text", "")))
    add_section(main_blocks, "Projects", _split_lines(data.get("projects_text", "")))
    add_section(main_blocks, "Education", _split_lines(data.get("education_text", "")))

    skills_list = _split_skills(data.get("skills", ""))
    skills_line = [", ".join(skills_list)] if skills_list else []

    extras: list[tuple[str, list[str]]] = []
    if "certifications" in meta.optional_fields:
        extras.append(("Certifications", _split_lines(data.get("certifications_text", ""))))
    if "achievements" in meta.optional_fields:
        extras.append(("Achievements", _split_lines(data.get("achievements_text", ""))))
    if "languages" in meta.optional_fields:
        extras.append(("Languages", _split_lines(data.get("languages_text", ""))))

    story: list = []
    content_w = letter[0] - inch

    if meta.layout == "modern_banner":
        banner_name = ParagraphStyle("BN", fontName=bold_font, fontSize=18, textColor=white, leading=21)
        banner_role = ParagraphStyle("BR", fontName=base_font, fontSize=10.5, textColor=HexColor("#E2E8F0"), leading=14)
        banner_cnt = ParagraphStyle("BC", fontName=base_font, fontSize=8.2, textColor=HexColor("#CBD5E1"), leading=11)
        cell = [Paragraph(html.escape(name), banner_name)]
        if role:
            cell.append(Paragraph(html.escape(role), banner_role))
        if contact_markup_light:
            cell.append(Spacer(1, 3))
            cell.append(Paragraph(contact_markup_light, banner_cnt))
        banner = Table([[cell]], colWidths=[content_w])
        banner.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), primary),
                    ("LINEBELOW", (0, 0), (-1, -1), 3, accent),
                    ("LEFTPADDING", (0, 0), (-1, -1), 16),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 16),
                    ("TOPPADDING", (0, 0), (-1, -1), 14),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 13),
                ]
            )
        )
        story.append(banner)
        story.append(Spacer(1, 6))
        story.extend(main_blocks)
        add_section(story, "Skills", skills_line)
        for t, ls in extras:
            add_section(story, t, ls)

    elif meta.layout in {"two_col_left", "two_col_right"}:
        side_w = content_w * 0.32
        main_w = content_w - side_w
        is_left = meta.layout == "two_col_left"

        side_txt_color = white if is_left else HexColor("#0F172A")
        side_sub_color = HexColor("#CBD5E1") if is_left else HexColor("#334155")
        side_h = ParagraphStyle("SH", fontName=bold_font, fontSize=9, textColor=HexColor("#BAE6FD") if is_left else primary, spaceBefore=10, spaceAfter=3)
        side_b = ParagraphStyle("SB", fontName=base_font, fontSize=8.3, textColor=side_sub_color, leading=11.5, spaceAfter=2)
        side_name = ParagraphStyle("SN", fontName=bold_font, fontSize=14, textColor=side_txt_color, leading=17)
        side_role = ParagraphStyle("SR", fontName=base_font, fontSize=9, textColor=side_sub_color, leading=12)

        rail: list = []
        if is_left:
            rail.append(Paragraph(html.escape(name), side_name))
            if role:
                rail.append(Paragraph(html.escape(role), side_role))
        rail.append(Paragraph("CONTACT", side_h))
        for lbl, href in contacts:
            if href:
                c_col = "#E0F2FE" if is_left else "#1D4ED8"
                rail.append(Paragraph(f'<a href="{html.escape(href)}" color="{c_col}">{html.escape(lbl)}</a>', side_b))
            else:
                rail.append(Paragraph(html.escape(lbl), side_b))
        if skills_list:
            rail.append(Paragraph("SKILLS", side_h))
            for s in skills_list:
                rail.append(Paragraph(f"• {html.escape(s)}", side_b))
        for t, ls in extras:
            if ls:
                rail.append(Paragraph(t.upper(), side_h))
                for ln in ls:
                    rail.append(Paragraph(html.escape(ln), side_b))

        main_col: list = []
        if not is_left:
            mn = ParagraphStyle("MN", fontName=bold_font, fontSize=17, textColor=primary, leading=20)
            mr = ParagraphStyle("MR", fontName=base_font, fontSize=10, textColor=accent, leading=13, spaceAfter=6)
            main_col.append(Paragraph(html.escape(name), mn))
            if role:
                main_col.append(Paragraph(html.escape(role), mr))
        main_col.extend(main_blocks)

        data_row = [[rail, main_col]] if is_left else [[main_col, rail]]
        widths = [side_w, main_w] if is_left else [main_w, side_w]
        tbl = Table(data_row, colWidths=widths)
        tbl_styles = [
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 12),
            ("RIGHTPADDING", (0, 0), (-1, -1), 12),
            ("TOPPADDING", (0, 0), (-1, -1), 12),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 12),
        ]
        if is_left:
            tbl_styles.append(("BACKGROUND", (0, 0), (0, 0), primary))
        else:
            tbl_styles.append(("BACKGROUND", (1, 0), (1, 0), HexColor("#F8FAFC")))
            tbl_styles.append(("LINEBEFORE", (1, 0), (1, 0), 1.5, accent))
        tbl.setStyle(TableStyle(tbl_styles))
        story.append(tbl)

    elif meta.layout == "executive_split":
        l_name = ParagraphStyle("LN", fontName=bold_font, fontSize=17, textColor=primary, alignment=TA_LEFT, leading=20)
        l_role = ParagraphStyle("LR", fontName=base_font, fontSize=10, textColor=accent, alignment=TA_LEFT, leading=13)
        r_cnt = ParagraphStyle("RC", fontName=base_font, fontSize=8.3, textColor=HexColor("#475569"), alignment=TA_RIGHT, leading=11.5)
        left_cell = [Paragraph(html.escape(name), l_name)]
        if role:
            left_cell.append(Paragraph(html.escape(role), l_role))
        right_cell = [Paragraph(contact_markup, r_cnt)] if contact_markup else []
        hdr = Table([[left_cell, right_cell]], colWidths=[content_w * 0.56, content_w * 0.44])
        hdr.setStyle(
            TableStyle(
                [
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("LINEABOVE", (0, 0), (-1, -1), 3, primary),
                    ("LINEBELOW", (0, 0), (-1, -1), 1.2, primary),
                    ("TOPPADDING", (0, 0), (-1, -1), 8),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                ]
            )
        )
        story.append(hdr)
        story.append(Spacer(1, 5))
        story.extend(main_blocks)
        add_section(story, "Skills", skills_line)
        for t, ls in extras:
            add_section(story, t, ls)

    else:  # ats_single
        c_name = ParagraphStyle("CN", fontName=bold_font, fontSize=18, textColor=primary, alignment=TA_CENTER, leading=21)
        c_role = ParagraphStyle("CR", fontName=base_font, fontSize=10.5, textColor=accent, alignment=TA_CENTER, leading=14)
        c_cnt = ParagraphStyle("CC", fontName=base_font, fontSize=8.4, textColor=HexColor("#475569"), alignment=TA_CENTER, leading=11.5)
        story.append(Paragraph(html.escape(name), c_name))
        if role:
            story.append(Paragraph(html.escape(role), c_role))
        if contact_markup:
            story.append(Spacer(1, 2))
            story.append(Paragraph(contact_markup, c_cnt))
        story.append(Spacer(1, 4))
        story.append(HRFlowable(width="100%", thickness=1.2, color=primary, spaceAfter=4))
        story.extend(main_blocks)
        add_section(story, "Skills", skills_line)
        for t, ls in extras:
            add_section(story, t, ls)

    doc.build(story)
    return buf.getvalue()


def build_resume_docx(meta: TemplateMeta, data: dict) -> bytes:
    """Build an editable DOCX resume matching the chosen template palette & sections."""
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Pt, RGBColor

    def hex_rgb(hx: str) -> RGBColor:
        h = hx.lstrip("#")
        return RGBColor(int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)) if len(h) == 6 else RGBColor(15, 23, 42)

    # If a sanitized source DOCX template exists, replace known placeholders in place
    if meta.sanitized_docx:
        src = BASE_DIR / meta.sanitized_docx
        if src.exists():
            doc = Document(str(src))
            replacements = {
                "{{full_name}}": _full_name(data),
                "{{first_name}}": data.get("first_name", ""),
                "{{last_name}}": data.get("last_name", ""),
                "{{email}}": data.get("email", ""),
                "{{phone}}": data.get("phone", ""),
                "{{linkedin}}": data.get("linkedin", ""),
                "{{github}}": data.get("github", ""),
                "{{portfolio}}": data.get("portfolio", ""),
                "{{location}}": data.get("location", ""),
            }
            for p in doc.paragraphs:
                for run in p.runs:
                    for k, v in replacements.items():
                        if k in run.text:
                            run.text = run.text.replace(k, v)
            out = io.BytesIO()
            doc.save(out)
            return out.getvalue()

    doc = Document()
    primary = hex_rgb(meta.primary_color)
    accent = hex_rgb(meta.accent_color)

    title_p = doc.add_paragraph()
    if meta.layout == "ats_single":
        title_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    name_run = title_p.add_run(_full_name(data))
    name_run.bold = True
    name_run.font.size = Pt(18)
    name_run.font.color.rgb = primary

    role = (data.get("target_role") or "").strip()
    if role:
        rp = doc.add_paragraph()
        if meta.layout == "ats_single":
            rp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        rr = rp.add_run(role)
        rr.font.size = Pt(11)
        rr.font.color.rgb = accent

    contact_text = " | ".join(
        f"{lbl}: {href}" if href and lbl in {"LinkedIn", "GitHub", "Portfolio"} else lbl
        for lbl, href in _contact_items(data)
    )
    if contact_text:
        cp = doc.add_paragraph()
        if meta.layout == "ats_single":
            cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cr = cp.add_run(contact_text)
        cr.font.size = Pt(9.5)
        cr.font.color.rgb = RGBColor(71, 85, 105)

    def add_docx_section(title: str, lines: list[str]) -> None:
        if not lines:
            return
        h = doc.add_paragraph()
        hr = h.add_run(title.upper())
        hr.bold = True
        hr.font.size = Pt(11)
        hr.font.color.rgb = accent
        for ln in lines:
            p = doc.add_paragraph()
            clean = ln.lstrip("-•* ") if ln.startswith(("-", "•", "*")) else ln
            run = p.add_run(f"• {clean}" if ln.startswith(("-", "•", "*")) else clean)
            run.font.size = Pt(10)
            if not ln.startswith(("-", "•", "*")) and title in {"Experience", "Projects"}:
                run.bold = True

    if (data.get("summary") or "").strip():
        add_docx_section("Summary", [data["summary"].strip()])
    skills_list = _split_skills(data.get("skills", ""))
    if skills_list:
        add_docx_section("Skills", [", ".join(skills_list)])
    add_docx_section("Experience", _split_lines(data.get("experience_text", "")))
    add_docx_section("Projects", _split_lines(data.get("projects_text", "")))
    add_docx_section("Education", _split_lines(data.get("education_text", "")))
    if "certifications" in meta.optional_fields:
        add_docx_section("Certifications", _split_lines(data.get("certifications_text", "")))
    if "achievements" in meta.optional_fields:
        add_docx_section("Achievements", _split_lines(data.get("achievements_text", "")))
    if "languages" in meta.optional_fields:
        add_docx_section("Languages", _split_lines(data.get("languages_text", "")))

    out = io.BytesIO()
    doc.save(out)
    return out.getvalue()


def _latex_escape(text: str) -> str:
    """Escape special LaTeX characters cleanly for Overleaf/pdflatex/tectonic."""
    out = (text or "").strip()
    replacements = [
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
        ("~", r"\textasciitilde{}"),
        ("^", r"\textasciicircum{}"),
    ]
    for src, dst in replacements:
        out = out.replace(src, dst)
    return out


def build_resume_latex(meta: TemplateMeta, data: dict, student_order: bool = True) -> str:
    """Generate a Harvard/ATS-friendly single-page LaTeX (.tex) resume.

    Inspired by `devcelio/resume-template`: `a4paper,10pt`, 1.5cm margins,
    `\\pagestyle{empty}`, crisp `titlesec` horizontal rules, tight `enumitem`,
    and clean `hyperref` links with zero colored boxes.
    """
    name = _latex_escape(_full_name(data))
    role = _latex_escape(data.get("target_role", ""))
    primary_hex = meta.primary_color.lstrip("#")
    if len(primary_hex) != 6:
        primary_hex = "0F172A"

    contact_parts: list[str] = []
    for lbl, href in _contact_items(data):
        if href:
            contact_parts.append(rf"\href{{{href}}}{{{_latex_escape(lbl)}}}")
        else:
            contact_parts.append(_latex_escape(lbl))
    contact_line = r" \enspace|\enspace ".join(contact_parts)

    def render_tex_section(title: str, lines: list[str]) -> str:
        if not lines:
            return ""
        out = [rf"\section*{{{_latex_escape(title)}}}"]
        in_list = False
        for ln in lines:
            if ln.startswith(("-", "•", "*")):
                if not in_list:
                    out.append(r"\begin{itemize}[leftmargin=1.2em, itemsep=1.5pt, topsep=2pt]")
                    in_list = True
                out.append(rf"  \item {_latex_escape(ln.lstrip('-•* '))}")
            else:
                if in_list:
                    out.append(r"\end{itemize}")
                    in_list = False
                out.append(rf"\noindent\textbf{{{_latex_escape(ln)}}}\par")
        if in_list:
            out.append(r"\end{itemize}")
        return "\n".join(out)

    summary_lines = [data["summary"].strip()] if (data.get("summary") or "").strip() else []
    skills_list = _split_skills(data.get("skills", ""))
    skills_lines = [", ".join(skills_list)] if skills_list else []

    ordered_blocks: list[str] = []
    if summary_lines:
        ordered_blocks.append(render_tex_section("Summary", summary_lines))
    if student_order:
        ordered_blocks.append(render_tex_section("Education", _split_lines(data.get("education_text", ""))))
        ordered_blocks.append(render_tex_section("Skills", skills_lines))
        ordered_blocks.append(render_tex_section("Projects", _split_lines(data.get("projects_text", ""))))
        ordered_blocks.append(render_tex_section("Experience", _split_lines(data.get("experience_text", ""))))
    else:
        ordered_blocks.append(render_tex_section("Experience", _split_lines(data.get("experience_text", ""))))
        ordered_blocks.append(render_tex_section("Projects", _split_lines(data.get("projects_text", ""))))
        ordered_blocks.append(render_tex_section("Skills", skills_lines))
        ordered_blocks.append(render_tex_section("Education", _split_lines(data.get("education_text", ""))))

    if "certifications" in meta.optional_fields:
        ordered_blocks.append(render_tex_section("Certifications", _split_lines(data.get("certifications_text", ""))))
    if "achievements" in meta.optional_fields:
        ordered_blocks.append(render_tex_section("Achievements", _split_lines(data.get("achievements_text", ""))))
    if "languages" in meta.optional_fields:
        ordered_blocks.append(render_tex_section("Languages", _split_lines(data.get("languages_text", ""))))

    body = "\n\n".join(b for b in ordered_blocks if b.strip())
    role_line = rf"\\{{\small\color{{brand}}{role}}}" if role else ""
    cnt_line = rf"\\{{\footnotesize {contact_line}}}" if contact_line else ""

    return rf"""% Generated by SmartHire GenAI (ATS-friendly one-page LaTeX resume)
% Compile cleanly on Overleaf with pdfLaTeX or Tectonic.
\documentclass[a4paper,10pt]{{article}}
\usepackage[margin=1.5cm]{{geometry}}
\usepackage[T1]{{fontenc}}
\usepackage[utf8]{{inputenc}}
\usepackage{{enumitem}}
\usepackage{{titlesec}}
\usepackage{{xcolor}}
\usepackage{{microtype}}
\usepackage[hidelinks]{{hyperref}}

\definecolor{{brand}}{{HTML}}{{{primary_hex}}}
\pagestyle{{empty}}
\setlength{{\parindent}}{{0pt}}
\setlength{{\parskip}}{{2pt}}

\titleformat{{\section}}{{\large\bfseries\color{{brand}}}}{{}}{{0em}}{{}}[\titlerule]
\titlespacing*{{\section}}{{0pt}}{{8pt}}{{4pt}}

\begin{{document}}
\begin{{center}}
  {{\LARGE\bfseries\color{{brand}} {name}}}{role_line}{cnt_line}
\end{{center}}

{body}

\end{{document}}
"""


def polish_summary_with_ai(summary_text: str, target_role: str = "") -> str:
    """Optionally polish a student's About/Summary text using Gemini + Module 5 guardrails."""
    guard = check_input_safety(summary_text, context="general", enforce_career_scope=False)
    if not guard.allowed:
        raise ValueError(guard.user_message)

    llm = get_llm(temperature=0.2)
    prompt = (
        "Rewrite the student resume summary below into a crisp, honest, ATS-friendly "
        "2-3 sentence professional summary. Do NOT invent fake metrics, employers, or skills.\n"
        f"Target Role: {target_role or 'Not specified'}\n"
        f"Original Summary:\n{guard.sanitized_text}\n\n"
        "Return ONLY the polished summary text:"
    )
    res = llm.invoke(prompt)
    return extract_response_text(res)
