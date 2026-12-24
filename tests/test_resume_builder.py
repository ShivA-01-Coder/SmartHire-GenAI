"""Automated tests for the 43-Template Resume Builder."""

from __future__ import annotations

import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from docx import Document
from pypdf import PdfReader

from backend.generate.resume_builder import (
    build_resume_docx,
    build_resume_pdf,
    default_form_data,
    load_template_catalog,
    prefill_from_profile,
    render_resume_html_preview,
)
from backend.parsing.resume_parser import EducationItem, ExperienceItem, ProjectItem, ResumeProfile


def _sample_form() -> dict:
    d = default_form_data()
    d.update(
        {
            "first_name": "Ananya",
            "last_name": "Rao",
            "target_role": "Junior Data Analyst",
            "email": "ananya.rao@example.com",
            "phone": "+91-98000-12345",
            "location": "Bengaluru, India",
            "linkedin": "https://linkedin.com/in/ananya-demo",
            "github": "https://github.com/ananya-demo",
            "summary": "Analytical CS graduate skilled in SQL, Power BI, and Python.",
            "skills": "SQL, Python, Power BI, Excel, Pandas",
            "education_text": "B.Tech CSE | Demo Institute | 2022-2026 | CGPA 8.6/10",
            "experience_text": "Data Intern | FinDemo (2025)\n- Built sales KPI dashboards in Power BI.",
            "projects_text": "Retail Insights (SQL, Python)\n- Analyzed 30K+ order records.",
            "certifications_text": "Google Data Analytics Certificate",
            "achievements_text": "Winner - College Hackathon 2025",
            "languages_text": "English, Hindi",
        }
    )
    return d


def test_catalog_has_43_unique_templates_and_previews() -> None:
    catalog = load_template_catalog()
    assert len(catalog) == 43
    ids = [t.template_id for t in catalog]
    assert len(set(ids)) == 43
    for t in catalog:
        prev = ROOT / t.preview_image
        assert prev.exists(), f"Missing preview for {t.template_id}"
        assert prev.stat().st_size > 1000


def test_prefill_from_profile_maps_fields() -> None:
    prof = ResumeProfile(
        name="Rohan Kulkarni",
        email="rohan@example.com",
        phone="9999999999",
        location="Pune",
        summary="GenAI enthusiast.",
        skills=["Python", "LangChain"],
        target_role="GenAI Engineer",
        education=[EducationItem(degree="B.Tech AI", institution="PICT", year="2026", score="8.9")],
        experience=[ExperienceItem(role="Intern", company="NovaLabs", duration="2026", highlights=["Built RAG"])],
        projects=[ProjectItem(name="SmartHire", tech_stack=["FAISS"], highlights=["Semantic search"])],
        certifications=["LangChain Cert"],
    )
    data = prefill_from_profile(prof)
    assert data["first_name"] == "Rohan"
    assert data["last_name"] == "Kulkarni"
    assert data["email"] == "rohan@example.com"
    assert "Python, LangChain" == data["skills"]
    assert "NovaLabs" in data["experience_text"]
    assert "SmartHire" in data["projects_text"]


def test_all_layout_families_render_html_pdf_docx() -> None:
    catalog = load_template_catalog()
    form = _sample_form()
    seen_layouts: set[str] = set()
    for tpl in catalog:
        if tpl.layout in seen_layouts:
            continue
        seen_layouts.add(tpl.layout)

        html_out = render_resume_html_preview(tpl, form)
        assert "Ananya Rao" in html_out
        assert "LinkedIn" in html_out

        pdf_bytes = build_resume_pdf(tpl, form)
        reader = PdfReader(io.BytesIO(pdf_bytes))
        extracted = "\n".join((p.extract_text() or "") for p in reader.pages)
        assert "Ananya Rao" in extracted
        assert "Junior Data Analyst" in extracted

        docx_bytes = build_resume_docx(tpl, form)
        doc = Document(io.BytesIO(docx_bytes))
        doc_text = "\n".join(p.text for p in doc.paragraphs)
        assert "Ananya Rao" in doc_text
        assert "ananya.rao@example.com" in doc_text

    assert seen_layouts == {"ats_single", "modern_banner", "two_col_left", "two_col_right", "executive_split"}
