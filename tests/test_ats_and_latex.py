"""Tests for ATS writing score, JD keyword matcher & Harvard/ATS LaTeX export."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.generate.ats_analyzer import compare_resume_to_jd_keywords, compute_ats_score, extract_jd_keywords
from backend.generate.resume_builder import build_resume_latex, default_form_data, load_template_catalog
from backend.parsing.resume_parser import ResumeProfile


def test_ats_score_flags_weak_openers_and_rewards_strong_resume() -> None:
    weak_cv = "Name: Sam\nWorked on sales data.\nResponsible for making reports.\nHelped with dashboard."
    weak_score = compute_ats_score(weak_cv)
    assert weak_score.total_score < 60
    assert len(weak_score.weak_openers_found) >= 2
    assert "Email" in weak_score.missing_contact_items

    strong_cv = """
    Ananya Rao
    ananya.rao@example.com | +91-98000-12345 | linkedin.com/in/ananya | github.com/ananya
    SUMMARY
    Analytical Data Analyst graduate focused on SQL, Power BI, and Python automation.
    EDUCATION
    B.Tech CSE | Demo University | 2026 | CGPA 8.7/10
    SKILLS
    SQL, Python, Power BI, Excel, Pandas, Git, Statistics
    EXPERIENCE
    Data Analyst Intern | FinEdge (2025)
    - Built automated SQL and Power BI KPI dashboards across 40,000+ sales records.
    - Reduced weekly manual reporting time by 35% using Python Pandas scripts.
    - Analyzed customer churn cohorts and presented 3 retention recommendations.
    PROJECTS
    Retail Insights Portal (Python, SQL, Streamlit)
    - Deployed interactive analytics app serving 120+ student testers with 98% uptime.
    - Validated data cleaning pipelines covering 15,000+ rows with automated checks.
    """ + (" data analytics sql python power bi reporting dashboard " * 25)
    prof = ResumeProfile(name="Ananya Rao", email="ananya.rao@example.com", phone="+91-98000-12345")
    strong_score = compute_ats_score(strong_cv, prof)
    assert strong_score.total_score >= 80
    assert len(strong_score.weak_openers_found) == 0
    assert strong_score.quantified_bullets >= 3


def test_jd_keyword_extraction_and_overlap() -> None:
    jd = (
        "Title: Generative AI Engineer\n"
        "Required Skills: Python, LangChain, RAG, FAISS, FastAPI, Docker\n"
        "Build semantic search and prompt engineering pipelines using PyTorch and REST APIs."
    )
    terms = extract_jd_keywords(jd)
    assert "Python" in terms
    assert "LangChain" in terms
    assert "FAISS" in terms

    resume = "Built RAG career mentor using Python, LangChain, and FAISS vector search."
    overlap = compare_resume_to_jd_keywords(resume, jd)
    assert "Python" in overlap.matched
    assert "LangChain" in overlap.matched
    assert "FAISS" in overlap.matched
    assert "Docker" in overlap.missing
    assert 0 < overlap.match_percent < 100


def test_latex_export_harvard_ats_structure() -> None:
    tpl = load_template_catalog()[0]
    data = default_form_data()
    data.update(
        {
            "first_name": "Meera",
            "last_name": "Iyer",
            "target_role": "GenAI Engineer",
            "email": "meera@example.com",
            "phone": "+91-98000-55555",
            "location": "Pune, India",
            "linkedin": "linkedin.com/in/meera-demo",
            "github": "github.com/meera-demo",
            "summary": "AI graduate building grounded RAG systems.",
            "skills": "Python, LangChain, FAISS, C++, 100% accuracy",
            "education_text": "B.Tech AI | PICT | 2026 | CGPA 8.9/10",
            "experience_text": "AI Intern | NovaLabs (2026)\n- Built RAG pipeline cutting latency by 40%.",
            "projects_text": "SmartHire (Python, FAISS)\n- Achieved 90% retrieval hit rate.",
            "certifications_text": "DeepLearning.AI LangChain",
        }
    )
    tex_student = build_resume_latex(tpl, data, student_order=True)
    assert "\\documentclass[a4paper,10pt]{article}" in tex_student
    assert "margin=1.5cm" in tex_student
    assert "\\pagestyle{empty}" in tex_student
    assert "40\\%" in tex_student  # properly escaped %
    # Student-first places Education before Experience
    assert tex_student.index("\\section*{Education}") < tex_student.index("\\section*{Experience}")

    tex_exp = build_resume_latex(tpl, data, student_order=False)
    assert tex_exp.index("\\section*{Experience}") < tex_exp.index("\\section*{Education}")
