"""Generate `reports/final_report.pdf` for SmartHire GenAI capstone submission.

Uses ReportLab when available, with a clean multi-section built-in PDF 1.4
fallback so a valid submission PDF is always generated offline.
"""

from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import EVAL_REPORT_MD, FINAL_REPORT_PDF, REPORTS_DIR, SEED_JOBS_CSV

REPORT_SECTIONS: list[tuple[str, list[str]]] = [
    (
        "Project Metadata (Edit Before Final Submission)",
        [
            "Project Title: SmartHire GenAI - Resume Matching & AI Career Mentor",
            "Student Name(s): [Your Name / Team Member Names]",
            "Roll Number(s): [Your Roll Number(s)]",
            "Project Guide: [Your Guide / Faculty Name]",
            "Institution / Department: [Your College / Department]",
            f"Report Date: {dt.date.today().isoformat()}",
            "GitHub Repository: [Add your GitHub repo link here]",
            "Streamlit Live URL: [Add your deployed Streamlit Cloud URL here]",
        ],
    ),
    (
        "1. Executive Summary",
        [
            "SmartHire GenAI is an end-to-end Generative AI career portal that helps students upload "
            "a resume (PDF/DOCX), extract a validated structured JSON profile, discover top-N semantically "
            "matching jobs via FAISS vector search, receive actionable CV improvement suggestions and "
            "a tailored resume rewrite, and consult a grounded RAG-based AI Career Mentor.",
            "Every module strictly uses techniques from the project specification: prompt engineering, "
            "Google Gemini APIs, structured JSON outputs with Pydantic validation, document loading and "
            "chunking, embeddings, FAISS vector search, LangChain RAG, safety guardrails, evaluation, "
            "and Streamlit Community Cloud deployment.",
        ],
    ),
    (
        "2. Modules Implemented (All 6 Core + 3 Stretch Goals)",
        [
            "Module 1 - Resume Parser (src/parsing/loader.py, resume_parser.py): Loads PDF/DOCX files, "
            "chunks text with RecursiveCharacterTextSplitter, sends to Gemini with a strict JSON prompt, "
            "and validates output against the ResumeProfile Pydantic schema with retry and caching.",
            "Module 2 - Semantic Job Search (src/search/embed.py, job_search.py): Embeds pre-collected "
            "Naukri/LinkedIn-style job descriptions (no live scraping) into FAISS using Gemini embeddings "
            "and returns top-N ranked matches with normalized similarity scores and skill-gap breakdowns.",
            "Module 3 - CV Improvement Generator (src/generate/prompts.py, cv_suggestions.py): Versioned "
            "prompt library producing missing skills, weak-to-strong bullet rewrites, ATS keywords, "
            "rewritten summary, and a prioritized action plan.",
            "Module 4 - AI Career Mentor RAG (src/mentor/rag_chain.py): LangChain RAG chatbot grounded "
            "in 8 curated career roadmaps/guides plus the job corpus FAISS index, enforcing strict "
            "grounding and refusing out-of-context questions.",
            "Module 5 - Guardrails Layer (src/safety/guardrails.py): Pre-LLM validation checking input "
            "length, empty submissions, prompt-injection patterns, unsafe/fraudulent requests, PII "
            "masking (Aadhaar/SSN/card patterns), and career-scope filtering for the mentor.",
            "Module 6 - Streamlit Portal & Deploy (app/streamlit_app.py): Section-based UI with "
            "clickable Home cards, sidebar navigation, API key setup guide, auto-build FAISS fallback, "
            "and Streamlit secrets management (no hardcoded API keys).",
            "Stretch Goals Included: (1) Conversation memory for follow-up mentor questions, "
            "(2) Inline & expandable source citations showing exact job/note references, and "
            "(3) Full 'Rewrite my resume for this job' tailored Markdown resume download.",
        ],
    ),
    (
        "3. Datasets & Knowledge Base (Ethical / No Scraping)",
        [
            "Live scraping of LinkedIn or Naukri violates Terms of Service and is strictly avoided.",
            "Job Corpus (data_seed/jobs/jobs.csv): 68 curated Naukri/LinkedIn-style job postings across "
            "Data Analytics, Data Science, GenAI/LLM, Software Engineering, Cloud/DevOps, QA, Business "
            "Analysis, Cybersecurity, Mobile, and UI/UX. Users can drop any Kaggle CSV into data/jobs/.",
            "Career Notes (data_seed/career_notes/*.md): 8 focused guides covering Data Analyst roadmap, "
            "GenAI/LLM engineering, Software Engineering fresher prep, ML/DS roadmap, ATS resume writing, "
            "STAR interview prep, career switching playbook, and Cloud/DevOps fundamentals.",
            "Sample Resumes (data_seed/resumes/): 3 synthetic student resumes (PDF & DOCX) for testing.",
        ],
    ),
    (
        "4. Security & API Key Hygiene",
        [
            "Zero API keys are hardcoded or committed anywhere in the codebase.",
            "src/config.py resolves GEMINI_API_KEY from environment variables (.env locally) and "
            "st.secrets (Streamlit Community Cloud).",
            ".gitignore explicitly excludes .env, .streamlit/secrets.toml, vectorstore/*, and cache files.",
        ],
    ),
    (
        "5. Evaluation Summary",
        [
            "Automated evaluation lives in src/evaluate.py and writes detailed metrics to "
            "reports/answer_quality.md covering: (a) Guardrails safety & scope accuracy, "
            "(b) FAISS Hit Rate@5 retrieval relevance, (c) Mentor grounding & citation checks, "
            "(d) Out-of-corpus hallucination refusal checks, and (e) v1 basic vs v2 structured prompt "
            "comparison for CV improvement.",
            "See reports/answer_quality.md for the full per-test breakdown table.",
        ],
    ),
    (
        "6. What Worked, Limitations & Future Scope",
        [
            "What Worked: Strict Pydantic JSON validation with retry eliminated malformed parser outputs; "
            "separating jobs_faiss and mentor_faiss kept matching crisp and RAG grounding focused; "
            "two-stage guardrails reliably blocked prompt injection and off-topic requests at zero token cost.",
            "Limitations: Default seed corpus has 68 curated roles rather than tens of thousands of Kaggle "
            "rows; scanned image PDFs require OCR preprocessing before text extraction; API latency "
            "depends on external Gemini quota.",
            "Future Scope: Add OCR support for scanned resumes, hybrid BM25 + dense retrieval, and "
            "benchmark a second embedding model (e.g., local all-MiniLM-L6-v2 vs Gemini embeddings).",
        ],
    ),
]


def _pdf_escape(text: str) -> str:
    safe = text.encode("latin-1", errors="replace").decode("latin-1")
    return safe.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _wrap_text(text: str, width: int = 88) -> list[str]:
    words = text.split()
    out: list[str] = []
    cur = ""
    for w in words:
        cand = f"{cur} {w}".strip()
        if len(cand) > width and cur:
            out.append(cur)
            cur = w
        else:
            cur = cand
    if cur:
        out.append(cur)
    return out or [""]


def _write_minimal_multipage_pdf(path: Path) -> None:
    """Write a clean multi-page PDF 1.4 report without external dependencies."""
    lines: list[tuple[str, int, bool]] = [
        ("SmartHire GenAI - Capstone Final Report", 17, True),
        ("Resume Matching & AI Career Mentor", 12, False),
        ("", 8, False),
    ]
    for heading, paras in REPORT_SECTIONS:
        lines.append((heading, 11.5, True))
        for p in paras:
            for w in _wrap_text(p, width=88):
                lines.append((w, 9.5, False))
            lines.append(("", 4, False))

    if EVAL_REPORT_MD.exists():
        lines.append(("Appendix: Latest Evaluation Metrics", 11.5, True))
        for raw_line in EVAL_REPORT_MD.read_text(encoding="utf-8").splitlines()[:35]:
            if raw_line.strip():
                for w in _wrap_text(raw_line, width=90):
                    lines.append((w, 8.5, False))

    # Paginate
    pages: list[list[tuple[str, int, bool]]] = []
    current_page: list[tuple[str, int, bool]] = []
    y = 750.0
    for item in lines:
        step = item[1] + (5.0 if item[2] else 3.2)
        if y - step < 52 and current_page:
            pages.append(current_page)
            current_page = []
            y = 750.0
        current_page.append(item)
        y -= step
    if current_page:
        pages.append(current_page)

    objects: list[bytes] = []
    # 1 = Catalog, 2 = Pages, 3 = F1, 4 = F2
    page_ids = []
    next_id = 5
    page_objs: list[bytes] = []
    for p_items in pages:
        content_id = next_id
        page_id = next_id + 1
        next_id += 2
        page_ids.append(page_id)

        cmds = ["BT"]
        y = 750.0
        for text, size, bold in p_items:
            if text:
                cmds.append(f"{'/F2' if bold else '/F1'} {size} Tf")
                cmds.append(f"1 0 0 1 48 {y:.1f} Tm")
                cmds.append(f"({_pdf_escape(text)}) Tj")
            y -= size + (5.0 if bold else 3.2)
        cmds.append("ET")
        stream = "\n".join(cmds).encode("latin-1")
        page_objs.append(
            f"{content_id} 0 obj << /Length {len(stream)} >>\nstream\n".encode("latin-1")
            + stream
            + b"\nendstream\nendobj\n"
        )
        page_objs.append(
            (
                f"{page_id} 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                f"/Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> /Contents {content_id} 0 R >> endobj\n"
            ).encode("latin-1")
        )

    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects.append(b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n")
    objects.append(f"2 0 obj << /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >> endobj\n".encode("latin-1"))
    objects.append(b"3 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n")
    objects.append(b"4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >> endobj\n")
    objects.extend(page_objs)

    pdf = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(pdf))
        pdf.extend(obj)
    xref = len(pdf)
    pdf.extend(f"xref\n0 {len(offsets)}\n".encode("latin-1"))
    pdf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        pdf.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    pdf.extend(
        f"trailer << /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode("latin-1")
    )
    path.write_bytes(bytes(pdf))


def build_report_pdf() -> Path:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    try:
        from reportlab.lib.colors import HexColor
        from reportlab.lib.pagesizes import letter
        from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
        from reportlab.lib.units import inch
        from reportlab.platypus import HRFlowable, Paragraph, SimpleDocTemplate, Spacer

        doc = SimpleDocTemplate(
            str(FINAL_REPORT_PDF),
            pagesize=letter,
            leftMargin=0.7 * inch,
            rightMargin=0.7 * inch,
            topMargin=0.65 * inch,
            bottomMargin=0.65 * inch,
        )
        styles = getSampleStyleSheet()
        title_s = ParagraphStyle(
            "TitleS", parent=styles["Heading1"], fontSize=20, textColor=HexColor("#3B0764"), spaceAfter=4
        )
        sub_s = ParagraphStyle(
            "SubS", parent=styles["Normal"], fontSize=11, textColor=HexColor("#5B21B6"), spaceAfter=10
        )
        h_s = ParagraphStyle(
            "HS", parent=styles["Heading2"], fontSize=12, textColor=HexColor("#3B0764"), spaceBefore=12, spaceAfter=5
        )
        b_s = ParagraphStyle("BS", parent=styles["Normal"], fontSize=9.8, leading=14, spaceAfter=5)

        story = [
            Paragraph("SmartHire GenAI — Capstone Final Report", title_s),
            Paragraph("Resume Matching &amp; AI Career Mentor (LLM APIs · Embeddings · FAISS · RAG · LangChain · Streamlit)", sub_s),
            HRFlowable(width="100%", thickness=1.5, color=HexColor("#5B21B6"), spaceAfter=8),
        ]
        for heading, paras in REPORT_SECTIONS:
            story.append(Paragraph(heading, h_s))
            for p in paras:
                story.append(Paragraph(p, b_s))
            story.append(Spacer(1, 3))
        doc.build(story)
    except Exception:
        _write_minimal_multipage_pdf(FINAL_REPORT_PDF)

    return FINAL_REPORT_PDF


if __name__ == "__main__":
    out = build_report_pdf()
    print(f"Generated final report PDF at: {out} ({out.stat().st_size:,} bytes)")
