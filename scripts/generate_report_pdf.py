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

from backend.config import EVAL_REPORT_MD, FINAL_REPORT_PDF, REPORTS_DIR, SEED_JOBS_CSV

REPORT_SECTIONS: list[tuple[str, list[str]]] = [
    (
        "Project Metadata",
        [
            "Project Title: SmartHire GenAI - Resume Matching & AI Career Mentor",
            "Student Name: Kale Shiva",
            "Roll Number: 23WJ1A04A1",
            "Department: Guru Nanak Institute's Technical Campus",
            f"Report Date: {dt.date.today().isoformat()}",
            "GitHub Repository: https://github.com/ShivA-01-Coder/SmartHire-GenAI",
            "Streamlit Live URL: https://smarthire-genai-r.streamlit.app/",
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
        "2. Modules Implemented (All 6 Core + Stretch Goals)",
        [
            "Module 1 - Resume Parser (backend/parsing/loader.py, resume_parser.py): Loads PDF/DOCX files, "
            "chunks text with RecursiveCharacterTextSplitter, sends to Gemini with a strict JSON prompt, "
            "and validates output against the ResumeProfile Pydantic schema with retry and caching.",
            "Module 2 - Semantic Job Search (backend/search/embed.py, job_search.py): Embeds pre-collected "
            "Naukri/LinkedIn-style job descriptions (no live scraping) into FAISS using Gemini embeddings "
            "and returns top-N ranked matches with normalized similarity scores, release dates, and skill-gap breakdowns.",
            "Module 3 - CV Improvement Generator (backend/generate/prompts.py, cv_suggestions.py, "
            "ats_analyzer.py, resume_builder.py): Versioned prompt library producing missing skills, "
            "weak-to-strong bullet rewrites, ATS keywords, rewritten summary, cover letter generation, "
            "local 0-100 ATS scorecard, and ATS-friendly PDF/DOCX/LaTeX resume builder.",
            "Module 4 - AI Career Mentor RAG (backend/mentor/rag_chain.py): Streaming LangChain RAG chatbot "
            "grounded in 9 curated career roadmaps/guides plus the job corpus FAISS index, enforcing strict "
            "grounding and refusing out-of-context questions.",
            "Module 5 - Guardrails Layer (backend/safety/guardrails.py): Pre-LLM validation checking input "
            "length, empty submissions, prompt-injection patterns, unsafe/fraudulent requests, PII "
            "masking (Aadhaar/SSN/card patterns), and career-scope filtering for the mentor.",
            "Module 6 - Streamlit Portal & Deploy (frontend/streamlit_app.py, shim at app/streamlit_app.py): "
            "Responsive section-based UI with fixed top navigation, mobile drawer menu, drag-and-drop "
            "50 MB uploader, auto-build FAISS fallback, and Streamlit secrets management (no hardcoded API keys).",
            "Stretch Goals Included: (1) Conversation memory for follow-up mentor questions, "
            "(2) Inline & expandable source citations showing exact job/note references, "
            "(3) Real-time streaming mentor replies with disk caching, and "
            "(4) Full 'Rewrite my resume for this job' tailored Markdown resume download.",
        ],
    ),
    (
        "3. Datasets & Knowledge Base (Ethical / No Scraping)",
        [
            "Live scraping of LinkedIn or Naukri violates Terms of Service and is strictly avoided.",
            "Job Corpus (data_seed/jobs/jobs.csv): 68 curated Naukri/LinkedIn-style job postings across "
            "Data Analytics, Data Science, GenAI/LLM, Software Engineering, Cloud/DevOps, QA, Business "
            "Analysis, Cybersecurity, Mobile, and UI/UX. Users can drop any Kaggle CSV into data/jobs/.",
            "Career Notes (data_seed/career_notes/*.md): 9 focused guides covering Data Analyst roadmap, "
            "GenAI/LLM engineering, Software Engineering fresher prep, ML/DS roadmap, ATS resume writing, "
            "Harvard/ATS resume formatting, STAR interview prep, career switching playbook, and Cloud/DevOps fundamentals.",
            "Sample Resumes (data_seed/resumes/): 3 synthetic student resumes (PDF & DOCX) for testing.",
        ],
    ),
    (
        "4. Security & API Key Hygiene",
        [
            "Zero API keys are hardcoded or committed anywhere in the codebase.",
            "backend/config.py resolves GEMINI_API_KEY from environment variables (.env locally) and "
            "st.secrets (Streamlit Community Cloud).",
            ".gitignore explicitly excludes .env, .streamlit/secrets.toml, vectorstore/*, and cache files.",
        ],
    ),
    (
        "5. Evaluation Summary",
        [
            "Automated evaluation lives in backend/evaluate.py and writes detailed metrics to "
            "reports/answer_quality.md covering: (a) Guardrails safety & scope accuracy, "
            "(b) FAISS Hit Rate@5 retrieval relevance, (c) Mentor grounding & citation checks, "
            "(d) Out-of-corpus hallucination refusal checks, and (e) v1 basic vs v2 structured prompt "
            "comparison for CV improvement.",
            "Offline guardrails evaluation achieved 11 / 11 (100.0%) passed. Automated pytest suite "
            "covers parser validation, guardrails, resume builder, ATS analyzer, LaTeX export, and "
            "secret-leak checks (21 tests passing). See reports/answer_quality.md for full details.",
        ],
    ),
    (
        "6. What Worked, Limitations & Future Scope",
        [
            "What Worked: Strict Pydantic JSON validation with retry eliminated malformed parser outputs; "
            "clean frontend/ and backend/ separation simplified maintenance; separating jobs_faiss and "
            "mentor_faiss (with vector reuse) reduced embedding quota pressure; two-stage guardrails "
            "reliably blocked prompt injection and off-topic requests at zero token cost.",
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


def _format_reportlab_paragraph(text: str) -> str:
    from xml.sax.saxutils import escape
    import re

    escaped = escape(text)
    if ": " in text:
        label, value = text.split(": ", 1)
        if label in {
            "Project Title",
            "Student Name",
            "Roll Number",
            "Department",
            "Report Date",
            "GitHub Repository",
            "Streamlit Live URL",
        }:
            escaped = f"<b>{escape(label)}:</b> {escape(value)}"
    return re.sub(
        r"(https?://[^\s<]+)",
        r'<a href="\1" color="#1D4ED8"><u>\1</u></a>',
        escaped,
    )


def build_report_pdf() -> Path:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    try:
        from reportlab.lib.colors import HexColor
        from reportlab.lib.pagesizes import letter
        from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
        from reportlab.lib.units import inch
        from reportlab.platypus import HRFlowable, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

        doc = SimpleDocTemplate(
            str(FINAL_REPORT_PDF),
            pagesize=letter,
            leftMargin=0.7 * inch,
            rightMargin=0.7 * inch,
            topMargin=0.6 * inch,
            bottomMargin=0.6 * inch,
        )
        styles = getSampleStyleSheet()
        title_s = ParagraphStyle(
            "TitleS", parent=styles["Heading1"], fontSize=19, textColor=HexColor("#0F172A"), spaceAfter=4
        )
        sub_s = ParagraphStyle(
            "SubS", parent=styles["Normal"], fontSize=10.5, textColor=HexColor("#334155"), spaceAfter=8
        )
        h_s = ParagraphStyle(
            "HS", parent=styles["Heading2"], fontSize=11.8, textColor=HexColor("#0F172A"), spaceBefore=10, spaceAfter=4
        )
        b_s = ParagraphStyle("BS", parent=styles["Normal"], fontSize=9.6, leading=13.6, spaceAfter=4, textColor=HexColor("#1E293B"))

        story = [
            Paragraph("SmartHire GenAI &mdash; Capstone Final Report", title_s),
            Paragraph(
                "Resume Matching &amp; AI Career Mentor (LLM APIs &middot; Embeddings &middot; FAISS &middot; RAG &middot; LangChain &middot; Streamlit)",
                sub_s,
            ),
            HRFlowable(width="100%", thickness=1.5, color=HexColor("#0F172A"), spaceAfter=8),
        ]
        for heading, paras in REPORT_SECTIONS:
            story.append(Paragraph(heading, h_s))
            if heading == "Project Metadata":
                rows = []
                for p in paras:
                    k, v = p.split(": ", 1)
                    rows.append([
                        Paragraph(f"<b>{k}</b>", b_s),
                        Paragraph(_format_reportlab_paragraph(v), b_s),
                    ])
                meta_tbl = Table(rows, colWidths=[1.65 * inch, 5.45 * inch])
                meta_tbl.setStyle(
                    TableStyle(
                        [
                            ("BACKGROUND", (0, 0), (-1, -1), HexColor("#F8FAFC")),
                            ("BOX", (0, 0), (-1, -1), 0.75, HexColor("#CBD5E1")),
                            ("INNERGRID", (0, 0), (-1, -1), 0.4, HexColor("#E2E8F0")),
                            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                            ("TOPPADDING", (0, 0), (-1, -1), 4),
                            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                            ("LEFTPADDING", (0, 0), (-1, -1), 8),
                            ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                        ]
                    )
                )
                story.append(meta_tbl)
                story.append(Spacer(1, 4))
            else:
                for p in paras:
                    story.append(Paragraph(_format_reportlab_paragraph(p), b_s))
                story.append(Spacer(1, 2))
        doc.build(story)
    except Exception:
        _write_minimal_multipage_pdf(FINAL_REPORT_PDF)

    return FINAL_REPORT_PDF


if __name__ == "__main__":
    out = build_report_pdf()
    print(f"Generated final report PDF at: {out} ({out.stat().st_size:,} bytes)")
