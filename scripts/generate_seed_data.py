"""Generate realistic sample resumes (PDF and DOCX) in `data_seed/resumes/`.

Uses ReportLab for PDFs when installed, with a clean built-in PDF 1.4 text
fallback so valid selectable-text PDFs can always be created offline.
Uses `python-docx` for DOCX generation.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.config import SEED_JOBS_CSV, SEED_RESUMES_DIR

ARJUN_DATA_ANALYST = {
    "filename": "arjun_data_analyst.pdf",
    "name": "Arjun Mehta",
    "contact": "arjun.mehta.demo@example.com | +91-98000-11101 | Bengaluru, India | linkedin.com/in/arjun-demo",
    "summary": (
        "Final-year B.Tech Computer Science graduate passionate about transforming raw data "
        "into business decisions. Skilled in SQL, Excel, Power BI, and Python (Pandas, Matplotlib). "
        "Seeking an entry-level Data Analyst role."
    ),
    "skills": "SQL, Excel, Pivot Tables, Power BI, Python, Pandas, NumPy, Matplotlib, Statistics, Data Cleaning, Git",
    "experience": [
        "Data Analytics Intern | FinEdge Solutions (May 2025 - Jul 2025)",
        "- Worked on sales data in Excel and built weekly reports for the team.",
        "- Wrote SQL queries to pull customer churn metrics across 3 regional tables.",
        "- Created a Power BI dashboard used by managers to monitor revenue KPIs.",
    ],
    "projects": [
        "E-Commerce Sales Analysis (SQL, Power BI, Python)",
        "- Analyzed 40,000+ order records to identify top-performing categories and loss-making regions.",
        "- Built interactive filters for region, payment mode, and quarter-over-quarter profit.",
        "Customer Churn Exploratory Study (Python, Pandas)",
        "- Cleaned missing values and plotted retention trends across customer tenure cohorts.",
    ],
    "education": [
        "B.Tech in Computer Science & Engineering | RV College of Engineering (2022 - 2026) | CGPA: 8.4/10",
    ],
    "certifications": [
        "Google Data Analytics Certificate (Coursera, 2025)",
        "Microsoft Power BI Data Analyst Foundations (2025)",
    ],
    "target_role": "Junior Data Analyst",
}

PRIYA_FULLSTACK_DEV = {
    "filename": "priya_fullstack_dev.docx",
    "name": "Priya Nair",
    "contact": "priya.nair.demo@example.com | +91-98000-22202 | Mumbai, India | github.com/priya-demo",
    "summary": (
        "Full-stack web developer with hands-on internship experience building React frontends "
        "and Node.js / Express REST APIs backed by PostgreSQL and MongoDB. Targeting Junior "
        "Full Stack Developer or Frontend Developer positions."
    ),
    "skills": "JavaScript, TypeScript, React, HTML, CSS, Tailwind CSS, Node.js, Express, PostgreSQL, MongoDB, REST APIs, Git, Docker",
    "experience": [
        "Software Developer Intern | CloudNest Tech (Jun 2025 - Aug 2025)",
        "- Developed reusable React components for a customer onboarding dashboard.",
        "- Integrated REST APIs with Express and handled form validation and error states.",
        "- Fixed UI bugs and collaborated in agile sprints using GitHub pull requests.",
    ],
    "projects": [
        "Campus Event & Club Portal (React, Node.js, PostgreSQL)",
        "- Built role-based authentication and event registration workflows for 600+ students.",
        "- Reduced page load time by optimizing image assets and API pagination.",
        "Expense Tracker Web App (MERN Stack)",
        "- Implemented JWT auth, monthly category charts, and CSV export functionality.",
    ],
    "education": [
        "B.E. in Information Technology | DJ Sanghvi College of Engineering (2022 - 2026) | CGPA: 8.7/10",
    ],
    "certifications": [
        "Meta Front-End Developer Specialization (2025)",
    ],
    "target_role": "Full Stack Developer",
}

ROHAN_GENAI_FRESHER = {
    "filename": "rohan_aiml_fresher.pdf",
    "name": "Rohan Kulkarni",
    "contact": "rohan.kulkarni.demo@example.com | +91-98000-33303 | Pune, India | github.com/rohan-genai-demo",
    "summary": (
        "B.Tech AI & Data Science graduate focused on Generative AI, Retrieval-Augmented Generation (RAG), "
        "LangChain, embeddings, and FAISS vector search. Experienced with Python, scikit-learn, FastAPI, "
        "and Streamlit deployment."
    ),
    "skills": "Python, LLMs, LangChain, RAG, Embeddings, FAISS, Prompt Engineering, Streamlit, Scikit-learn, Pandas, FastAPI, Git, Guardrails",
    "experience": [
        "AI Engineering Intern | NovaLabs AI (Jan 2026 - Apr 2026)",
        "- Built document-loading and chunking pipelines for PDF and DOCX knowledge bases.",
        "- Prototyped a RAG Q&A assistant using LangChain, Gemini API, and FAISS with source citations.",
        "- Added prompt-injection and off-topic safety guardrails before every LLM call.",
    ],
    "projects": [
        "Academic Policy Assistant (Python, LangChain, FAISS, Streamlit)",
        "- Indexed 120+ handbook pages and achieved 90% retrieval hit rate on 20 evaluation queries.",
        "- Enforced strict grounding so out-of-scope questions return polite refusals.",
        "Spam & Ticket Classifier (Python, Scikit-learn, FastAPI)",
        "- Trained TF-IDF + Logistic Regression baseline with 0.93 F1 score and exposed REST endpoint.",
    ],
    "education": [
        "B.Tech in Artificial Intelligence & Data Science | Pune Institute of Computer Technology (2022 - 2026) | CGPA: 8.9/10",
    ],
    "certifications": [
        "DeepLearning.AI LangChain for LLM Application Development (2025)",
        "AWS Cloud Practitioner Essentials (2026)",
    ],
    "target_role": "Generative AI Engineer",
}


def _resume_lines(data: dict) -> list[str]:
    lines = [
        data["name"],
        data["contact"],
        f"Target Role: {data['target_role']}",
        "",
        "PROFESSIONAL SUMMARY",
        data["summary"],
        "",
        "TECHNICAL SKILLS",
        data["skills"],
        "",
        "EXPERIENCE",
        *data["experience"],
        "",
        "PROJECTS",
        *data["projects"],
        "",
        "EDUCATION",
        *data["education"],
        "",
        "CERTIFICATIONS",
        *data["certifications"],
    ]
    return lines


def _pdf_escape(text: str) -> str:
    safe = text.encode("latin-1", errors="replace").decode("latin-1")
    return safe.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _write_minimal_pdf(path: Path, lines: list[str]) -> None:
    """Write a clean, standards-compliant single-page PDF 1.4 without external deps."""
    wrapped: list[tuple[str, int, bool]] = []
    headings = {
        "PROFESSIONAL SUMMARY",
        "TECHNICAL SKILLS",
        "EXPERIENCE",
        "PROJECTS",
        "EDUCATION",
        "CERTIFICATIONS",
    }

    for idx, line in enumerate(lines):
        if idx == 0:
            wrapped.append((line, 16, True))
        elif line in headings:
            wrapped.append((line, 11, True))
        elif line == "":
            wrapped.append(("", 8, False))
        else:
            # Simple word wrap at ~86 characters
            words = line.split()
            current = ""
            for w in words:
                candidate = f"{current} {w}".strip()
                if len(candidate) > 86 and current:
                    wrapped.append((current, 9.5, False))
                    current = w
                else:
                    current = candidate
            if current:
                wrapped.append((current, 9.5, False))

    commands = ["BT"]
    y = 760.0
    for text, size, bold in wrapped:
        if y < 48:
            break
        font_name = "/F2" if bold else "/F1"
        if text:
            commands.append(f"{font_name} {size} Tf")
            commands.append(f"1 0 0 1 50 {y:.1f} Tm")
            commands.append(f"({_pdf_escape(text)}) Tj")
        y -= size + (4.5 if bold else 3.2)
    commands.append("ET")
    stream = "\n".join(commands).encode("latin-1")

    objects = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        (
            b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R /F2 5 0 R >> >> /Contents 6 0 R >> endobj\n"
        ),
        b"4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
        b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >> endobj\n",
        (
            f"6 0 obj << /Length {len(stream)} >>\nstream\n".encode("latin-1")
            + stream
            + b"\nendstream\nendobj\n"
        ),
    ]

    pdf = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(pdf))
        pdf.extend(obj)
    xref_pos = len(pdf)
    pdf.extend(f"xref\n0 {len(offsets)}\n".encode("latin-1"))
    pdf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        pdf.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    pdf.extend(
        (
            f"trailer << /Size {len(offsets)} /Root 1 0 R >>\n"
            f"startxref\n{xref_pos}\n%%EOF\n"
        ).encode("latin-1")
    )
    path.write_bytes(bytes(pdf))


def write_resume_pdf(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = _resume_lines(data)
    try:
        from reportlab.lib.colors import HexColor
        from reportlab.lib.pagesizes import letter
        from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
        from reportlab.lib.units import inch
        from reportlab.platypus import HRFlowable, Paragraph, SimpleDocTemplate, Spacer

        doc = SimpleDocTemplate(
            str(path),
            pagesize=letter,
            leftMargin=0.65 * inch,
            rightMargin=0.65 * inch,
            topMargin=0.6 * inch,
            bottomMargin=0.6 * inch,
        )
        styles = getSampleStyleSheet()
        name_style = ParagraphStyle(
            "Name",
            parent=styles["Heading1"],
            fontSize=18,
            textColor=HexColor("#3B0764"),
            spaceAfter=4,
        )
        meta_style = ParagraphStyle(
            "Meta",
            parent=styles["Normal"],
            fontSize=9,
            textColor=HexColor("#4B5563"),
            spaceAfter=6,
        )
        sec_style = ParagraphStyle(
            "Section",
            parent=styles["Heading2"],
            fontSize=11,
            textColor=HexColor("#5B21B6"),
            spaceBefore=10,
            spaceAfter=4,
        )
        body_style = ParagraphStyle(
            "Body",
            parent=styles["Normal"],
            fontSize=9.5,
            leading=13.5,
            spaceAfter=2,
        )

        story = [
            Paragraph(data["name"], name_style),
            Paragraph(data["contact"], meta_style),
            Paragraph(f"<b>Target Role:</b> {data['target_role']}", body_style),
            HRFlowable(width="100%", thickness=1, color=HexColor("#DDD6FE"), spaceAfter=6),
        ]
        for title, items in [
            ("PROFESSIONAL SUMMARY", [data["summary"]]),
            ("TECHNICAL SKILLS", [data["skills"]]),
            ("EXPERIENCE", data["experience"]),
            ("PROJECTS", data["projects"]),
            ("EDUCATION", data["education"]),
            ("CERTIFICATIONS", data["certifications"]),
        ]:
            story.append(Paragraph(title, sec_style))
            for item in items:
                story.append(Paragraph(item, body_style))
            story.append(Spacer(1, 2))
        doc.build(story)
    except Exception:
        _write_minimal_pdf(path, lines)


def write_resume_docx(path: Path, data: dict) -> None:
    from docx import Document
    from docx.shared import Pt, RGBColor

    path.parent.mkdir(parents=True, exist_ok=True)
    doc = Document()

    title = doc.add_heading(data["name"], level=0)
    for run in title.runs:
        run.font.color.rgb = RGBColor(0x3B, 0x07, 0x64)

    p_meta = doc.add_paragraph(f"{data['contact']}\nTarget Role: {data['target_role']}")
    for run in p_meta.runs:
        run.font.size = Pt(9.5)

    sections = [
        ("PROFESSIONAL SUMMARY", [data["summary"]]),
        ("TECHNICAL SKILLS", [data["skills"]]),
        ("EXPERIENCE", data["experience"]),
        ("PROJECTS", data["projects"]),
        ("EDUCATION", data["education"]),
        ("CERTIFICATIONS", data["certifications"]),
    ]
    for sec_title, items in sections:
        h = doc.add_heading(sec_title, level=2)
        for run in h.runs:
            run.font.color.rgb = RGBColor(0x5B, 0x21, 0xB6)
        for item in items:
            p = doc.add_paragraph(item)
            for run in p.runs:
                run.font.size = Pt(10)

    doc.save(str(path))


def main() -> None:
    SEED_RESUMES_DIR.mkdir(parents=True, exist_ok=True)
    write_resume_pdf(SEED_RESUMES_DIR / ARJUN_DATA_ANALYST["filename"], ARJUN_DATA_ANALYST)
    write_resume_docx(SEED_RESUMES_DIR / PRIYA_FULLSTACK_DEV["filename"], PRIYA_FULLSTACK_DEV)
    write_resume_pdf(SEED_RESUMES_DIR / ROHAN_GENAI_FRESHER["filename"], ROHAN_GENAI_FRESHER)

    print(f"Generated 3 sample resumes in: {SEED_RESUMES_DIR}")
    if SEED_JOBS_CSV.exists():
        import csv

        with SEED_JOBS_CSV.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        print(f"Verified jobs corpus: {len(rows)} job postings in {SEED_JOBS_CSV}")
    else:
        print(f"WARNING: Missing jobs CSV at {SEED_JOBS_CSV}")


if __name__ == "__main__":
    main()
