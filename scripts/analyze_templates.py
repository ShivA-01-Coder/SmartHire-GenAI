"""Template catalog generator, thumbnail renderer & raw Instagram template analyzer.

Modes:
1. Default (no files in `data/raw_templates/`):
   Creates 43 distinct, curated resume templates (`T01`–`T43`) across 5 layout
   families in `data_seed/resume_templates/catalog.json` + crisp PNG thumbnails
   in `frontend/assets/template_previews/T01.png` .. `T43.png` using dummy student data.
2. Ingestion (`python scripts/analyze_templates.py --from-raw`):
   Scans `data/raw_templates/` for `.docx`, `.pdf`, `.png`, `.jpg`, `.jpeg` files,
   detects style/palette/sections, strips original personal info (emails, phones,
   social URLs) into clean placeholders for `.docx` copies, updates `catalog.json`,
   and regenerates dummy-data preview thumbnails.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

RAW_TEMPLATES_DIR = ROOT / "data" / "raw_templates"
CATALOG_DIR = ROOT / "data_seed" / "resume_templates"
CATALOG_JSON = CATALOG_DIR / "catalog.json"
SANITIZED_DOCX_DIR = CATALOG_DIR / "docx"
PREVIEWS_DIR = ROOT / "frontend" / "assets" / "template_previews"

# 43 distinct, curated templates covering popular ATS, fresher, tech, modern & executive layouts
_CURATED_SPECS: list[tuple[str, str, str, str, str, str, list[str]]] = [
    # (name, category, layout, primary_hex, accent_hex, font_family, optional_fields)
    ("Apex ATS Classic", "ATS Minimal", "ats_single", "#1E293B", "#334155", "Helvetica", ["certifications"]),
    ("Clarity One-Page", "ATS Minimal", "ats_single", "#0F172A", "#2563EB", "Helvetica", ["certifications"]),
    ("Ivory Academic Serif", "ATS Minimal", "ats_single", "#1F2937", "#475569", "Times-Roman", ["certifications", "achievements"]),
    ("Pure Linear CV", "ATS Minimal", "ats_single", "#111827", "#0F766E", "Helvetica", []),
    ("Metro Grid Clean", "ATS Minimal", "ats_single", "#1E3A8A", "#3B82F6", "Helvetica", ["certifications", "languages"]),
    ("Slate Minimalist Pro", "ATS Minimal", "ats_single", "#334155", "#64748B", "Helvetica", ["achievements"]),
    ("Oxford Serif Standard", "ATS Minimal", "ats_single", "#1C1917", "#57534E", "Times-Roman", ["certifications", "languages"]),
    ("Harbor Crisp ATS", "ATS Minimal", "ats_single", "#0C4A6E", "#0284C7", "Helvetica", ["certifications"]),
    ("Mono Dev Minimal", "ATS Minimal", "ats_single", "#18181B", "#3F3F46", "Courier", ["certifications"]),
    ("Summit Modern Header", "Modern Header", "modern_banner", "#0F172A", "#0EA5E9", "Helvetica", ["certifications"]),
    ("Teal Horizon Banner", "Modern Header", "modern_banner", "#115E59", "#14B8A6", "Helvetica", ["certifications", "languages"]),
    ("Royal Indigo Pulse", "Modern Header", "modern_banner", "#1E1B4B", "#6366F1", "Helvetica", ["achievements"]),
    ("Nordic Slate Wave", "Modern Header", "modern_banner", "#1E293B", "#38BDF8", "Helvetica", ["certifications"]),
    ("Emerald Career Crest", "Modern Header", "modern_banner", "#064E3B", "#10B981", "Helvetica", ["certifications", "achievements"]),
    ("Crimson Executive Bar", "Modern Header", "modern_banner", "#7F1D1D", "#DC2626", "Times-Roman", ["certifications"]),
    ("Cobalt Tech Header", "Modern Header", "modern_banner", "#1D4ED8", "#3B82F6", "Helvetica", ["certifications"]),
    ("Charcoal Gold Banner", "Modern Header", "modern_banner", "#18181B", "#CA8A04", "Helvetica", ["achievements", "languages"]),
    ("Plum Studio Modern", "Modern Header", "modern_banner", "#581C87", "#9333EA", "Helvetica", ["certifications"]),
    ("Azure Sidebar Pro", "Two-Column", "two_col_left", "#0F172A", "#0284C7", "Helvetica", ["certifications", "languages"]),
    ("Mint Left Rail", "Two-Column", "two_col_left", "#065F46", "#10B981", "Helvetica", ["languages"]),
    ("Graphite Split CV", "Two-Column", "two_col_left", "#1F2937", "#4F46E5", "Helvetica", ["certifications", "achievements"]),
    ("Navy Analyst Sidebar", "Two-Column", "two_col_left", "#172554", "#38BDF8", "Helvetica", ["certifications"]),
    ("Forest Sidebar Classic", "Two-Column", "two_col_left", "#14532D", "#22C55E", "Helvetica", ["languages"]),
    ("Obsidian Rail Modern", "Two-Column", "two_col_left", "#111827", "#64748B", "Helvetica", ["certifications", "languages"]),
    ("Deep Teal Split", "Two-Column", "two_col_left", "#134E4A", "#2DD4BF", "Helvetica", ["achievements"]),
    ("Indigo Accent Rail", "Two-Column", "two_col_left", "#312E81", "#818CF8", "Helvetica", ["certifications", "languages"]),
    ("Burgundy Right Rail", "Two-Column", "two_col_right", "#4C0519", "#E11D48", "Times-Roman", ["languages"]),
    ("Ocean Right Sidebar", "Two-Column", "two_col_right", "#0C4A6E", "#0EA5E9", "Helvetica", ["certifications"]),
    ("Steel Right Column", "Two-Column", "two_col_right", "#334155", "#0F172A", "Helvetica", ["certifications", "languages"]),
    ("Amber Accent Right", "Two-Column", "two_col_right", "#78350F", "#D97706", "Helvetica", ["achievements"]),
    ("Executive Split Navy", "Executive", "executive_split", "#0F172A", "#475569", "Times-Roman", ["certifications", "achievements"]),
    ("Boardroom Charcoal", "Executive", "executive_split", "#18181B", "#71717A", "Times-Roman", ["achievements", "languages"]),
    ("Heritage Emerald Exec", "Executive", "executive_split", "#064E3B", "#059669", "Times-Roman", ["certifications"]),
    ("Sapphire Leadership", "Executive", "executive_split", "#1E3A8A", "#2563EB", "Times-Roman", ["achievements"]),
    ("Titanium Director", "Executive", "executive_split", "#27272A", "#0284C7", "Helvetica", ["certifications", "languages"]),
    ("Campus Launchpad", "Fresher & Tech", "modern_banner", "#1E293B", "#06B6D4", "Helvetica", ["certifications", "achievements"]),
    ("Grad Portfolio Clean", "Fresher & Tech", "ats_single", "#0F766E", "#14B8A6", "Helvetica", ["achievements"]),
    ("Data Analyst Blueprint", "Fresher & Tech", "two_col_left", "#1E3A8A", "#0EA5E9", "Helvetica", ["certifications"]),
    ("GenAI Engineer Spec", "Fresher & Tech", "modern_banner", "#312E81", "#38BDF8", "Helvetica", ["certifications", "achievements"]),
    ("FullStack Grid Resume", "Fresher & Tech", "two_col_right", "#0F172A", "#10B981", "Helvetica", ["certifications"]),
    ("Intern Spotlight ATS", "Fresher & Tech", "ats_single", "#374151", "#2563EB", "Helvetica", ["achievements", "languages"]),
    ("Cloud Ops Compact", "Fresher & Tech", "two_col_left", "#0C4A6E", "#38BDF8", "Helvetica", ["certifications", "languages"]),
    ("First Role Classic", "Fresher & Tech", "executive_split", "#1F2937", "#0F766E", "Helvetica", ["certifications", "achievements"]),
]

BASE_REQUIRED_FIELDS = [
    "first_name",
    "last_name",
    "target_role",
    "email",
    "phone",
    "location",
    "linkedin",
    "github",
    "portfolio",
    "summary",
    "skills",
    "education",
    "experience",
    "projects",
]

# Patterns for sanitizing third-party personal data in raw `.docx` templates
_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_PHONE_RE = re.compile(r"(?:\+?\d{1,3}[\s-]?)?\(?\d{3,5}\)?[\s.-]?\d{3,5}[\s.-]?\d{3,5}\b")
_LINKEDIN_RE = re.compile(r"(?:https?://)?(?:www\.)?linkedin\.com/in/[\w-]+/?", re.I)
_GITHUB_RE = re.compile(r"(?:https?://)?(?:www\.)?github\.com/[\w-]+/?", re.I)


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    if len(h) != 6:
        return (15, 23, 42)
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def _mix_white(rgb: tuple[int, int, int], factor: float = 0.88) -> tuple[int, int, int]:
    return tuple(int(c + (255 - c) * factor) for c in rgb)  # type: ignore[return-value]


_EXAMPLE_PROFILES: list[tuple[str, str, str, str, str, str, str]] = [
    # (full_name, role, city, college, company, skills, project)
    ("Ananya Rao", "Junior Data Analyst", "Bengaluru, IN", "RV College of Engg (2026)", "FinEdge Analytics", "SQL, Power BI, Python, Excel, Pandas", "Retail Sales KPI Dashboard"),
    ("Karthik Nair", "Full Stack Developer", "Mumbai, IN", "DJ Sanghvi College (2026)", "CloudNest Tech", "React, Node.js, TypeScript, PostgreSQL", "Campus Event & Club Portal"),
    ("Meera Iyer", "Generative AI Engineer", "Pune, IN", "PICT Pune (2026)", "NovaLabs AI", "Python, LangChain, RAG, FAISS, Gemini", "SmartHire RAG Career Mentor"),
    ("Vikram Desai", "Backend Engineer", "Hyderabad, IN", "IIIT Hyderabad (2025)", "ByteScale Systems", "Python, FastAPI, Docker, Redis, SQL", "Order Fulfillment REST API"),
    ("Sneha Patil", "Business Analyst", "Pune, IN", "MIT-WPU Pune (2026)", "AdvisoryCore India", "SQL, Excel, Tableau, Power BI, Agile", "Customer Churn Root-Cause Study"),
    ("Rahul Verma", "Machine Learning Engineer", "Gurugram, IN", "DTU Delhi (2025)", "TensorPeak Labs", "Python, Scikit-learn, XGBoost, MLflow", "Fraud Risk Scoring Pipeline"),
    ("Divya Menon", "Frontend Developer", "Chennai, IN", "SSN College (2026)", "PixelCraft Studio", "React, TypeScript, Tailwind CSS, HTML", "Accessible Design System UI"),
    ("Siddharth Joshi", "Cloud / DevOps Engineer", "Noida, IN", "Jaypee Institute (2025)", "SkyGrid Cloud", "AWS, Docker, Kubernetes, Terraform, CI/CD", "Zero-Downtime App Pipeline"),
    ("Priya Sharma", "Data Scientist", "Bengaluru, IN", "PES University (2025)", "InsightPulse AI", "Python, Statistics, NLP, PyTorch, SQL", "Ticket Intent Classifier"),
    ("Aditya Kulkarni", "Python Developer", "Pune, IN", "COEP Tech (2026)", "CodeFlow India", "Python, Django, Flask, PostgreSQL, Git", "Automated Invoice Parser"),
    ("Neha Reddy", "Product Analyst", "Hyderabad, IN", "CBIT Hyderabad (2025)", "QuickCart Labs", "SQL, Mixpanel, Tableau, A/B Testing", "Checkout Funnel Optimization"),
    ("Aravind Kumar", "QA Automation Engineer", "Chennai, IN", "VIT Vellore (2026)", "TestShield Tech", "Playwright, Selenium, Pytest, Postman", "E2E Regression Suite"),
    ("Ishita Gupta", "Cybersecurity Analyst", "Delhi, IN", "NSUT Delhi (2025)", "SecureOps India", "Linux, SIEM, Splunk, OWASP, Python", "Web Vulnerability Scanner"),
    ("Rohan Shetty", "Data Engineer", "Bengaluru, IN", "BMSCE Bengaluru (2025)", "DataBridge Tech", "SQL, PySpark, Airflow, AWS S3, ETL", "Streaming Clickstream ETL"),
    ("Kavya Krishnan", "UI/UX Designer", "Kochi, IN", "CUSAT Kochi (2026)", "FlowUX Studio", "Figma, Prototyping, Wireframing, A11y", "Student Career Portal Redesign"),
    ("Nikhil Bansal", "Software Engineer I", "Noida, IN", "IIIT Delhi (2025)", "CoreStack Tech", "Java, Spring Boot, DSA, SQL, Docker", "Distributed Rate Limiter"),
    ("Pooja Hegde", "BI Developer", "Bengaluru, IN", "MSRIT Bengaluru (2025)", "MetricWorks", "Power BI, DAX, SQL Server, Azure ETL", "Executive Margin Tracker"),
    ("Varun Kapoor", "NLP & RAG Specialist", "Gurugram, IN", "BITS Pilani (2025)", "LexiAI Labs", "Python, LLMs, LangChain, FAISS, Eval", "Policy Docs Grounded Q&A"),
    ("Tanvi Deshmukh", "Android Developer", "Pune, IN", "VIT Pune (2026)", "AppOrbit Labs", "Kotlin, Jetpack Compose, MVVM, Git", "Campus Transit Live App"),
    ("Harsh Agarwal", "Operations Analyst", "Jaipur, IN", "MNIT Jaipur (2026)", "SwiftLogix", "Excel, SQL, Power BI, Forecasting", "Warehouse SLA Tracker"),
]


def _load_ttf(font_family: str, bold: bool, size: int):
    """Load crisp Windows/system TrueType font matching the template font family."""
    from PIL import ImageFont

    candidates: dict[tuple[str, bool], list[str]] = {
        ("Helvetica", False): ["C:/Windows/Fonts/arial.ttf", "DejaVuSans.ttf"],
        ("Helvetica", True): ["C:/Windows/Fonts/arialbd.ttf", "DejaVuSans-Bold.ttf"],
        ("Times-Roman", False): ["C:/Windows/Fonts/times.ttf", "DejaVuSerif.ttf"],
        ("Times-Roman", True): ["C:/Windows/Fonts/timesbd.ttf", "DejaVuSerif-Bold.ttf"],
        ("Courier", False): ["C:/Windows/Fonts/cour.ttf", "DejaVuSansMono.ttf"],
        ("Courier", True): ["C:/Windows/Fonts/courbd.ttf", "DejaVuSansMono-Bold.ttf"],
    }
    key = (font_family if font_family in {"Helvetica", "Times-Roman", "Courier"} else "Helvetica", bold)
    for path in candidates[key]:
        try:
            return ImageFont.truetype(path, size=size)
        except Exception:
            continue
    return ImageFont.load_default()


def _wrap_px(draw, text: str, font, max_w: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    cur = ""
    for w in words:
        cand = f"{cur} {w}".strip()
        if draw.textlength(cand, font=font) <= max_w or not cur:
            cur = cand
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def _example_for_template(meta: dict) -> dict:
    """Pick a distinct realistic fictional student example for each template card."""
    try:
        idx = int(re.sub(r"\D+", "", meta["template_id"])) - 1
    except ValueError:
        idx = 0
    full_name, role, city, college, company, skills, project = _EXAMPLE_PROFILES[idx % len(_EXAMPLE_PROFILES)]
    slug = full_name.lower().replace(" ", ".")
    handle = full_name.lower().replace(" ", "-")
    return {
        "name": full_name,
        "role": role,
        "email": f"{slug}@example.com",
        "phone": f"+91-98000-{10100 + idx * 17}",
        "city": city,
        "linkedin": f"linkedin.com/in/{handle}",
        "github": f"github.com/{handle}",
        "college": college,
        "cgpa": f"CGPA {8.1 + (idx % 9) * 0.1:.1f}/10",
        "company": company,
        "skills": [s.strip() for s in skills.split(",") if s.strip()],
        "project": project,
        "summary": (
            f"Detail-oriented {role} graduate skilled in {', '.join(s.strip() for s in skills.split(',')[:3])}. "
            f"Delivered real projects including {project} with measurable impact."
        ),
        "exp_bullets": [
            f"Built automated workflows at {company}, cutting manual effort by 35%.",
            f"Collaborated in agile sprints using Git and delivered weekly insights.",
        ],
        "proj_bullets": [
            f"Designed and deployed {project} using {skills.split(',')[0].strip()} & {skills.split(',')[1].strip()}.",
            "Documented clean README, tests, and live demo for recruiters.",
        ],
    }


def _render_thumbnail(meta: dict, out_path: Path) -> None:
    """Render a crisp 600x776 real readable EXAMPLE resume preview card (no dummy bars)."""
    from PIL import Image, ImageDraw

    w, h = 600, 776
    img = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    primary = _hex_to_rgb(meta["primary_color"])
    accent = _hex_to_rgb(meta["accent_color"])
    tint = _mix_white(primary, 0.92)
    text_dark = (15, 23, 42)
    text_body = (51, 65, 85)
    text_muted = (100, 116, 139)

    ff = meta.get("font_family", "Helvetica")
    f_name_lg = _load_ttf(ff, True, 29)
    f_name_md = _load_ttf(ff, True, 22)
    f_role = _load_ttf(ff, False, 15)
    f_cnt = _load_ttf(ff, False, 11)
    f_sec = _load_ttf(ff, True, 12)
    f_item = _load_ttf(ff, True, 12)
    f_body = _load_ttf(ff, False, 11)

    ex = _example_for_template(meta)
    layout = meta["layout"]

    def draw_section(x0: int, y0: int, width: int, heading: str, items: list[tuple[str, bool]]) -> int:
        cy = y0
        if cy > h - 42:
            return cy
        draw.text((x0, cy), heading.upper(), font=f_sec, fill=accent)
        cy += 17
        draw.line([x0, cy, x0 + width, cy], fill=accent, width=2)
        cy += 8
        for txt, is_bold in items:
            font = f_item if is_bold else f_body
            color = text_dark if is_bold else text_body
            for line in _wrap_px(draw, txt, font, width):
                if cy > h - 24:
                    return cy
                draw.text((x0, cy), line, font=font, fill=color)
                cy += 15 if not is_bold else 16
        return cy + 12

    def draw_main_body(x0: int, y0: int, width: int, include_skills: bool = True, include_extras: bool = True) -> None:
        cy = draw_section(x0, y0, width, "Summary", [(ex["summary"], False)])
        cy = draw_section(
            x0,
            cy,
            width,
            "Experience",
            [
                (f"{ex['role']} Intern  |  {ex['company']} (2025)", True),
                *((f"• {b}", False) for b in ex["exp_bullets"]),
            ],
        )
        cy = draw_section(
            x0,
            cy,
            width,
            "Projects",
            [
                (f"{ex['project']}  ({', '.join(ex['skills'][:3])})", True),
                *((f"• {b}", False) for b in ex["proj_bullets"]),
            ],
        )
        cy = draw_section(
            x0,
            cy,
            width,
            "Education",
            [(f"B.Tech / B.E.  |  {ex['college']}  |  {ex['cgpa']}", True)],
        )
        if include_skills:
            cy = draw_section(x0, cy, width, "Skills", [(", ".join(ex["skills"]), False)])
        if include_extras:
            if "certifications" in meta.get("optional_fields", []):
                cy = draw_section(
                    x0,
                    cy,
                    width,
                    "Certifications",
                    [(f"• Certified {ex['role']} Foundations (2025)", False)],
                )
            if "achievements" in meta.get("optional_fields", []) and cy < h - 55:
                cy = draw_section(
                    x0,
                    cy,
                    width,
                    "Achievements",
                    [("• Finalist — National College Tech Hackathon (2025)", False)],
                )
            if "languages" in meta.get("optional_fields", []) and cy < h - 45:
                draw_section(x0, cy, width, "Languages", [("English, Hindi", False)])

    if layout == "modern_banner":
        draw.rectangle([0, 0, w, 126], fill=primary)
        draw.text((34, 24), ex["name"], font=f_name_lg, fill=(255, 255, 255))
        draw.text((34, 60), ex["role"], font=f_role, fill=_mix_white(accent, 0.55))
        cnt = f"{ex['email']}  |  {ex['phone']}  |  {ex['city']}"
        links = f"{ex['linkedin']}  |  {ex['github']}"
        draw.text((34, 84), cnt, font=f_cnt, fill=_mix_white(primary, 0.72))
        draw.text((34, 100), links, font=f_cnt, fill=_mix_white(primary, 0.72))
        draw.rectangle([0, 126, w, 132], fill=accent)
        draw_main_body(34, 152, w - 68, include_skills=True)

    elif layout == "two_col_left":
        rail_w = 198
        draw.rectangle([0, 0, rail_w, h], fill=primary)
        y = 34
        for part in _wrap_px(draw, ex["name"], f_name_md, rail_w - 30):
            draw.text((18, y), part, font=f_name_md, fill=(255, 255, 255))
            y += 26
        draw.text((18, y + 2), ex["role"], font=f_cnt, fill=_mix_white(accent, 0.55))
        y += 38

        def rail_head(title: str, ry: int) -> int:
            draw.text((18, ry), title.upper(), font=f_sec, fill=_mix_white(accent, 0.55))
            ry += 16
            draw.line([18, ry, rail_w - 18, ry], fill=_mix_white(primary, 0.35), width=1)
            return ry + 8

        y = rail_head("Contact", y)
        for line in (ex["email"], ex["phone"], ex["city"], ex["linkedin"], ex["github"]):
            for wl in _wrap_px(draw, line, f_cnt, rail_w - 32):
                draw.text((18, y), wl, font=f_cnt, fill=(226, 232, 240))
                y += 15
        y += 16
        y = rail_head("Skills", y)
        for sk in ex["skills"]:
            draw.text((18, y), f"• {sk}", font=f_body, fill=(226, 232, 240))
            y += 17
        if "certifications" in meta.get("optional_fields", []):
            y += 16
            y = rail_head("Certifications", y)
            for wl in _wrap_px(draw, f"{ex['role']} Foundations", f_cnt, rail_w - 32):
                draw.text((18, y), wl, font=f_cnt, fill=(226, 232, 240))
                y += 15
        if "languages" in meta.get("optional_fields", []):
            y += 16
            y = rail_head("Languages", y)
            draw.text((18, y), "English, Hindi", font=f_cnt, fill=(226, 232, 240))

        draw_main_body(rail_w + 26, 36, w - rail_w - 50, include_skills=False, include_extras=False)

    elif layout == "two_col_right":
        main_w = 382
        draw.rectangle([main_w, 0, w, h], fill=tint)
        draw.line([main_w, 0, main_w, h], fill=accent, width=3)
        draw.text((28, 30), ex["name"], font=f_name_lg, fill=primary)
        draw.text((28, 66), ex["role"], font=f_role, fill=accent)
        draw_main_body(28, 102, main_w - 48, include_skills=False, include_extras=False)

        rx = main_w + 18
        rw = w - main_w - 34
        ry = 36
        ry = draw_section(
            rx,
            ry,
            rw,
            "Contact",
            [(ex["email"], False), (ex["phone"], False), (ex["city"], False), (ex["linkedin"], False), (ex["github"], False)],
        )
        ry = draw_section(rx, ry, rw, "Skills", [(f"• {s}", False) for s in ex["skills"]])
        if "certifications" in meta.get("optional_fields", []):
            ry = draw_section(rx, ry, rw, "Certifications", [(f"• {ex['role']} Cert", False)])
        if "languages" in meta.get("optional_fields", []):
            draw_section(rx, ry, rw, "Languages", [("English, Hindi", False)])

    elif layout == "executive_split":
        draw.rectangle([0, 0, w, 10], fill=primary)
        draw.text((34, 30), ex["name"], font=f_name_lg, fill=primary)
        draw.text((34, 65), ex["role"], font=f_role, fill=accent)
        right_lines = [ex["email"], ex["phone"], ex["city"], ex["linkedin"]]
        ry = 28
        for rl in right_lines:
            tw = draw.textlength(rl, font=f_cnt)
            draw.text((w - 34 - tw, ry), rl, font=f_cnt, fill=text_muted)
            ry += 15
        draw.line([34, 100, w - 34, 100], fill=primary, width=3)
        draw_main_body(34, 120, w - 68, include_skills=True)

    else:  # ats_single
        nw = draw.textlength(ex["name"], font=f_name_lg)
        draw.text(((w - nw) / 2, 26), ex["name"], font=f_name_lg, fill=primary)
        rw = draw.textlength(ex["role"], font=f_role)
        draw.text(((w - rw) / 2, 62), ex["role"], font=f_role, fill=accent)
        cnt = f"{ex['email']}  |  {ex['phone']}  |  {ex['city']}"
        cw = draw.textlength(cnt, font=f_cnt)
        draw.text(((w - cw) / 2, 86), cnt, font=f_cnt, fill=text_muted)
        ln = f"{ex['linkedin']}  |  {ex['github']}"
        lw = draw.textlength(ln, font=f_cnt)
        draw.text(((w - lw) / 2, 102), ln, font=f_cnt, fill=text_muted)
        draw.line([34, 124, w - 34, 124], fill=primary, width=2)
        draw_main_body(34, 140, w - 68, include_skills=True)

    draw.rectangle([0, 0, w - 1, h - 1], outline=(203, 213, 225), width=2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


def _detect_dominant_color(image_path: Path) -> str:
    """Estimate primary non-white brand color from an image template."""
    from PIL import Image

    im = Image.open(image_path).convert("RGB").resize((80, 100))
    pixels = [
        p
        for p in im.getdata()
        if not (p[0] > 235 and p[1] > 235 and p[2] > 235)
    ]
    if not pixels:
        return "#1E293B"
    # Bucket colors crudely and pick most frequent dark/saturated tone
    buckets: dict[tuple[int, int, int], int] = {}
    for r, g, b in pixels:
        key = (r // 32 * 32, g // 32 * 32, b // 32 * 32)
        buckets[key] = buckets.get(key, 0) + 1
    dom = max(buckets.items(), key=lambda kv: kv[1])[0]
    return f"#{dom[0]:02X}{dom[1]:02X}{dom[2]:02X}"


def _sanitize_docx_copy(src_path: Path, dst_path: Path) -> list[str]:
    """Copy a raw `.docx` template while stripping original PII into placeholders."""
    from docx import Document

    doc = Document(str(src_path))
    detected_sections: set[str] = set()
    section_map = {
        "certif": "certifications",
        "achiev": "achievements",
        "award": "achievements",
        "language": "languages",
    }

    def scrub(text: str) -> str:
        out = _EMAIL_RE.sub("{{email}}", text)
        out = _LINKEDIN_RE.sub("{{linkedin}}", out)
        out = _GITHUB_RE.sub("{{github}}", out)
        out = _PHONE_RE.sub("{{phone}}", out)
        return out

    for p in doc.paragraphs:
        low = p.text.lower()
        for k, v in section_map.items():
            if k in low:
                detected_sections.add(v)
        if p.text:
            new_text = scrub(p.text)
            if new_text != p.text:
                for run in p.runs:
                    run.text = scrub(run.text)

    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                for p in cell.paragraphs:
                    low = p.text.lower()
                    for k, v in section_map.items():
                        if k in low:
                            detected_sections.add(v)
                    if p.text:
                        for run in p.runs:
                            run.text = scrub(run.text)

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(dst_path))
    return sorted(detected_sections)


def generate_curated_catalog() -> list[dict]:
    CATALOG_DIR.mkdir(parents=True, exist_ok=True)
    PREVIEWS_DIR.mkdir(parents=True, exist_ok=True)

    catalog: list[dict] = []
    for idx, (name, cat, layout, primary, accent, font_fam, opt_fields) in enumerate(_CURATED_SPECS, start=1):
        tid = f"T{idx:02d}"
        preview_rel = f"frontend/assets/template_previews/{tid}.png"
        meta = {
            "template_id": tid,
            "name": name,
            "category": cat,
            "layout": layout,
            "primary_color": primary,
            "accent_color": accent,
            "font_family": font_fam,
            "source_format": "generated",
            "sanitized_docx": "",
            "required_fields": BASE_REQUIRED_FIELDS + opt_fields,
            "optional_fields": opt_fields,
            "preview_image": preview_rel,
            "description": f"{cat} layout using {layout.replace('_', ' ')} structure with {font_fam} typography.",
        }
        _render_thumbnail(meta, ROOT / preview_rel)
        catalog.append(meta)

    CATALOG_JSON.write_text(json.dumps(catalog, indent=2), encoding="utf-8")
    return catalog


def ingest_raw_templates(ats_friendly: bool = True) -> list[dict]:
    """Analyze & sanitize raw template files placed in `data/raw_templates/`.

    When `ats_friendly=True` (default), every imported template is normalized into
    a clean single-column ATS-friendly layout with standard headings, ATS-safe
    typography (`Helvetica` / `Times-Roman`), no photo slots, and stripped PII.
    """
    if not RAW_TEMPLATES_DIR.exists():
        print(f"No folder found at {RAW_TEMPLATES_DIR}. Generating curated 43-template catalog instead.")
        return generate_curated_catalog()

    supported = {".docx", ".pdf", ".png", ".jpg", ".jpeg", ".webp"}
    files = sorted(p for p in RAW_TEMPLATES_DIR.iterdir() if p.is_file() and p.suffix.lower() in supported)
    if not files:
        print(f"No template files found in {RAW_TEMPLATES_DIR}. Generating curated 43-template catalog instead.")
        return generate_curated_catalog()

    CATALOG_DIR.mkdir(parents=True, exist_ok=True)
    PREVIEWS_DIR.mkdir(parents=True, exist_ok=True)
    layouts = ["ats_single", "modern_banner", "two_col_left", "two_col_right", "executive_split"]
    cats = ["ATS Minimal", "Modern Header", "Two-Column", "Executive", "Fresher & Tech"]
    ats_safe_layouts = ["ats_single", "modern_banner", "executive_split"]

    catalog: list[dict] = []
    for idx, path in enumerate(files, start=1):
        tid = f"T{idx:02d}"
        ext = path.suffix.lower().lstrip(".")
        opt_fields: list[str] = ["certifications"]
        primary = "#1E293B"
        sanitized_docx_rel = ""

        if ext == "docx":
            dst = SANITIZED_DOCX_DIR / f"{tid}.docx"
            detected = _sanitize_docx_copy(path, dst)
            if detected:
                opt_fields = detected
            # When enforcing ATS-friendly mode, export via clean single-column generator
            # rather than keeping complex multi-column tables/textboxes from the source DOCX.
            if not ats_friendly:
                sanitized_docx_rel = f"data_seed/resume_templates/docx/{tid}.docx"
        elif ext in {"png", "jpg", "jpeg", "webp"}:
            primary = _detect_dominant_color(path)
        elif ext == "pdf":
            from pypdf import PdfReader

            txt = "\n".join((p.extract_text() or "") for p in PdfReader(str(path)).pages).lower()
            opt_fields = [
                f for f, kw in [("certifications", "certif"), ("achievements", "achiev"), ("languages", "language")] if kw in txt
            ] or ["certifications"]

        if ats_friendly:
            layout = ats_safe_layouts[(idx - 1) % len(ats_safe_layouts)]
            cat = "ATS Minimal" if layout == "ats_single" else ("Modern Header" if layout == "modern_banner" else "Executive")
            font_family = "Times-Roman" if (idx % 4 == 0) else "Helvetica"
            desc = (
                f"Converted from {ext.upper()} into an ATS-friendly single-column layout "
                f"(standard headings, {font_family}, no photos/tables, PII sanitized)."
            )
        else:
            layout = layouts[(idx - 1) % len(layouts)]
            cat = cats[(idx - 1) % len(cats)]
            font_family = "Helvetica"
            desc = f"Imported from {ext.upper()} template and sanitized with placeholders."

        clean_name = re.sub(r"[_-]+", " ", path.stem).strip().title()
        preview_rel = f"frontend/assets/template_previews/{tid}.png"

        meta = {
            "template_id": tid,
            "name": clean_name or f"Template {tid}",
            "category": cat,
            "layout": layout,
            "primary_color": primary,
            "accent_color": "#0284C7",
            "font_family": font_family,
            "source_format": ext,
            "sanitized_docx": sanitized_docx_rel,
            "required_fields": BASE_REQUIRED_FIELDS + opt_fields,
            "optional_fields": opt_fields,
            "preview_image": preview_rel,
            "description": desc,
        }
        _render_thumbnail(meta, ROOT / preview_rel)
        catalog.append(meta)

    CATALOG_JSON.write_text(json.dumps(catalog, indent=2), encoding="utf-8")
    return catalog


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze/generate SmartHire 43 resume templates.")
    parser.add_argument("--from-raw", action="store_true", help="Ingest raw templates from data/raw_templates/")
    parser.add_argument(
        "--preserve-raw-layout",
        action="store_true",
        help="Keep raw DOCX layout instead of normalizing to ATS-friendly single-column.",
    )
    args = parser.parse_args()

    catalog = (
        ingest_raw_templates(ats_friendly=not args.preserve_raw_layout)
        if args.from_raw
        else generate_curated_catalog()
    )
    print(f"Ready: {len(catalog)} templates saved to {CATALOG_JSON}")
    print(f"Thumbnails saved to {PREVIEWS_DIR}")


if __name__ == "__main__":
    main()
