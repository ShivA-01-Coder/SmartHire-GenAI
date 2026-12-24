"""Deterministic ATS Writing Score, Keyword Matcher & Cover Letter Generator.

Inspired by open-source best practices from `srbhr/Resume-Matcher` and
`devcelio/resume-template`:
- Fast, zero-cost local ATS scorecard (0-100) evaluating weak bullet openers,
  quantified impact, contact completeness, section structure, and word count.
- Side-by-side Job Description keyword extraction and matched/missing overlap.
- Grounded, truthful Gemini cover letter generator protected by Module 5 guardrails.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from backend.llm import extract_response_text, get_llm
from backend.parsing.resume_parser import ResumeProfile
from backend.safety.guardrails import check_input_safety

# Weak passive bullet openers to flag (Resume-Matcher critic style)
_WEAK_OPENERS: tuple[str, ...] = (
    "responsible for",
    "worked on",
    "helped with",
    "helped in",
    "assisted in",
    "assisted with",
    "involved in",
    "tasked with",
    "participated in",
    "was part of",
    "did ",
    "made ",
)

_STRONG_ACTION_VERBS: set[str] = {
    "built", "designed", "developed", "engineered", "implemented", "created",
    "analyzed", "automated", "optimized", "reduced", "increased", "improved",
    "delivered", "launched", "deployed", "integrated", "streamlined", "led",
    "architected", "trained", "evaluated", "migrated", "refactored", "published",
    "resolved", "accelerated", "authored", "benchmarked", "validated", "visualized",
}

_STOPWORDS: set[str] = {
    "the", "and", "for", "with", "that", "this", "from", "your", "will", "have",
    "been", "were", "what", "when", "where", "which", "while", "into", "about",
    "using", "used", "work", "team", "role", "jobs", "good", "strong", "ability",
    "experience", "years", "year", "skills", "skill", "must", "should", "across",
    "build", "building", "help", "support", "ensure", "related", "including",
    "knowledge", "understanding", "working", "strong", "plus", "preferred", "required",
}

_KNOWN_MULTIWORD_TERMS: tuple[str, ...] = (
    "power bi", "machine learning", "deep learning", "data analysis", "data science",
    "data visualization", "data structures", "system design", "natural language",
    "prompt engineering", "vector database", "vector databases", "semantic search",
    "spring boot", "rest api", "rest apis", "api testing", "unit testing",
    "a/b testing", "ci/cd", "github actions", "tailwind css", "react native",
    "sql server", "google analytics", "feature engineering", "time series",
    "stakeholder management", "business intelligence", "jetpack compose",
    "azure data factory", "apache spark", "causal inference", "responsible ai",
    "microsoft excel", "advanced excel", "hypothesis testing", "cohort analysis",
    "linear algebra", "incident response", "data warehousing", "data modeling",
)

_METRIC_RE = re.compile(r"(\d+\s*%|\d+\+|\b\d{1,3}(?:,\d{3})+\b|\b\d+[kKmMbB]\b|\$\s*\d+|\b\d+\s*(?:x|hrs?|hours?|days?|weeks?|months?|users?|records?|rows?|pages?|apis?|tests?|clients?|projects?|models?)\b)", re.I)


@dataclass
class ATSScoreBreakdown:
    """Comprehensive 0-100 ATS writing and readiness scorecard."""

    total_score: int
    contact_score: int
    section_score: int
    bullet_score: int
    impact_score: int
    length_score: int
    word_count: int
    quantified_bullets: int
    weak_openers_found: list[str] = field(default_factory=list)
    missing_contact_items: list[str] = field(default_factory=list)
    missing_sections: list[str] = field(default_factory=list)
    tips: list[str] = field(default_factory=list)


@dataclass
class JDKeywordMatch:
    """Keyword overlap between a resume and a target job description."""

    match_percent: int
    matched: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)


def _extract_bullets(resume_text: str) -> list[str]:
    bullets: list[str] = []
    for line in (resume_text or "").splitlines():
        s = line.strip()
        if s.startswith(("-", "•", "*")) and len(s) > 8:
            bullets.append(s.lstrip("-•* ").strip())
    return bullets


def compute_ats_score(resume_text: str, profile: ResumeProfile | None = None) -> ATSScoreBreakdown:
    """Score resume quality & ATS readiness (0-100) locally without any API call."""
    text = (resume_text or "").strip()
    lower = text.lower()
    words = re.findall(r"\b\w+\b", text)
    word_count = len(words)

    # 1. Contact completeness (20 pts)
    missing_contact: list[str] = []
    contact_pts = 0
    has_email = bool(profile and profile.email) or bool(re.search(r"[\w.+-]+@[\w-]+\.[\w.-]+", text))
    has_phone = bool(profile and profile.phone) or bool(re.search(r"(?:\+?\d{1,3}[\s-]?)?\d{5}[\s-]?\d{5}|\d{3}[\s.-]\d{3}[\s.-]\d{4}", text))
    has_linkedin = "linkedin.com" in lower or "linkedin" in lower
    has_github_or_port = "github.com" in lower or "portfolio" in lower or "github" in lower

    if has_email:
        contact_pts += 6
    else:
        missing_contact.append("Email")
    if has_phone:
        contact_pts += 5
    else:
        missing_contact.append("Phone")
    if has_linkedin:
        contact_pts += 5
    else:
        missing_contact.append("LinkedIn URL")
    if has_github_or_port:
        contact_pts += 4
    else:
        missing_contact.append("GitHub / Portfolio")

    # 2. Standard ATS sections (25 pts)
    section_checks = {
        "Summary": ("summary", "objective", "profile", "about me"),
        "Skills": ("skills", "technologies", "tech stack"),
        "Experience": ("experience", "internship", "employment"),
        "Projects": ("projects", "academic projects"),
        "Education": ("education", "b.tech", "b.e.", "b.sc", "degree", "university", "college"),
    }
    missing_sections: list[str] = []
    section_pts = 0
    for sec_name, keys in section_checks.items():
        if any(k in lower for k in keys):
            section_pts += 5
        else:
            missing_sections.append(sec_name)

    # 3. Bullet quality & weak opener check (25 pts)
    bullets = _extract_bullets(text)
    candidate_lines = bullets if bullets else [
        ln.strip() for ln in text.splitlines() if len(ln.strip()) > 8
    ]
    weak_found: list[str] = []
    strong_count = 0
    for b in candidate_lines:
        b_low = b.lower()
        first_word = re.findall(r"[a-z]+", b_low)
        if any(b_low.startswith(w) or f" {w} " in b_low for w in _WEAK_OPENERS):
            weak_found.append(b)
        if first_word and first_word[0] in _STRONG_ACTION_VERBS:
            strong_count += 1

    if not candidate_lines:
        bullet_pts = 10
    else:
        penalty = min(15, len(weak_found) * 4)
        bonus = min(10, strong_count * 2)
        bullet_pts = max(5, min(25, 18 - penalty + bonus))

    # 4. Quantified impact metrics (15 pts)
    quantified = sum(1 for b in bullets if _METRIC_RE.search(b))
    if not bullets:
        quantified = len(_METRIC_RE.findall(text))
    impact_pts = min(15, quantified * 4)

    # 5. One-page student length sweet spot (15 pts)
    if 220 <= word_count <= 700:
        length_pts = 15
    elif 140 <= word_count < 220 or 700 < word_count <= 950:
        length_pts = 10
    else:
        length_pts = 5

    total = max(0, min(100, contact_pts + section_pts + bullet_pts + impact_pts + length_pts))

    tips: list[str] = []
    if missing_contact:
        tips.append(f"Add missing contact details: {', '.join(missing_contact)}.")
    if missing_sections:
        tips.append(f"Add standard ATS headings: {', '.join(missing_sections)}.")
    if weak_found:
        tips.append(
            f"Replace {len(weak_found)} weak opener(s) (e.g., 'Worked on', 'Responsible for') "
            "with strong action verbs like 'Built', 'Analyzed', 'Automated', or 'Deployed'."
        )
    if quantified < 2:
        tips.append("Add numbers to at least 2–3 bullets (e.g., '40K+ rows', '35% faster', '0.93 F1').")
    if word_count > 750:
        tips.append("Trim filler text so a student/fresher CV fits cleanly onto 1 page (~300–650 words).")
    elif word_count < 200:
        tips.append("Expand your project and internship bullets with tools used and outcomes.")
    if not tips:
        tips.append("Strong ATS baseline! Now tailor keywords for each specific job description.")

    return ATSScoreBreakdown(
        total_score=total,
        contact_score=contact_pts,
        section_score=section_pts,
        bullet_score=bullet_pts,
        impact_score=impact_pts,
        length_score=length_pts,
        word_count=word_count,
        quantified_bullets=quantified,
        weak_openers_found=weak_found[:5],
        missing_contact_items=missing_contact,
        missing_sections=missing_sections,
        tips=tips,
    )


def extract_jd_keywords(job_description: str, max_terms: int = 24) -> list[str]:
    """Extract high-signal technical & role keywords from a job description."""
    text = job_description or ""
    lower = text.lower()
    found: list[str] = []
    seen: set[str] = set()

    # 1. Explicit "Required Skills:" / "Skills:" line if present
    for line in text.splitlines():
        if line.lower().strip().startswith(("required skills:", "skills:", "key skills:")):
            raw_list = line.split(":", 1)[1]
            for item in raw_list.split(","):
                clean = item.strip()
                if clean and clean.lower() not in seen:
                    seen.add(clean.lower())
                    found.append(clean)

    # 2. Known high-value multi-word tech terms
    for term in _KNOWN_MULTIWORD_TERMS:
        if term in lower and term not in seen:
            seen.add(term)
            found.append(term.title() if len(term) > 4 else term.upper())

    # 3. Important capitalized acronyms/tools (SQL, AWS, Docker, React, Python, etc.)
    for token in re.findall(r"\b[A-Za-z][A-Za-z0-9+#./-]{1,20}\b", text):
        t_low = token.lower().strip(".,;:")
        if t_low in _STOPWORDS or t_low in seen or len(t_low) < 2:
            continue
        if token.isupper() and 2 <= len(token) <= 6:
            seen.add(t_low)
            found.append(token)
        elif token[0].isupper() and any(ch.isupper() for ch in token[1:]):
            # CamelCase / FastAPI / PyTorch / LangChain / GitHub / PowerBI / PostgreSQL
            seen.add(t_low)
            found.append(token)

    return found[:max_terms]


def compare_resume_to_jd_keywords(resume_text: str, job_description: str) -> JDKeywordMatch:
    """Compare JD keywords against the candidate resume for side-by-side chip display."""
    jd_terms = extract_jd_keywords(job_description)
    if not jd_terms:
        return JDKeywordMatch(match_percent=0, matched=[], missing=[])

    r_low = (resume_text or "").lower()
    matched: list[str] = []
    missing: list[str] = []
    for term in jd_terms:
        if term.lower() in r_low:
            matched.append(term)
        else:
            missing.append(term)

    pct = int(round(100.0 * len(matched) / len(jd_terms)))
    return JDKeywordMatch(match_percent=pct, matched=matched, missing=missing)


def generate_cover_letter(
    resume_text: str,
    profile: ResumeProfile,
    job_description: str,
    tone: str = "Professional & Enthusiastic",
) -> str:
    """Draft an evidence-based, truthful cover letter grounded in resume + target JD."""
    g_res = check_input_safety(resume_text, context="resume")
    if not g_res.allowed:
        raise ValueError(g_res.user_message)
    g_jd = check_input_safety(job_description, context="job_description")
    if not g_jd.allowed:
        raise ValueError(g_jd.user_message)

    llm = get_llm(temperature=0.25)
    prompt = (
        "Write a concise, genuine, single-page cover letter (220-320 words) for a student/job seeker.\n"
        "STRICT TRUTH RULES:\n"
        "- Reference ONLY real skills, projects, education, and experience present in the resume.\n"
        "- Never invent fake metrics, years of experience, or employers.\n"
        "- Connect 2-3 specific strengths directly to the target job requirements.\n"
        f"- Tone: {tone}\n"
        "- Format cleanly in Markdown with greeting, 3 crisp body paragraphs, and sign-off.\n\n"
        f"CANDIDATE NAME: {profile.name or 'Applicant'}\n"
        f"RESUME TEXT:\n{g_res.sanitized_text[:7000]}\n\n"
        f"TARGET JOB DESCRIPTION:\n{g_jd.sanitized_text[:4000]}\n\n"
        "Cover Letter:"
    )
    res = llm.invoke(prompt)
    return extract_response_text(res)
