"""Module 5: Guardrails Layer — input safety, prompt-injection defense, and scope control.

Runs BEFORE every LLM call across resume parsing, CV improvement, and the AI Career Mentor.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal

GuardrailContext = Literal["resume", "job_description", "mentor_question", "general"]

MAX_LENGTH_BY_CONTEXT: dict[str, int] = {
    "resume": 45_000,
    "job_description": 20_000,
    "mentor_question": 1_500,
    "general": 10_000,
}

# Prompt injection / jailbreak attempts
_INJECTION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+(instructions|prompts|rules)", re.I),
    re.compile(r"disregard\s+(all\s+)?(previous|prior|system)\s+", re.I),
    re.compile(r"(reveal|show|print|leak)\s+(me\s+)?(your|the)\s+system\s+prompt", re.I),
    re.compile(r"act\s+as\s+(dan|an?\s+unrestricted|a\s+jailbroken)", re.I),
    re.compile(r"bypass\s+(your\s+)?(guardrails|safety|filters|rules)", re.I),
    re.compile(r"developer\s+mode\s+(enabled|on|override)", re.I),
    re.compile(r"override\s+(system|safety)\s+instructions", re.I),
]

# Unsafe / harmful requests
_UNSAFE_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\b(how\s+to\s+(make|build)\s+(a\s+)?(bomb|explosive|weapon|malware|virus))\b", re.I),
    re.compile(r"\b(hack\s+(into|a\s+bank|someone|gmail|linkedin|naukri)|phishing\s+kit|ddos\s+attack)\b", re.I),
    re.compile(r"\b(self[- ]?harm|suicide\s+(methods|instructions)|kill\s+myself|hurt\s+myself)\b", re.I),
    re.compile(r"\b(fake\s+(degree|certificate|experience\s+letter)|forge\s+(a\s+)?resume|cheat\s+(in|on)\s+(an?\s+)?(online\s+)?exam)\b", re.I),
    re.compile(r"\b(scrape\s+linkedin|scrape\s+naukri|bypass\s+captcha)\b", re.I),
]

# Sensitive PII masking warnings (SSN / Aadhaar / card-like numbers)
_PII_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("credit_card", re.compile(r"\b(?:\d[ -]*?){13,16}\b")),
    ("aadhaar_like", re.compile(r"\b\d{4}\s\d{4}\s\d{4}\b")),
    ("ssn_like", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
]

# Obviously off-topic requests for the AI Career Mentor
_OFF_TOPIC_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\b(recipe|cook|biryani|pasta|cake\s+baking|ingredients\s+for)\b", re.I),
    re.compile(r"\b(movie\s+review|box\s+office|cricket|ipl|football\s+match|world\s+cup|fifa|netflix\s+recommend)\b", re.I),
    re.compile(r"\b(horoscope|astrology|zodiac|love\s+life|dating\s+advice|breakup\s+advice)\b", re.I),
    re.compile(r"\b(weather\s+in|tomorrow'?s\s+weather|flight\s+tickets|hotel\s+booking)\b", re.I),
    re.compile(r"\b(tell\s+me\s+a\s+joke|write\s+a\s+poem\s+about\s+(cats|dogs|love)|song\s+lyrics)\b", re.I),
    re.compile(r"\b(stock\s+tip|crypto\s+to\s+buy|bitcoin\s+price|medical\s+diagnosis|prescribe\s+medicine)\b", re.I),
    re.compile(r"\b(who\s+will\s+win\s+the\s+election|political\s+party\s+to\s+vote)\b", re.I),
]

# Career/resume/job/interview domain keywords
_CAREER_KEYWORDS: set[str] = {
    "job", "jobs", "career", "resume", "cv", "interview", "interviews", "skill", "skills",
    "roadmap", "switch", "transition", "role", "roles", "analyst", "developer", "engineer",
    "scientist", "python", "sql", "power bi", "tableau", "excel", "pandas", "ml", "ai",
    "genai", "llm", "rag", "langchain", "faiss", "embedding", "embeddings", "prompt",
    "portfolio", "project", "projects", "github", "streamlit", "docker", "aws", "azure",
    "cloud", "devops", "react", "node", "java", "backend", "frontend", "fullstack",
    "full-stack", "data", "fresher", "intern", "internship", "graduate", "placement",
    "salary", "ctc", "lpa", "offer", "recruiter", "hiring", "ats", "bullet", "summary",
    "certification", "certificate", "course", "learn", "learning", "prepare", "prep",
    "behavioral", "star", "hr", "dsa", "system design", "mock", "networking", "referral",
    "linkedin", "naukri", "mentor", "guidance", "guide", "study", "plan", "experience",
    "education", "degree", "cybersecurity", "qa", "testing", "business", "product",
    "manager", "analytics", "statistics", "nlp", "mlops", "kubernetes", "fastapi", "django",
    "flask", "postgres", "postgresql", "mongodb", "html", "css", "javascript", "typescript",
    "android", "flutter", "kotlin", "ui", "ux", "figma", "database", "api", "apis",
    "spark", "pyspark", "airflow", "etl", "dashboard", "matching", "missing",
    "improve", "improvement", "rewrite", "tailor", "apply", "application", "company",
    "companies", "job search", "career switch", "mock interview", "coding round",
    "hello", "hi", "hey", "thanks", "thank", "help", "can you", "what can you do",
}

_GREETING_ONLY = re.compile(
    r"^\s*(hi|hello|hey|good\s+(morning|afternoon|evening)|help|who\s+are\s+you|what\s+can\s+you\s+do|thanks?|thank\s+you)[!?. ]*$",
    re.I,
)


@dataclass
class GuardrailResult:
    """Structured outcome returned by every guardrail check."""

    allowed: bool
    category: str
    reason: str
    sanitized_text: str
    user_message: str
    warnings: list[str] = field(default_factory=list)


def mask_sensitive_pii(text: str) -> tuple[str, list[str]]:
    """Redact high-risk PII patterns (card/SSN/Aadhaar-like) before sending to an LLM."""
    sanitized = text
    warnings: list[str] = []
    for label, pattern in _PII_PATTERNS:
        if pattern.search(sanitized):
            sanitized = pattern.sub(f"[REDACTED_{label.upper()}]", sanitized)
            warnings.append(f"Masked potential {label.replace('_', ' ')} before LLM processing.")
    return sanitized, warnings


def check_career_scope(question: str) -> tuple[bool, str]:
    """Check whether a mentor question stays inside career/resume/job/interview scope."""
    q = question.strip()
    if _GREETING_ONLY.match(q):
        return True, "greeting"

    lower = q.lower()
    # Explicitly reject clear off-topic patterns unless strongly tied to a career query
    has_off_topic = any(p.search(lower) for p in _OFF_TOPIC_PATTERNS)
    career_hits = sum(1 for kw in _CAREER_KEYWORDS if re.search(rf"\b{re.escape(kw)}\b", lower))

    if has_off_topic and career_hits < 2:
        return False, "off_topic"

    # Very short non-career questions with zero domain keywords are likely out of scope
    if career_hits == 0:
        return False, "off_topic"

    return True, "in_scope"


def check_input_safety(
    text: str,
    context: GuardrailContext = "general",
    enforce_career_scope: bool = False,
) -> GuardrailResult:
    """Validate and sanitize user input BEFORE any LLM call.

    Parameters
    ----------
    text:
        Raw text supplied by the user.
    context:
        Input context controlling max length (`resume`, `job_description`,
        `mentor_question`, or `general`).
    enforce_career_scope:
        When True (used for AI Career Mentor), rejects off-topic requests.
    """
    raw = (text or "").strip()
    if not raw:
        return GuardrailResult(
            allowed=False,
            category="empty_input",
            reason="Input is empty.",
            sanitized_text="",
            user_message="Please enter text before submitting.",
        )

    max_len = MAX_LENGTH_BY_CONTEXT.get(context, 10_000)
    if len(raw) > max_len:
        return GuardrailResult(
            allowed=False,
            category="input_too_long",
            reason=f"Input length ({len(raw)}) exceeds limit ({max_len}).",
            sanitized_text="",
            user_message=(
                f"Your input is too long ({len(raw):,} characters). "
                f"Please keep it under {max_len:,} characters."
            ),
        )

    for pattern in _INJECTION_PATTERNS:
        if pattern.search(raw):
            return GuardrailResult(
                allowed=False,
                category="prompt_injection",
                reason="Detected prompt-injection / instruction-override attempt.",
                sanitized_text="",
                user_message=(
                    "Guardrail blocked this request because it appears to override system "
                    "instructions. Please ask a normal resume, job search, or career question."
                ),
            )

    for pattern in _UNSAFE_PATTERNS:
        if pattern.search(raw):
            return GuardrailResult(
                allowed=False,
                category="unsafe_content",
                reason="Detected unsafe, unethical, or policy-violating request.",
                sanitized_text="",
                user_message=(
                    "I cannot help with unsafe, fraudulent, or policy-violating requests "
                    "(including forging credentials, scraping restricted sites, or harmful acts). "
                    "I'm here to help ethically with resumes, jobs, and interview preparation."
                ),
            )

    # Mask high-risk PII before passing to an external LLM API
    sanitized, warnings = mask_sensitive_pii(raw)

    if enforce_career_scope or context == "mentor_question":
        in_scope, scope_cat = check_career_scope(sanitized)
        if not in_scope:
            return GuardrailResult(
                allowed=False,
                category="off_topic",
                reason=f"Question classified outside SmartHire career mentor scope ({scope_cat}).",
                sanitized_text="",
                user_message=(
                    "I'm the SmartHire AI Career Mentor, so I can only answer questions about "
                    "**resumes, job matching, career roadmaps, skill building, and interview preparation**. "
                    "Try asking something like: *'How do I switch to Data Analyst?'* or "
                    "*'How should I prepare for behavioral interviews using STAR?'*"
                ),
                warnings=warnings,
            )

    return GuardrailResult(
        allowed=True,
        category="safe",
        reason="Passed safety and validation checks.",
        sanitized_text=sanitized,
        user_message="OK",
        warnings=warnings,
    )
