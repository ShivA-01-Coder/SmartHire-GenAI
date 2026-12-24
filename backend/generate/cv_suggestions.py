"""Module 3b: CV Improvement Generator + Stretch Goal tailored resume rewrite."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field

from backend.generate.prompts import (
    CV_IMPROVEMENT_PROMPT_V1_BASIC,
    CV_IMPROVEMENT_PROMPT_V2_STRUCTURED,
    TAILORED_RESUME_REWRITE_PROMPT,
)
from backend.llm import extract_response_text, get_llm, make_cache_key, read_cache, write_cache
from backend.parsing.resume_parser import ResumeProfile, extract_json_object
from backend.safety.guardrails import check_input_safety


class MissingSkillAdvice(BaseModel):
    skill: str = ""
    priority: str = "Medium"
    how_to_build: str = ""


class BulletImprovement(BaseModel):
    original: str = ""
    issue: str = ""
    rewritten: str = ""


class CVImprovementReport(BaseModel):
    match_assessment: str = ""
    estimated_ats_fit: int = Field(default=0, ge=0, le=100)
    strengths: list[str] = Field(default_factory=list)
    missing_skills: list[MissingSkillAdvice] = Field(default_factory=list)
    weak_bullets: list[BulletImprovement] = Field(default_factory=list)
    rewritten_summary: str = ""
    ats_keywords: list[str] = Field(default_factory=list)
    action_plan: list[str] = Field(default_factory=list)


def generate_cv_suggestions(
    resume_text: str,
    profile: ResumeProfile,
    job_description: str,
    use_cache: bool = True,
) -> CVImprovementReport:
    """Generate structured, actionable CV improvement suggestions (v2 optimized prompt)."""
    g_resume = check_input_safety(resume_text, context="resume")
    if not g_resume.allowed:
        raise ValueError(g_resume.user_message)
    g_jd = check_input_safety(job_description, context="job_description")
    if not g_jd.allowed:
        raise ValueError(g_jd.user_message)

    cache_key = make_cache_key("cv_suggest_v2", g_resume.sanitized_text, g_jd.sanitized_text)
    if use_cache:
        cached = read_cache("cv_suggestions", cache_key)
        if cached:
            return CVImprovementReport.model_validate(cached)

    llm = get_llm(temperature=0.25)
    prompt = CV_IMPROVEMENT_PROMPT_V2_STRUCTURED.format(
        profile_json=profile.model_dump_json(indent=2),
        resume_text=g_resume.sanitized_text[:10000],
        job_description=g_jd.sanitized_text[:6000],
    )

    last_err: Optional[Exception] = None
    for attempt in range(2):
        res = llm.invoke(
            prompt
            if attempt == 0
            else prompt + "\n\nIMPORTANT: Return ONLY valid JSON matching the exact schema."
        )
        content = extract_response_text(res)
        try:
            raw = extract_json_object(content)
            fit = raw.get("estimated_ats_fit", 0)
            try:
                raw["estimated_ats_fit"] = max(0, min(100, int(round(float(fit)))))
            except (TypeError, ValueError):
                raw["estimated_ats_fit"] = 0
            report = CVImprovementReport.model_validate(raw)
            if use_cache:
                write_cache("cv_suggestions", cache_key, report.model_dump())
            return report
        except Exception as exc:
            last_err = exc

    raise RuntimeError(f"Could not generate valid CV improvement JSON: {last_err}")


def generate_basic_v1_comparison(resume_text: str, job_description: str) -> str:
    """Run the basic v1 prompt for Section 8 before/after evaluation comparison."""
    g_resume = check_input_safety(resume_text, context="resume")
    g_jd = check_input_safety(job_description, context="job_description")
    if not g_resume.allowed or not g_jd.allowed:
        raise ValueError("Input failed safety guardrail.")

    llm = get_llm(temperature=0.3)
    prompt = CV_IMPROVEMENT_PROMPT_V1_BASIC.format(
        resume_text=g_resume.sanitized_text[:6000],
        job_description=g_jd.sanitized_text[:4000],
    )
    res = llm.invoke(prompt)
    return extract_response_text(res)


def rewrite_resume_for_job(
    resume_text: str,
    job_description: str,
    use_cache: bool = True,
) -> str:
    """Stretch Goal: Return a complete ATS-friendly Markdown resume tailored to a job."""
    g_resume = check_input_safety(resume_text, context="resume")
    if not g_resume.allowed:
        raise ValueError(g_resume.user_message)
    g_jd = check_input_safety(job_description, context="job_description")
    if not g_jd.allowed:
        raise ValueError(g_jd.user_message)

    cache_key = make_cache_key("cv_rewrite_v1", g_resume.sanitized_text, g_jd.sanitized_text)
    if use_cache:
        cached = read_cache("cv_rewrites", cache_key)
        if isinstance(cached, dict) and cached.get("markdown"):
            return str(cached["markdown"])

    llm = get_llm(temperature=0.2)
    prompt = TAILORED_RESUME_REWRITE_PROMPT.format(
        resume_text=g_resume.sanitized_text[:10000],
        job_description=g_jd.sanitized_text[:6000],
    )
    res = llm.invoke(prompt)
    markdown = extract_response_text(res)
    if use_cache and markdown:
        write_cache("cv_rewrites", cache_key, {"markdown": markdown})
    return markdown
