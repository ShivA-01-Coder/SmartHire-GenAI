"""Module 1b: Structured LLM Resume Parser with strict JSON output & Pydantic validation."""

from __future__ import annotations

import json
import re
from typing import Optional

from pydantic import BaseModel, Field, ValidationError

from backend.generate.prompts import RESUME_PARSER_PROMPT
from backend.llm import extract_response_text, get_llm, make_cache_key, read_cache, write_cache
from backend.parsing.loader import chunk_text
from backend.safety.guardrails import check_input_safety


class ExperienceItem(BaseModel):
    role: str = Field(default="", description="Job title or internship role")
    company: str = Field(default="", description="Organization name")
    duration: str = Field(default="", description="Date range if available")
    highlights: list[str] = Field(default_factory=list, description="Key responsibilities or achievements")


class EducationItem(BaseModel):
    degree: str = Field(default="", description="Degree or program")
    institution: str = Field(default="", description="College or university name")
    year: str = Field(default="", description="Graduation year or range")
    score: str = Field(default="", description="GPA/CGPA/percentage if present")


class ProjectItem(BaseModel):
    name: str = Field(default="", description="Project title")
    tech_stack: list[str] = Field(default_factory=list, description="Technologies used")
    highlights: list[str] = Field(default_factory=list, description="Summary bullets")


class ResumeProfile(BaseModel):
    """Validated structured profile extracted from a student/candidate resume."""

    name: str = Field(default="Unknown Candidate")
    email: str = Field(default="")
    phone: str = Field(default="")
    location: str = Field(default="")
    summary: str = Field(default="")
    skills: list[str] = Field(default_factory=list)
    experience: list[ExperienceItem] = Field(default_factory=list)
    education: list[EducationItem] = Field(default_factory=list)
    projects: list[ProjectItem] = Field(default_factory=list)
    certifications: list[str] = Field(default_factory=list)
    target_role: str = Field(default="")
    years_of_experience: float = Field(default=0.0, ge=0.0)

    def to_search_query(self) -> str:
        """Build a concise semantic search representation of the candidate profile."""
        exp_titles = ", ".join(e.role for e in self.experience if e.role)
        proj_names = ", ".join(p.name for p in self.projects if p.name)
        parts = [
            f"Target role: {self.target_role}" if self.target_role else "",
            f"Summary: {self.summary}" if self.summary else "",
            f"Skills: {', '.join(self.skills)}" if self.skills else "",
            f"Experience: {exp_titles}" if exp_titles else "",
            f"Projects: {proj_names}" if proj_names else "",
            f"Years of experience: {self.years_of_experience}",
        ]
        return "\n".join(p for p in parts if p)


def extract_json_object(raw_text: str) -> dict:
    """Safely extract a JSON object from raw or markdown-fenced LLM output."""
    text = (raw_text or "").strip()
    if not text:
        raise ValueError("LLM returned empty output.")

    # Strip ```json ... ``` fences if present
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.S | re.I)
    if fenced:
        text = fenced.group(1).strip()
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            text = text[start : end + 1]

    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("Parsed JSON root must be an object.")
    return data


def validate_resume_json(raw_json_or_dict: str | dict) -> ResumeProfile:
    """Normalize and validate extracted JSON against the `ResumeProfile` schema."""
    data = (
        extract_json_object(raw_json_or_dict)
        if isinstance(raw_json_or_dict, str)
        else dict(raw_json_or_dict)
    )

    # Light coercion for common LLM quirks
    if isinstance(data.get("skills"), str):
        data["skills"] = [s.strip() for s in data["skills"].split(",") if s.strip()]
    if isinstance(data.get("certifications"), str):
        data["certifications"] = [c.strip() for c in data["certifications"].split(",") if c.strip()]
    if data.get("years_of_experience") in (None, ""):
        data["years_of_experience"] = 0.0
    else:
        try:
            data["years_of_experience"] = max(0.0, float(data["years_of_experience"]))
        except (TypeError, ValueError):
            data["years_of_experience"] = 0.0

    # Replace explicit None values on string and list fields
    for str_field in ("name", "email", "phone", "location", "summary", "target_role"):
        if data.get(str_field) is None:
            data[str_field] = ""
    for list_field in ("skills", "experience", "education", "projects", "certifications"):
        if data.get(list_field) is None:
            data[list_field] = []

    # Deduplicate skills preserving order
    seen: set[str] = set()
    clean_skills: list[str] = []
    for s in data.get("skills", []) or []:
        s_clean = str(s).strip()
        if s_clean and s_clean.lower() not in seen:
            seen.add(s_clean.lower())
            clean_skills.append(s_clean)
    data["skills"] = clean_skills

    try:
        return ResumeProfile.model_validate(data)
    except ValidationError as exc:
        raise ValueError(f"Resume JSON failed schema validation: {exc}") from exc


def parse_resume_with_llm(
    resume_text: str,
    use_cache: bool = True,
) -> tuple[ResumeProfile, list[str], int]:
    """Run guardrails -> chunk -> Gemini strict JSON prompt -> Pydantic validation.

    Returns `(profile, warnings, chunk_count)`.
    """
    guard = check_input_safety(resume_text, context="resume", enforce_career_scope=False)
    if not guard.allowed:
        raise ValueError(guard.user_message)

    sanitized_text = guard.sanitized_text
    chunks = chunk_text(sanitized_text, chunk_size=2500, chunk_overlap=200)
    combined_text = "\n\n---\n\n".join(doc.page_content for doc in chunks[:8])

    cache_key = make_cache_key("resume_parse_v1", combined_text)
    if use_cache:
        cached = read_cache("resume_parser", cache_key)
        if cached:
            return validate_resume_json(cached), guard.warnings, len(chunks)

    llm = get_llm(temperature=0.0)
    prompt = RESUME_PARSER_PROMPT.format(resume_text=combined_text)

    last_error: Optional[Exception] = None
    for attempt in range(2):
        response = llm.invoke(
            prompt
            if attempt == 0
            else (
                prompt
                + "\n\nIMPORTANT: Your previous output was invalid JSON. "
                "Return ONLY a single valid JSON object with no markdown or extra commentary."
            )
        )
        content = extract_response_text(response)
        try:
            profile = validate_resume_json(content)
            if use_cache:
                write_cache("resume_parser", cache_key, profile.model_dump())
            return profile, guard.warnings, len(chunks)
        except Exception as exc:
            last_error = exc

    raise RuntimeError(f"Failed to parse valid resume JSON after retry: {last_error}")
