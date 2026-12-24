"""Module 2b: Semantic job matching with similarity scores and skill-gap breakdown."""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import Optional

from backend.parsing.resume_parser import ResumeProfile
from backend.search.embed import load_jobs_dataframe, load_jobs_faiss


@dataclass
class JobMatch:
    """Ranked semantic job match returned by FAISS search."""

    job_id: str
    title: str
    company: str
    location: str
    experience_level: str
    source: str
    salary_range: str
    skills: list[str]
    description: str
    raw_distance: float
    match_score: float
    matched_skills: list[str]
    missing_skills: list[str]
    posted_date: str = ""

    def to_jd_text(self) -> str:
        return (
            f"Title: {self.title}\n"
            f"Company: {self.company}\n"
            f"Location: {self.location}\n"
            f"Experience Level: {self.experience_level}\n"
            f"Posted Date: {self.posted_date}\n"
            f"Required Skills: {', '.join(self.skills)}\n"
            f"Description: {self.description}"
        )


def parse_posted_date(date_str: str) -> Optional[dt.date]:
    """Parse an ISO YYYY-MM-DD (or common format) job release date safely."""
    raw = (date_str or "").strip()
    if not raw:
        return None
    for fmt in ("%Y-%m-%d", "%d-%m-%Y", "%d/%m/%Y", "%Y/%m/%d"):
        try:
            return dt.datetime.strptime(raw[:10], fmt).date()
        except ValueError:
            continue
    return None


def format_posted_date(date_str: str, today: Optional[dt.date] = None) -> str:
    """Format a job release date as e.g. '20 Dec 2026 (2 days ago)'."""
    parsed = parse_posted_date(date_str)
    if parsed is None:
        return "Date not listed"
    ref = today or dt.date.today()
    diff = (ref - parsed).days
    pretty = parsed.strftime("%d %b %Y")
    if diff <= 0:
        return f"{pretty} (Today)"
    if diff == 1:
        return f"{pretty} (Yesterday)"
    if diff < 30:
        return f"{pretty} ({diff} days ago)"
    weeks = diff // 7
    return f"{pretty} ({weeks} weeks ago)"


def _posted_date_lookup() -> dict[str, str]:
    """Read live job release dates from the CSV so existing FAISS indexes need no rebuild."""
    try:
        df = load_jobs_dataframe()
        if "job_id" in df.columns and "posted_date" in df.columns:
            return dict(zip(df["job_id"].astype(str), df["posted_date"].astype(str)))
    except Exception:
        pass
    return {}


def parse_skills_list(skills_str: str) -> list[str]:
    return [s.strip() for s in (skills_str or "").split(",") if s.strip()]


def compute_skill_overlap(candidate_skills: list[str], job_skills: list[str]) -> tuple[list[str], list[str]]:
    """Compare candidate skills against job-required skills (case-insensitive substring aware)."""
    cand_norm = [s.strip().lower() for s in candidate_skills if s.strip()]
    matched: list[str] = []
    missing: list[str] = []

    for jskill in job_skills:
        j_low = jskill.strip().lower()
        if not j_low:
            continue
        found = any(j_low == c or j_low in c or c in j_low for c in cand_norm)
        if found:
            matched.append(jskill.strip())
        else:
            missing.append(jskill.strip())
    return matched, missing


def distance_to_score(distance: float) -> float:
    """Convert FAISS L2 distance to an intuitive 0-100 similarity percentage."""
    if distance <= 0:
        return 100.0
    score = 100.0 / (1.0 + float(distance))
    return round(max(1.0, min(99.9, score)), 1)


def search_matching_jobs(
    profile: ResumeProfile,
    top_k: int = 5,
    location_filter: Optional[str] = None,
    experience_filter: Optional[str] = None,
    posted_within_days: Optional[int] = None,
    sort_by: str = "score",
) -> list[JobMatch]:
    """Embed candidate profile and retrieve top-N semantically matching jobs from FAISS."""
    vs = load_jobs_faiss()
    query_text = profile.to_search_query() or "Software and Data fresher looking for opportunities"

    date_map = _posted_date_lookup()
    today = dt.date.today()

    # Over-fetch so optional UI filters still return top_k jobs
    fetch_k = max(top_k * 6, 40)
    raw_results = vs.similarity_search_with_score(query_text, k=fetch_k)

    matches: list[JobMatch] = []
    seen_ids: set[str] = set()
    loc_f = (location_filter or "").strip().lower()
    exp_f = (experience_filter or "").strip().lower()

    for doc, dist in raw_results:
        meta = doc.metadata or {}
        job_id = str(meta.get("job_id", ""))
        if job_id in seen_ids:
            continue

        loc = str(meta.get("location", ""))
        exp = str(meta.get("experience_level", ""))
        if loc_f and loc_f != "all" and loc_f not in loc.lower():
            continue
        if exp_f and exp_f != "all" and exp_f not in exp.lower():
            continue

        posted_date = date_map.get(job_id) or str(meta.get("posted_date", ""))
        if posted_within_days is not None:
            parsed = parse_posted_date(posted_date)
            if parsed is None or (today - parsed).days > posted_within_days:
                continue

        job_skills = parse_skills_list(str(meta.get("skills", "")))
        matched, missing = compute_skill_overlap(profile.skills, job_skills)

        seen_ids.add(job_id)
        matches.append(
            JobMatch(
                job_id=job_id,
                title=str(meta.get("title", "")),
                company=str(meta.get("company", "")),
                location=loc,
                experience_level=exp,
                source=str(meta.get("source", "Dataset")),
                salary_range=str(meta.get("salary_range", "Not disclosed")),
                skills=job_skills,
                description=str(meta.get("description", "")),
                raw_distance=float(dist),
                match_score=distance_to_score(float(dist)),
                matched_skills=matched,
                missing_skills=missing,
                posted_date=posted_date,
            )
        )
        if sort_by != "newest" and len(matches) >= top_k:
            break

    if sort_by == "newest":
        matches.sort(
            key=lambda m: (parse_posted_date(m.posted_date) or dt.date.min, m.match_score),
            reverse=True,
        )
        matches = matches[:top_k]

    return matches
