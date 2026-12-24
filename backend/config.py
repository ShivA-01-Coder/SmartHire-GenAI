"""Centralized configuration and secure secret loading for SmartHire GenAI.

Secrets are resolved in the following order:
1. Environment variables (including values loaded from local `.env`)
2. Streamlit secrets (`st.secrets`, used on Streamlit Community Cloud)

No API keys are ever hardcoded in this repository.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from dotenv import dotenv_values, load_dotenv

# Project root (parent of `backend/`)
BASE_DIR: Path = Path(__file__).resolve().parent.parent

# Load local `.env` if present (does not override already-set env vars)
load_dotenv(BASE_DIR / ".env", override=False)

# Directories (Section 6 structure + tracked `data_seed/` for Cloud deploys)
DATA_SEED_DIR: Path = BASE_DIR / "data_seed"
DATA_DIR: Path = BASE_DIR / "data"
JOBS_DIR: Path = DATA_DIR / "jobs"
RESUMES_DIR: Path = DATA_DIR / "resumes"
CAREER_NOTES_DIR: Path = DATA_DIR / "career_notes"
CACHE_DIR: Path = DATA_DIR / "cache"

SEED_JOBS_CSV: Path = DATA_SEED_DIR / "jobs" / "jobs.csv"
SEED_RESUMES_DIR: Path = DATA_SEED_DIR / "resumes"
SEED_CAREER_NOTES_DIR: Path = DATA_SEED_DIR / "career_notes"

VECTORSTORE_DIR: Path = BASE_DIR / "vectorstore"
JOBS_FAISS_DIR: Path = VECTORSTORE_DIR / "jobs_faiss"
MENTOR_FAISS_DIR: Path = VECTORSTORE_DIR / "mentor_faiss"

REPORTS_DIR: Path = BASE_DIR / "reports"
EVAL_REPORT_MD: Path = REPORTS_DIR / "answer_quality.md"
FINAL_REPORT_PDF: Path = REPORTS_DIR / "final_report.pdf"

# Placeholder values that must NOT be treated as real API keys
_PLACEHOLDER_KEYS = {
    "",
    "your_gemini_api_key_here",
    "YOUR_GEMINI_API_KEY",
    "PASTE_YOUR_KEY_HERE",
}

# Deprecated Gemini model IDs auto-upgraded to prevent stale env/cache 404 errors
_DEPRECATED_CHAT_MODELS = {
    "gemini-2.5-flash",
    "gemini-2.0-flash",
    "gemini-1.5-flash",
    "gemini-1.5-pro",
}
DEFAULT_CHAT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_EMBEDDING_MODEL = "gemini-embedding-001"


def _read_streamlit_secret(key: str) -> Optional[str]:
    """Safely read a key from Streamlit secrets if running inside Streamlit."""
    try:
        import streamlit as st

        if key in st.secrets:
            val = str(st.secrets[key]).strip()
            return val if val else None
    except Exception:
        return None
    return None


def _read_dotenv_fresh(key: str) -> Optional[str]:
    """Read directly from `.env` so edits take effect without stale os.environ values."""
    env_path = BASE_DIR / ".env"
    if not env_path.exists():
        return None
    try:
        vals = dotenv_values(env_path)
        raw = vals.get(key)
        if raw is not None and str(raw).strip():
            return str(raw).strip()
    except Exception:
        return None
    return None


def get_setting(key: str, default: str = "") -> str:
    """Read a config setting from fresh `.env`, then env vars, then st.secrets."""
    dotenv_val = _read_dotenv_fresh(key)
    if dotenv_val is not None:
        return dotenv_val
    env_val = os.getenv(key)
    if env_val is not None and env_val.strip():
        return env_val.strip()
    secret_val = _read_streamlit_secret(key)
    if secret_val is not None:
        return secret_val
    return default


def get_gemini_api_key() -> str:
    """Return the configured Gemini API key, or empty string if missing/placeholder."""
    key = get_setting("GEMINI_API_KEY", "") or get_setting("GOOGLE_API_KEY", "")
    if key.strip() in _PLACEHOLDER_KEYS:
        return ""
    return key.strip()


def has_valid_api_key() -> bool:
    """Return True if a non-placeholder Gemini API key is configured."""
    return bool(get_gemini_api_key())


def get_model_name() -> str:
    model = get_setting("GEMINI_MODEL", DEFAULT_CHAT_MODEL)
    # Strip optional "models/" prefix for consistent comparison
    bare = model.removeprefix("models/").strip()
    if not bare or bare in _DEPRECATED_CHAT_MODELS:
        return DEFAULT_CHAT_MODEL
    return model


def get_embedding_model_name() -> str:
    return get_setting("GEMINI_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)


def get_top_k_jobs() -> int:
    try:
        return max(1, min(20, int(get_setting("TOP_K_JOBS", "5"))))
    except ValueError:
        return 5


def get_rag_top_k() -> int:
    try:
        return max(1, min(10, int(get_setting("RAG_TOP_K", "4"))))
    except ValueError:
        return 4


def get_chunk_size() -> int:
    try:
        return max(200, int(get_setting("CHUNK_SIZE", "1000")))
    except ValueError:
        return 1000


def get_chunk_overlap() -> int:
    try:
        return max(0, int(get_setting("CHUNK_OVERLAP", "150")))
    except ValueError:
        return 150


def resolve_jobs_csv() -> Path:
    """Prefer a user-supplied CSV in `data/jobs/`, otherwise use `data_seed/jobs/jobs.csv`."""
    if JOBS_DIR.exists():
        csv_files = sorted(JOBS_DIR.glob("*.csv"))
        if csv_files:
            return csv_files[0]
    return SEED_JOBS_CSV


def resolve_career_notes_dirs() -> list[Path]:
    """Return all available career notes directories (custom + seed)."""
    dirs: list[Path] = []
    if CAREER_NOTES_DIR.exists() and any(CAREER_NOTES_DIR.glob("*")):
        dirs.append(CAREER_NOTES_DIR)
    if SEED_CAREER_NOTES_DIR.exists():
        dirs.append(SEED_CAREER_NOTES_DIR)
    return dirs


def resolve_sample_resumes() -> list[Path]:
    """Return sample PDF/DOCX resumes from `data/resumes/` and `data_seed/resumes/`."""
    found: list[Path] = []
    seen: set[str] = set()
    for folder in (RESUMES_DIR, SEED_RESUMES_DIR):
        if folder.exists():
            for path in sorted(folder.iterdir()):
                if path.suffix.lower() in {".pdf", ".docx"} and path.name not in seen:
                    found.append(path)
                    seen.add(path.name)
    return found


def ensure_runtime_dirs() -> None:
    """Ensure local runtime directories exist without errors."""
    for directory in (
        DATA_DIR,
        JOBS_DIR,
        RESUMES_DIR,
        CAREER_NOTES_DIR,
        CACHE_DIR,
        VECTORSTORE_DIR,
        REPORTS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
