"""Module 2a: Embedding pipeline and FAISS index build/load helpers.

Builds and persists two local FAISS indices:
1. `vectorstore/jobs_faiss`: Pre-collected Naukri/LinkedIn-style job postings (Module 2).
2. `vectorstore/mentor_faiss`: Combined chunked career notes + job summaries (Module 4 RAG).
"""

from __future__ import annotations

import re
import shutil
import time
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Optional

from langchain_core.documents import Document

if TYPE_CHECKING:
    import pandas as pd

from backend.config import (
    JOBS_FAISS_DIR,
    MENTOR_FAISS_DIR,
    ensure_runtime_dirs,
    resolve_career_notes_dirs,
    resolve_jobs_csv,
)
from backend.llm import get_embeddings
from backend.parsing.loader import chunk_text, load_markdown_notes

REQUIRED_JOB_COLUMNS = {"title", "company", "skills", "description"}


def load_jobs_dataframe(csv_path: Optional[Path] = None) -> "pd.DataFrame":
    """Load and normalize the job corpus CSV (supports Kaggle Naukri/LinkedIn swaps)."""
    import pandas as pd

    path = csv_path or resolve_jobs_csv()
    if not path.exists():
        raise FileNotFoundError(f"Job dataset CSV not found at: {path}")

    df = pd.read_csv(path).fillna("")
    # Normalize common column variants if user swaps in a Kaggle CSV
    rename_map = {
        "Job Title": "title",
        "job_title": "title",
        "Company": "company",
        "company_name": "company",
        "Location": "location",
        "job_location": "location",
        "Key Skills": "skills",
        "key_skills": "skills",
        "Job Description": "description",
        "job_description": "description",
        "Experience": "experience_level",
        "Role": "title",
        "Salary": "salary_range",
        "Posted Date": "posted_date",
        "date_posted": "posted_date",
        "release_date": "posted_date",
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns and v not in df.columns})

    missing = REQUIRED_JOB_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(
            f"Job CSV '{path.name}' is missing required columns: {sorted(missing)}. "
            f"Found columns: {list(df.columns)}"
        )

    if "job_id" not in df.columns:
        df["job_id"] = [f"J{i + 1:03d}" for i in range(len(df))]
    if "location" not in df.columns:
        df["location"] = "India"
    if "experience_level" not in df.columns:
        df["experience_level"] = "Not specified"
    if "source" not in df.columns:
        df["source"] = path.stem
    if "salary_range" not in df.columns:
        df["salary_range"] = "Not disclosed"
    if "posted_date" not in df.columns:
        df["posted_date"] = ""

    for col in (
        "job_id",
        "title",
        "company",
        "location",
        "experience_level",
        "source",
        "skills",
        "salary_range",
        "posted_date",
        "description",
    ):
        df[col] = df[col].astype(str).str.strip()

    df = df[df["title"] != ""].reset_index(drop=True)
    return df


def jobs_to_documents(df: pd.DataFrame) -> list[Document]:
    """Convert job rows into LangChain Documents ready for FAISS embedding."""
    docs: list[Document] = []
    for _, row in df.iterrows():
        text = (
            f"Job Title: {row['title']}\n"
            f"Company: {row['company']}\n"
            f"Location: {row['location']}\n"
            f"Experience Level: {row['experience_level']}\n"
            f"Required Skills: {row['skills']}\n"
            f"Salary: {row['salary_range']}\n"
            f"Description: {row['description']}"
        )
        docs.append(
            Document(
                page_content=text,
                metadata={
                    "source_type": "job_posting",
                    "source_name": f"{row['job_id']} - {row['title']} ({row['company']})",
                    "job_id": row["job_id"],
                    "title": row["title"],
                    "company": row["company"],
                    "location": row["location"],
                    "experience_level": row["experience_level"],
                    "source": row["source"],
                    "skills": row["skills"],
                    "salary_range": row["salary_range"],
                    "posted_date": row["posted_date"],
                    "description": row["description"],
                },
            )
        )
    return docs


def _faiss_exists(folder: Path) -> bool:
    return (folder / "index.faiss").exists() and (folder / "index.pkl").exists()


def indexes_exist() -> bool:
    return _faiss_exists(JOBS_FAISS_DIR) and _faiss_exists(MENTOR_FAISS_DIR)


def _parse_retry_delay_seconds(err_msg: str, default_wait: int = 20) -> int:
    """Extract RetryInfo seconds from a Gemini 429 RESOURCE_EXHAUSTED error."""
    m = re.search(r"retry\s+in\s+([0-9]+(?:\.[0-9]+)?)s", err_msg, flags=re.I)
    if m:
        return max(5, int(float(m.group(1))) + 2)
    m2 = re.search(r"retryDelay['\"]?\s*:\s*['\"]([0-9]+)s", err_msg, flags=re.I)
    if m2:
        return max(5, int(m2.group(1)) + 2)
    return default_wait


def _embed_docs_batched(
    docs: list[Document],
    embeddings,
    batch_size: int = 20,
    max_retries: int = 4,
    progress_callback: Optional[Callable[[str], None]] = None,
):
    """Embed LangChain Documents in small batches with automatic 429 retry backoff."""
    from langchain_community.vectorstores import FAISS

    text_embedding_pairs: list[tuple[str, list[float]]] = []
    metadatas: list[dict] = []
    total = len(docs)

    for start in range(0, total, batch_size):
        batch = docs[start : start + batch_size]
        texts = [d.page_content for d in batch]
        batch_meta = [d.metadata for d in batch]

        if progress_callback:
            end = min(start + batch_size, total)
            progress_callback(f"Embedding batch {start + 1}-{end} of {total}...")

        last_err: Optional[Exception] = None
        for attempt in range(max_retries):
            try:
                vecs = embeddings.embed_documents(texts)
                text_embedding_pairs.extend(zip(texts, vecs))
                metadatas.extend(batch_meta)
                last_err = None
                break
            except Exception as exc:
                last_err = exc
                msg = str(exc)
                if ("429" in msg or "RESOURCE_EXHAUSTED" in msg) and attempt < max_retries - 1:
                    wait_s = _parse_retry_delay_seconds(msg, default_wait=20 + attempt * 15)
                    if progress_callback:
                        progress_callback(
                            f"Free-tier rate limit reached (100 req/min). Waiting {wait_s}s before retrying..."
                        )
                    time.sleep(wait_s)
                else:
                    raise

        if last_err is not None:
            raise last_err

    return FAISS.from_embeddings(
        text_embeddings=text_embedding_pairs,
        embedding=embeddings,
        metadatas=metadatas,
    )


def build_jobs_faiss(
    force_rebuild: bool = False,
    progress_callback: Optional[Callable[[str], None]] = None,
):
    """Build and save the FAISS vector index for job postings."""
    ensure_runtime_dirs()
    if _faiss_exists(JOBS_FAISS_DIR) and not force_rebuild:
        return load_jobs_faiss()

    if progress_callback:
        progress_callback("Loading job corpus CSV...")
    df = load_jobs_dataframe()
    docs = jobs_to_documents(df)

    if progress_callback:
        progress_callback(f"Embedding {len(docs)} job postings with Gemini Embeddings...")
    embeddings = get_embeddings()
    vs = _embed_docs_batched(docs, embeddings, progress_callback=progress_callback)

    if JOBS_FAISS_DIR.exists():
        shutil.rmtree(JOBS_FAISS_DIR, ignore_errors=True)
    JOBS_FAISS_DIR.mkdir(parents=True, exist_ok=True)
    vs.save_local(str(JOBS_FAISS_DIR))

    if progress_callback:
        progress_callback("Saved jobs FAISS index successfully.")
    return vs


def build_mentor_faiss(
    force_rebuild: bool = False,
    progress_callback: Optional[Callable[[str], None]] = None,
    existing_jobs_vs=None,
):
    """Build and save the FAISS vector index for the AI Career Mentor RAG knowledge base.

    Reuses the already-embedded `jobs_faiss` vectors whenever available, cutting
    embedding API requests from ~163 down to ~95 (27 notes + 68 jobs).
    """
    ensure_runtime_dirs()
    if _faiss_exists(MENTOR_FAISS_DIR) and not force_rebuild:
        return load_mentor_faiss()

    if progress_callback:
        progress_callback("Loading & chunking career notes...")
    note_docs = load_markdown_notes(resolve_career_notes_dirs())
    chunked_notes: list[Document] = []
    for doc in note_docs:
        chunked_notes.extend(chunk_text(doc.page_content, metadata=doc.metadata))

    embeddings = get_embeddings()
    jobs_vs = existing_jobs_vs
    if jobs_vs is None and _faiss_exists(JOBS_FAISS_DIR):
        jobs_vs = load_jobs_faiss()

    if jobs_vs is not None:
        if progress_callback:
            progress_callback(
                f"Embedding {len(chunked_notes)} career-note chunks and merging existing job vectors..."
            )
        vs = _embed_docs_batched(chunked_notes, embeddings, progress_callback=progress_callback)
        vs.merge_from(jobs_vs)
    else:
        df = load_jobs_dataframe()
        job_docs = jobs_to_documents(df)
        all_docs = chunked_notes + job_docs
        if progress_callback:
            progress_callback(
                f"Embedding {len(chunked_notes)} career-note chunks + {len(job_docs)} job postings..."
            )
        vs = _embed_docs_batched(all_docs, embeddings, progress_callback=progress_callback)

    if MENTOR_FAISS_DIR.exists():
        shutil.rmtree(MENTOR_FAISS_DIR, ignore_errors=True)
    MENTOR_FAISS_DIR.mkdir(parents=True, exist_ok=True)
    vs.save_local(str(MENTOR_FAISS_DIR))

    if progress_callback:
        progress_callback("Saved AI Career Mentor FAISS index successfully.")
    return vs


_FAISS_MEM_CACHE: dict[str, tuple[float, object]] = {}


def _index_mtime(folder: Path) -> float:
    f = folder / "index.faiss"
    return f.stat().st_mtime if f.exists() else 0.0


def load_jobs_faiss():
    """Load persisted jobs FAISS index (cached in memory for instant searches)."""
    from langchain_community.vectorstores import FAISS

    if not _faiss_exists(JOBS_FAISS_DIR):
        vs = build_jobs_faiss(force_rebuild=False)
        _FAISS_MEM_CACHE["jobs"] = (_index_mtime(JOBS_FAISS_DIR), vs)
        return vs
    mtime = _index_mtime(JOBS_FAISS_DIR)
    cached = _FAISS_MEM_CACHE.get("jobs")
    if cached and cached[0] == mtime:
        return cached[1]
    embeddings = get_embeddings()
    vs = FAISS.load_local(
        str(JOBS_FAISS_DIR),
        embeddings,
        allow_dangerous_deserialization=True,
    )
    _FAISS_MEM_CACHE["jobs"] = (mtime, vs)
    return vs


def load_mentor_faiss():
    """Load persisted mentor RAG FAISS index (cached in memory for instant RAG replies)."""
    from langchain_community.vectorstores import FAISS

    if not _faiss_exists(MENTOR_FAISS_DIR):
        vs = build_mentor_faiss(force_rebuild=False)
        _FAISS_MEM_CACHE["mentor"] = (_index_mtime(MENTOR_FAISS_DIR), vs)
        return vs
    mtime = _index_mtime(MENTOR_FAISS_DIR)
    cached = _FAISS_MEM_CACHE.get("mentor")
    if cached and cached[0] == mtime:
        return cached[1]
    embeddings = get_embeddings()
    vs = FAISS.load_local(
        str(MENTOR_FAISS_DIR),
        embeddings,
        allow_dangerous_deserialization=True,
    )
    _FAISS_MEM_CACHE["mentor"] = (mtime, vs)
    return vs


def ensure_all_indexes(
    force_rebuild: bool = False,
    progress_callback: Optional[Callable[[str], None]] = None,
) -> tuple[int, int]:
    """Ensure both FAISS indexes exist (auto-builds on Streamlit Cloud if missing)."""
    jobs_vs = build_jobs_faiss(force_rebuild=force_rebuild, progress_callback=progress_callback)
    # Capture count BEFORE merge_from(), which drains the source in-memory FAISS index
    jobs_count = int(jobs_vs.index.ntotal)
    mentor_vs = build_mentor_faiss(
        force_rebuild=force_rebuild,
        progress_callback=progress_callback,
        existing_jobs_vs=jobs_vs,
    )
    return jobs_count, int(mentor_vs.index.ntotal)
