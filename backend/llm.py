"""Shared Google Gemini LLM & Embeddings factory + lightweight disk cache."""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

from backend.config import (
    CACHE_DIR,
    ensure_runtime_dirs,
    get_embedding_model_name,
    get_gemini_api_key,
    get_model_name,
)


class MissingAPIKeyError(RuntimeError):
    """Raised when a live Gemini call is attempted without a configured API key."""

    def __init__(self) -> None:
        super().__init__(
            "GEMINI_API_KEY is not configured. Get a free key at "
            "https://aistudio.google.com/apikey and add it to `.env` (local) "
            "or Streamlit Cloud Settings -> Secrets."
        )


def extract_response_text(response: Any) -> str:
    """Safely extract plain text from LangChain/Gemini responses (str or content blocks)."""
    content = getattr(response, "content", response)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text" and isinstance(block.get("text"), str):
                parts.append(block["text"])
            elif isinstance(block, dict) and "text" in block and isinstance(block["text"], str):
                parts.append(block["text"])
        return "".join(parts).strip()
    return str(content).strip()


@lru_cache(maxsize=8)
def _cached_chat_client(
    model_name: str,
    api_key: str,
    temperature: float,
    max_output_tokens: Optional[int],
):
    from langchain_google_genai import ChatGoogleGenerativeAI

    kwargs: dict[str, Any] = {
        "model": model_name,
        "google_api_key": api_key,
    }
    # gemini-3.5-flash-lite uses fixed sampling defaults and warns if temperature is passed
    if not model_name.removeprefix("models/").startswith("gemini-3.5-flash-lite"):
        kwargs["temperature"] = temperature
    if max_output_tokens is not None:
        kwargs["max_output_tokens"] = max_output_tokens
    return ChatGoogleGenerativeAI(**kwargs)


@lru_cache(maxsize=4)
def _cached_embeddings_client(model_name: str, api_key: str):
    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    return GoogleGenerativeAIEmbeddings(
        model=model_name,
        google_api_key=api_key,
    )


def get_llm(temperature: float = 0.2, max_output_tokens: Optional[int] = None):
    """Return a cached ChatGoogleGenerativeAI client (reuses HTTP keep-alive connections)."""
    api_key = get_gemini_api_key()
    if not api_key:
        raise MissingAPIKeyError()
    return _cached_chat_client(get_model_name(), api_key, float(temperature), max_output_tokens)


def get_embeddings():
    """Return a cached GoogleGenerativeAIEmbeddings client (reuses HTTP keep-alive connections)."""
    api_key = get_gemini_api_key()
    if not api_key:
        raise MissingAPIKeyError()
    return _cached_embeddings_client(get_embedding_model_name(), api_key)


def make_cache_key(*parts: str) -> str:
    """Create a deterministic SHA-256 cache key from string parts."""
    h = hashlib.sha256()
    for part in parts:
        h.update(part.encode("utf-8", errors="ignore"))
        h.update(b"||")
    return h.hexdigest()[:24]


def read_cache(namespace: str, key: str) -> Optional[Any]:
    """Read a cached JSON value from `data/cache/<namespace>/<key>.json`."""
    path: Path = CACHE_DIR / namespace / f"{key}.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def write_cache(namespace: str, key: str, value: Any) -> None:
    """Write a JSON-serializable value to `data/cache/<namespace>/<key>.json`."""
    ensure_runtime_dirs()
    ns_dir = CACHE_DIR / namespace
    ns_dir.mkdir(parents=True, exist_ok=True)
    path = ns_dir / f"{key}.json"
    try:
        path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass
