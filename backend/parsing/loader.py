"""Module 1a: Document loading & chunking for PDF and DOCX resumes and career notes."""

from __future__ import annotations

import io
from pathlib import Path
from typing import BinaryIO, Union

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend.config import get_chunk_overlap, get_chunk_size


def extract_text_from_pdf(source: Union[Path, str, BinaryIO, bytes]) -> str:
    """Extract selectable text from a PDF file path, stream, or raw bytes."""
    from pypdf import PdfReader

    if isinstance(source, (str, Path)):
        reader = PdfReader(str(source))
    elif isinstance(source, bytes):
        reader = PdfReader(io.BytesIO(source))
    else:
        reader = PdfReader(source)

    pages: list[str] = []
    for page in reader.pages:
        text = page.extract_text() or ""
        if text.strip():
            pages.append(text.strip())
    return "\n\n".join(pages).strip()


def extract_text_from_docx(source: Union[Path, str, BinaryIO, bytes]) -> str:
    """Extract text from paragraphs and tables inside a DOCX resume."""
    from docx import Document as DocxDocument

    if isinstance(source, (str, Path)):
        doc = DocxDocument(str(source))
    elif isinstance(source, bytes):
        doc = DocxDocument(io.BytesIO(source))
    else:
        doc = DocxDocument(source)

    parts: list[str] = []
    for paragraph in doc.paragraphs:
        if paragraph.text.strip():
            parts.append(paragraph.text.strip())
    for table in doc.tables:
        for row in table.rows:
            row_vals = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if row_vals:
                parts.append(" | ".join(row_vals))
    return "\n".join(parts).strip()


def load_resume_text(filename: str, data: Union[Path, str, bytes, BinaryIO]) -> str:
    """Load resume text based on file extension (`.pdf` or `.docx`)."""
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        text = extract_text_from_pdf(data)
    elif ext == ".docx":
        text = extract_text_from_docx(data)
    else:
        raise ValueError(f"Unsupported resume format '{ext}'. Please upload a PDF or DOCX file.")

    if not text.strip():
        raise ValueError(
            "Could not extract readable text from the file. Make sure it is a text-based PDF/DOCX "
            "(not a scanned image)."
        )
    return text


def chunk_text(
    text: str,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    metadata: dict | None = None,
) -> list[Document]:
    """Split text into overlapping LangChain Document chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size or get_chunk_size(),
        chunk_overlap=chunk_overlap or get_chunk_overlap(),
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    docs = splitter.create_documents([text], metadatas=[metadata or {}])
    return [doc for doc in docs if doc.page_content.strip()]


def load_markdown_notes(directories: list[Path]) -> list[Document]:
    """Load all `.md` and `.txt` career notes with source metadata."""
    docs: list[Document] = []
    seen_names: set[str] = set()
    for folder in directories:
        if not folder.exists():
            continue
        for path in sorted(folder.iterdir()):
            if path.suffix.lower() not in {".md", ".txt"}:
                continue
            if path.name in seen_names:
                continue
            content = path.read_text(encoding="utf-8", errors="ignore").strip()
            if not content:
                continue
            seen_names.add(path.name)
            title = path.stem.replace("_", " ").title()
            for line in content.splitlines():
                if line.startswith("# "):
                    title = line[2:].strip()
                    break
            docs.append(
                Document(
                    page_content=content,
                    metadata={
                        "source_type": "career_note",
                        "source_name": path.name,
                        "title": title,
                    },
                )
            )
    return docs
