# Generative AI & LLM Engineer Career Guide

## What Companies Expect from Entry-Level GenAI Engineers
Hiring managers for **Generative AI Engineer**, **LLM Application Developer**, and **AI Intern** roles look for practical engineering skills around LLM reliability, retrieval, evaluation, and deployment — not just prompt tricks.

### Core Technical Skills
1. **Python & APIs:** Clean Python, type hints, Pydantic validation, async/REST calls with FastAPI, environment variables (`.env` / secrets management).
2. **Prompt Engineering & Structured Output:** System vs user prompts, few-shot examples, strict JSON schemas, retry/validation logic, and prompt versioning.
3. **Document Loading & Chunking:** Reading PDF/DOCX/Markdown/CSV files, choosing chunk size and overlap (`RecursiveCharacterTextSplitter`), preserving metadata for citations.
4. **Embeddings & Vector Databases:** Dense semantic embeddings, cosine/L2 similarity, FAISS or ChromaDB, storing and persisting indexes, metadata filtering.
5. **RAG (Retrieval-Augmented Generation):** Retrieving relevant context, grounding answers strictly in retrieved documents, citing sources, and handling "I don't know" when context is missing.
6. **LangChain Workflows:** Composing multi-step chains (`parse -> match -> advise`), conversational memory, and tool/retriever abstractions.
7. **Evaluation & Guardrails:** Retrieval hit rate / recall@K, answer faithfulness/correctness, before/after prompt comparisons, hallucination testing, prompt-injection defense, and off-topic scope filtering.
8. **Deployment:** Streamlit Community Cloud, Docker basics, GitHub hygiene (no committed API keys, clear README).

### Standout Portfolio Ideas
- **SmartHire-style RAG Career Portal:** Resume parsing + FAISS semantic job matching + grounded AI mentor + safety guardrails + evaluation report.
- **Technical Docs Q&A Assistant:** Grounded answers with clickable document citations and hallucination refusal metrics.
- **Structured Invoice / Contract Extractor:** PDF upload → Pydantic-validated JSON + automated accuracy benchmark.

### Interview Topics to Prepare
- Why use RAG instead of fine-tuning for fast-changing knowledge?
- How do chunk size and chunk overlap affect retrieval quality?
- How do you measure and reduce LLM hallucinations?
- What is the difference between keyword search (BM25) and semantic vector search (FAISS)?
- How do you keep API keys secure in a public GitHub repository?
