# SmartHire GenAI — Resume Matching & AI Career Mentor

An end-to-end **Generative AI Career Portal** built strictly with the tools and techniques from the SmartHire GenAI capstone specification: **Google Gemini API, LangChain, Embeddings, FAISS Vector Database, RAG, Structured JSON Output, Guardrails, Evaluation, and Streamlit Deployment**.

---

## Features & Modules

| Module | Capability | Core Files |
| --- | --- | --- |
| **Module 1** | **Resume Parser** — PDF/DOCX loader, chunking, strict JSON extraction, Pydantic validation | `src/parsing/loader.py`, `src/parsing/resume_parser.py` |
| **Module 2** | **Semantic Job Search** — Gemini embeddings + FAISS index over curated Naukri/LinkedIn-style postings | `src/search/embed.py`, `src/search/job_search.py` |
| **Module 3** | **CV Improvement Generator** — Versioned prompt library, missing skills, weak bullet rewrites, rewritten summary, **+ Stretch: full tailored resume rewrite** | `src/generate/prompts.py`, `src/generate/cv_suggestions.py` |
| **Module 4** | **AI Career Mentor (RAG)** — LangChain RAG over career notes + job corpus, **+ Stretch: conversation memory & source citations** | `src/mentor/rag_chain.py` |
| **Module 5** | **Guardrails Layer** — Pre-LLM input validation, prompt-injection blocking, unsafe-request filtering, PII masking, career-scope enforcement | `src/safety/guardrails.py` |
| **Module 6** | **Streamlit Portal + Deploy** — Clickable section cards, sidebar nav, auto-build FAISS fallback, Streamlit Secrets support | `app/streamlit_app.py`, `.streamlit/` |

> **No Live Scraping:** Per platform Terms of Service and project rules, SmartHire GenAI never scrapes LinkedIn or Naukri live. It searches a pre-collected job CSV (`data_seed/jobs/jobs.csv`, 68 roles) semantically via FAISS. Drop any Kaggle Naukri/LinkedIn CSV into `data/jobs/` to expand the corpus anytime.

---

## Project Structure

```text
SmartHire-Genai-02/
├── README.md
├── requirements.txt
├── .env.example
├── .gitignore
├── .streamlit/
│   ├── config.toml
│   └── secrets.toml.example
├── data_seed/                  # Tracked curated dataset for immediate Cloud deploy
│   ├── jobs/jobs.csv           # 68 Naukri/LinkedIn-style tech/data/AI job postings
│   ├── resumes/                # 3 sample resumes (PDF & DOCX)
│   └── career_notes/           # 8 role guides, roadmaps & interview prep docs
├── data/                       # Drop custom Kaggle CSVs here (gitignored runtime)
├── vectorstore/                # Saved FAISS indices (gitignored; auto-built)
├── notebooks/
│   ├── 01_embeddings_explore.ipynb
│   ├── 02_build_faiss.ipynb
│   └── 03_rag_prototype.ipynb
├── src/
│   ├── config.py
│   ├── llm.py
│   ├── parsing/ (loader.py, resume_parser.py)
│   ├── search/ (embed.py, job_search.py)
│   ├── generate/ (prompts.py, cv_suggestions.py)
│   ├── mentor/ (rag_chain.py)
│   ├── safety/ (guardrails.py)
│   └── evaluate.py
├── app/
│   └── streamlit_app.py
├── scripts/
│   ├── generate_seed_data.py
│   └── generate_report_pdf.py
├── tests/
│   └── test_offline.py
└── reports/
    ├── answer_quality.md
    └── final_report.pdf
```

---

## Quick Start (Local Setup)

### 1. Create a virtual environment & install dependencies
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Get & configure your FREE Google Gemini API Key
1. Go to **[https://aistudio.google.com/apikey](https://aistudio.google.com/apikey)**.
2. Sign in with your Google account and click **Create API key**.
3. Copy `.env.example` to `.env`:
   ```bash
   copy .env.example .env
   ```
4. Open `.env` and replace `your_gemini_api_key_here` with your real key:
   ```env
   GEMINI_API_KEY=AIza...your_key_here
   GEMINI_MODEL=gemini-3.5-flash-lite
   GEMINI_EMBEDDING_MODEL=gemini-embedding-001
   ```
   *(Never commit `.env` to GitHub — it is already in `.gitignore`.)*

### 3. Run the Streamlit Portal
```bash
streamlit run app/streamlit_app.py
```
On first use, SmartHire automatically builds both FAISS vector indexes (`jobs_faiss` and `mentor_faiss`) using your configured `GEMINI_API_KEY`!

### 4. Run Tests & Evaluation
```bash
pytest tests/test_offline.py
python src/evaluate.py
python scripts/generate_report_pdf.py
```

---

## Deploying to Streamlit Community Cloud

1. Push this repository to GitHub (double-check `.env` and `.streamlit/secrets.toml` are NOT committed).
2. Go to **[https://share.streamlit.io](https://share.streamlit.io)** and click **New app**.
3. Select your GitHub repository, branch (`main`), and main file path:
   ```
   app/streamlit_app.py
   ```
4. Click **Advanced settings → Secrets** (or after deploy: **Manage app → Settings → Secrets**) and paste:
   ```toml
   GEMINI_API_KEY = "AIza...your_key_here"
   GEMINI_MODEL = "gemini-3.5-flash-lite"
   GEMINI_EMBEDDING_MODEL = "gemini-embedding-001"
   TOP_K_JOBS = "5"
   RAG_TOP_K = "4"
   ```
5. Click **Deploy**! The app loads `data_seed/` automatically and builds the FAISS indexes on first use.

---

## Using a Full Kaggle Job Dataset (Optional)
Download any Naukri or LinkedIn job postings CSV from Kaggle containing at least `title`, `company`, `skills`, and `description` columns, place it inside `data/jobs/`, and click **Rebuild FAISS Vector Indexes Now** inside the **Evaluation & Guardrails** section.

---

## Live Demo Link
- _Add your Streamlit Community Cloud URL here after deploying._

## Open-Source Inspirations & Credits
- **[srbhr/Resume-Matcher](https://github.com/srbhr/Resume-Matcher):** Inspired the local ATS writing scorecard (0–100), weak bullet-opener critic, instant JD keyword match chips, and evidence-based cover letter workflow.
- **[devcelio/resume-template](https://github.com/devcelio/resume-template):** Inspired the Harvard/ATS one-page resume guide (`data_seed/career_notes/harvard_ats_resume_guide.md`), Student vs. Experienced section order toggle, and Overleaf-ready LaTeX (`.tex`) export.
