# SmartHire GenAI — Student Career, Resume Matching & AI Career Mentor Portal

An end-to-end **Generative AI Career Portal** built with **Google Gemini API, LangChain, Embeddings, FAISS Vector Database, RAG, Structured JSON Output, Guardrails, ATS Scoring, Resume Builder, and Streamlit**.

- **Live Demo:** [https://smarthire-genai-r.streamlit.app/](https://smarthire-genai-r.streamlit.app/)
- **Repository:** [https://github.com/ShivA-01-Coder/SmartHire-GenAI](https://github.com/ShivA-01-Coder/SmartHire-GenAI)

---

## How the Project Works (Architecture Diagram)

```mermaid
flowchart LR
    U["Student (Browser / Mobile)"] --> FE["frontend/\nStreamlit UI + Assets"]
    FE --> G["backend/safety/\nGuardrails Layer"]
    G --> P["backend/parsing/\nPDF/DOCX Loader + JSON Parser"]
    G --> M["backend/mentor/\nStreaming RAG AI Career Mentor"]
    G --> GEN["backend/generate/\nCV Suggestions, ATS Score,\nCover Letter & Resume Builder"]
    P --> S["backend/search/\nEmbeddings + FAISS Search"]
    S --> DB["vectorstore/ (FAISS)\n& data_seed/ (Jobs + Guides)"]
    M --> DB
    P --> LLM["Google Gemini API\n(via .env / st.secrets)"]
    M --> LLM
    GEN --> LLM
    S --> LLM
```

---

## Clean Folder Pattern (`frontend/` → `backend/` → other)

```text
SmartHire-GenAI/
├── frontend/                     # 1. FRONTEND — All UI, layout, styling & visual assets
│   ├── __init__.py
│   ├── streamlit_app.py          #    Main Streamlit portal (Home, Mentor, Analyzer, Jobs, CV, About)
│   └── assets/
│       ├── logo.png              #    Cropped navbar & favicon logo
│       ├── logo_full.jpg         #    Original full brand logo
│       └── template_previews/    #    Example resume preview images (T01..T43)
│
├── backend/                      # 2. BACKEND — All AI, RAG, FAISS, parsing, scoring & safety logic
│   ├── __init__.py
│   ├── config.py                 #    Centralized paths, model names & secret loader
│   ├── llm.py                    #    Cached Gemini LLM & Embeddings factory + disk cache
│   ├── evaluate.py               #    Evaluation suite (guardrails, retrieval, RAG, prompt diff)
│   ├── parsing/
│   │   ├── loader.py             #    PDF/DOCX text extraction & LangChain chunking
│   │   └── resume_parser.py      #    Strict JSON LLM extraction + Pydantic validation
│   ├── search/
│   │   ├── embed.py              #    Batched FAISS index builder (429 retry + memory cache)
│   │   └── job_search.py         #    Top-N semantic job search, skill overlap & release dates
│   ├── generate/
│   │   ├── prompts.py            #    Versioned prompt library (v1 vs v2 comparison)
│   │   ├── cv_suggestions.py     #    Actionable CV feedback & tailored resume rewrite
│   │   ├── ats_analyzer.py       #    Local ATS scorecard (0-100), JD keywords & cover letter
│   │   └── resume_builder.py     #    HTML preview + PDF / DOCX / LaTeX (.tex) resume generator
│   ├── mentor/
│   │   └── rag_chain.py          #    Streaming/async RAG mentor with memory & citations
│   └── safety/
│       └── guardrails.py         #    Input safety, injection defense, PII mask & scope filter
│
├── app/
│   └── streamlit_app.py          # Thin compatibility shim -> frontend/streamlit_app.py
│                                 # (keeps the deployed Streamlit Cloud entry point working)
│
├── data_seed/                    # 3. DATA & KNOWLEDGE BASE (safe curated seed files)
│   ├── jobs/jobs.csv             #    68 curated job postings with release dates
│   ├── career_notes/             #    9 career, interview & Harvard/ATS guides
│   ├── resumes/                  #    3 synthetic sample resumes (PDF & DOCX)
│   └── resume_templates/         #    Sanitized template catalog (catalog.json)
│
├── notebooks/                    # 4. EXPLORATION NOTEBOOKS
│   ├── 01_embeddings_explore.ipynb
│   ├── 02_build_faiss.ipynb
│   └── 03_rag_prototype.ipynb
│
├── scripts/                      # 5. HELPER SCRIPTS
│   ├── analyze_templates.py      #    Template catalog generator & ATS-friendly raw importer
│   ├── generate_seed_data.py     #    Sample PDF/DOCX resume generator
│   └── generate_report_pdf.py    #    Capstone PDF report builder
│
├── tests/                        # 6. AUTOMATED TESTS (pytest)
│   ├── test_offline.py           #    Core parser, guardrails, CSV, notebooks & secret-leak tests
│   ├── test_resume_builder.py    #    Template catalog, prefill, HTML/PDF/DOCX tests
│   └── test_ats_and_latex.py     #    ATS scorecard, JD keyword & LaTeX export tests
│
├── reports/                      # 7. REPORTS
│   ├── answer_quality.md         #    Evaluation report
│   └── final_report.pdf          #    Written capstone report
│
├── .streamlit/                   # Streamlit theme config & secrets template
├── data/                         # Runtime uploads, custom Kaggle CSVs & cache (gitignored)
├── vectorstore/                  # Persisted FAISS indices (gitignored; auto-built)
├── requirements.txt
├── .env.example
└── .gitignore
```

> **No Live Scraping:** Per platform Terms of Service, SmartHire GenAI never scrapes LinkedIn or Naukri live. Drop any Kaggle Naukri/LinkedIn CSV into `data/jobs/` to expand the corpus anytime.

---

## Quick Start (Local)

```powershell
pip install -r requirements.txt
copy .env.example .env
# Add your real GEMINI_API_KEY inside .env (get one at https://aistudio.google.com/apikey)
streamlit run frontend/streamlit_app.py
```

*(Running `streamlit run app/streamlit_app.py` also works via the compatibility shim.)*

### Run Tests & Reports
```powershell
pytest tests/ -v
python backend/evaluate.py
python scripts/generate_report_pdf.py
```

---

## Open-Source Inspirations & Credits
- **[srbhr/Resume-Matcher](https://github.com/srbhr/Resume-Matcher):** Inspired the local ATS writing scorecard (0–100), weak bullet-opener critic, instant JD keyword match chips, and evidence-based cover letter workflow.
- **[devcelio/resume-template](https://github.com/devcelio/resume-template):** Inspired the Harvard/ATS one-page resume guide, Student vs. Experienced section order toggle, and Overleaf-ready LaTeX (`.tex`) export.
