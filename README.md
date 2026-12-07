---
title: DocIntel
emoji: 📄
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# 📄 DocIntel — AI Document Intelligence

Understand Arabic & English documents ...
# 📄 DocIntel — AI Document Intelligence

Understand Arabic & English documents (PDFs, scans, photos) with free, CPU-only AI.

## ✅ Features (so far)
- **Step 1:** Smart text extraction
  - Digital PDF pages → embedded text (fast & exact)
  - Scanned pages / images → OCR (EasyOCR, Arabic + English, CPU)
  - Per-page result showing which method was used
- **Step 2:** AI understanding
  - Classifies the document (invoice, contract, CV, academic, ...)
  - Summary + key fields as validated JSON (auto-retry on bad LLM output)
  - Pluggable LLM: Gemini free tier or local Ollama — switch from `.env`
- **Step 3:** Chat with your documents (RAG)
  - Page-aware chunking with overlap
  - Local multilingual embeddings (`multilingual-e5-small`, CPU, Arabic + English)
  - NumPy vector store with cosine search, persisted to disk
  - Answers grounded in the document, with **verified page citations** (hallucinated pages are dropped)
  - Says "not in the document" instead of guessing
- **Step 4a:** Better retrieval
  - **Hybrid search**: embeddings (meaning) + BM25 (exact words, written from scratch), merged with Reciprocal Rank Fusion
  - Repeated headers/footers removed before chunking (kept once, so facts in them aren't lost)
  - Embedding model preloaded at server start
  - `scripts/evaluate.py`: Hit@k / MRR for vector-only vs hybrid on your own questions

## 🗺️ Roadmap
- [x] Step 1 — Text extraction (PDF + OCR)
- [x] Step 2 — Document classification + structured data extraction (JSON, validated with Pydantic)
- [x] Step 3 — Chat with your documents (RAG) with page citations
- [ ] Step 4 — Docker, background jobs, evaluation metrics, deployment

## 🚀 Run locally
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |  Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt

# Copy .env.example to .env and add your free Gemini key

# Terminal 1 — API (docs at http://localhost:8000/docs)
uvicorn app.main:app --reload

# Terminal 2 — UI
streamlit run ui/streamlit_app.py
```

## 🔌 API
| Method | Endpoint | What it does |
|---|---|---|
| POST | `/documents/extract` | File → text per page |
| POST | `/documents/analyze` | File → type, summary, key fields |
| POST | `/documents/index` | File → ready for questions (returns `doc_id`) |
| GET | `/documents` | List indexed documents |
| POST | `/documents/{doc_id}/ask` | Question → answer + cited pages |

## 🛠️ Troubleshooting
- **Embedding model download stalls** (first `/documents/index` call): download it once by hand.
  PowerShell: `$env:HF_HUB_DISABLE_XET="1"` then
  `python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('intfloat/multilingual-e5-small')"`

## 📏 Evaluate retrieval
```bash
python scripts/evaluate.py "path/to/file.pdf" eval/questions.json
```

## 🧪 Tests
```bash
pytest -v
```

## 🏗️ Structure
```
app/
  main.py              # FastAPI endpoints
  config.py            # settings (.env overridable)
  schemas.py           # Pydantic response models
  services/
    extractor.py       # PDF/image → text (native vs OCR routing)
    ocr.py             # EasyOCR wrapper (lazy-loaded)
    llm.py             # Gemini / Ollama providers (one interface)
    analyzer.py        # classification + key-field extraction
    chunker.py         # pages → overlapping chunks (keeps page numbers)
    embeddings.py      # text → vectors (multilingual-e5, local)
    vector_store.py    # save / search vectors (NumPy, cosine similarity)
    rag.py             # hybrid retrieve → generate → verify citations
    bm25.py            # keyword search (BM25) from scratch
    cleaner.py         # strip repeated page headers / footers
scripts/evaluate.py    # retrieval accuracy: Hit@k, MRR
eval/questions.json    # your test questions + the page each answer is on
ui/streamlit_app.py    # demo UI
tests/                 # pytest
```
