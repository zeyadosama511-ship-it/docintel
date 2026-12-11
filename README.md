# 📄 DocIntel — AI Document Intelligence

Upload a PDF, scan or photo — in **Arabic or English** — and DocIntel reads it, classifies it, extracts the key fields, and lets you **chat with it**. Every answer comes with verified page citations, and it says *"not in the document"* instead of guessing.

Runs on a normal laptop: **CPU-only, free tools** (local embeddings + OCR, Gemini free tier or a local Ollama model).

<p align="center">
  <img src="docs/welcome.png" alt="DocIntel welcome screen" width="880">
</p>

<!-- Demo video: drag the .mp4 into the GitHub editor and paste the link on its own line here -->

## ✨ What it does

| | |
|---|---|
| 📝 **Smart text extraction** | Digital PDFs use the embedded text (fast and exact). Scanned pages and images go through OCR (EasyOCR, Arabic + English). |
| 🧠 **Document understanding** | Classifies the document (invoice, contract, CV, academic, ...), writes a summary and extracts key fields as **validated JSON** (Pydantic, with automatic retry on bad LLM output). |
| 💬 **Chat with the document (RAG)** | Hybrid retrieval, answers grounded in the text, **page citations that are verified** (a page the model "invents" is dropped), and an honest refusal when the answer isn't there. |

<p align="center">
  <img src="docs/analyze.png" alt="Analysis result: type, summary and key fields" width="880">
</p>

## 💬 Example

Asked on a university lecture about the backpropagation algorithm (29 pages):

| Question | Result |
|---|---|
| *Why is it impossible to compute the error signal for internal neurons directly?* | Correct answer, cited **page 19** (the sentence is on that page). |
| *What is the backpropagation algorithm?* | Correct answer assembled from the lecture (it checks out against page 5). |
| *What is the ANN* | **Refuses**: the lecture never defines "ANN" (it only uses MLP / FNN), so the system says the document doesn't mention it instead of inventing a definition. |

<p align="center">
  <img src="docs/chat.png" alt="Chat with a document: answer with page citation" width="880">
</p>

## 🧩 How it works

```
            ┌────────────── index (once per document) ──────────────┐
 PDF/image → extract text (native | OCR) → clean headers/footers → chunk (800 chars, 150 overlap)
                                                                   → embeddings (multilingual-e5-small) → vector store

            ┌────────────── ask (every question) ───────────────────┐
 question → embeddings (meaning)  ┐
          → BM25 (exact words)    ┴→ Reciprocal Rank Fusion → top-4 chunks → LLM (JSON answer)
                                                              → keep only cited pages that were really retrieved
```

Design decisions worth knowing:
- **Hybrid search** — embeddings find paraphrases, BM25 (written from scratch, with Arabic letter normalisation) finds names, numbers and codes. Merged with Reciprocal Rank Fusion, which ignores raw scores (they live on different scales).
- **Provider interface for the LLM** — Gemini or Ollama behind one small protocol; switch from `.env`.
- **Structured output** — every LLM answer is parsed into a Pydantic model; invalid JSON triggers a retry.
- **Transient API errors** (503 / 429 from Gemini) are retried with exponential backoff.
- **Safe uploads** — size limit, extension whitelist, and document ids are validated against path traversal.

## 📊 Measured retrieval quality

Evaluated with `scripts/evaluate.py` on one 9-page English lecture PDF with **20 hand-verified questions** (15 English, 5 Arabic). A question counts as a hit if a chunk from the correct page is in the top-k.

| | Hit@1 | Hit@3 | Hit@4 | MRR |
|---|---|---|---|---|
| Vector search only | 75% | 90% | 95% | 0.84 |
| **Hybrid (vector + BM25)** | **80%** | 90% | 95% | **0.86** |

Honest reading: hybrid search helped on exact-term questions (one question moved from rank 2 to rank 1), but with 20 questions on one document the gain is small and I did not tune weights on it.

## ⚠️ Known limitations

- **Broad questions** such as *"What are the applications of logic programming?"* can miss: the word "applications" also appears on intro pages, so the right pages ranked 7th–10th (outside the top-4).
- **Arabic retrieval is a bit weaker** than English in my test (two of five Arabic questions only reached rank 3 and 4).
- **Acronyms** that are never spelled out in the document are not understood (by design the system refuses rather than guesses).
- **Diagrams and figures** are not understood; only their text (via OCR when a page has none).
- **OCR on CPU is slow** (a 39-page scanned document took several minutes).
- The evaluation set is small and comes from a single document.
- Indexes are stored on local disk (`data/`); there is no multi-user or authentication layer.

## 🚀 Run locally

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |  Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt

# Copy .env.example to .env and add a free Gemini key (https://aistudio.google.com/apikey)
# or set LLM_PROVIDER=ollama to use a local model.

# Terminal 1 — API (interactive docs at http://localhost:8000/docs)
uvicorn app.main:app --port 8000

# Terminal 2 — UI (http://localhost:8501)
streamlit run ui/streamlit_app.py
```

The first indexing run downloads the embedding model (~470 MB) once.

### Docker

A `Dockerfile` is included (CPU-only PyTorch, models downloaded at build time, API + UI in one container):

```bash
docker build -t docintel .
docker run -p 7860:7860 -e GEMINI_API_KEY=your_key docintel   # UI at http://localhost:7860
```

> I wrote this image but have not been able to build it on my own machine yet.

## 🔌 API

| Method | Endpoint | What it does |
|---|---|---|
| POST | `/documents/extract` | File → text per page |
| POST | `/documents/analyze` | File → type, summary, key fields |
| POST | `/documents/index` | File → ready for questions (returns `doc_id`) |
| GET | `/documents` | List indexed documents |
| POST | `/documents/{doc_id}/ask` | Question → answer + cited pages |

## 🧪 Tests and evaluation

```bash
pytest -v                                                    # unit tests
python scripts/evaluate.py "path/to/file.pdf" eval/questions.json   # Hit@k / MRR
```

Tests cover extraction routing, the analyzer, chunking, RAG (with mocked embeddings and LLM), BM25, header/footer cleaning, hybrid search and the LLM retry logic.

## 🛠️ Troubleshooting

- **Embedding model download stalls** on the first `/documents/index` call. PowerShell: `$env:HF_HUB_DISABLE_XET="1"` and then
  `python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('intfloat/multilingual-e5-small')"`
- **`503 UNAVAILABLE` from Gemini** means Google's free tier is busy; the app retries automatically, otherwise try again in a minute.
- **"The API is not running"** in the UI: start `uvicorn` first (see above).

## 🏗️ Project structure

```
app/
  main.py              # FastAPI endpoints
  config.py            # settings (overridable from .env)
  schemas.py           # Pydantic models
  services/
    extractor.py       # PDF/image → text (native vs OCR routing)
    ocr.py             # EasyOCR wrapper (lazy-loaded)
    llm.py             # Gemini / Ollama providers, validation + retries
    analyzer.py        # classification + key-field extraction
    chunker.py         # pages → overlapping chunks (keeps page numbers)
    embeddings.py      # text → vectors (multilingual-e5, local)
    vector_store.py    # save / search vectors (NumPy, cosine similarity)
    rag.py             # hybrid retrieve → generate → verify citations
    bm25.py            # keyword search (BM25) from scratch
    cleaner.py         # strip repeated page headers / footers
scripts/evaluate.py    # retrieval accuracy: Hit@k, MRR
eval/questions.json    # test questions + the page each answer is on
ui/                    # Streamlit UI (streamlit_app.py + style.css)
tests/                 # pytest
```

## 🧱 Tech stack

Python · FastAPI · Pydantic v2 · Streamlit · PyMuPDF · EasyOCR · sentence-transformers (`multilingual-e5-small`) · NumPy · Google Gemini API / Ollama · pytest · Docker
