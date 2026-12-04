# 📄 DocIntel — AI Document Intelligence

Understand Arabic & English documents (PDFs, scans, photos) with free, CPU-only AI.

## ✅ Features (so far)
- **Step 1:** Smart text extraction
  - Digital PDF pages → embedded text (fast & exact)
  - Scanned pages / images → OCR (EasyOCR, Arabic + English, CPU)
  - Per-page result showing which method was used

## 🗺️ Roadmap
- [x] Step 1 — Text extraction (PDF + OCR)
- [ ] Step 2 — Document classification + structured data extraction (JSON)
- [ ] Step 3 — Chat with your documents (RAG) with page citations
- [ ] Step 4 — Docker, background jobs, evaluation metrics, deployment

## 🚀 Run locally
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |  Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt

# Terminal 1 — API (docs at http://localhost:8000/docs)
uvicorn app.main:app --reload

# Terminal 2 — UI
streamlit run ui/streamlit_app.py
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
ui/streamlit_app.py    # demo UI
tests/                 # pytest
```
