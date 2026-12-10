import html
import json
import os
from pathlib import Path

import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000")

TYPE_LABELS = {
    "invoice": "🧾 Invoice",
    "receipt": "🧾 Receipt",
    "contract": "📜 Contract",
    "id_card": "🪪 ID card",
    "cv": "👤 Resume / CV",
    "academic": "🎓 Academic",
    "letter": "✉️ Letter",
    "report": "📊 Report",
    "other": "📄 Other",
}

SUGGESTED_QUESTIONS = [
    "Summarize this document in 3 bullet points",
    "What are the key dates and numbers?",
    "Which people or organizations are mentioned?",
    "What is the main topic of this document?",
]

st.set_page_config(page_title="DocIntel — AI Document Intelligence", page_icon="📄", layout="wide")

CSS_FILE = Path(__file__).with_name("style.css")
if CSS_FILE.exists():
    st.markdown(f"<style>{CSS_FILE.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

st.session_state.setdefault("doc_id", None)
st.session_state.setdefault("doc_name", None)
st.session_state.setdefault("messages", [])


# ---------------- helpers ----------------
def esc(text) -> str:
    """Escape text coming from documents / the LLM before putting it in HTML."""
    return html.escape(str(text))


def rtl(text: str) -> str:
    # <br> instead of raw newlines: a blank line would end the HTML block in Markdown
    body = esc(text).replace("\r", "").replace("\n", "<br>")
    return f'<div dir="auto" style="line-height:1.65">{body}</div>'


def api_post(path: str, **kwargs):
    try:
        resp = requests.post(f"{API_URL}{path}", timeout=900, **kwargs)
    except requests.ConnectionError:
        st.error("The API is not running. Start it first: `uvicorn app.main:app --reload`")
        st.stop()
    if resp.status_code != 200:
        try:
            detail = resp.json().get("detail", resp.text)
        except ValueError:
            detail = resp.text
        st.error(detail)
        st.stop()
    return resp.json()


def upload_files():
    return {"file": (uploaded.name, uploaded.getvalue())}


def show_pages(extraction: dict):
    for page in extraction["pages"]:
        label = "🔍 OCR" if page["method"] == "ocr" else "📝 Native text"
        with st.expander(f"Page {page['page_number']} · {label} · {page['char_count']} chars"):
            st.markdown(rtl(page["text"]), unsafe_allow_html=True)


def show_answer(msg: dict):
    st.markdown(rtl(msg["answer"]), unsafe_allow_html=True)
    if msg["cited_pages"]:
        pages = ", ".join(str(p) for p in msg["cited_pages"])
        st.markdown(f'<div class="source">📄 Source: page {esc(pages)}</div>', unsafe_allow_html=True)
    with st.expander("Passages retrieved from the document"):
        for s in msg["sources"]:
            st.markdown(f"**Page {s['page_number']}** · similarity {s['score']:.2f}")
            st.markdown(rtl(s["text"]), unsafe_allow_html=True)


def ask(question: str):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.spinner("Searching the document..."):
        answer = api_post(f"/documents/{st.session_state.doc_id}/ask", json={"question": question})
    st.session_state.messages.append({"role": "assistant", **answer})
    st.rerun()


# ---------------- header / hero ----------------
uploaded = None

st.markdown(
    '<div class="brand">📄 <span>DocIntel</span> <small>AI Document Intelligence</small></div>',
    unsafe_allow_html=True,
)

uploaded = st.file_uploader(
    "Drop a PDF or image here", type=["pdf", "png", "jpg", "jpeg", "webp"], label_visibility="collapsed"
)

if not uploaded:
    st.markdown(
        """
        <div class="hero">
          <div class="pill">ARABIC + ENGLISH · RUNS ON CPU · FREE</div>
          <h1>Understand any document.<br>Ask it anything.</h1>
          <p>Upload a PDF, scan or photo. DocIntel reads it (with OCR when needed), classifies it,
          extracts the key fields, and lets you chat with it — every answer comes with page citations.</p>
        </div>
        <div class="steps">
          <div class="step"><div class="num">1</div><h4>Upload</h4>
            <p>Digital PDFs, scanned pages or photos. Arabic and English are both supported.</p></div>
          <div class="step"><div class="num">2</div><h4>Analyze</h4>
            <p>Get the document type, a summary and the key fields as clean, validated JSON.</p></div>
          <div class="step"><div class="num">3</div><h4>Ask</h4>
            <p>Chat with the document. Answers are grounded in it and cite the exact pages.</p></div>
        </div>
        <div class="chips">
          <span class="chip">Hybrid search (embeddings + BM25)</span>
          <span class="chip">Verified page citations</span>
          <span class="chip">Refuses when the answer isn't in the document</span>
          <span class="chip">EasyOCR · FastAPI · Gemini</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

tab_analyze, tab_chat = st.tabs(["🧠  Analyze", "💬  Chat with document"])

# ---------------- Tab 1: extract + analyze ----------------
with tab_analyze:
    if not uploaded:
        st.info("Upload a file above to get started.")
    else:
        st.markdown(f'<div class="doc-pill">📎 <b>{esc(uploaded.name)}</b></div>', unsafe_allow_html=True)
        col_a, col_b = st.columns(2)
        do_extract = col_a.button("📝  Extract text only", use_container_width=True)
        do_analyze = col_b.button("🧠  Analyze with AI", type="primary", use_container_width=True)

        if do_extract:
            with st.spinner("Extracting text..."):
                result = api_post("/documents/extract", files=upload_files())
            c1, c2, c3 = st.columns(3)
            c1.metric("Pages", result["page_count"])
            c2.metric("Processing time", f'{result["processing_time_sec"]} s')
            c3.metric("OCR pages", sum(p["method"] == "ocr" for p in result["pages"]))
            show_pages(result)

        if do_analyze:
            with st.spinner("Reading and analyzing..."):
                result = api_post("/documents/analyze", files=upload_files())
            a, ex = result["analysis"], result["extraction"]
            total = ex["processing_time_sec"] + result["llm_time_sec"]

            st.markdown(
                f"""
                <div class="card">
                  <span class="badge b-type">{esc(TYPE_LABELS.get(a["document_type"], a["document_type"]))}</span>
                  <span class="badge b-conf">Confidence {a["confidence"]:.0%}</span>
                  <span class="badge b-lang">{esc(a["language"])}</span>
                  <span class="badge b-time">{total:.1f} s</span>
                  <h3 dir="auto">{esc(a["title"])}</h3>
                  {rtl(a["summary"])}
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown('<div class="section-title">Extracted fields</div>', unsafe_allow_html=True)
            if a["key_fields"]:
                cards = "".join(
                    f'<div class="field"><div class="k">{esc(f["name"])}</div>'
                    f'<div class="v" dir="auto">{esc(f["value"])}</div></div>'
                    for f in a["key_fields"]
                )
                st.markdown(f'<div class="fields">{cards}</div>', unsafe_allow_html=True)
            else:
                st.caption("No key fields were found.")

            st.markdown('<div class="section-title">Full text</div>', unsafe_allow_html=True)
            show_pages(ex)  # one expander per page (expanders can't be nested)
            st.download_button(
                "⬇️  Download analysis (JSON)",
                json.dumps(a, ensure_ascii=False, indent=2),
                file_name="analysis.json",
                mime="application/json",
            )

# ---------------- Tab 2: chat (RAG) ----------------
with tab_chat:
    if uploaded and st.button("📚  Prepare document for questions", type="primary"):
        with st.spinner("Chunking and indexing... the first run loads the embedding model"):
            info = api_post("/documents/index", files=upload_files())
        st.session_state.doc_id = info["doc_id"]
        st.session_state.doc_name = info["filename"]
        st.session_state.messages = []
        st.success(
            f'Ready ✅ {info["page_count"]} pages → {info["chunk_count"]} chunks in {info["processing_time_sec"]} s'
        )

    if not st.session_state.doc_id:
        st.info("Upload a file and click “Prepare document for questions”.")
    else:
        st.markdown(
            f'<div class="doc-pill">💬 Asking about <b>{esc(st.session_state.doc_name)}</b></div>',
            unsafe_allow_html=True,
        )

        if not st.session_state.messages:
            st.markdown('<div class="section-title">Try asking</div>', unsafe_allow_html=True)
            cols = st.columns(2)
            for i, q in enumerate(SUGGESTED_QUESTIONS):
                if cols[i % 2].button(q, key=f"sq{i}", use_container_width=True):
                    ask(q)

        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                if msg["role"] == "user":
                    st.markdown(rtl(msg["content"]), unsafe_allow_html=True)
                else:
                    show_answer(msg)

        question = st.chat_input("Ask anything about the document...")
        if question:
            ask(question)
