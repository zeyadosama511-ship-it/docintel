import os
import json

import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000")

TYPE_LABELS = {
    "invoice": "🧾 فاتورة",
    "receipt": "🧾 إيصال",
    "contract": "📜 عقد",
    "id_card": "🪪 بطاقة هوية",
    "cv": "👤 سيرة ذاتية",
    "academic": "🎓 محتوى دراسي",
    "letter": "✉️ خطاب",
    "report": "📊 تقرير",
    "other": "📄 أخرى",
}

st.set_page_config(page_title="DocIntel", page_icon="📄", layout="wide")
st.title("📄 DocIntel — AI Document Intelligence")
st.caption("ارفع PDF أو صورة: نقرا النص، نحلل المستند، وتقدر تسأله أي سؤال")

st.session_state.setdefault("doc_id", None)
st.session_state.setdefault("doc_name", None)
st.session_state.setdefault("messages", [])

uploaded = st.file_uploader("اختار ملف", type=["pdf", "png", "jpg", "jpeg", "webp"])


def api_post(path: str, **kwargs):
    try:
        resp = requests.post(f"{API_URL}{path}", timeout=900, **kwargs)
    except requests.ConnectionError:
        st.error("الـ API مش شغال. شغّله الأول: uvicorn app.main:app --reload")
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


def rtl(text: str) -> str:
    return f'<div dir="auto" style="white-space: pre-wrap">{text}</div>'


def show_pages(extraction: dict):
    for page in extraction["pages"]:
        label = "🔍 OCR" if page["method"] == "ocr" else "📝 نص أصلي"
        with st.expander(f"صفحة {page['page_number']} — {label} — {page['char_count']} حرف"):
            st.markdown(rtl(page["text"]), unsafe_allow_html=True)


def show_answer(msg: dict):
    st.markdown(rtl(msg["answer"]), unsafe_allow_html=True)
    if msg["cited_pages"]:
        st.caption("📄 المصدر: " + "، ".join(f"صفحة {p}" for p in msg["cited_pages"]))
    with st.expander("الأجزاء اللي اتقرت من المستند"):
        for s in msg["sources"]:
            st.markdown(f"**صفحة {s['page_number']}** — تشابه {s['score']:.2f}")
            st.markdown(rtl(s["text"]), unsafe_allow_html=True)


tab_analyze, tab_chat = st.tabs(["🧠 تحليل المستند", "💬 اسأل المستند"])

# ---------------- Tab 1: extract + analyze ----------------
with tab_analyze:
    if not uploaded:
        st.info("ارفع ملف الأول")
    else:
        col_a, col_b = st.columns(2)
        do_extract = col_a.button("📝 استخراج النص فقط", use_container_width=True)
        do_analyze = col_b.button("🧠 تحليل بالذكاء الاصطناعي", type="primary", use_container_width=True)

        if do_extract:
            with st.spinner("جاري استخراج النص..."):
                result = api_post("/documents/extract", files=upload_files())
            c1, c2, c3 = st.columns(3)
            c1.metric("عدد الصفحات", result["page_count"])
            c2.metric("وقت المعالجة", f'{result["processing_time_sec"]} ث')
            c3.metric("صفحات OCR", sum(p["method"] == "ocr" for p in result["pages"]))
            show_pages(result)

        if do_analyze:
            with st.spinner("جاري القراءة والتحليل..."):
                result = api_post("/documents/analyze", files=upload_files())
            a, ex = result["analysis"], result["extraction"]
            st.subheader(a["title"])
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("نوع المستند", TYPE_LABELS.get(a["document_type"], a["document_type"]))
            c2.metric("الثقة", f'{a["confidence"]:.0%}')
            c3.metric("اللغة", a["language"])
            c4.metric("الوقت الكلي", f'{ex["processing_time_sec"] + result["llm_time_sec"]:.1f} ث')
            st.markdown("#### الملخص")
            st.markdown(rtl(a["summary"]), unsafe_allow_html=True)
            st.markdown("#### البيانات المستخرجة")
            st.table({"الحقل": [f["name"] for f in a["key_fields"]], "القيمة": [f["value"] for f in a["key_fields"]]})
            with st.expander("النص الكامل"):
                show_pages(ex)
            st.download_button("تحميل التحليل JSON", json.dumps(a, ensure_ascii=False, indent=2),
                               file_name="analysis.json", mime="application/json")

# ---------------- Tab 2: chat (RAG) ----------------
with tab_chat:
    if uploaded and st.button("📚 جهّز المستند للأسئلة", type="primary"):
        with st.spinner("بنقسّم المستند ونفهرسه... أول مرة بتحمّل موديل الـ embeddings"):
            info = api_post("/documents/index", files=upload_files())
        st.session_state.doc_id = info["doc_id"]
        st.session_state.doc_name = info["filename"]
        st.session_state.messages = []
        st.success(f'جاهز ✅ {info["page_count"]} صفحة ← {info["chunk_count"]} جزء في {info["processing_time_sec"]} ث')

    if not st.session_state.doc_id:
        st.info("ارفع ملف ودوس «جهّز المستند للأسئلة»")
    else:
        st.caption(f"بتسأل في: **{st.session_state.doc_name}**")

        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                if msg["role"] == "user":
                    st.markdown(rtl(msg["content"]), unsafe_allow_html=True)
                else:
                    show_answer(msg)

        question = st.chat_input("اسأل أي سؤال عن المستند...")
        if question:
            st.session_state.messages.append({"role": "user", "content": question})
            with st.spinner("بدوّر في المستند..."):
                answer = api_post(f"/documents/{st.session_state.doc_id}/ask", json={"question": question})
            st.session_state.messages.append({"role": "assistant", **answer})
            st.rerun()
