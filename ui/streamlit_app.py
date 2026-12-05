import json

import requests
import streamlit as st

API_URL = "http://localhost:8000"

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
st.caption("ارفع PDF أو صورة: هنستخرج النص، نعرف نوع المستند، ونطلع أهم بياناته")

uploaded = st.file_uploader("اختار ملف", type=["pdf", "png", "jpg", "jpeg", "webp"])


def call_api(endpoint: str):
    try:
        resp = requests.post(
            f"{API_URL}/documents/{endpoint}",
            files={"file": (uploaded.name, uploaded.getvalue())},
            timeout=900,
        )
    except requests.ConnectionError:
        st.error("الـ API مش شغال. شغّله الأول: uvicorn app.main:app --reload")
        st.stop()
    if resp.status_code != 200:
        st.error(resp.json().get("detail", resp.text))
        st.stop()
    return resp.json()


def show_pages(extraction: dict):
    for page in extraction["pages"]:
        label = "🔍 OCR" if page["method"] == "ocr" else "📝 نص أصلي"
        with st.expander(f"صفحة {page['page_number']} — {label} — {page['char_count']} حرف"):
            st.markdown(f'<div dir="auto" style="white-space: pre-wrap">{page["text"]}</div>', unsafe_allow_html=True)


if uploaded:
    col_a, col_b = st.columns(2)
    do_extract = col_a.button("📝 استخراج النص فقط", use_container_width=True)
    do_analyze = col_b.button("🧠 تحليل المستند بالذكاء الاصطناعي", type="primary", use_container_width=True)

    if do_extract:
        with st.spinner("جاري استخراج النص..."):
            result = call_api("extract")
        c1, c2, c3 = st.columns(3)
        c1.metric("عدد الصفحات", result["page_count"])
        c2.metric("وقت المعالجة", f'{result["processing_time_sec"]} ث')
        c3.metric("صفحات OCR", sum(p["method"] == "ocr" for p in result["pages"]))
        show_pages(result)
        st.download_button("تحميل النتيجة JSON", json.dumps(result, ensure_ascii=False, indent=2),
                           file_name="extraction.json", mime="application/json")

    if do_analyze:
        with st.spinner("جاري القراءة والتحليل..."):
            result = call_api("analyze")
        a, ex = result["analysis"], result["extraction"]

        st.subheader(a["title"])
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("نوع المستند", TYPE_LABELS.get(a["document_type"], a["document_type"]))
        c2.metric("الثقة", f'{a["confidence"]:.0%}')
        c3.metric("اللغة", a["language"])
        c4.metric("الوقت الكلي", f'{ex["processing_time_sec"] + result["llm_time_sec"]:.1f} ث')

        st.markdown("#### الملخص")
        st.markdown(f'<div dir="auto">{a["summary"]}</div>', unsafe_allow_html=True)

        st.markdown("#### البيانات المستخرجة")
        st.table({"الحقل": [f["name"] for f in a["key_fields"]], "القيمة": [f["value"] for f in a["key_fields"]]})

        with st.expander("النص الكامل"):
            show_pages(ex)
        st.download_button("تحميل التحليل JSON", json.dumps(a, ensure_ascii=False, indent=2),
                           file_name="analysis.json", mime="application/json")
