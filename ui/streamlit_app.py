import requests
import streamlit as st

API_URL = "http://localhost:8000"

st.set_page_config(page_title="DocIntel", page_icon="📄", layout="wide")
st.title("📄 DocIntel — AI Document Intelligence")
st.caption("ارفع PDF أو صورة، وهنستخرج النص منها (عربي وإنجليزي)")

uploaded = st.file_uploader("اختار ملف", type=["pdf", "png", "jpg", "jpeg", "webp"])

if uploaded and st.button("استخراج النص", type="primary"):
    with st.spinner("جاري المعالجة... أول مرة ممكن تاخد وقت لتحميل موديل الـ OCR"):
        try:
            resp = requests.post(
                f"{API_URL}/documents/extract",
                files={"file": (uploaded.name, uploaded.getvalue())},
                timeout=600,
            )
        except requests.ConnectionError:
            st.error("الـ API مش شغال. شغّله الأول: uvicorn app.main:app --reload")
            st.stop()

    if resp.status_code != 200:
        st.error(resp.json().get("detail", resp.text))
        st.stop()

    result = resp.json()
    c1, c2, c3 = st.columns(3)
    c1.metric("عدد الصفحات", result["page_count"])
    c2.metric("وقت المعالجة", f'{result["processing_time_sec"]} ث')
    c3.metric("صفحات OCR", sum(p["method"] == "ocr" for p in result["pages"]))

    for page in result["pages"]:
        label = "🔍 OCR" if page["method"] == "ocr" else "📝 نص أصلي"
        with st.expander(f"صفحة {page['page_number']} — {label} — {page['char_count']} حرف"):
            st.markdown(f'<div dir="auto" style="white-space: pre-wrap">{page["text"]}</div>', unsafe_allow_html=True)

    st.download_button("تحميل النتيجة JSON", resp.text, file_name="result.json", mime="application/json")
