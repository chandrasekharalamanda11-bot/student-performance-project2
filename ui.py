"""Look and feel only. No data or calculations here."""
import streamlit as st

CSS = """
<style>
.block-container {padding-top: 3.5rem; max-width: 1200px;}

/* header banner */
.hero {background: linear-gradient(120deg,#4F46E5,#7C3AED 55%,#0EA5E9); color:#fff;
       padding: 28px 32px; border-radius: 20px; margin-bottom: 24px;
       box-shadow: 0 12px 30px rgba(79,70,229,.25);}
.hero h1 {color:#fff; font-size: 1.8rem; margin:0; padding:0;}
.hero p {margin:6px 0 0; opacity:.9;}

/* dark sidebar with pill-style menu */
[data-testid="stSidebar"] {background:#111831;}
[data-testid="stSidebar"] * {color:#E5E9F5;}
[data-testid="stSidebar"] [role="radiogroup"] {gap:6px;}
[data-testid="stSidebar"] [role="radiogroup"] label {width:100%; padding:10px 14px;
       border-radius:12px; transition: background .2s;}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {background:rgba(255,255,255,.08);}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
       background: linear-gradient(90deg,#4F46E5,#7C3AED);}

/* cards */
[data-testid="stMetric"], [data-testid="stForm"] {
       background:#fff; border:1px solid #E6E9F2; border-radius:16px; padding:16px;
       box-shadow: 0 4px 16px rgba(23,32,51,.06);}

/* buttons */
.stButton button, .stDownloadButton button, [data-testid="stFormSubmitButton"] button {
       border-radius:10px; font-weight:600; border:1px solid #4F46E5;}
.stButton button:hover, .stDownloadButton button:hover,
[data-testid="stFormSubmitButton"] button:hover {box-shadow:0 6px 16px rgba(79,70,229,.25);}
</style>
"""


def apply_style():
    st.markdown(CSS, unsafe_allow_html=True)


def header():
    st.markdown('<div class="hero"><h1>🎓 Student Academic Performance</h1>'
                '<p>Prediction and Analysis System</p></div>', unsafe_allow_html=True)
