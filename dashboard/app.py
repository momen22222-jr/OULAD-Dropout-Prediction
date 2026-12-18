"""Run from the project root:  streamlit run dashboard/app.py"""
import streamlit as st
from utils import ui

st.set_page_config(page_title="Student Dropout Dashboard", page_icon=":material/school:", layout="wide")
ui.inject_css()

pages = [
    st.Page("views/overview.py", title="Overview", icon=":material/dashboard:", default=True),
    st.Page("views/prediction.py", title="Student prediction", icon=":material/person_search:"),
    st.Page("views/performance.py", title="Model performance", icon=":material/analytics:"),
    st.Page("views/fairness.py", title="Fairness analysis", icon=":material/balance:"),
]
with st.sidebar:
    st.caption("OULAD Dropout Prediction\nBig Data Analytics project")
st.navigation(pages).run()
