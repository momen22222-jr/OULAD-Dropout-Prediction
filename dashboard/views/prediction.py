import pandas as pd
import streamlit as st
from utils.config import FEATURES, THRESHOLD, EARLY_PERIOD_DAYS, ROSE, INDIGO
from utils.model_loader import load_predictor
from utils.data_loader import complete_row

st.title("Student dropout prediction")
st.write(f"Enter a student's details. Engagement inputs cover the first {EARLY_PERIOD_DAYS} days of the course.")

predictor = load_predictor()
if predictor.demo:
    st.warning("**Demo mode.** No trained model found in `models/best_model.joblib`, so the numbers below come "
               "from a placeholder formula and mean nothing. Do not present them as results.")
else:
    st.success(f"Model loaded: {predictor.name}")
    if predictor.note:
        st.caption(predictor.note)

values = {}
with st.form("student_form"):
    groups = list(dict.fromkeys(f["group"] for f in FEATURES))
    tabs = st.tabs(groups)
    for tab, group in zip(tabs, groups):
        with tab:
            cols = st.columns(2)
            for i, f in enumerate([x for x in FEATURES if x["group"] == group]):
                with cols[i % 2]:
                    if f["type"] == "select":
                        values[f["name"]] = st.selectbox(f["label"], f["options"], index=f.get("default", 0))
                    else:
                        values[f["name"]] = st.number_input(f["label"], min_value=f["min"], max_value=f["max"],
                                                            value=f["default"], step=f["step"])
    submitted = st.form_submit_button("Estimate dropout risk", type="primary")

if submitted:
    row = pd.DataFrame([complete_row(values)])   # form values + consistent typical values
    missing = predictor.missing_columns(row)
    if missing:
        st.error(f"The model expects columns the form does not provide: {', '.join(missing)}. "
                 "Update FEATURES in dashboard/utils/config.py to match the training data.")
        st.stop()
    try:
        prob = predictor.predict_proba(row)
    except Exception as e:
        st.error(f"The model could not score this input: {e}")
        st.stop()

    at_risk = prob >= THRESHOLD
    st.divider()
    a, b = st.columns(2)
    a.metric("Predicted class", "Dropout Risk" if at_risk else "Not Identified as Dropout Risk")
    b.metric("Dropout probability", f"{prob:.1%}")
    st.progress(min(max(prob, 0.0), 1.0))
    st.caption("Inputs not shown on the form (for example weekly click counts) are filled in with typical values that stay consistent with the inputs above.")
    st.info("This is a statistical estimate, not a guaranteed outcome. It should support, not replace, "
            "an advisor's judgement, and a low score does not mean a student needs no support.")
