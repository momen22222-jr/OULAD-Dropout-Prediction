import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from utils import ui
from utils.config import ASSETS, BEST_MODEL_NAME

st.title("Model performance and explainability")

ALIASES = {"f1_score": "f1", "f1-score": "f1", "auc": "roc_auc", "roc-auc": "roc_auc", "model_name": "model"}
METRICS = [("accuracy", "Accuracy"), ("precision", "Precision"), ("recall", "Recall"),
           ("f1", "F1-score"), ("roc_auc", "ROC-AUC")]

st.subheader("Model comparison")
path = ASSETS / "model_comparison.csv"
if path.exists():
    comp = pd.read_csv(path)
    comp.columns = [ALIASES.get(c.strip().lower(), c.strip().lower()) for c in comp.columns]
    cols = [m for m, _ in METRICS if m in comp.columns]
    st.dataframe(comp.style.highlight_max(subset=cols, color="#DDE3F8").format({c: "{:.3f}" for c in cols}),
                 width="stretch", hide_index=True)

    names = comp["model"].tolist()
    default = names.index(BEST_MODEL_NAME) if BEST_MODEL_NAME in names else int(comp["f1"].idxmax()) if "f1" in comp else 0
    chosen = st.selectbox("Selected model", names, index=default)
    row = comp[comp["model"] == chosen].iloc[0]
    for col, (key, label) in zip(st.columns(5), METRICS):
        col.metric(label, f"{row[key]:.3f}" if key in row and pd.notna(row[key]) else "n/a")
MODEL_DIR = ASSETS / "model"
cmp_img = MODEL_DIR / "model_comparison.png"
if cmp_img.exists():
    st.image(str(cmp_img), caption="Model comparison", width="stretch")
if not path.exists() and not cmp_img.exists():
    ui.empty_state("Model comparison not found.",
                   "Copy <code>model_comparison.png</code> into <code>dashboard/assets/model/</code>, or save a CSV with columns "
                   "<code>model, accuracy, precision, recall, f1, roc_auc</code> as <code>dashboard/assets/model_comparison.csv</code>.")

st.subheader("Confusion matrix")
cm_csv, cm_png = ASSETS / "confusion_matrix.csv", ASSETS / "confusion_matrix.png"
if cm_csv.exists():
    m = pd.read_csv(cm_csv, header=None).apply(pd.to_numeric, errors="coerce").dropna(how="all").dropna(axis=1, how="all")
    fig = px.imshow(m.values, text_auto=True, color_continuous_scale="Blues",
                    x=["Predicted: not dropout", "Predicted: dropout"],
                    y=["Actual: not dropout", "Actual: dropout"])
    fig.update_layout(coloraxis_showscale=False, width=520, height=420)
    st.plotly_chart(fig)
elif sorted(MODEL_DIR.glob("*confusion_matrix*.png")):
    ui.show_images(sorted(MODEL_DIR.glob("*confusion_matrix*.png")))
elif cm_png.exists():
    st.image(str(cm_png), width=520)
else:
    ui.empty_state("Confusion matrix not found.",
                   "Save a 2x2 CSV (rows = actual, columns = predicted, order: not dropout, dropout) as "
                   "<code>dashboard/assets/confusion_matrix.csv</code>, or a PNG named <code>confusion_matrix.png</code>.")

st.subheader("What drives the predictions (SHAP)")
imgs = ui.find_images(ASSETS / "shap")
if imgs:
    ui.show_images(imgs)
else:
    ui.empty_state("No SHAP plots yet.", "Copy Ahmed's SHAP figures (PNG) into <code>dashboard/assets/shap/</code>.")
expl = ui.read_text(ASSETS / "shap_explanation.md")
if expl:
    st.markdown(expl)
else:
    st.caption("Write a short plain-language explanation of the top factors in "
               "`dashboard/assets/shap_explanation.md` and it will appear here.")
