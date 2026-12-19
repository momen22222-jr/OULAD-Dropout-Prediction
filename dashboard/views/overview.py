import pandas as pd
import plotly.express as px
import streamlit as st
from utils import ui
from utils.config import ASSETS, DEMOGRAPHIC_COLUMNS, INDIGO, ROSE, GREY
from utils.data_loader import load_student_info, summary_stats, dropout_rate_by, engagement_bins, DEMO_COUNTS

st.title("Predicting student dropout")
st.write(
    "Students who leave a course early lose time and money, and universities lose the chance to help. "
    "This project uses the Open University Learning Analytics Dataset (OULAD) to find the engagement "
    "and background patterns linked to dropout, and to flag students at risk early enough to act."
)

df = load_student_info()
if df is None:
    ui.empty_state(
        "Showing public OULAD figures, not your processed data.",
        "Put <code>modeling_dataset.parquet</code> (from Moaz) in <code>data/processed/</code> and refresh.",
    )

s = summary_stats(df)
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total students", f"{s['total']:,}")
c2.metric("Dropout students", f"{s['dropout']:,}")
c3.metric("Non-dropout students", f"{s['non_dropout']:,}")
c4.metric("Dropout rate", f"{s['pct']:.1f}%")

st.subheader("Outcomes")
left, right = st.columns(2)

with left:
    if df is not None and "final_result" in df.columns:
        counts = df["final_result"].value_counts().rename_axis("Result").reset_index(name="Students")
    elif df is not None:
        counts = (df["dropout"].map({1: "Dropout", 0: "Not dropout"}).value_counts()
                  .rename_axis("Result").reset_index(name="Students"))
    else:
        counts = pd.DataFrame({"Result": list(DEMO_COUNTS), "Students": list(DEMO_COUNTS.values())})
    counts["is_dropout"] = counts["Result"].str.lower().isin(["withdrawn", "dropout"])
    fig = px.bar(counts, x="Result", y="Students", color="is_dropout",
                 color_discrete_map={True: ROSE, False: INDIGO}, title="Outcome")
    fig.update_layout(showlegend=False, margin=dict(t=50, b=10))
    st.plotly_chart(fig, width="stretch")

with right:
    if df is not None:
        usable = {k: v for k, v in DEMOGRAPHIC_COLUMNS.items() if k in df.columns}
        col = st.selectbox("Dropout rate by", list(usable), format_func=usable.get)
        rate = dropout_rate_by(df, col)
        fig = px.bar(rate, x=col, y="dropout_rate", hover_data=["students"],
                     labels={"dropout_rate": "Dropout rate (%)", col: usable[col]},
                     color_discrete_sequence=[GREY])
        fig.update_layout(margin=dict(t=30, b=10))
        st.plotly_chart(fig, width="stretch")
    else:
        st.caption("The demographic breakdown appears once the student data is available.")

if df is not None and "total_clicks_early" in df.columns:
    st.subheader("Early engagement and dropout")
    eb = engagement_bins(df)
    fig = px.bar(eb, x="bin", y="dropout_rate", hover_data=["students"],
                 labels={"bin": "Total VLE clicks in the first 4 weeks", "dropout_rate": "Dropout rate (%)"},
                 color_discrete_sequence=[ROSE])
    fig.update_layout(margin=dict(t=20, b=10))
    st.plotly_chart(fig, width="stretch")
    st.caption("The more a student engages in the first four weeks, the less likely they are to drop out.")

st.subheader("Key findings")
custom = ui.read_text(ASSETS / "key_findings.md")
if custom:
    st.markdown(custom)
else:
    ui.empty_state("Add the team's findings here.",
                   "Write them in <code>dashboard/assets/key_findings.md</code> (Markdown) and they show up automatically.")
if df is not None:
    st.markdown("**Computed from the data**")
    for col, name in DEMOGRAPHIC_COLUMNS.items():
        if col in df.columns:
            r = dropout_rate_by(df, col)
            if len(r) > 1:
                hi, lo = r.iloc[0], r.iloc[-1]
                st.markdown(f"- **{name}:** highest dropout in *{hi[col]}* ({hi['dropout_rate']}%), "
                            f"lowest in *{lo[col]}* ({lo['dropout_rate']}%).")

st.subheader("Exploratory analysis")
imgs = ui.find_images(ASSETS / "eda")
if imgs:
    ui.show_images(imgs)
else:
    ui.empty_state("No EDA charts yet.",
                   "Copy Moaz's figures (PNG) into <code>dashboard/assets/eda/</code>. The file name becomes the caption.")
