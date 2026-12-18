import pandas as pd
import plotly.express as px
import streamlit as st
from utils import ui
from utils.config import ASSETS, INDIGO

st.title("Fairness analysis")
st.write("Does the model work equally well for different groups of students? "
         "These results come from Fairlearn, evaluated per demographic group.")

FAIR = ASSETS / "fairness"
path = FAIR / "fairness_metrics.csv"
if path.exists():
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    c1, c2 = st.columns(2)
    attr = c1.selectbox("Demographic attribute", list(dict.fromkeys(df["attribute"])))
    sub = df[df["attribute"] == attr]
    metrics = [c for c in sub.select_dtypes("number").columns if c != "count" and sub[c].notna().any()]
    metric = c2.selectbox("Metric", metrics, index=metrics.index("recall") if "recall" in metrics else 0)
    sub = sub.dropna(subset=[metric]).sort_values(metric)

    has_count = "count" in sub.columns and sub["count"].notna().any()
    fig = px.bar(sub, x=metric, y="group", orientation="h", text_auto=".3f",
                 hover_data=["count"] if has_count else None, color_discrete_sequence=[INDIGO])
    fig.update_layout(margin=dict(t=20, b=10), height=140 + 34 * len(sub), yaxis_title=None,
                      xaxis_range=[0, 1] if sub[metric].max() <= 1 else None)
    st.plotly_chart(fig, width="stretch")

    hi, lo = sub.iloc[-1], sub.iloc[0]
    gap = hi[metric] - lo[metric]
    st.metric(f"Gap in {metric} across {attr.lower()} groups", f"{gap:.3f}",
              help=f"Highest: {hi['group']} ({hi[metric]:.3f}). Lowest: {lo['group']} ({lo[metric]:.3f}).")
    st.markdown(f"{metric.replace('_', ' ').capitalize()} is highest for **{hi['group']}** and lowest for **{lo['group']}**.")
    if has_count:
        small = sub[sub["count"] < 100]
        if len(small):
            st.caption("Small groups (under 100 students) give unstable estimates: "
                       + ", ".join(f"{r.group} (n={int(r['count'])})" for _, r in small.iterrows()) + ".")
    with st.expander("Full results table"):
        st.dataframe(df, width="stretch", hide_index=True)
else:
    ui.empty_state("Fairlearn results not found.",
                   "Save a CSV with columns <code>attribute, group, count, accuracy, precision, recall, f1, "
                   "selection_rate</code> (one row per group) as <code>dashboard/assets/fairness/fairness_metrics.csv</code>.")

findings = ui.read_text(FAIR / "fairness_findings.md")
if findings:
    st.subheader("Main findings")
    st.markdown(findings)

imgs = ui.find_images(FAIR)
if imgs:
    st.subheader("Fairness visualizations")
    ui.show_images(imgs)

st.subheader("Why fairness analysis matters, and its limits")
st.markdown(
    "- **Why it matters:** a model that misses more at-risk students in one group means that group gets less support.\n"
    "- **Limit: small groups.** Few students in a group makes its numbers unstable.\n"
    "- **Limit: no single definition of fair.** Equal recall, equal selection rates and equal accuracy can't all be achieved at once.\n"
    "- **Limit: only the groups we measured.** Gender, region and education were checked. Other characteristics, and overlaps between groups, were not.\n"
    "- **Limit: it describes, it doesn't explain.** A gap shows where to investigate, not why it exists.\n"
    "- **Limit: it depends on the threshold and the test sample.** Results can change if either changes."
)
