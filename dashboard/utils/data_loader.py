import pandas as pd
import streamlit as st
from utils.config import STUDENT_INFO_CANDIDATES, DROPOUT_LABELS

# Public OULAD figures, used only when no data file is found.
DEMO_COUNTS = {"Pass": 12361, "Withdrawn": 10156, "Fail": 7052, "Distinction": 3024}

@st.cache_data(show_spinner=False)
def load_student_info():
    """Return the student table with a 0/1 'dropout' column, or None if no data file is found."""
    for path in STUDENT_INFO_CANDIDATES:
        if path.exists():
            df = pd.read_parquet(path) if path.suffix == ".parquet" or path.is_dir() else pd.read_csv(path)
            return add_dropout_flag(df)
    return None

def add_dropout_flag(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "dropout_target" in df.columns:               # Moaz's modeling dataset
        df["dropout"] = df["dropout_target"].astype(int)
    else:
        df["dropout"] = (df["final_result"].astype(str).str.strip().str.lower()
                         .isin([x.lower() for x in DROPOUT_LABELS])).astype(int)
    return df

def summary_stats(df: pd.DataFrame | None):
    if df is None:
        total = sum(DEMO_COUNTS.values())
        drop = sum(v for k, v in DEMO_COUNTS.items() if k.lower() in DROPOUT_LABELS)
    else:
        total, drop = len(df), int(df["dropout"].sum())
    return dict(total=total, dropout=drop, non_dropout=total - drop, pct=100 * drop / total)

def dropout_rate_by(df: pd.DataFrame, col: str, min_n: int = 100) -> pd.DataFrame:
    d = df.assign(**{col: df[col].fillna("Missing")})
    g = d.groupby(col)["dropout"].agg(students="size", dropout_rate="mean").reset_index()
    g = g[g["students"] >= min_n].copy()
    g["dropout_rate"] = (g["dropout_rate"] * 100).round(1)
    return g.sort_values("dropout_rate", ascending=False)

def engagement_bins(df: pd.DataFrame) -> pd.DataFrame:
    """Dropout rate by total VLE clicks in the first 4 weeks."""
    bins = [-1, 0, 10, 50, 100, 250, 500, 1000, float("inf")]
    labels = ["0", "1-10", "11-50", "51-100", "101-250", "251-500", "501-1000", ">1000"]
    d = df.assign(bin=pd.cut(df["total_clicks_early"], bins=bins, labels=labels))
    g = d.groupby("bin", observed=True)["dropout"].agg(students="size", dropout_rate="mean").reset_index()
    g["dropout_rate"] = (g["dropout_rate"] * 100).round(1)
    return g

@st.cache_data(show_spinner=False)
def feature_defaults() -> dict:
    """Typical value of every column (median / most common). Fills model inputs the form doesn't ask for."""
    df = load_student_info()
    if df is None:
        return {}
    out = {}
    for c in df.columns:
        if c in ("dropout", "dropout_target", "id_student"):
            continue
        s = df[c].dropna()
        if s.empty:
            continue
        out[c] = s.median() if pd.api.types.is_numeric_dtype(s) else s.mode().iloc[0]
    return out


@st.cache_data(show_spinner=False)
def _typical_values(active: int) -> dict:
    """Median / most common value of every column among students with (1) or without (0) early VLE activity."""
    df = load_student_info()
    if df is None:
        return {}
    if "has_early_vle_activity" in df.columns:
        df = df[df["has_early_vle_activity"] == active]
    out = {}
    for c in df.columns:
        if c in ("dropout", "dropout_target", "id_student"):
            continue
        s = df[c].dropna()
        if s.empty:
            out[c] = float("nan")          # e.g. last-activity date for students with no activity
        else:
            out[c] = s.median() if pd.api.types.is_numeric_dtype(s) else s.mode().iloc[0]
    return out

@st.cache_data(show_spinner=False)
def _click_shares() -> dict:
    """Typical share of early clicks falling in each period, among active students."""
    df = load_student_info()
    cols = ["clicks_pre_start", "clicks_week_1_early", "clicks_week_2_early", "clicks_week_3_early", "clicks_week_4_early"]
    if df is None or not all(c in df.columns for c in cols + ["total_clicks_early"]):
        return {}
    a = df[df["total_clicks_early"] > 0]
    sh = {c: float((a[c] / a["total_clicks_early"]).median()) for c in cols}
    total = sum(sh.values()) or 1.0
    return {c: v / total for c, v in sh.items()}

def complete_row(values: dict) -> dict:
    """Turn the form inputs into a full feature row, keeping the unasked features consistent with the inputs."""
    nan = float("nan")
    clicks, days = values.get("total_clicks_early", 0), values.get("active_days_early", 0)
    n_sub, n_missed = values.get("n_submitted_assessments_early", 0), values.get("n_missed_assessments_early", 0)
    row = dict(_typical_values(int(clicks > 0)))
    row.update(values)
    # engagement
    row["has_early_vle_activity"] = int(clicks > 0)
    if clicks > 0:
        days = max(days, 1)
        row["active_days_early"] = days
        row["avg_clicks_per_active_day_early"] = clicks / days
        for c, share in _click_shares().items():
            row[c] = round(clicks * share)
        row["max_daily_clicks_early"] = min(row.get("max_daily_clicks_early", clicks), clicks)
    else:
        row["active_days_early"] = 0
    # assessments
    row["has_early_submission"] = int(n_sub > 0)
    n_due = int(max(row.get("n_due_assessments_early", 0) or 0, n_missed))
    row["n_due_assessments_early"] = n_due
    row["n_submitted_due_assessments_early"] = max(0, min(n_sub, n_due - n_missed))
    row["submission_rate_early"] = row["n_submitted_due_assessments_early"] / n_due if n_due > 0 else nan
    if n_sub > 0:
        row["weighted_avg_score_early"] = values.get("avg_score_early", nan)
    else:
        row["avg_score_early"] = row["weighted_avg_score_early"] = row["avg_days_late_early"] = nan
    return row
