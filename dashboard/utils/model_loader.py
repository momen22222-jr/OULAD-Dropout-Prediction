import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from utils.config import MODEL_CANDIDATES, PREPROCESSOR_CANDIDATES

class Predictor:
    """Wraps a saved model (+ optional separate preprocessor) behind one interface."""
    def __init__(self, model, preprocessor=None, name="Saved model", demo=False, note=""):
        self.model, self.preprocessor, self.name, self.demo, self.note = model, preprocessor, name, demo, note

    def predict_proba(self, df: pd.DataFrame) -> float:
        X = self.preprocessor.transform(df) if self.preprocessor is not None else df
        return float(self.model.predict_proba(X)[0, 1])

    def missing_columns(self, df: pd.DataFrame):
        expected = getattr(self.preprocessor or self.model, "feature_names_in_", None)
        return [] if expected is None else [c for c in expected if c not in df.columns]

class _DemoModel:
    """Placeholder so the page can be demonstrated before the real model exists."""
    def predict_proba(self, df):
        r = df.iloc[0]
        z = (-0.3 + 0.5 * r.get("num_of_prev_attempts", 0)
             - 0.9 * np.log1p(r.get("total_clicks_early", 0)) / 6
             - 0.06 * r.get("active_days_early", 0)
             - 0.025 * (r.get("avg_score_early", 60) - 60) + 0.8)
        p = 1 / (1 + np.exp(-z))
        return np.array([[1 - p, p]])

@st.cache_resource(show_spinner=False)
def load_predictor():
    model_path = next((p for p in MODEL_CANDIDATES if p.exists()), None)
    if model_path is None:
        return Predictor(_DemoModel(), name="Demo placeholder", demo=True)
    obj = joblib.load(model_path)
    pre_path = next((p for p in PREPROCESSOR_CANDIDATES if p.exists()), None)
    pre = joblib.load(pre_path) if pre_path else None
    if isinstance(obj, dict):                       # {"model":..., "preprocessor":...}
        pre = obj.get("preprocessor", obj.get("pipeline_preprocessor", pre))
        obj = obj.get("model", obj.get("pipeline"))
    info = model_path.with_name("model_info.json")
    note = json.loads(info.read_text(encoding="utf-8")).get("note", "") if info.exists() else ""
    return Predictor(obj, pre, name=model_path.stem.replace("_", " ").title(), note=note)
