"""Train a scikit-learn Random Forest for the dashboard's Prediction page.

Run from the project root (with the venv active):
    python dashboard/train_dashboard_model.py

Reads  data/processed/modeling_dataset.parquet   (Moaz's early-window features)
Writes models/best_model.joblib and models/model_info.json
"""
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "modeling_dataset.parquet"
OUT = ROOT / "models"
IDENTIFIERS = ["code_module", "code_presentation", "id_student"]   # not features (feature_manifest.csv)
TARGET = "dropout_target"

if not DATA.exists():
    sys.exit(f"Dataset not found: {DATA}\nCopy Moaz's modeling_dataset.parquet into data/processed/ first.")

df = pd.read_parquet(DATA)
X, y = df.drop(columns=IDENTIFIERS + [TARGET]), df[TARGET]
cat = X.select_dtypes(exclude="number").columns.tolist()
num = [c for c in X.columns if c not in cat]
print(f"{len(df):,} rows, {X.shape[1]} features ({len(num)} numeric, {len(cat)} categorical)")

pre = ColumnTransformer([
    ("num", SimpleImputer(strategy="median", add_indicator=True), num),
    ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                      ("onehot", OneHotEncoder(handle_unknown="ignore"))]), cat),
])
model = Pipeline([("prep", pre),
                  ("rf", RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                                                n_jobs=-1, random_state=42))])

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
print("Training...")
model.fit(X_tr, y_tr)

prob = model.predict_proba(X_te)[:, 1]
pred = (prob >= 0.5).astype(int)
metrics = dict(accuracy=accuracy_score(y_te, pred), precision=precision_score(y_te, pred),
               recall=recall_score(y_te, pred), f1=f1_score(y_te, pred), roc_auc=roc_auc_score(y_te, prob))
print(f"\nTest set: {len(y_te):,} students")
for k, v in metrics.items():
    print(f"  {k:10s} {v:.4f}")

OUT.mkdir(exist_ok=True)
joblib.dump(model, OUT / "best_model.joblib", compress=3)
note = ("This page uses a scikit-learn Random Forest trained for the dashboard on the same early-window features. "
        "It is not the Databricks Spark model evaluated in the report, so its numbers differ slightly.")
(OUT / "model_info.json").write_text(json.dumps({"note": note, "test_size": len(y_te),
                                                 "metrics": {k: round(v, 4) for k, v in metrics.items()}}, indent=2))
print(f"\nSaved {OUT / 'best_model.joblib'}")
