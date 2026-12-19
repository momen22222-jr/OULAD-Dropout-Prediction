# Dashboard

Run from the project root:

    pip install -r dashboard/requirements.txt
    streamlit run dashboard/app.py

## Files teammates need to hand over

| From | File | Goes to |
|---|---|---|
| Ahmed | trained model (full pipeline) | `models/best_model.joblib` |
| Ahmed | metrics table: `model, accuracy, precision, recall, f1, roc_auc` | `dashboard/assets/model_comparison.csv` |
| Ahmed | 2x2 confusion matrix | `dashboard/assets/confusion_matrix.csv` (or `.png`) |
| Ahmed | SHAP figures | `dashboard/assets/shap/*.png` |
| Ahmed | Fairlearn table: `attribute, group, accuracy, precision, recall, selection_rate` | `dashboard/assets/fairness/fairness_metrics.csv` |
| Moaz | EDA figures | `dashboard/assets/eda/*.png` |
| Moaz | feature list + early cutoff | update `FEATURES` / `EARLY_PERIOD_DAYS` in `dashboard/utils/config.py` |
| Momen | `studentInfo.parquet` | `data/processed/` |

Optional text: `dashboard/assets/key_findings.md`, `dashboard/assets/shap_explanation.md`.
