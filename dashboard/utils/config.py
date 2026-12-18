"""Central settings. Edit this file when teammates hand over their outputs."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]      # project root
DASH = ROOT / "dashboard"
ASSETS = DASH / "assets"

# --- Data -------------------------------------------------------------------
STUDENT_INFO_CANDIDATES = [
    ROOT / "data" / "processed" / "modeling_dataset.parquet",   # from Moaz (has dropout_target)
    ROOT / "data" / "processed" / "studentInfo.parquet",
    ROOT / "data" / "original" / "studentInfo.csv",
]
# Dropout = final_result 'Withdrawn' (target definition: Moaz, documentation/dropout_target.md).
DROPOUT_LABELS = ["withdrawn"]

# --- Model (from Ahmed) ------------------------------------------------------
MODEL_CANDIDATES = [
    ROOT / "models" / "best_model.joblib",
    ROOT / "models" / "best_model.pkl",
    ASSETS / "best_model.joblib",
]
PREPROCESSOR_CANDIDATES = [          # only needed if the model is NOT a full pipeline
    ROOT / "models" / "preprocessor.joblib",
    ASSETS / "preprocessor.joblib",
]
BEST_MODEL_NAME = "Random Forest"               # e.g. "Random Forest"; None = pick highest F1
THRESHOLD = 0.5                      # probability cut-off for "Dropout Risk"
EARLY_PERIOD_DAYS = 28               # first 4 weeks: activity before day 28 (Moaz, early_prediction_period.md)

# --- Input form (must match the columns the model was trained on) -------------
REGIONS = [
    "East Anglian Region", "East Midlands Region", "Ireland", "London Region",
    "North Region", "North Western Region", "Scotland", "South East Region",
    "South Region", "South West Region", "Wales", "West Midlands Region",
    "Yorkshire Region",
]
# Inputs shown on the form. Names match Moaz's feature_manifest.csv. Every other feature the
# model needs is filled with the typical (median / most common) value from the modeling dataset.
FEATURES = [
    # Demographic
    dict(name="gender", label="Gender", group="Demographic", type="select", options=["M", "F"]),
    dict(name="age_band", label="Age band", group="Demographic", type="select",
         options=["0-35", "35-55", "55<="]),
    dict(name="highest_education", label="Highest education", group="Demographic",
         type="select", options=["No Formal quals", "Lower Than A Level",
                                 "A Level or Equivalent", "HE Qualification",
                                 "Post Graduate Qualification"], default=2),
    dict(name="region", label="Region", group="Demographic", type="select", options=REGIONS),
    dict(name="imd_band", label="Deprivation band (IMD)", group="Demographic",
         type="select", options=["0-10%", "10-20", "20-30%", "30-40%", "40-50%",
                                 "50-60%", "60-70%", "70-80%", "80-90%", "90-100%"], default=4),
    dict(name="disability", label="Disability", group="Demographic", type="select",
         options=["N", "Y"]),
    # Academic
    dict(name="num_of_prev_attempts", label="Previous attempts", group="Academic",
         type="number", min=0, max=6, default=0, step=1),
    dict(name="studied_credits", label="Credits being studied", group="Academic",
         type="number", min=30, max=655, default=60, step=30),
    dict(name="n_submitted_assessments_early", label="Assessments submitted (first 4 weeks)",
         group="Academic", type="number", min=0, max=10, default=1, step=1),
    dict(name="n_missed_assessments_early", label="Due assessments missed (first 4 weeks)",
         group="Academic", type="number", min=0, max=10, default=0, step=1),
    dict(name="avg_score_early", label="Average assessment score so far (0-100)",
         group="Academic", type="number", min=0, max=100, default=75, step=1),
    # Engagement
    dict(name="total_clicks_early", label="Total VLE clicks (first 4 weeks)",
         group="Engagement", type="number", min=0, max=20000, default=170, step=10),
    dict(name="active_days_early", label="Active days (first 4 weeks)",
         group="Engagement", type="number", min=0, max=60, default=10, step=1),
]

DEMOGRAPHIC_COLUMNS = {   # used for breakdown charts on the Overview page
    "gender": "Gender", "age_band": "Age band", "highest_education": "Highest education",
    "region": "Region", "imd_band": "Deprivation band", "disability": "Disability",
}

# Palette
INDIGO = "#3B4BA6"
ROSE = "#D1495B"
GREY = "#8A90A6"
