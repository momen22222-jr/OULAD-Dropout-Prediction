# Handover to the Modelling Team (Ahmed) — OULAD Dropout Prediction

## 1. Final dataset at a glance

| Item | Detail |
|---|---|
| File | `data/processed/modeling_dataset.parquet` |
| Format | Apache Parquet (Spark), 42 columns |
| Grain | One row per student-presentation, keyed by (`code_module`, `code_presentation`, `id_student`) |
| Size | **32,593 rows** (28,785 distinct students), 38 predictive features + 3 identifiers + 1 target |
| Target | `dropout_target`: **1 = Withdrawn (dropout), 10,156 students (31.16%)**; 0 = not withdrawn, 22,437 (68.84%) |
| Prediction period | First four weeks of each presentation only (course-relative `date < 28`); see §3 |
| Machine-readable dictionary | `outputs/reports/data_dictionary.csv` (column, type, role, source, definition, missing values per column) |
| Column roles | `outputs/reports/feature_manifest.csv` |

Verified on the saved file: 32,593 distinct keys, 0 null targets, target
counts unchanged from §B, and no `final_result` / date-leakage columns present.

**Use this file for modelling.** Do not rebuild features from the raw tables
unless you need something not in it — the intermediate tables are listed in §4
for traceability.

## 2. Target variable

`dropout_target` (int) is derived from `studentInfo.final_result`:

| `final_result` | `dropout_target` |
|---|---:|
| Withdrawn | 1 |
| Pass / Fail / Distinction | 0 |

Rationale in one line: dropout means the student **withdrew**; `Fail`
students completed and were assessed, so they are not dropouts (merging them
would answer "did not succeed", 52.8%, a different question). `final_result`
itself is deliberately **not** in the modelling dataset — only the binary
target is, so it cannot leak in as a feature. Full definition, counts and
validation: [`dropout_target.md`](dropout_target.md); code: `src/target_creation.py`.

## 3. Early prediction methodology

- Prediction point: **start of day 28** of each presentation (after the first
  four weeks have elapsed; presentation start = day 0).
- Every behavioural feature uses only rows with course-relative
  `date < 28` (VLE) / `date_submitted < 28` (assessments). Pre-start access
  (`date < 0`) is included — it precedes the prediction point and cannot leak.
- Excluded as leakage: `final_result` (the outcome), `date_unregistration`
  (filled almost only for Withdrawn students), the full-course
  `student_engagement` aggregates, and any post-day-28 activity.
- Why four weeks: early enough to intervene (200+ days of a 234–269-day
  presentation remain) yet already containing 25% of all clicks and covering
  88.3% of enrolments with some activity.

Details: [`early_prediction_period.md`](early_prediction_period.md); code: `src/early_prediction.py`.

## 4. Dataset structure and lineage

```text
data/original/*.csv (7 OULAD tables, git-ignored)
  -> notebooks/Copy_of_01_dataset_exploration.ipynb   (cleaning, PySpark VLE processing)
  -> data/processed/{assessments,courses,studentAssessment,studentInfo,
                     studentRegistration,studentVle,vle}.parquet
       + student_vle_daily.parquet, student_engagement.parquet (full-course; do not use as features)
  -> src/target_creation.py    -> data/processed/dropout_target.parquet
  -> src/early_prediction.py   -> data/processed/student_vle_early.parquet
                                  data/processed/student_vle_daily_early.parquet
                                  data/processed/student_engagement_early.parquet
  -> src/feature_engineering.py -> data/processed/modeling_dataset.parquet   <-- MODEL FROM HERE
  -> src/eda.py, src/visualizations.py -> outputs/reports/eda_*.csv, outputs/figures/*.png
```

Join logic (full explanation in [`table_relationships_and_dropout_features.md`](table_relationships_and_dropout_features.md)):
base = `studentInfo` (1:1 with `studentRegistration`, not used for features;
N:1 with `courses`), **left joins** for early VLE and assessment aggregates
(students with no activity/submission are kept), assessment module/presentation
via `assessments.id_assessment`, VLE resource types via `vle.id_site`.

## 5. Columns and feature meanings

Identifiers and target (**exclude from X**): `code_module`, `code_presentation`,
`id_student`, `dropout_target`. `code_module`/`code_presentation` are useful
for stratified evaluation; `id_student` is for group splits (see §7).

Features (38), grouped — complete per-column definitions, types, sources and
missing-value behaviour are in `outputs/reports/data_dictionary.csv` and
[`feature_engineering.md`](feature_engineering.md):

- **Course context:** `module_presentation_length`, `presentation_season` (B/J)
- **Demographics/background:** `gender`, `region`, `highest_education`, `imd_band`, `age_band`, `disability`, `num_of_prev_attempts`, `studied_credits`
- **VLE engagement (first 4 weeks):** `total_clicks_early`, `active_days_early`, `avg_clicks_per_active_day_early`, `max_daily_clicks_early`, `total_resource_day_interactions_early`, `n_unique_resources_early`, `n_unique_activity_types_early`, `clicks_pre_start`, `clicks_week_1_early`…`clicks_week_4_early`, `weekly_click_trend_early`, `first_activity_date_early`, `last_activity_date_early`, `days_since_last_activity_early`, `has_early_vle_activity`
- **Academic performance (submissions before day 28):** `n_submitted_assessments_early`, `n_submitted_due_assessments_early`, `n_due_assessments_early`, `n_missed_assessments_early`, `submission_rate_early`, `avg_score_early`, `weighted_avg_score_early`, `avg_days_late_early`, `n_late_assessments_early`, `n_banked_assessments_early`, `has_early_submission`

Categorical features are stored as raw strings (encoding is a modelling
choice). Count/click features are 0-filled where the student had no activity;
the only remaining nulls are genuinely undefined values (§6).

## 6. Missing values

Full per-feature report: `outputs/reports/feature_missing_values.csv`. Only 8 of 38 features have nulls:

| Feature(s) | Missing | Meaning |
|---|---:|---|
| `weighted_avg_score_early` | 13,724 (42.1%) | No scored early submission, or only zero-weight assessments |
| `submission_rate_early` | 5,468 (16.8%) | Nothing due before day 28 in that presentation — rate undefined |
| `avg_score_early` | 11,904 (36.5%) | No early submission (11,891) + 13 all-null-score cases |
| `avg_days_late_early` | 11,891 (36.5%) | No early submission |
| `first/last_activity_date_early`, `days_since_last_activity_early` | 3,819 each (11.7%) | No VLE activity in first 4 weeks |
| `imd_band` | 1,111 (3.4%) | Missing in source data |

This missingness is informative: use the `has_early_vle_activity` /
`has_early_submission` flags when imputing (e.g. median/0 imputation *plus*
flag) rather than dropping rows — dropping would remove most dropouts.

## 7. Important EDA findings

Details: [`eda_report.md`](eda_report.md); charts: [`visualizations.md`](visualizations.md) (`outputs/figures/01_*.png`–`10_*.png`).

- No early VLE activity → **80.8% dropout** (vs 24.6% with any); no early submission → **51.7%** (vs 19.4%).
- Dropout rate falls monotonically with clicks (0 → 80.8% … >1000 → 10.9%), active days, and early score.
- Strongest univariate associates: `submission_rate_early`, `n_missed_assessments_early`, then the correlated engagement cluster (`active_days`, `total_clicks`, week-4 clicks, unique resources). Expect redundancy — regularisation/feature selection will matter.
- Module base rates differ 4-fold (GGG 11.5% … CCC 44.5%); gender is negligible (30.5% vs 31.7%); disability (39.3% Y), lower education and higher deprivation (IMD) are associated with higher dropout, partly confounded by module mix.

## 8. Modelling instructions and caveats

1. **Features = the 38 manifest features only.** Exclude the 3 identifiers and `dropout_target` from X (`outputs/reports/feature_manifest.csv` lists roles).
2. **Group-split by `id_student`** (28,785 students → 32,593 rows) to prevent the same student's other presentations leaking across train/test.
3. **Handle imbalance** (31.2% positive): report AUC/PR-AUC and threshold-based metrics, not accuracy alone.
4. **Encode** the categoricals (gender, region, highest_education, imd_band — keep "Missing" as a category — age_band, disability, presentation_season); consider module as a categorical/stratifier given the 4-fold base-rate spread, and evaluate performance within modules.
5. **Impute with flags:** score/date features are null exactly when the student did nothing early; keep `has_early_*` alongside any imputation.
6. **Watch collinearity** among the engagement features (seven of the top-10 univariate features measure overlapping click behaviour).
7. Do **not** reintroduce leakage columns (`final_result`, `date_unregistration`, full-course `student_engagement`, or any post-day-28 aggregates) from the intermediate tables.

## 9. Limitations and known quirks

- Associations in EDA are univariate and observational — not causal, and demographic rates are confounded by module mix.
- `n_missed`/`submission_rate` are identifiable only where an assessment was due before day 28 (16 of 22 presentations, 1–2 each); elsewhere the rate is null by design.
- `weighted_avg_score_early` is null when a student's only early submissions carry assessment `weight = 0` (56 assessments).
- Cleaned `studentVle` is not unique on (student, site, date) — exact duplicates only were removed; all modelling features aggregate it, so this does not affect the dataset.
- Students appearing in multiple presentations are separate rows by design (the prediction unit is the enrolment).
- The original OULAD download endpoint currently redirects to the project homepage; the CSVs used here are the UCI mirror (dataset 349) of the same CC-BY release, verified against the original Colab run's file sizes and row counts (e.g. `studentVle` 10,655,280 rows).
- Placeholder files `documentation/data_dictionary.md`, `dataset_description.md`, `preprocessing_report.md` and notebooks `01_…`–`04_…` in the repo are empty; the working notebook is `Copy_of_01_dataset_exploration.ipynb` and the populated docs are the ones linked here.

## 10. Reproducing the whole pipeline

```bash
export JAVA_HOME=/opt/homebrew/opt/openjdk@17/libexec/openjdk.jdk/Contents/Home
export PATH="$JAVA_HOME/bin:$PATH"          # venv must exist: python3 -m venv venv && venv/bin/pip install -r requirements.txt
venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/Copy_of_01_dataset_exploration.ipynb
venv/bin/python -m src.target_creation
venv/bin/python -m src.early_prediction
venv/bin/python -m src.feature_engineering
venv/bin/python -m src.data_dictionary
venv/bin/python -m src.eda
venv/bin/python -m src.visualizations
```

## 11. Document and artefact index

| Artefact | Purpose |
|---|---|
| `documentation/dropout_target.md` | Target definition, reasoning, counts, validation (§B) |
| `documentation/early_prediction_period.md` | 4-week prediction window definition and rationale (§C) |
| `documentation/feature_engineering.md` | All 38 features and definitions (§D) |
| `documentation/table_relationships_and_dropout_features.md` | Table relationships, join rules, leakage exclusions (§A) |
| `documentation/eda_report.md` | EDA findings and feature-association ranking |
| `documentation/visualizations.md` | Chart catalogue with interpretations (10 figures) |
| `outputs/reports/data_dictionary.csv` | Machine-readable dictionary for all 42 columns |
| `outputs/reports/feature_manifest.csv` | Column roles (identifier / target / feature) |
| `outputs/reports/feature_missing_values.csv` | Missing-value audit of engineered features |
| `outputs/reports/eda_*.csv`, `outputs/figures/*.png` | EDA tables and charts for report/dashboard |
| `data/processed/modeling_dataset.parquet` | **Final modelling dataset (this handover)** |
