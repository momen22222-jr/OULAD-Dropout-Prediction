# Feature Engineering — Modelling Dataset for Ahmed

## 1. Output

`data/processed/modeling_dataset.parquet` — **one row per student-presentation
(32,593 rows)**, 42 columns:

| Role | Columns |
|---|---|
| Identifiers (keys, **not features**) | `code_module`, `code_presentation`, `id_student` |
| Target (**not a feature**) | `dropout_target` (1 = Withdrawn, 0 = otherwise; §B) |
| Features | 38 columns listed in §3 |

Built by `src/feature_engineering.py` (rerun:
`venv/bin/python -m src.feature_engineering`). Column roles are also listed
in `outputs/reports/feature_manifest.csv`.

Sources combined: `studentInfo` (demographics/background) + `courses`
(course length/season) + early VLE tables from §C
(`student_vle_daily_early`, `student_engagement_early`, `student_vle_early`,
`vle`) + `studentAssessment` ⋈ `assessments` (submissions before day 28) +
`dropout_target` from §B. `studentRegistration` is not used (its
`date_unregistration` is target leakage; timing features are out of scope here).

## 2. Leakage / identifier safeguards

- `FEATURE_COLUMNS` in the code is an explicit allow-list; a validation step
  asserts that the identifiers, `dropout_target`, `final_result`,
  `date_unregistration` and `date_registration` are **not** in it, and that
  `final_result` is not even present in the output dataset.
- Every behavioural feature is computed only from rows with course-relative
  `date < 28` / `date_submitted < 28` (the §C early prediction period) —
  asserted in code; the full-course `student_engagement` is never used.
- Target counts in the output are unchanged: 10,156 dropout / 22,437 not withdrawn.

## 3. Features

### Course context and demographics/background

| Feature | Source | Notes |
|---|---|---|
| `module_presentation_length` | `courses` | days (234–269) |
| `presentation_season` | derived from `code_presentation` | `B` (Feb start) / `J` (Oct start) |
| `gender`, `region`, `highest_education`, `imd_band`, `age_band`, `disability` | `studentInfo` | categorical, kept raw (encoding is a modelling choice) |
| `num_of_prev_attempts`, `studied_credits` | `studentInfo` | numeric prior-history features |

### Student engagement (first four weeks, `date < 28`)

| Feature | Definition |
|---|---|
| `total_clicks_early` | total clicks in the first four weeks |
| `active_days_early` | distinct days with clicks > 0 |
| `avg_clicks_per_active_day_early` | mean daily clicks over active days |
| `max_daily_clicks_early` | largest single-day click total |
| `total_resource_day_interactions_early` | sum over days of distinct resources used |
| `n_unique_resources_early` | distinct learning resources (`id_site`) accessed |
| `n_unique_activity_types_early` | distinct VLE `activity_type` values accessed (via `vle`) |
| `clicks_pre_start` | clicks before day 0 (materials accessible pre-start) |
| `clicks_week_1_early` … `clicks_week_4_early` | clicks in days 0–6, 7–13, 14–20, 21–27 (weekly engagement activity) |
| `weekly_click_trend_early` | week-4 clicks − week-1 clicks |
| `first_activity_date_early`, `last_activity_date_early` | first/last active day in window |
| `days_since_last_activity_early` | 27 − last activity date (recency at the prediction point) |
| `has_early_vle_activity` | 1 if any early VLE activity, else 0 |

Students with no early activity are retained (left join) with 0 counts/clicks
and null activity dates — absence of activity is itself predictive.

### Academic performance (submissions with `date_submitted < 28` only)

`studentAssessment` is joined to `assessments` on `id_assessment` for the
module/presentation, due date (`assessments.date`) and `weight`.

| Feature | Definition |
|---|---|
| `n_submitted_assessments_early` | number of assessments submitted before day 28 (submission activity) |
| `avg_score_early` | mean score of those submissions |
| `weighted_avg_score_early` | weight-weighted mean score (`weight` from `assessments`) |
| `n_due_assessments_early` | assessments due before day 28 in this presentation (from `assessments.date < 28`; only 16 of 22 presentations have any, 1–2 each) |
| `n_submitted_due_assessments_early` | of those due assessments, how many were submitted before day 28 |
| `n_missed_assessments_early` | `n_due − n_submitted_due` (missed = due but not submitted by day 28, where identifiable) |
| `submission_rate_early` | `n_submitted_due / n_due`; 0 when due work was missed, null when nothing was due |
| `avg_days_late_early` | mean(`date_submitted − due_date`) over early submissions |
| `n_late_assessments_early` | early submissions after their due date |
| `n_banked_assessments_early` | early submissions with `is_banked = 1` |
| `has_early_submission` | 1 if any submission before day 28, else 0 |

## 4. Missing values in the engineered features

Checked on the final dataset (full report:
`outputs/reports/feature_missing_values.csv`). Zeros are filled only where
absence is a true zero (no clicks/activity/submissions); the following remain
genuinely missing and are explained by the flags above — no other feature
has any missing values:

| Feature | Missing | % | Reason |
|---|---:|---:|---|
| `weighted_avg_score_early` | 13,724 | 42.11% | No early submission, all early scores null, or early submissions only to zero-weight assessments (56 of 206 assessments have `weight = 0`) |
| `submission_rate_early` | 5,468 | 16.78% | Nothing was due before day 28 in this presentation (`n_due = 0`) — rate undefined, not 0 |
| `avg_score_early` | 11,904 | 36.52% | No early submission (11,891) plus 13 with early submissions whose scores are all null |
| `avg_days_late_early` | 11,891 | 36.48% | No early submission |
| `first_activity_date_early`, `last_activity_date_early`, `days_since_last_activity_early` | 3,819 each | 11.72% | No VLE activity in the first four weeks (`has_early_vle_activity = 0`) |
| `imd_band` | 1,111 | 3.41% | Missing in the source `studentInfo` (keep as its own category / impute in modelling) |

Missingness here is informative (e.g. a null `avg_score_early` exactly means
"nothing submitted in the first four weeks"); imputation/encoding choices are
left to the modelling stage, using the `has_early_*` flags.

## 5. Verification performed

- 32,593 rows, all student keys distinct, target counts unchanged
  (10,156 / 22,437), no null targets.
- Engagement reconciles: weekly clicks (pre-start + weeks 1–4) sum to
  `total_clicks_early` for every row; dataset total clicks = 9,619,516,
  matching §C.
- `n_missed_assessments_early ≥ 0` and `submission_rate_early ∈ [0, 1]`
  wherever defined; `avg_score_early ∈ [0, 100]`.
- No `final_result`, `date_unregistration` or `date_registration` column in
  the output; identifiers/target are present only as key/label columns and
  are excluded from `FEATURE_COLUMNS`.
