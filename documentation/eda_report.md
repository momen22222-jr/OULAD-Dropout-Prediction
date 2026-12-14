# Exploratory Data Analysis (EDA) — Findings

Dataset: `data/processed/modeling_dataset.parquet` — 32,593 student-presentations,
38 early-window features, binary target `dropout_target` (1 = Withdrawn).
Reproduce with `venv/bin/python -m src.eda` (same `JAVA_HOME` setup as before).
Tables: `outputs/reports/eda_*.csv`. Figures: `outputs/figures/*.png`.

Methods are univariate/descriptive: group means/medians, dropout rates per
group/bin, Cohen's *d*, Pearson/Spearman correlations, and Mann–Whitney
univariate AUC (reported as strength = max(AUC, 1−AUC)). These measure
**association, not causation**, and several engagement features are mutually
correlated measures of the same underlying behaviour.

## 1. Overall dropout distribution

| Target | Students | Share |
|---|---:|---:|
| Not withdrawn (0) | 22,437 | 68.84% |
| **Dropout (1)** | **10,156** | **31.16%** |

Rates vary strongly by course context: by module from **11.5% (GGG)** and
16.8% (AAA) to **44.5% (CCC)** and 35.9% (DDD); by presentation from 26.8%
(2013J) to 34.0% (2014J). Any demographic comparison below is therefore
potentially confounded by module mix.

## 2. Descriptive statistics (selected features)

Full table (overall / dropout / not-withdrawn: n, missing, mean, std,
median, quartiles, min/max): `eda_descriptive_stats_by_target.csv`.

| Feature | Mean: dropout | Mean: not withdrawn | Median: dropout | Median: not withdrawn |
|---|---:|---:|---:|---:|
| `total_clicks_early` | 162.8 | 355.0 | 56 | 223 |
| `active_days_early` | 7.8 | 14.7 | 5 | 13 |
| `avg_clicks_per_active_day_early` | 12.6 | 20.2 | 10 | 17.5 |
| `n_unique_resources_early` | 16.5 | 29.4 | 11 | 24 |
| `n_submitted_assessments_early` | 0.46 | 0.92 | 0 | 1 |
| `avg_score_early` | 64.7 | 74.7 | 70 | 78 |
| `n_missed_assessments_early` | 0.54 | 0.07 | 1 | 0 |
| `submission_rate_early` | 0.43 | 0.91 | 0 | 1 |

## 3. Engagement: dropout vs non-dropout students

Dropout students are far less engaged in **every** week, including pre-start
access (mean clicks 36.7 vs 76.6) — the gap is present from the very
beginning and widens relatively by week 4 (24.2 vs 61.0 mean clicks; 41.8%
of dropout students active in week 4 vs 79.7% of non-dropout students).
Headline contrasts:

- **No VLE activity in the first 4 weeks: 80.8% dropout** (3,819 students) vs 24.6% for students with any activity.
- **No assessment submission in the first 4 weeks: 51.7% dropout** (11,891) vs 19.4% with ≥1 submission.
- Recency matters: students last active on day 27 (the final day of the
  window) drop out at 15.1%; those inactive for >14 days at the cutoff,
  57.5%.

## 4. Dropout patterns across demographic groups

Full table: `eda_demographic_dropout_rates.csv` (figure: `dropout_rate_by_demographic.png`).

| Variable | Pattern |
|---|---|
| Gender | Negligible: F 30.5% vs M 31.7% |
| Disability | **Y 39.3% vs N 30.3%** (9-point gap) |
| Age band | Youngest highest: 0–35 32.2%, 35–55 28.8%, 55<= 25.0% (smallest group, n=216) |
| Highest education | Gradient: No Formal quals 42.9% (n=347) and Lower Than A Level 35.1% at the high end; Post Graduate 23.6% (n=313) and HE Qualification 27.1% at the low end; A Level 28.7% |
| Region | 12.5-point spread: Ireland 23.1%, Wales 25.1%, Scotland 26.3% lowest; North Western 35.6%, West Midlands 35.4%, East Midlands 34.8%, London 34.5% highest |
| IMD band (deprivation) | Most-deprived bands highest (0–10%: 37.2%) declining to least-deprived (90–100%: 25.9%); the `Missing` group (n=1,111) is lowest at 21.2%, so that missingness is not random |
| Previous attempts | Rises with attempts: 0 → 30.6%, 1 → 34.9%, 2 → 36.6%, 3+ ≈ 37% (small groups) |
| Studied credits | Dropout students average *more* prior credits (mean 91 vs 74; medians equal at 60) — consistent with repeat-attempt students accumulating credits |

## 5. Early engagement vs dropout (dose–response)

Dropout rate falls monotonically as early engagement rises
(`eda_engagement_bins_dropout_rates.csv`):

| Total clicks (first 4 weeks) | 0 | 1–10 | 11–50 | 51–100 | 101–250 | 251–500 | 501–1000 | >1000 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dropout rate | 80.8% | 46.2% | 36.1% | 29.2% | 25.1% | 19.8% | 16.3% | 10.9% |

Active days show the same gradient (0 days 80.8% → >21 days 14.9%), as does
early assessment score (≤40: 38.8% → >80: 12.5%, among students with a score)
and missed due assessments (missed 1 by day 28: 76.8% dropout vs 19.1% for
none missed). There is no safe "engaged enough" plateau in the observed
range — more early activity is monotonically associated with lower dropout.

## 6. Features most strongly associated with dropout

Univariate AUC ranking (`eda_feature_association_ranking.csv`, figure
`feature_auc_ranking.png`). Strength = max(AUC, 1−AUC); 0.5 = no association.

| Rank | Feature | AUC strength | Direction | Pearson r | Cohen's d |
|---:|---|---:|---|---:|---:|
| 1 | `submission_rate_early` | 0.743 | higher → lower dropout | −0.53 | −1.32 |
| 2 | `n_missed_assessments_early` | 0.722 | higher → higher dropout | +0.49 | +1.23 |
| 3 | `active_days_early` | 0.721 | higher → lower dropout | −0.31 | −0.70 |
| 4 | `total_clicks_early` | 0.719 | higher → lower dropout | −0.22 | −0.50 |
| 5 | `total_resource_day_interactions_early` | 0.718 | higher → lower dropout | −0.26 | −0.59 |
| 6 | `clicks_week_4_early` | 0.712 | higher → lower dropout | −0.19 | −0.43 |
| 7 | `n_unique_resources_early` | 0.703 | higher → lower dropout | −0.27 | −0.60 |
| 8 | `n_unique_activity_types_early` | 0.689 | higher → lower dropout | −0.36 | −0.84 |
| 9 | `n_submitted_assessments_early` | 0.681 | higher → lower dropout | −0.27 | −0.60 |
| 10 | `weighted_avg_score_early` | 0.649 | higher → lower dropout | −0.25 | — |

Caveats for interpretation:

- Ranks 1–2 are two views of the same signal (due-assessment completion
  before day 28) and rank 1 is computed only where something was due
  (27,125 students; null for the other 5,468).
- Ranks 3–8 are highly correlated engagement measures; the model will not
  gain much from all of them independently.
- Scores (`avg_score_early`, strength 0.635) are only observed for students
  who submitted early (63.5%), so their association is conditional on
  submitting at all — the `has_early_submission` flag (0.675) is the more
  complete signal.
- Among demographics the spread is modest compared with behaviour, except
  module itself (11.5%–44.5%), disability (9 points), education and IMD
  gradients. `num_of_prev_attempts` (0.512), `module_presentation_length`
  (0.508) and `first_activity_date_early` (0.507) are essentially unassociated alone.

## 7. Takeaways for modelling (Ahmed)

1. Prioritise due-assessment completion (`n_missed` / `submission_rate`),
   active days, total/unique-resource clicks, week-4 activity and recency —
   these carry the strongest univariate signal.
2. Keep the `has_early_*` flags with the score/date features: their
   missingness is informative, not a data defect.
3. Expect redundancy among engagement features; regularisation or selection
   will matter more than adding more click variants.
4. Account for module: base rates differ 4-fold, so evaluate within/across
   modules deliberately rather than letting module mix drive demographic effects.
5. Use group splits by `id_student` (28,785 students → 32,593 rows).
