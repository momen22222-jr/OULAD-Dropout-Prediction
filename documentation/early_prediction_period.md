# Early Prediction Period — Definition

## 1. Definition

The **early prediction period is the first four weeks of each course
presentation**, expressed on the course-relative `date` column (days since
the presentation start; presentation start = day 0) as:

```text
date < 28        (equivalently date <= 27; cutoff day 28 is exclusive)
```

| Course-relative days | Period |
|---|---|
| −25 … −1 | Pre-start access to materials (included, see §2) |
| 0 … 6 | Week 1 |
| 7 … 13 | Week 2 |
| 14 … 20 | Week 3 |
| 21 … 27 | Week 4 |
| **28** | **Prediction point (start of day 28) — first excluded day (week 5 begins)** |
| 28 … 269 | After the prediction period — never used as a feature |

So the prediction is made **after four weeks have elapsed**, using only
activity recorded before day 28, identically for every presentation.
`CUTOFF_DAY = 28` (exclusive) in `src/early_prediction.py` is the single
place this is defined; all early-window tables are built with it.

## 2. Boundary notes

- **Pre-start activity (`date < 0`) is included.** Materials can be accessed
  before day 0 (earliest date −25); this activity happens before the
  prediction point, so it cannot leak future information, and it is real
  engagement signal (657,160 cleaned VLE rows / 2,092,641 clicks, i.e.
  21.8% of early clicks). The window is anchored by its **endpoint**
  (28 days after presentation start), not by day 0.
- **Day 28 is excluded**: it is the first day of week 5
  (days 28–34), i.e. after the prediction point.

## 3. Why four weeks — importance for early dropout detection

- **Early enough to act.** Presentations last 234–269 days; a prediction at
  day 28 still leaves more than 200 days for retention/support interventions,
  whereas full-course or end-of-course signals arrive too late to help.
- **Enough signal has accumulated.** The first four weeks already contain
  2,628,891 of 9,868,110 cleaned VLE rows (26.6%) and 9,619,516 of
  38,343,063 clicks (25.1%), covering 28,774 student-presentations
  (88.3% of the 32,593 enrolments). Engagement patterns, activity regularity
  and first-assessment behaviour in this window are the earliest observable
  behaviour, and disengagement in it is a classic dropout precursor.
- **A single, leakage-safe rule.** One fixed cutoff applied to every
  presentation means features are comparable across modules/presentations
  and the model genuinely predicts the future instead of reading the outcome.
- **Trade-off (limitation).** Students who withdraw *within* the first four
  weeks are still labelled from their eventual `final_result`; at prediction
  time (start of day 28) their truncated activity is itself part of the
  signal. A week-2 cutoff would intervene earlier but on much thinner data;
  the 4-week point is the chosen compromise, and sensitivity to the cutoff
  can be re-tested by changing `CUTOFF_DAY`.

## 4. Filtering applied to student VLE activities

Implemented in `src/early_prediction.py` from the cleaned
`data/processed/studentVle.parquet`:

| Output | Derivation | Rows |
|---|---|---:|
| `student_vle_early.parquet` | `studentVle` filtered to `date < 28` | 2,628,891 |
| `student_vle_daily_early.parquet` | daily aggregation (sum clicks, distinct sites) of the filtered rows | 409,475 |
| `student_engagement_early.parquet` | per student-presentation aggregates **of the early daily table only** (same metrics as full-course `student_engagement`, plus first/last activity date) | 28,774 |

The full-course `student_engagement` table is **not** used for these outputs.
As a cross-check, filtering the existing `student_vle_daily` to `date < 28`
gives the identical 409,475 rows and 9,619,516 clicks.

## 5. Leakage guarantee

- Verified on the written outputs: **0 rows with `date >= 28`** in
  `student_vle_early` and `student_vle_daily_early`; max `last_activity_date`
  in `student_engagement_early` is 27.
- Click totals reconcile exactly across the three early tables (9,619,516).
- **General rule for every other feature source:** the same `date < 28`
  predicate must be applied before aggregation (e.g. assessment submissions
  with `date_submitted < 28` in later feature engineering). Aggregates such
  as the full-course `student_engagement` must never be used as early
  prediction features.

Students with no early activity — 3,819 of 32,593 (11.7%): 3,365 with no VLE
activity at all plus 454 whose first activity is after day 28 — have no row
in the early engagement table and must be kept via a **left join** (zero
clicks / zero active days) when the modelling table is built.

## 6. How to reproduce

```bash
export JAVA_HOME=/opt/homebrew/opt/openjdk@17/libexec/openjdk.jdk/Contents/Home
export PATH="$JAVA_HOME/bin:$PATH"
venv/bin/python -m src.early_prediction
```

Summary of full-vs-early counts is written to
`outputs/reports/early_prediction_summary.csv`.
