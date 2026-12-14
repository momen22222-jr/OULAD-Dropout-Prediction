# Relationships Between the Processed Tables and Dropout Features

This document explains, **before any joining for modelling**, how the processed
tables (in `data/processed/`) relate to each other, how they should be joined,
and which features are available for student-dropout analysis.
All counts and coverage checks below were verified directly on the processed
Parquet files produced by `notebooks/Copy_of_01_dataset_exploration.ipynb`.

## 1. Processed tables at a glance

| Table | Rows | Grain (one row per …) | Key columns |
|---|---:|---|---|
| `courses` | 22 | module presentation | `code_module` + `code_presentation` (unique) |
| `assessments` | 206 | assessment | `id_assessment` (unique) |
| `vle` | 6,364 | VLE resource | `id_site` (unique in this processed table) |
| `studentInfo` | 32,593 | student in a presentation | `code_module` + `code_presentation` + `id_student` (unique) |
| `studentRegistration` | 32,593 | student in a presentation | `code_module` + `code_presentation` + `id_student` (unique) |
| `studentAssessment` | 173,912 | student submission to an assessment | `id_assessment` + `id_student` (unique) |
| `studentVle` | 9,868,110 | student click summary for a site on a date | see note* |
| `student_vle_daily` | 1,808,119 | student in a presentation on a date | `code_module` + `code_presentation` + `id_student` + `date` (unique) |
| `student_engagement` | 29,228 | student in a presentation (whole course) | `code_module` + `code_presentation` + `id_student` (unique) |

\* `studentVle` is **not** unique on
(`code_module`, `code_presentation`, `id_student`, `id_site`, `date`):
that key has only 8,459,320 distinct values for 9,868,110 cleaned rows,
because cleaning removed only *exact* duplicate rows — rows sharing the key
with a different `sum_click` remain. Aggregate (as `student_vle_daily` does)
before joining at student level.

There are 7 modules (AAA–GGG), 4 presentations (2013B, 2013J, 2014B, 2014J)
and 22 module-presentations in `courses`; 28,785 distinct students account
for the 32,593 student-presentations (a student can appear in up to 5).

## 2. Relationships (entity-relationship view)

```mermaid
erDiagram
    courses ||--o{ studentInfo : "code_module + code_presentation"
    courses ||--o{ studentRegistration : "code_module + code_presentation"
    courses ||--o{ assessments : "code_module + code_presentation"
    courses ||--o{ vle : "code_module + code_presentation"
    studentInfo ||--|| studentRegistration : "student key (1:1)"
    studentInfo ||--o{ studentAssessment : "via assessments + id_student"
    assessments ||--o{ studentAssessment : "id_assessment"
    studentInfo ||--o{ studentVle : "student key (optional activity)"
    vle ||--o{ studentVle : "id_site"
    studentVle ||--|| student_vle_daily : "derived: daily aggregation"
    student_vle_daily ||--|| student_engagement : "derived: whole-course aggregation"
```

| Relationship | Cardinality | Join keys | Verified coverage |
|---|---|---|---|
| `courses` → `studentInfo`, `studentRegistration`, `assessments`, `vle` | 1 : many | `code_module`, `code_presentation` | Both directions exact: 22 presentations, 0 orphans |
| `studentInfo` ↔ `studentRegistration` | **1 : 1** | `code_module`, `code_presentation`, `id_student` | Identical 32,593 keys both ways, 0 orphans — inner join loses nothing |
| `assessments` → `studentAssessment` | 1 : many | `id_assessment` | All 188 submitted assessments exist in `assessments`; 18 of 206 assessments have no submissions |
| `studentInfo` → `studentAssessment` | 1 : many, via `assessments` | student key + `id_assessment` | `studentAssessment` has **no** module/presentation columns — they must be obtained through `assessments`. 25,843 student-presentations have ≥1 submission; **6,750 (20.7%) have none** |
| `vle` → `studentVle` | 1 : many | `id_site` (use the composite below to be safe) | All 6,268 used `id_site`s exist in `vle`; 96 VLE resources are never used |
| `studentInfo` → `studentVle` / `student_vle_daily` / `student_engagement` | 1 : many or 1 : 0-or-1 | student key | 29,228 student-presentations have VLE activity; **3,365 (10.3%) have none** and must be kept with a left join |
| `studentVle` → `student_vle_daily` → `student_engagement` | derived | student key (+ `date` for daily) | Daily clicks sum back exactly to the cleaned `studentVle` total (38,343,063) |

## 3. How to join them (modelling base table)

Build **one row per student-presentation (32,593 rows)** starting from
`studentInfo` (the enrolment population, and the home of `final_result`):

1. `studentInfo` **inner join** `studentRegistration` on the student key (1:1, lossless).
2. `studentInfo` **inner join** `courses` on (`code_module`, `code_presentation`) for course context.
3. **Left join** early-window VLE aggregates computed from `student_vle_daily`
   (filter `date <= cutoff` first, then aggregate) on the student key.
   Students with no activity get 0 clicks / 0 active days — that absence is itself a signal.
4. **Left join** early-window assessment aggregates computed from
   `studentAssessment` joined to `assessments` on `id_assessment`
   (to get module/presentation and due dates; filter `date_submitted <= cutoff`),
   then aggregate by student key. No submissions ⇒ counts of 0, not missing rows.
5. Optionally **left join** `vle` resource metadata onto `studentVle` rows
   (`id_site` + `code_module` + `code_presentation`) *before* aggregating, to get
   clicks by `activity_type`. Do not join `studentVle` row-level into the student-level table.

> Never inner-join steps 3–4: that would silently drop the highest-risk
> students (no activity / no submissions).

## 4. Target variable

`studentInfo.final_result` is the target source. Its distribution:

| `final_result` | Students | Share |
|---|---:|---:|
| Pass | 12,361 | 37.9% |
| **Withdrawn** | **10,156** | **31.2%** |
| Fail | 7,052 | 21.6% |
| Distinction | 3,024 | 9.3% |

Recommended binary target: **`Withdrawn = 1`, everyone else = 0** (strict
"dropout"). Combining Fail with Withdrawn changes the question to
"did not succeed" and must be declared explicitly if used. `final_result`
itself must never be a feature.

## 5. Features available for dropout analysis

Timing rule: a feature is only valid for early prediction if it is known
**before the chosen cutoff**. "At enrolment" = known at/before course start;
"by cutoff" = must be computed from rows with `date <= cutoff`.

### 5.1 Course context (known before the course)

| Feature | Source column/table | Notes |
|---|---|---|
| Module, presentation season | `courses.code_module`, `code_presentation` (B = Feb start, J = Oct start) | categorical |
| Course length (days, 234–269) | `courses.module_presentation_length` | |
| Assessment load | derived from `assessments`: count per presentation (5–14), mix of `assessment_type` (TMA 106, CMA 76, Exam 24), total `weight` | known in advance |
| Due-date schedule | `assessments.date` (12–261; null for 11 assessments) | known in advance |

### 5.2 Student profile at enrolment (`studentInfo`)

| Feature | Column | Values / notes |
|---|---|---|
| Gender | `gender` | F / M |
| Region | `region` | 13 regions |
| Highest education | `highest_education` | 5 levels ("No Formal quals" … "Post Graduate Qualification") |
| Deprived-area band | `imd_band` | 11 bands; **missing for 1,111 students (3.4%)** — keep as its own category |
| Age band | `age_band` | 0-35, 35-55, 55<= |
| Disability | `disability` | Y / N |
| Previous attempts | `num_of_prev_attempts` | 0–6 |
| Prior credits | `studied_credits` | 30–655 |

### 5.3 Registration timing (`studentRegistration`)

| Feature | Column | Notes |
|---|---|---|
| Days from presentation start to registration | `date_registration` (−322…167; missing for 45) | Usable only as known-by-cutoff (cap/flag values after the cutoff) |
| ~~Unregistration date~~ | `date_unregistration` | **Exclude — leakage (see §6)** |

### 5.4 Assessment performance (by cutoff only)

From `studentAssessment` + `assessments`, aggregated per student-presentation
for submissions with `date_submitted <= cutoff` (dates are days since
presentation start, range −11…608; `score` 0–100, null for 173 rows):

- number of submissions, and number of assessments due by the cutoff not yet submitted
- mean / min / weighted mean `score` so far (weight from `assessments.weight`)
- days late per submission (`date_submitted − assessments.date`), late-submission rate
- share/count of banked submissions (`is_banked`; 1,909 banked rows overall)
- score trend over time (first vs latest submission)

### 5.5 VLE engagement (by cutoff only, from `student_vle_daily`)

`date` ranges −25…269. For the window `date <= cutoff`, per student-presentation:

- `daily_clicks` aggregated: total clicks, mean clicks per active day, max daily clicks
- `active_days` (distinct dates with `daily_clicks > 0`), longest inactive gap
- `unique_resources_used` aggregated (distinct resources, resource-day interactions)
- recency: days from last active day to the cutoff ("days since last click")
- trend: clicks in first vs second half of the window / clicks in the last 7–14 days
- joined with `vle` on `studentVle` rows for clicks by `activity_type`
  (20 activity types; `week_from`/`week_to` are null for 82% of resources, so
  week-based features are only partially available)

### 5.6 Identifiers (not features)

`id_student`, `code_module`, `code_presentation` are keys, not predictive
features. Because 28,785 students produce 32,593 rows, split train/test
**by `id_student`** (group split) so the same student's other presentations
cannot leak across the split.

## 6. Leakage exclusions — do NOT use as features

| Column(s) | Why it leaks |
|---|---|
| `studentInfo.final_result` | It **is** the outcome (target). |
| `studentRegistration.date_unregistration` | Present for 10,063 of 10,156 Withdrawn students and almost nobody else (9 Fail, 0 Pass/Distinction) — it reveals the target. |
| `student_engagement` (all columns) | Whole-course aggregates (`total_clicks`, `active_days`, …) use information from after any early cutoff. Use `student_vle_daily` restricted to `date <= cutoff` instead. |
| Any `studentVle` / `studentAssessment` rows after the cutoff | Future behaviour/performance cannot be known at prediction time. Always filter before aggregating. |
| `date_registration` values after the cutoff | Same rule: cap at the cutoff or treat as "registered late / not yet". |

## 7. Summary

- One modelling row = one student-presentation (32,593), keyed by
  (`code_module`, `code_presentation`, `id_student`) from `studentInfo`.
- `courses` and `studentRegistration` join losslessly; VLE and assessment
  aggregates must be **left joins** so inactive/non-submitting students
  (10.3% and 20.7%) are retained.
- `studentAssessment` reaches a student-presentation only through
  `assessments.id_assessment`; `studentVle` reaches resource metadata
  through `vle.id_site`.
- Usable feature families: course context, student profile/prior attempts,
  registration timing, early assessment performance, and early VLE
  engagement — everything computed strictly up to the prediction cutoff,
  with `final_result`, `date_unregistration` and full-course engagement
  excluded as leakage.
