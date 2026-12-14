# Dropout Target Variable — Definition

## 1. Definition

The binary target `dropout_target` is derived from `studentInfo.final_result`:

| `final_result` | `dropout_target` | Meaning |
|---|---:|---|
| `Withdrawn` | **1** | Student withdrew from the module presentation (dropout) |
| `Pass` | 0 | Student completed and passed |
| `Fail` | 0 | Student completed but failed |
| `Distinction` | 0 | Student completed with distinction |
| anything else / null | null (invalid) | Validation failure — never written silently |

- **Grain:** one row per student-presentation
  (`code_module`, `code_presentation`, `id_student`) — the same grain as
  `studentInfo`, 32,593 rows (28,785 distinct students; a student can appear
  in several presentations).
- **`final_result` is retained** in the output alongside the target so the
  mapping stays auditable and alternative targets remain derivable.

Output dataset: `data/processed/dropout_target.parquet`
(columns: `code_module`, `code_presentation`, `id_student`, `final_result`,
`dropout_target` as `int`).

## 2. Reasoning

- **Dropout means withdrawal, not failure.** A `Withdrawn` student left the
  course before completing it; a `Fail` student stayed, was assessed, and
  earned a failing outcome. Labelling `Fail` as dropout would conflate two
  different events — leaving versus performing poorly — which have different
  causes and different interventions (retention/outreach vs academic support).
- `Pass` and `Distinction` both mean the student completed successfully, so
  both are clearly "not withdrawn" (0).
- The binary form matches the modelling task (predict withdrawal risk early
  enough to intervene) and gives an interpretable probability of dropout.
- Alternatives considered and **not** used for the main target:
  - *Unsuccessful outcome* (`Withdrawn` + `Fail` = 1): 17,208 students
    (52.8%). This answers "did not succeed", a different question from dropout.
  - *Four-class target* (Pass / Distinction / Fail / Withdrawn): preserves
    all distinctions but is not the binary dropout task specified here.
  Because `final_result` is kept in the output, either alternative can be
  derived later without re-reading the source data.

## 3. Counts (verified on the processed data)

| `final_result` | `dropout_target` | Students | Share |
|---|---:|---:|---:|
| Pass | 0 | 12,361 | 37.93% |
| Withdrawn | **1** | **10,156** | **31.16%** |
| Fail | 0 | 7,052 | 21.64% |
| Distinction | 0 | 3,024 | 9.28% |
| **Total** | | **32,593** | 100% |

- **Dropout (1): 10,156 students (31.16%)**
- **Not withdrawn (0): 22,437 students (68.84%)** — Pass 12,361 + Fail 7,052 + Distinction 3,024

The classes are moderately imbalanced (≈ 1 : 2.2), which standard metrics
and threshold handling can address; no resampling is part of the target
definition.

## 4. Verification

Checked when the target was created (in `src/target_creation.py`) and
re-verified by reading the written Parquet back:

- Row count equals `studentInfo`: 32,593 = 32,593.
- Key sets identical both ways: 0 `studentInfo` keys missing from the target
  and 0 target keys missing from `studentInfo`; all 32,593 student keys are distinct.
- **Every student-presentation has a valid label:** 0 null `final_result`,
  0 null `dropout_target`, and `dropout_target` takes only the values {0, 1}.
- The only `final_result` values present are the four expected ones
  (Pass, Fail, Distinction, Withdrawn).

Independent sanity check (not used in the definition): in
`studentRegistration`, `date_unregistration` is filled for 10,063 of the
10,156 Withdrawn students, but for only 9 Fail students and no Pass/Distinction
students — consistent with `Withdrawn` identifying the students who left.
(`date_unregistration` itself is leakage and must not be used as a feature;
see `table_relationships_and_dropout_features.md`.)

## 5. How to reproduce

```bash
export JAVA_HOME=/opt/homebrew/opt/openjdk@17/libexec/openjdk.jdk/Contents/Home
export PATH="$JAVA_HOME/bin:$PATH"
venv/bin/python -m src.target_creation
```

This reads `data/processed/studentInfo.parquet`, validates the result, writes
`data/processed/dropout_target.parquet`, and saves the count summary to
`outputs/reports/dropout_target_summary.csv`.
