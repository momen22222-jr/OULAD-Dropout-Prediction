# Data Preprocessing Handoff — OULAD

## 1. Completed Work

The preprocessing stage provides:

- Seven cleaned OULAD datasets.
- Standardized categorical values.
- Correct numerical data types.
- Exact duplicate removal.
- Missing-value analysis.
- Data-quality reports.
- PySpark processing of the studentVle dataset.

## 2. Available Processed Datasets

| Dataset | Description |
|---|---|
| assessments.parquet | Assessment definitions |
| courses.parquet | Course information |
| studentAssessment.parquet | Student assessment results |
| studentInfo.parquet | Student demographic information and final result |
| studentRegistration.parquet | Registration information |
| studentVle.parquet | Original student VLE interactions after cleaning |
| vle.parquet | VLE resource information |
| student_vle_daily.parquet | Daily student engagement |
| student_engagement.parquet | Full-course engagement statistics |

## 3. Important Join Keys

- Student information: `code_module`, `code_presentation`, `id_student`.
- Assessment information: `id_assessment`.
- VLE information: `id_site`.
- Course information: `code_module`, `code_presentation`.

## 4. Instructions for Modeling

1. Load the cleaned datasets from the processed directory.
2. Create the dropout target using `studentInfo.final_result`.
3. Define and document the early prediction period.
4. Use `student_vle_daily` to calculate early-period clicks and active days.
5. Create academic and engagement features.
6. Join the features using the appropriate student and course identifiers.
7. Ensure that no information from after the prediction cutoff is used.

## 5. Important Notes

- `student_engagement.parquet` contains full-course statistics.
- Do not use full-course statistics as early prediction features.
- Use the daily dataset for time-restricted feature extraction.
- Missing values have not all been replaced because some represent meaningful information.
- Students without VLE activity may need to be retained using a left join from the student population.

## 6. Output

The next stage is to produce a modeling-ready student-level dataset containing one row per student and course presentation, with an appropriate dropout target and early-period features.