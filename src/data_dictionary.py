"""Write a machine-readable data dictionary for the modeling dataset.

Reads the schema of data/processed/modeling_dataset.parquet and writes
outputs/reports/data_dictionary.csv (column, type, role, source, definition,
missing values), reusing the feature/key/target lists from
src/feature_engineering.py so the dictionary cannot drift from the dataset.
Narrative version: documentation/handoff_to_modeling_team.md.
"""

import os

from pyspark.sql import SparkSession

from src.feature_engineering import FEATURE_COLUMNS, KEY_COLUMNS, TARGET_COLUMN, ZERO_FILL_COLUMNS

# column -> (source table(s), definition, missing-value behaviour)
DEFINITIONS = {
    "code_module": ("studentInfo", "Module code (AAA-GGG). Part of the student-presentation key.", "Never missing; identifier, not a feature."),
    "code_presentation": ("studentInfo", "Presentation code (year + B Feb / J Oct). Part of the key.", "Never missing; identifier, not a feature."),
    "id_student": ("studentInfo", "Student identifier. Part of the key; use for group splits.", "Never missing; identifier, not a feature."),
    "dropout_target": ("derived from studentInfo.final_result", "Binary target: 1 = Withdrawn (dropout), 0 = Pass/Fail/Distinction.", "Never missing (validated)."),
    "module_presentation_length": ("courses", "Course presentation length in days.", "Never missing."),
    "presentation_season": ("derived from code_presentation", "'B' February-start or 'J' October-start presentation.", "Never missing."),
    "gender": ("studentInfo", "Student gender (F/M).", "Never missing."),
    "region": ("studentInfo", "Student region (13 UK/Ireland regions).", "Never missing."),
    "highest_education": ("studentInfo", "Highest education level (5 levels).", "Never missing."),
    "imd_band": ("studentInfo", "Index of multiple deprivation band (11 bands).", "Missing for 1,111 students (3.41%); keep as own category or impute in modelling."),
    "age_band": ("studentInfo", "Age band (0-35, 35-55, 55<=).", "Never missing."),
    "disability": ("studentInfo", "Disability flag (Y/N).", "Never missing."),
    "num_of_prev_attempts": ("studentInfo", "Number of previous attempts at the presentation (0-6).", "Never missing."),
    "studied_credits": ("studentInfo", "Credits studied so far (30-655).", "Never missing."),
    "total_clicks_early": ("student_engagement_early", "Total VLE clicks in the first four weeks (date < 28).", "0-filled where no early activity."),
    "active_days_early": ("student_engagement_early", "Distinct days with clicks > 0 in the first four weeks.", "0-filled where no early activity."),
    "avg_clicks_per_active_day_early": ("student_engagement_early", "Mean daily clicks across active days.", "0-filled where no early activity."),
    "max_daily_clicks_early": ("student_engagement_early", "Largest single-day click total in the first four weeks.", "0-filled where no early activity."),
    "total_resource_day_interactions_early": ("student_engagement_early", "Sum over days of distinct resources used per day.", "0-filled where no early activity."),
    "n_unique_resources_early": ("student_vle_early", "Distinct learning resources (id_site) accessed in the first four weeks.", "0-filled where no early activity."),
    "n_unique_activity_types_early": ("student_vle_early joined to vle", "Distinct VLE activity_type values accessed in the first four weeks.", "0-filled where no early activity."),
    "clicks_pre_start": ("student_vle_daily_early", "Clicks before presentation day 0 (pre-start access).", "0-filled where none."),
    "clicks_week_1_early": ("student_vle_daily_early", "Clicks on days 0-6 (week 1).", "0-filled where none."),
    "clicks_week_2_early": ("student_vle_daily_early", "Clicks on days 7-13 (week 2).", "0-filled where none."),
    "clicks_week_3_early": ("student_vle_daily_early", "Clicks on days 14-20 (week 3).", "0-filled where none."),
    "clicks_week_4_early": ("student_vle_daily_early", "Clicks on days 21-27 (week 4).", "0-filled where none."),
    "weekly_click_trend_early": ("derived", "Week-4 clicks minus week-1 clicks.", "0-filled where no early activity."),
    "first_activity_date_early": ("student_engagement_early", "First active day (course-relative) in the first four weeks.", "Null for 3,819 students with no early activity."),
    "last_activity_date_early": ("student_engagement_early", "Last active day (course-relative) in the first four weeks.", "Null for 3,819 students with no early activity."),
    "days_since_last_activity_early": ("derived", "27 minus last_activity_date_early (recency at prediction point).", "Null for 3,819 students with no early activity."),
    "has_early_vle_activity": ("derived", "1 if any VLE activity before day 28, else 0.", "Never missing."),
    "n_submitted_assessments_early": ("studentAssessment", "Assessments submitted with date_submitted < 28.", "0-filled where none submitted."),
    "n_submitted_due_assessments_early": ("studentAssessment joined to assessments", "Of assessments due before day 28, how many were submitted before day 28.", "0-filled where none."),
    "n_due_assessments_early": ("assessments", "Assessments due before day 28 in this presentation (assessments.date < 28).", "0 where nothing due (5,468 students)."),
    "n_missed_assessments_early": ("derived", "n_due_assessments_early minus n_submitted_due_assessments_early.", "0-filled where nothing missed."),
    "submission_rate_early": ("derived", "n_submitted_due / n_due assessments due before day 28.", "Null for 5,468 students where nothing was due (rate undefined)."),
    "avg_score_early": ("studentAssessment", "Mean score of submissions before day 28.", "Null for 11,904 students with no early scored submission."),
    "weighted_avg_score_early": ("studentAssessment joined to assessments", "Weight-weighted mean early score (weight from assessments).", "Null for 13,724 students (no early submission, all scores null, or only zero-weight assessments)."),
    "avg_days_late_early": ("studentAssessment joined to assessments", "Mean (date_submitted - due_date) over early submissions; negative = early.", "Null for 11,891 students with no early submission."),
    "n_late_assessments_early": ("studentAssessment joined to assessments", "Early submissions made after their due date.", "0-filled where none late."),
    "n_banked_assessments_early": ("studentAssessment", "Early submissions with is_banked = 1.", "0-filled where none banked."),
    "has_early_submission": ("derived", "1 if any submission before day 28, else 0.", "Never missing."),
}


def main():
    spark = (
        SparkSession.builder.appName("OULAD_Data_Dictionary")
        .master("local[*]")
        .config("spark.driver.memory", "4g")
        .config("spark.sql.execution.arrow.pyspark.enabled", "false")
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    schema = spark.read.parquet("data/processed/modeling_dataset.parquet").schema
    spark.stop()

    roles = {c: "identifier (not a feature)" for c in KEY_COLUMNS}
    roles[TARGET_COLUMN] = "target (not a feature)"
    roles.update({c: "feature" for c in FEATURE_COLUMNS})

    rows = []
    for field in schema.fields:
        source, definition, missing = DEFINITIONS[field.name]
        rows.append(
            {
                "column": field.name,
                "type": str(field.dataType),
                "role": roles[field.name],
                "source": source,
                "definition": definition,
                "missing_values": missing,
            }
        )
    assert len(rows) == len(schema.fields) == 42
    assert set(DEFINITIONS) == {f.name for f in schema.fields}

    os.makedirs("outputs/reports", exist_ok=True)
    import pandas as pd

    pd.DataFrame(rows).to_csv("outputs/reports/data_dictionary.csv", index=False)
    print(f"Saved outputs/reports/data_dictionary.csv ({len(rows)} columns)")


if __name__ == "__main__":
    main()
