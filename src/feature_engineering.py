"""Build the final feature-engineered modeling dataset for Ahmed.

One row per student-presentation (32,593 rows). All behavioural features
use only the early prediction period (course-relative date < 28, see
documentation/early_prediction_period.md):

- VLE engagement  <- student_vle_daily_early / student_engagement_early /
                     student_vle_early (Section C outputs)
- Academic        <- studentAssessment submissions with
                     date_submitted < 28, joined to assessments for due
                     dates/weights/module-presentation
- Background      <- studentInfo demographics + courses length/season
- Target          <- dropout_target from data/processed/dropout_target.parquet
                     (Section B). Kept as the label column only: it, the
                     identifiers, final_result and date_unregistration are
                     NOT predictive features.

Outputs:
    data/processed/modeling_dataset.parquet
    outputs/reports/feature_missing_values.csv
    outputs/reports/feature_manifest.csv
"""

import os

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

BASE_DIR = "data/processed"
CUTOFF_DAY = 28  # exclusive, same definition as src/early_prediction.py

KEY_COLUMNS = ["code_module", "code_presentation", "id_student"]
TARGET_COLUMN = "dropout_target"

# Every predictive feature column, explicitly. Keys/target are excluded.
FEATURE_COLUMNS = [
    # course context
    "module_presentation_length",
    "presentation_season",
    # demographics / background (studentInfo)
    "gender",
    "region",
    "highest_education",
    "imd_band",
    "age_band",
    "disability",
    "num_of_prev_attempts",
    "studied_credits",
    # VLE engagement, first four weeks
    "total_clicks_early",
    "active_days_early",
    "avg_clicks_per_active_day_early",
    "max_daily_clicks_early",
    "total_resource_day_interactions_early",
    "n_unique_resources_early",
    "n_unique_activity_types_early",
    "clicks_pre_start",
    "clicks_week_1_early",
    "clicks_week_2_early",
    "clicks_week_3_early",
    "clicks_week_4_early",
    "weekly_click_trend_early",
    "first_activity_date_early",
    "last_activity_date_early",
    "days_since_last_activity_early",
    "has_early_vle_activity",
    # academic performance, submissions before day 28
    "n_submitted_assessments_early",
    "n_submitted_due_assessments_early",
    "n_due_assessments_early",
    "n_missed_assessments_early",
    "submission_rate_early",
    "avg_score_early",
    "weighted_avg_score_early",
    "avg_days_late_early",
    "n_late_assessments_early",
    "n_banked_assessments_early",
    "has_early_submission",
]

# Counts/clicks for absent activity are true zeros, not missing values.
ZERO_FILL_COLUMNS = [
    "total_clicks_early",
    "active_days_early",
    "avg_clicks_per_active_day_early",
    "max_daily_clicks_early",
    "total_resource_day_interactions_early",
    "n_unique_resources_early",
    "n_unique_activity_types_early",
    "clicks_pre_start",
    "clicks_week_1_early",
    "clicks_week_2_early",
    "clicks_week_3_early",
    "clicks_week_4_early",
    "weekly_click_trend_early",
    "n_submitted_assessments_early",
    "n_submitted_due_assessments_early",
    "n_due_assessments_early",
    "n_missed_assessments_early",
    "n_late_assessments_early",
    "n_banked_assessments_early",
]


def build_engagement_features(spark):
    """Early-window VLE features per student-presentation."""
    daily_early = spark.read.parquet(f"{BASE_DIR}/student_vle_daily_early.parquet")
    assert daily_early.agg(F.max("date")).first()[0] < CUTOFF_DAY

    engagement = (
        spark.read.parquet(f"{BASE_DIR}/student_engagement_early.parquet")
        .select(
            *KEY_COLUMNS,
            F.col("total_clicks").alias("total_clicks_early"),
            F.col("active_days").alias("active_days_early"),
            F.col("avg_clicks_per_active_day").alias("avg_clicks_per_active_day_early"),
            F.col("max_daily_clicks").alias("max_daily_clicks_early"),
            F.col("total_resource_day_interactions").alias(
                "total_resource_day_interactions_early"
            ),
            F.col("first_activity_date").alias("first_activity_date_early"),
            F.col("last_activity_date").alias("last_activity_date_early"),
        )
        .withColumn(
            "days_since_last_activity_early",
            (CUTOFF_DAY - 1) - F.col("last_activity_date_early"),
        )
        .withColumn("has_early_vle_activity", F.lit(1))
    )

    weekly = (
        daily_early.withColumn(
            "week_bucket",
            F.when(F.col("date") < 0, F.lit("pre"))
            .when(F.col("date") < 7, F.lit("week_1"))
            .when(F.col("date") < 14, F.lit("week_2"))
            .when(F.col("date") < 21, F.lit("week_3"))
            .otherwise(F.lit("week_4")),
        )
        .groupBy(*KEY_COLUMNS)
        .agg(
            F.sum(F.when(F.col("week_bucket") == "pre", F.col("daily_clicks"))).alias(
                "clicks_pre_start"
            ),
            F.sum(F.when(F.col("week_bucket") == "week_1", F.col("daily_clicks"))).alias(
                "clicks_week_1_early"
            ),
            F.sum(F.when(F.col("week_bucket") == "week_2", F.col("daily_clicks"))).alias(
                "clicks_week_2_early"
            ),
            F.sum(F.when(F.col("week_bucket") == "week_3", F.col("daily_clicks"))).alias(
                "clicks_week_3_early"
            ),
            F.sum(F.when(F.col("week_bucket") == "week_4", F.col("daily_clicks"))).alias(
                "clicks_week_4_early"
            ),
        )
        .withColumn(
            "weekly_click_trend_early",
            F.col("clicks_week_4_early") - F.col("clicks_week_1_early"),
        )
    )

    vle_early = spark.read.parquet(f"{BASE_DIR}/student_vle_early.parquet")
    resources = vle_early.groupBy(*KEY_COLUMNS).agg(
        F.countDistinct("id_site").alias("n_unique_resources_early")
    )
    vle_dim = spark.read.parquet(f"{BASE_DIR}/vle.parquet").select(
        "id_site", "code_module", "code_presentation", "activity_type"
    )
    activity_types = (
        vle_early.join(
            vle_dim, ["id_site", "code_module", "code_presentation"], "left"
        )
        .groupBy(*KEY_COLUMNS)
        .agg(F.countDistinct("activity_type").alias("n_unique_activity_types_early"))
    )

    return (
        engagement.join(weekly, KEY_COLUMNS, "left")
        .join(resources, KEY_COLUMNS, "left")
        .join(activity_types, KEY_COLUMNS, "left")
    )


def build_academic_features(spark):
    """Assessment features from submissions before day 28 only."""
    assessments = spark.read.parquet(f"{BASE_DIR}/assessments.parquet")
    submissions = spark.read.parquet(f"{BASE_DIR}/studentAssessment.parquet")

    due_early = assessments.filter(F.col("date") < CUTOFF_DAY).select(
        "id_assessment", "code_module", "code_presentation"
    )
    # Assessments due before the cutoff, per presentation (0 where none due).
    n_due = (
        assessments.filter(F.col("date") < CUTOFF_DAY)
        .groupBy("code_module", "code_presentation")
        .agg(F.count("*").alias("n_due_assessments_early"))
    )

    joined = submissions.join(
        assessments.select(
            "id_assessment",
            F.col("code_module"),
            F.col("code_presentation"),
            F.col("date").alias("due_date"),
            "weight",
        ),
        "id_assessment",
        "left",
    )
    assert joined.filter(F.col("code_module").isNull()).count() == 0
    early_submissions = joined.filter(F.col("date_submitted") < CUTOFF_DAY)
    assert early_submissions.agg(F.max("date_submitted")).first()[0] < CUTOFF_DAY

    aggregates = early_submissions.groupBy(*KEY_COLUMNS).agg(
        F.count("*").alias("n_submitted_assessments_early"),
        F.avg("score").alias("avg_score_early"),
        # try_divide: a group whose early scores are all null has a zero
        # denominator and must yield null, not a divide-by-zero error.
        F.try_divide(
            F.sum(F.col("score") * F.col("weight")),
            F.sum(F.when(F.col("score").isNotNull(), F.col("weight"))),
        ).alias("weighted_avg_score_early"),
        F.avg(F.col("date_submitted") - F.col("due_date")).alias("avg_days_late_early"),
        F.sum(
            F.when(F.col("date_submitted") > F.col("due_date"), F.lit(1)).otherwise(0)
        ).alias("n_late_assessments_early"),
        F.sum(F.when(F.col("is_banked") == 1, F.lit(1)).otherwise(0)).alias(
            "n_banked_assessments_early"
        ),
    ).withColumn("has_early_submission", F.lit(1))

    submitted_due = (
        # early_submissions already carries code_module/code_presentation
        # from assessments; join on id_assessment only to avoid duplicates.
        early_submissions.join(
            due_early.select("id_assessment"), "id_assessment", "inner"
        )
        .groupBy(*KEY_COLUMNS)
        .agg(
            F.countDistinct("id_assessment").alias(
                "n_submitted_due_assessments_early"
            )
        )
    )

    return aggregates.join(submitted_due, KEY_COLUMNS, "left"), n_due


def build_modeling_dataset(spark):
    student_info = spark.read.parquet(f"{BASE_DIR}/studentInfo.parquet")
    courses = spark.read.parquet(f"{BASE_DIR}/courses.parquet")
    target = spark.read.parquet(f"{BASE_DIR}/dropout_target.parquet").select(
        *KEY_COLUMNS, TARGET_COLUMN
    )

    engagement_features = build_engagement_features(spark)
    academic_features, n_due = build_academic_features(spark)

    modeling = (
        student_info.drop("final_result")  # replaced by dropout_target below
        .join(target, KEY_COLUMNS, "inner")
        .join(
            courses.select(
                *KEY_COLUMNS[:2], "module_presentation_length"
            ),
            KEY_COLUMNS[:2],
            "left",
        )
        .withColumn(
            "presentation_season",
            F.substring(F.col("code_presentation"), 5, 1),  # 'B' (Feb) or 'J' (Oct)
        )
        .join(engagement_features, KEY_COLUMNS, "left")
        .join(academic_features, KEY_COLUMNS, "left")
        .join(n_due, KEY_COLUMNS[:2], "left")
    )

    modeling = modeling.withColumn(
        "n_missed_assessments_early",
        F.coalesce(F.col("n_due_assessments_early"), F.lit(0))
        - F.coalesce(F.col("n_submitted_due_assessments_early"), F.lit(0)),
    ).withColumn(
        "submission_rate_early",
        F.when(
            F.col("n_due_assessments_early") > 0,
            # coalesce: no due submission yet = rate 0.0 (a missed
            # assessment), not null. Null only when nothing was due.
            F.coalesce(F.col("n_submitted_due_assessments_early"), F.lit(0))
            / F.col("n_due_assessments_early"),
        ).otherwise(F.lit(None).cast("double")),
    )

    modeling = modeling.fillna(0, subset=ZERO_FILL_COLUMNS)
    modeling = modeling.fillna(
        0, subset=["has_early_vle_activity", "has_early_submission"]
    )

    expected = KEY_COLUMNS + [TARGET_COLUMN] + FEATURE_COLUMNS
    assert set(expected) <= set(modeling.columns), (
        set(expected) - set(modeling.columns)
    )
    return modeling.select(*expected)


def validate(modeling_df, expected_rows):
    assert modeling_df.count() == expected_rows
    assert modeling_df.select(*KEY_COLUMNS).distinct().count() == expected_rows
    assert modeling_df.filter(F.col(TARGET_COLUMN).isNull()).count() == 0
    # Identifiers/target/leakage columns must not be predictive features.
    for forbidden in [
        *KEY_COLUMNS,
        TARGET_COLUMN,
        "final_result",
        "date_unregistration",
        "date_registration",
    ]:
        assert forbidden not in FEATURE_COLUMNS, forbidden
    assert "final_result" not in modeling_df.columns
    assert "date_unregistration" not in modeling_df.columns
    assert "date_registration" not in modeling_df.columns
    counts = {
        row[TARGET_COLUMN]: row["count"]
        for row in modeling_df.groupBy(TARGET_COLUMN).count().collect()
    }
    return counts


def missing_values_report(modeling_df):
    total = modeling_df.count()
    rows = []
    for column in FEATURE_COLUMNS:
        nulls = modeling_df.filter(F.col(column).isNull()).count()
        rows.append(
            {
                "feature": column,
                "missing_count": nulls,
                "missing_percentage": round(nulls / total * 100, 2),
            }
        )
    return sorted(rows, key=lambda r: -r["missing_percentage"])


def main():
    spark = (
        SparkSession.builder.appName("OULAD_Feature_Engineering")
        .master("local[*]")
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.driver.memory", "4g")
        .config("spark.sql.execution.arrow.pyspark.enabled", "false")
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")

    student_info = spark.read.parquet(f"{BASE_DIR}/studentInfo.parquet")
    modeling_df = build_modeling_dataset(spark)
    target_counts = validate(modeling_df, student_info.count())
    print(f"Rows: {modeling_df.count():,}  Features: {len(FEATURE_COLUMNS)}")
    print(f"Target counts (unchanged): {target_counts}")

    modeling_df.write.mode("overwrite").parquet(f"{BASE_DIR}/modeling_dataset.parquet")
    print(f"Saved: {BASE_DIR}/modeling_dataset.parquet")

    import pandas as pd

    os.makedirs("outputs/reports", exist_ok=True)
    missing = missing_values_report(modeling_df)
    pd.DataFrame(missing).to_csv(
        "outputs/reports/feature_missing_values.csv", index=False
    )
    print("Saved: outputs/reports/feature_missing_values.csv")
    for row in missing:
        if row["missing_count"]:
            print(f"  missing {row['feature']}: {row['missing_count']:,} ({row['missing_percentage']}%)")

    manifest = pd.DataFrame(
        {
            "column": KEY_COLUMNS + [TARGET_COLUMN] + FEATURE_COLUMNS,
            "role": (
                ["identifier (not a feature)"] * len(KEY_COLUMNS)
                + ["target (not a feature)"]
                + ["feature"] * len(FEATURE_COLUMNS)
            ),
        }
    )
    manifest.to_csv("outputs/reports/feature_manifest.csv", index=False)
    print("Saved: outputs/reports/feature_manifest.csv")

    spark.stop()


if __name__ == "__main__":
    main()
