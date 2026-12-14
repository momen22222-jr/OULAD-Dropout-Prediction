"""Define the early prediction period and build early-window VLE tables.

Early prediction period (see documentation/early_prediction_period.md):

    course-relative ``date < 28``  (prediction at the start of day 28,
    i.e. after the first four weeks of the presentation have elapsed)

``date`` is days since presentation start (day 0), so days 0-27 are the
four 7-day weeks of the presentation. Activity before day 0 (pre-start
access to materials, min date -25) is included: it happened before the
day-28 prediction point, so it cannot leak future information.

Outputs (all derived only from rows with date < 28):

    data/processed/student_vle_early.parquet          filtered VLE rows
    data/processed/student_vle_daily_early.parquet    daily aggregation
    data/processed/student_engagement_early.parquet   per-student aggregates
    outputs/reports/early_prediction_summary.csv      full-vs-early summary
"""

import os

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

STUDENT_VLE_PATH = "data/processed/studentVle.parquet"
STUDENT_VLE_EARLY_PATH = "data/processed/student_vle_early.parquet"
DAILY_EARLY_PATH = "data/processed/student_vle_daily_early.parquet"
ENGAGEMENT_EARLY_PATH = "data/processed/student_engagement_early.parquet"
SUMMARY_PATH = "outputs/reports/early_prediction_summary.csv"

CUTOFF_DAY = 28  # exclusive: keep date <= 27 (first four weeks elapsed)

STUDENT_KEY = ["code_module", "code_presentation", "id_student"]


def filter_early_period(df, date_col="date", cutoff_day=CUTOFF_DAY):
    """Keep only rows known by the prediction point: date < cutoff_day."""
    return df.filter(F.col(date_col) < cutoff_day)


def build_daily(student_vle_early_df):
    """Aggregate filtered VLE rows to one row per student per day.

    Same aggregation as the full-course daily table in the exploration
    notebook: total clicks and distinct resources per student-day.
    """
    return student_vle_early_df.groupBy(
        "code_module", "code_presentation", "id_student", "date"
    ).agg(
        F.sum("sum_click").alias("daily_clicks"),
        F.countDistinct("id_site").alias("unique_resources_used"),
    )


def build_early_engagement(daily_early_df):
    """Per student-presentation aggregates over the early window only.

    Same metrics as the full-course ``student_engagement`` table, but
    computed exclusively from early-window daily rows.
    """
    return daily_early_df.groupBy(*STUDENT_KEY).agg(
        F.sum("daily_clicks").alias("total_clicks"),
        F.countDistinct(F.when(F.col("daily_clicks") > 0, F.col("date"))).alias(
            "active_days"
        ),
        F.avg("daily_clicks").alias("avg_clicks_per_active_day"),
        F.max("daily_clicks").alias("max_daily_clicks"),
        F.sum("unique_resources_used").alias("total_resource_day_interactions"),
        F.min("date").alias("first_activity_date"),
        F.max("date").alias("last_activity_date"),
    )


def validate_early(daily_early_df, engagement_early_df, raw_early_clicks):
    """Assert no row is at/after the cutoff and clicks reconcile."""
    for label, df in (
        ("daily_early", daily_early_df),
        ("engagement_early", engagement_early_df),
    ):
        late = df.filter(F.col("date") >= CUTOFF_DAY).count() if "date" in df.columns else 0
        assert late == 0, f"{label} contains {late} rows at/after day {CUTOFF_DAY}"

    daily_clicks = daily_early_df.agg(F.sum("daily_clicks")).first()[0]
    assert daily_clicks == raw_early_clicks, (
        f"daily clicks {daily_clicks} != filtered studentVle clicks {raw_early_clicks}"
    )

    daily_key = STUDENT_KEY + ["date"]
    assert daily_early_df.select(*daily_key).distinct().count() == daily_early_df.count()
    assert (
        engagement_early_df.select(*STUDENT_KEY).distinct().count()
        == engagement_early_df.count()
    )


def main():
    spark = (
        SparkSession.builder.appName("OULAD_Early_Prediction_Period")
        .master("local[*]")
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.driver.memory", "4g")
        .config("spark.sql.execution.arrow.pyspark.enabled", "false")
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")

    student_vle = spark.read.parquet(STUDENT_VLE_PATH)
    student_vle_early = filter_early_period(student_vle)
    daily_early = build_daily(student_vle_early)
    engagement_early = build_early_engagement(daily_early)

    raw_early_clicks = student_vle_early.agg(F.sum("sum_click")).first()[0]
    validate_early(daily_early, engagement_early, raw_early_clicks)

    full_clicks = student_vle.agg(F.sum("sum_click")).first()[0]
    full_combos = student_vle.select(*STUDENT_KEY).distinct().count()
    early_combos = student_vle_early.select(*STUDENT_KEY).distinct().count()
    only_after_cutoff = (
        student_vle.select(*STUDENT_KEY)
        .distinct()
        .join(engagement_early.select(*STUDENT_KEY), STUDENT_KEY, "left_anti")
        .count()
    )
    date_min, date_max = student_vle_early.agg(F.min("date"), F.max("date")).first()

    summary = {
        "cutoff_day_exclusive": CUTOFF_DAY,
        "prediction_point": "start of day 28 (after day 27)",
        "student_vle_rows_full": student_vle.count(),
        "student_vle_rows_early": student_vle_early.count(),
        "student_vle_clicks_full": full_clicks,
        "student_vle_clicks_early": raw_early_clicks,
        "daily_early_rows": daily_early.count(),
        "student_presentations_with_early_activity": early_combos,
        "student_presentations_with_activity_full_course": full_combos,
        "student_presentations_first_active_after_cutoff": only_after_cutoff,
        "early_date_min": date_min,
        "early_date_max": date_max,
    }
    for key, value in summary.items():
        print(f"{key}: {value}")

    student_vle_early.write.mode("overwrite").parquet(STUDENT_VLE_EARLY_PATH)
    daily_early.write.mode("overwrite").parquet(DAILY_EARLY_PATH)
    engagement_early.write.mode("overwrite").parquet(ENGAGEMENT_EARLY_PATH)
    print(f"Saved: {STUDENT_VLE_EARLY_PATH}")
    print(f"Saved: {DAILY_EARLY_PATH}")
    print(f"Saved: {ENGAGEMENT_EARLY_PATH}")

    os.makedirs(os.path.dirname(SUMMARY_PATH), exist_ok=True)
    import pandas as pd

    pd.DataFrame(
        {"metric": list(summary.keys()), "value": [str(v) for v in summary.values()]}
    ).to_csv(SUMMARY_PATH, index=False)
    print(f"Saved: {SUMMARY_PATH}")

    spark.stop()


if __name__ == "__main__":
    main()
