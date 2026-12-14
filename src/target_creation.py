"""Create the binary dropout target variable from processed studentInfo.

Definition (see documentation/dropout_target.md for the full reasoning):

    dropout_target = 1  if final_result == "Withdrawn"   (student withdrew)
    dropout_target = 0  if final_result in ("Pass", "Fail", "Distinction")
    dropout_target = null otherwise (invalid/unknown label -> validation fails)

Input : data/processed/studentInfo.parquet
Output: data/processed/dropout_target.parquet
        outputs/reports/dropout_target_summary.csv
"""

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

STUDENT_INFO_PATH = "data/processed/studentInfo.parquet"
OUTPUT_PATH = "data/processed/dropout_target.parquet"
SUMMARY_PATH = "outputs/reports/dropout_target_summary.csv"

NOT_WITHDRAWN_RESULTS = ("Pass", "Fail", "Distinction")


def create_dropout_target(student_info_df):
    """Return one row per student-presentation with the binary dropout target."""
    return (
        student_info_df.select(
            "code_module",
            "code_presentation",
            "id_student",
            "final_result",
        )
        .withColumn(
            "dropout_target",
            F.when(F.col("final_result") == "Withdrawn", F.lit(1))
            .when(F.col("final_result").isin(*NOT_WITHDRAWN_RESULTS), F.lit(0))
            .otherwise(F.lit(None).cast("int")),
        )
        .withColumn("dropout_target", F.col("dropout_target").cast("int"))
    )


def validate_dropout_target(target_df, expected_rows):
    """Check counts and that every student-presentation has a valid label."""
    total = target_df.count()
    assert total == expected_rows, f"row count {total} != studentInfo rows {expected_rows}"

    null_labels = target_df.filter(F.col("dropout_target").isNull()).count()
    assert null_labels == 0, f"{null_labels} rows have a null/invalid dropout_target"

    invalid = target_df.filter(~F.col("dropout_target").isin(0, 1)).count()
    assert invalid == 0, f"{invalid} rows have dropout_target outside {{0, 1}}"

    null_results = target_df.filter(F.col("final_result").isNull()).count()
    assert null_results == 0, f"{null_results} rows have a null final_result"

    key = ["code_module", "code_presentation", "id_student"]
    distinct_keys = target_df.select(*key).distinct().count()
    assert distinct_keys == total, f"duplicate student keys: {distinct_keys} distinct of {total}"

    counts = {
        row["dropout_target"]: row["count"]
        for row in target_df.groupBy("dropout_target").count().collect()
    }
    return {
        "total": total,
        "dropout": counts.get(1, 0),
        "not_dropout": counts.get(0, 0),
    }


def main():
    spark = (
        SparkSession.builder.appName("OULAD_Dropout_Target")
        .master("local[*]")
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.driver.memory", "4g")
        .config("spark.sql.execution.arrow.pyspark.enabled", "false")
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")

    student_info = spark.read.parquet(STUDENT_INFO_PATH)
    target_df = create_dropout_target(student_info)
    summary = validate_dropout_target(target_df, student_info.count())

    print("final_result x dropout_target:")
    target_df.groupBy("final_result", "dropout_target").count().orderBy(
        F.desc("count")
    ).show(truncate=False)
    print(
        f"Total={summary['total']:,}  "
        f"Dropout (1)={summary['dropout']:,} ({summary['dropout'] / summary['total']:.2%})  "
        f"Not withdrawn (0)={summary['not_dropout']:,} "
        f"({summary['not_dropout'] / summary['total']:.2%})"
    )

    target_df.write.mode("overwrite").parquet(OUTPUT_PATH)
    print(f"Saved: {OUTPUT_PATH}")

    report = (
        target_df.groupBy("final_result", "dropout_target")
        .count()
        .orderBy(F.desc("count"))
    )
    import os

    os.makedirs(os.path.dirname(SUMMARY_PATH), exist_ok=True)
    report.toPandas().to_csv(SUMMARY_PATH, index=False)
    print(f"Saved: {SUMMARY_PATH}")

    spark.stop()


if __name__ == "__main__":
    main()
