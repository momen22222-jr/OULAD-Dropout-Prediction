"""Exploratory data analysis (EDA) on the feature-engineered dataset.

Input : data/processed/modeling_dataset.parquet
Outputs:
    outputs/reports/eda_dropout_distribution.csv
    outputs/reports/eda_descriptive_stats_by_target.csv
    outputs/reports/eda_demographic_dropout_rates.csv
    outputs/reports/eda_engagement_bins_dropout_rates.csv
    outputs/reports/eda_feature_association_ranking.csv
    outputs/figures/*.png

Findings are written up in documentation/eda_report.md.
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pyspark.sql import SparkSession

REPORTS_DIR = "outputs/reports"
FIGURES_DIR = "outputs/figures"
TARGET = "dropout_target"

DEMOGRAPHIC_COLUMNS = [
    "gender",
    "region",
    "highest_education",
    "imd_band",
    "age_band",
    "disability",
    "presentation_season",
    "code_module",
    "code_presentation",
    "num_of_prev_attempts",
]

ENGAGEMENT_BIN_DEFS = {
    "total_clicks_early": [-1, 0, 10, 50, 100, 250, 500, 1000, np.inf],
    "active_days_early": [-1, 0, 3, 7, 14, 21, np.inf],
    "avg_score_early": [-1, 40, 50, 60, 70, 80, 101],
    "days_since_last_activity_early": [-1, 0, 2, 7, 14, np.inf],
    "n_missed_assessments_early": [-1, 0, 1, 2],
    "n_submitted_assessments_early": [-1, 0, 1, 2, np.inf],
}


def mann_whitney_auc(series, target):
    """AUC for 'higher feature -> dropout', with ties averaged (dropna pairs)."""
    mask = series.notna()
    x, y = series[mask], target[mask]
    ranks = x.rank()
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def spearman(series, target):
    mask = series.notna()
    return float(series[mask].rank().corr(target[mask].rank()))


def cohens_d(dropout_values, non_dropout_values):
    a = dropout_values.dropna()
    b = non_dropout_values.dropna()
    pooled = np.sqrt(((len(a) - 1) * a.var() + (len(b) - 1) * b.var()) / (len(a) + len(b) - 2))
    return float((a.mean() - b.mean()) / pooled) if pooled else np.nan


def descriptive_stats(df, numeric_features):
    rows = []
    for feature in numeric_features:
        for label, subset in [
            ("overall", df),
            ("dropout", df[df[TARGET] == 1]),
            ("not_dropout", df[df[TARGET] == 0]),
        ]:
            values = subset[feature].dropna()
            rows.append(
                {
                    "feature": feature,
                    "group": label,
                    "n": len(subset),
                    "n_nonmissing": len(values),
                    "missing": int(subset[feature].isna().sum()),
                    "mean": values.mean(),
                    "std": values.std(),
                    "median": values.median(),
                    "q1": values.quantile(0.25),
                    "q3": values.quantile(0.75),
                    "min": values.min(),
                    "max": values.max(),
                }
            )
    return pd.DataFrame(rows)


def demographic_rates(df):
    frames = []
    for column in DEMOGRAPHIC_COLUMNS:
        work = df.copy()
        if column == "imd_band":
            work[column] = work[column].fillna("Missing")
        grouped = (
            work.groupby(column)[TARGET]
            .agg(n="count", dropouts="sum")
            .reset_index()
            .rename(columns={column: "group"})
        )
        grouped["dropout_rate"] = grouped["dropouts"] / grouped["n"]
        grouped.insert(0, "variable", column)
        frames.append(grouped[["variable", "group", "n", "dropouts", "dropout_rate"]])
    return pd.concat(frames, ignore_index=True)


def engagement_bins(df):
    frames = []
    for feature, edges in ENGAGEMENT_BIN_DEFS.items():
        work = df.dropna(subset=[feature]).copy()
        # merge the >=2 tail of the small-count features into one bin
        if feature == "n_missed_assessments_early":
            work["bin"] = np.where(work[feature] >= 2, "2+", work[feature].astype(str))
        elif feature == "n_submitted_assessments_early":
            # bins: 0, 1, 2, 3+
            work["bin"] = np.where(work[feature] >= 3, "3+", work[feature].astype(str))
        else:
            # keep the ordered categorical so bins stay in numeric order
            work["bin"] = pd.cut(work[feature], edges)
        grouped = (
            work.groupby("bin", observed=True)[TARGET]
            .agg(n="count", dropouts="sum")
            .reset_index()
            .sort_values("bin")
        )
        grouped["bin"] = grouped["bin"].astype(str)
        grouped["dropout_rate"] = grouped["dropouts"] / grouped["n"]
        grouped.insert(0, "feature", feature)
        frames.append(grouped)
    return pd.concat(frames, ignore_index=True)


def association_ranking(df, numeric_features):
    rows = []
    for feature in numeric_features:
        series = df[feature]
        auc = mann_whitney_auc(series, df[TARGET])
        dropout_values = df.loc[df[TARGET] == 1, feature]
        non_dropout_values = df.loc[df[TARGET] == 0, feature]
        rows.append(
            {
                "feature": feature,
                "auc": auc,
                "auc_strength": max(auc, 1 - auc),
                "direction": (
                    "higher -> lower dropout"
                    if auc < 0.5
                    else "higher -> higher dropout"
                ),
                "pearson_r": series.corr(df[TARGET]),
                "spearman_rho": spearman(series, df[TARGET]),
                "cohens_d": cohens_d(dropout_values, non_dropout_values),
                "mean_dropout": dropout_values.mean(),
                "mean_not_dropout": non_dropout_values.mean(),
                "median_dropout": dropout_values.median(),
                "median_not_dropout": non_dropout_values.median(),
                "missing": int(series.isna().sum()),
            }
        )
    ranking = pd.DataFrame(rows).sort_values("auc_strength", ascending=False)
    return ranking.reset_index(drop=True)


def save_figures(df, demographic_df, ranking):
    os.makedirs(FIGURES_DIR, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 150})

    # 1. Overall dropout distribution
    fig, ax = plt.subplots(figsize=(6, 4))
    counts = df[TARGET].value_counts().sort_index()
    ax.bar(["Not withdrawn (0)", "Dropout (1)"], counts.values, color=["#4C78A8", "#E45756"])
    for position, value in enumerate(counts.values):
        ax.annotate(f"{value:,}\n({value / len(df):.1%})", (position, value),
                    ha="center", va="bottom")
    ax.set_ylabel("Students (student-presentations)")
    ax.set_title("Dropout distribution")
    ax.set_ylim(0, counts.max() * 1.15)
    fig.tight_layout()
    fig.savefig(f"{FIGURES_DIR}/dropout_distribution.png")
    plt.close(fig)

    # 2. Weekly clicks by target + engagement-bin dropout rates
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    weeks = ["clicks_pre_start", "clicks_week_1_early", "clicks_week_2_early",
             "clicks_week_3_early", "clicks_week_4_early"]
    labels = ["Pre-start", "Week 1", "Week 2", "Week 3", "Week 4"]
    for target, label, color in [(0, "Not withdrawn", "#4C78A8"), (1, "Dropout", "#E45756")]:
        axes[0].plot(labels, [df[df[TARGET] == target][w].mean() for w in weeks],
                     marker="o", label=label, color=color)
    axes[0].set_ylabel("Mean clicks")
    axes[0].set_title("Mean weekly clicks by target")
    axes[0].legend()
    axes[0].tick_params(axis="x", rotation=30)

    for ax, feature, title in [
        (axes[1], "total_clicks_early", "Dropout rate by total clicks (first 4 weeks)"),
        (axes[2], "active_days_early", "Dropout rate by active days"),
    ]:
        work = df.copy()
        work["bin"] = pd.cut(work[feature], ENGAGEMENT_BIN_DEFS[feature])
        rates = work.groupby("bin", observed=True)[TARGET].mean()
        ax.plot(rates.index.astype(str), rates.values, marker="o", color="#4C78A8")
        ax.tick_params(axis="x", rotation=40)
        ax.set_ylabel("Dropout rate")
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(f"{FIGURES_DIR}/engagement_and_dropout_by_week.png")
    plt.close(fig)

    # 3. Demographic dropout rates (selected variables)
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    for ax, variable in zip(
        axes.flat, ["gender", "education_group", "age_band", "disability", "region", "imd_band"]
    ):
        if variable == "education_group":
            sub = demographic_df[demographic_df["variable"] == "highest_education"]
            title = "Highest education"
        else:
            sub = demographic_df[demographic_df["variable"] == variable]
            title = variable.replace("_", " ").title()
        sub = sub.sort_values("dropout_rate")
        ax.barh(sub["group"].astype(str), sub["dropout_rate"], color="#72B7B2")
        ax.axvline(df[TARGET].mean(), color="#E45756", linestyle="--", linewidth=1)
        ax.set_title(f"{title} (dashed = overall {df[TARGET].mean():.1%})")
        ax.set_xlabel("Dropout rate")
    fig.suptitle("Dropout rate by demographic group")
    fig.tight_layout()
    fig.savefig(f"{FIGURES_DIR}/dropout_rate_by_demographic.png")
    plt.close(fig)

    # 4. Feature association ranking (top 15 by univariate AUC strength)
    top = ranking.head(15).sort_values("auc_strength")
    fig, ax = plt.subplots(figsize=(9, 6))
    colors = ["#E45756" if d.startswith("higher -> higher") else "#4C78A8" for d in top["direction"]]
    ax.barh(top["feature"], top["auc_strength"], color=colors)
    ax.axvline(0.5, color="black", linewidth=1)
    ax.set_xlabel("Univariate AUC strength, max(AUC, 1-AUC)  (red = higher feature -> higher dropout)")
    ax.set_title("Features most associated with dropout (univariate AUC)")
    fig.tight_layout()
    fig.savefig(f"{FIGURES_DIR}/feature_auc_ranking.png")
    plt.close(fig)


def main():
    spark = (
        SparkSession.builder.appName("OULAD_EDA")
        .master("local[*]")
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.driver.memory", "4g")
        .config("spark.sql.execution.arrow.pyspark.enabled", "false")
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    df = spark.read.parquet("data/processed/modeling_dataset.parquet").toPandas()
    spark.stop()

    os.makedirs(REPORTS_DIR, exist_ok=True)
    exclude = {TARGET, "id_student"}
    numeric_features = [
        c for c in df.columns if df[c].dtype.kind in "fiub" and c not in exclude
    ]

    distribution = df.groupby(TARGET).size().rename("n").reset_index()
    distribution["share"] = distribution["n"] / len(df)
    distribution.to_csv(f"{REPORTS_DIR}/eda_dropout_distribution.csv", index=False)

    descriptive_stats(df, numeric_features).to_csv(
        f"{REPORTS_DIR}/eda_descriptive_stats_by_target.csv", index=False
    )

    demographic_df = demographic_rates(df)
    demographic_df.to_csv(
        f"{REPORTS_DIR}/eda_demographic_dropout_rates.csv", index=False
    )

    engagement_bins(df).to_csv(
        f"{REPORTS_DIR}/eda_engagement_bins_dropout_rates.csv", index=False
    )

    ranking = association_ranking(df, numeric_features)
    ranking.to_csv(f"{REPORTS_DIR}/eda_feature_association_ranking.csv", index=False)

    save_figures(df, demographic_df, ranking)

    print(f"Rows: {len(df):,}  dropout rate: {df[TARGET].mean():.2%}")
    print("\nTop features by AUC strength:")
    print(ranking.head(10).to_string(index=False))
    print("\nSaved EDA tables to outputs/reports/ and figures to outputs/figures/")


if __name__ == "__main__":
    main()
