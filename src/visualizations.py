"""Data visualizations for the final report and dashboard.

Reads data/processed/modeling_dataset.parquet and writes numbered PNGs to
outputs/figures/ (01-06 are the required charts; 07-10 are additional).
Interpretations for each chart are in documentation/visualizations.md.
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pyspark.sql import SparkSession

FIGURES_DIR = "outputs/figures"
TARGET = "dropout_target"
COLORS = {0: "#2471A3", 1: "#C0392B"}  # not withdrawn (blue), dropout (red)
LABELS = {0: "Not withdrawn", 1: "Dropout"}
FOOTNOTE = "n = 32,593 student-presentations; behavioural features use the first four weeks (date < 28)"


def save(fig, filename):
    fig.text(0.01, 0.005, FOOTNOTE, fontsize=7, color="grey")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    path = os.path.join(FIGURES_DIR, filename)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"Saved: {path}")


def chart_dropout_distribution(df):
    counts = df[TARGET].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar([LABELS[t] for t in counts.index], counts.values,
                  color=[COLORS[t] for t in counts.index])
    for bar, value in zip(bars, counts.values):
        ax.annotate(f"{value:,}\n({value / len(df):.1%})",
                    (bar.get_x() + bar.get_width() / 2, value),
                    ha="center", va="bottom", fontsize=11)
    ax.set_title("Dropout vs. Non-Dropout Student Distribution")
    ax.set_ylabel("Student-presentations")
    ax.set_ylim(0, counts.max() * 1.18)
    save(fig, "01_dropout_distribution.png")


def chart_dropout_by_gender(df):
    grouped = df.groupby(["gender", TARGET]).size().unstack(fill_value=0)
    rates = grouped[1] / grouped.sum(axis=1)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = np.arange(len(grouped))
    width = 0.35
    for i, target in enumerate([0, 1]):
        bars = ax.bar(x + (i - 0.5) * width, grouped[target], width,
                      label=LABELS[target], color=COLORS[target])
        for bar, value in zip(bars, grouped[target]):
            ax.annotate(f"{value:,}", (bar.get_x() + bar.get_width() / 2, value),
                        ha="center", va="bottom", fontsize=9)
    for xi, gender in zip(x, grouped.index):
        ax.annotate(f"dropout rate {rates[gender]:.1%}",
                    (xi, grouped[1][gender] * 1.22), ha="center", fontsize=9,
                    color=COLORS[1], fontweight="bold")
    ax.set_xticks(x, [f"Gender {g}" for g in grouped.index])
    ax.set_title("Dropout Distribution Across Gender")
    ax.set_ylabel("Student-presentations")
    ax.legend(title="Final result")
    ax.set_ylim(0, grouped.max().max() * 1.35)
    save(fig, "02_dropout_by_gender.png")


def chart_dropout_by_education(df):
    grouped = df.groupby("highest_education")[TARGET].agg(["count", "mean"]).sort_values("mean")
    fig, ax = plt.subplots(figsize=(9, 4.5))
    bars = ax.barh(grouped.index, grouped["mean"], color="#7D3C98")
    ax.axvline(df[TARGET].mean(), color=COLORS[1], linestyle="--",
               label=f"Overall dropout rate ({df[TARGET].mean():.1%})")
    for bar, (_, row) in zip(bars, grouped.iterrows()):
        ax.annotate(f"{row['mean']:.1%}  (n={int(row['count']):,})",
                    (row["mean"] + 0.008, bar.get_y() + bar.get_height() / 2),
                    va="center", fontsize=9)
    ax.set_title("Dropout Rate by Education Level (Highest Qualification)")
    ax.set_xlabel("Dropout rate")
    ax.set_xlim(0, grouped["mean"].max() * 1.25)
    ax.legend()
    save(fig, "03_dropout_by_education.png")


def _mean_median_bars(df, feature, title, ylabel, filename):
    means = df.groupby(TARGET)[feature].mean()
    medians = df.groupby(TARGET)[feature].median()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar([LABELS[t] for t in means.index], means.values,
                  color=[COLORS[t] for t in means.index])
    for bar, target in zip(bars, means.index):
        ax.annotate(f"mean {means[target]:,.1f}",
                    (bar.get_x() + bar.get_width() / 2, means[target]),
                    ha="center", va="bottom", fontsize=10, fontweight="bold")
        ax.plot([bar.get_x() + bar.get_width() / 2], [medians[target]],
                marker="_", markersize=28, markeredgewidth=2.5, color="black")
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    # median markers need a legend entry
    ax.plot([], [], marker="_", markersize=18, markeredgewidth=2.5,
            color="black", label="Median (black tick)")
    ax.legend()
    ax.set_ylim(0, means.max() * 1.22)
    save(fig, filename)
    print(f"  {feature}: dropout mean={means[1]:.1f} median={medians[1]:.1f} | "
          f"not withdrawn mean={means[0]:.1f} median={medians[0]:.1f}")


def chart_assessment_performance(df):
    scored = df.dropna(subset=["avg_score_early"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    data = [scored[scored[TARGET] == t]["avg_score_early"] for t in [0, 1]]
    box = axes[0].boxplot(data, patch_artist=True, tick_labels=[
        f"Not withdrawn\n(n={len(data[0]):,})", f"Dropout\n(n={len(data[1]):,})"])
    for patch, target in zip(box["boxes"], [0, 1]):
        patch.set_facecolor(COLORS[target])
        patch.set_alpha(0.65)
    axes[0].set_title("Distribution of Early Average Assessment Score")
    axes[0].set_ylabel("Average score, first four weeks (0-100)")
    axes[0].set_xlabel("Dropout status (students with an early score only)")

    means = scored.groupby(TARGET)["avg_score_early"].mean()
    medians = scored.groupby(TARGET)["avg_score_early"].median()
    bars = axes[1].bar([LABELS[t] for t in means.index], means.values,
                       color=[COLORS[t] for t in means.index])
    for bar, target in zip(bars, means.index):
        ax_x = bar.get_x() + bar.get_width() / 2
        axes[1].annotate(f"mean {means[target]:.1f}",
                         (ax_x, max(means[target], medians[target]) + 2),
                         ha="center", va="bottom", fontweight="bold")
        axes[1].plot([ax_x], [medians[target]], marker="_", markersize=28,
                     markeredgewidth=2.5, color="black")
    axes[1].plot([], [], marker="_", markersize=18, markeredgewidth=2.5,
                 color="black", label="Median (black tick)")
    axes[1].set_title("Average Early Assessment Score by Dropout Status")
    axes[1].set_ylabel("Average score (0-100)")
    axes[1].set_ylim(0, 100)
    axes[1].legend()
    fig.suptitle("Assessment Performance Comparison by Dropout Status")
    save(fig, "06_assessment_performance_by_dropout.png")


def chart_weekly_trends(df):
    weeks = ["clicks_pre_start", "clicks_week_1_early", "clicks_week_2_early",
             "clicks_week_3_early", "clicks_week_4_early"]
    labels = ["Pre-start", "Week 1", "Week 2", "Week 3", "Week 4"]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for target in [0, 1]:
        means = [df[df[TARGET] == target][w].mean() for w in weeks]
        ax.plot(labels, means, marker="o", linewidth=2.5, label=LABELS[target],
                color=COLORS[target])
    ax.set_title("Weekly Engagement Trend by Dropout Status")
    ax.set_xlabel("Course week (relative to presentation start)")
    ax.set_ylabel("Mean clicks")
    ax.legend(title="Dropout status")
    save(fig, "07_weekly_engagement_trends.png")


def chart_dropout_by_region(df):
    grouped = df.groupby("region")[TARGET].agg(["count", "mean"]).sort_values("mean")
    fig, ax = plt.subplots(figsize=(9, 5.5))
    bars = ax.barh(grouped.index, grouped["mean"], color="#148F77")
    ax.axvline(df[TARGET].mean(), color=COLORS[1], linestyle="--",
               label=f"Overall dropout rate ({df[TARGET].mean():.1%})")
    for bar, (_, row) in zip(bars, grouped.iterrows()):
        ax.annotate(f"{row['mean']:.1%} (n={int(row['count']):,})",
                    (row["mean"] + 0.006, bar.get_y() + bar.get_height() / 2),
                    va="center", fontsize=9)
    ax.set_title("Dropout Rate by Region")
    ax.set_xlabel("Dropout rate")
    ax.set_xlim(0, grouped["mean"].max() * 1.28)
    ax.legend()
    save(fig, "08_dropout_by_region.png")


def chart_dropout_by_clicks_bin(df):
    work = df.copy()
    work["bin"] = pd.cut(work["total_clicks_early"],
                         [-1, 0, 10, 50, 100, 250, 500, 1000, np.inf])
    rates = work.groupby("bin", observed=True)[TARGET].mean()
    fig, ax = plt.subplots(figsize=(9, 4.5))
    bars = ax.bar(rates.index.astype(str), rates.values, color="#B9770E")
    ax.axhline(df[TARGET].mean(), color=COLORS[1], linestyle="--",
               label=f"Overall dropout rate ({df[TARGET].mean():.1%})")
    for bar, value in zip(bars, rates.values):
        ax.annotate(f"{value:.1%}", (bar.get_x() + bar.get_width() / 2, value),
                    ha="center", va="bottom", fontsize=9)
    ax.tick_params(axis="x", rotation=30)
    ax.set_title("Dropout Rate by Total Clicks in the First Four Weeks")
    ax.set_xlabel("Total clicks in first four weeks (bin)")
    ax.set_ylabel("Dropout rate")
    ax.set_ylim(0, rates.max() * 1.18)
    ax.legend()
    save(fig, "09_dropout_by_total_clicks.png")


def chart_feature_auc_ranking(df):
    def auc(series):
        mask = series.notna()
        x, y = series[mask], df.loc[mask, TARGET]
        ranks = x.rank()
        n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
        return (ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)

    numeric = [c for c in df.columns
               if df[c].dtype.kind in "fiub" and c not in (TARGET, "id_student")]
    strengths = {c: max(auc(df[c]), 1 - auc(df[c])) for c in numeric}
    top = pd.Series(strengths).sort_values(ascending=False).head(12).sort_values()
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.barh(top.index, top.values, color="#4C78A8")
    ax.axvline(0.5, color="black", linewidth=1, label="No association (0.50)")
    for value, feature in zip(top.values, top.index):
        ax.annotate(f"{value:.3f}", (value + 0.005, feature), va="center", fontsize=9)
    ax.set_title("Features Most Associated with Dropout (Top 12, Univariate AUC Strength)")
    ax.set_xlabel("AUC strength = max(AUC, 1-AUC); higher = stronger univariate association")
    ax.set_xlim(0.5, top.max() * 1.12)
    ax.legend()
    save(fig, "10_feature_auc_ranking.png")


def main():
    spark = (
        SparkSession.builder.appName("OULAD_Visualizations")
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

    os.makedirs(FIGURES_DIR, exist_ok=True)
    chart_dropout_distribution(df)
    chart_dropout_by_gender(df)
    chart_dropout_by_education(df)
    _mean_median_bars(df, "total_clicks_early",
                      "Average Student Clicks by Dropout Status",
                      "Mean clicks in first four weeks",
                      "04_avg_clicks_by_dropout_status.png")
    _mean_median_bars(df, "active_days_early",
                      "Average Active Days by Dropout Status",
                      "Mean active days in first four weeks",
                      "05_avg_active_days_by_dropout_status.png")
    chart_assessment_performance(df)
    chart_weekly_trends(df)
    chart_dropout_by_region(df)
    chart_dropout_by_clicks_bin(df)
    chart_feature_auc_ranking(df)
    print("All visualizations saved to outputs/figures/")


if __name__ == "__main__":
    main()
