"""Part C, Task 5: three charts, each returned as a matplotlib Figure (never saved or shown).

`python charts.py` writes outputs/chart_findings.csv, the numbers stated in the chart titles.
"""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from part_c_stats import METRO_CITIES, load_closed_tickets  # noqa: E402

ROOT = Path(__file__).resolve().parent
FEATURES_CSV = ROOT / "outputs" / "subscriber_features.csv"
CHART_FINDINGS_CSV = ROOT / "outputs" / "chart_findings.csv"

HIST_BINS = 40
TARGET = "churned"


def metro_city_means(tickets):
    """Mean resolution_hours of each metro city, in METRO_CITIES order (NaN hours are skipped)."""
    means = {}
    for city in METRO_CITIES:
        hours = tickets.loc[tickets["city"] == city, "resolution_hours"].dropna().to_numpy()
        if hours.size == 0:
            raise ValueError("no resolved tickets for %s" % city)
        means[city] = hours.mean()
    return pd.Series(means)


def resolution_summary(tickets):
    hours = tickets["resolution_hours"].dropna()
    return {"mean": float(hours.mean()), "median": float(hours.median()), "skew": float(hours.skew())}


def correlation_matrix(features):
    """Pairwise-complete Pearson correlations of the numeric columns; missing values are not filled."""
    return features.select_dtypes("number").corr()


def strongest_churn_correlation(corr):
    """(feature, r) with the largest |r| against churned, excluding churned itself."""
    with_target = corr[TARGET].drop(TARGET).dropna()
    feature = with_target.abs().idxmax()
    return feature, float(with_target[feature])


def chart_city_bar(tickets):
    means = metro_city_means(tickets)
    slowest, fastest = means.idxmax(), means.idxmin()
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(means.index, means.to_numpy(), color="tab:blue")
    ax.bar_label(bars, fmt="%.1f h")
    ax.set_ylim(bottom=0)
    ax.set_title("%s is the slowest metro city: mean %.1f h vs %.1f h in %s"
                 % (slowest, means[slowest], means[fastest], fastest))
    ax.set_xlabel("Metro city (closed tickets)")
    ax.set_ylabel("Mean resolution time (hours)")
    fig.tight_layout()
    return fig


def chart_resolution_hist(tickets):
    hours = tickets["resolution_hours"].dropna()
    summary = resolution_summary(tickets)
    shape = "right-skewed" if summary["skew"] > 0 else "left-skewed"
    relation = "above" if summary["mean"] > summary["median"] else "below"
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(hours, bins=HIST_BINS, color="tab:blue", edgecolor="white")
    ax.axvline(summary["median"], color="black", linestyle="--", label="median %.1f h" % summary["median"])
    ax.axvline(summary["mean"], color="tab:red", linestyle="-", label="mean %.1f h" % summary["mean"])
    ax.legend()
    ax.set_title("Resolution time is %s (skew %.2f): mean %.1f h is %s median %.1f h"
                 % (shape, summary["skew"], summary["mean"], relation, summary["median"]))
    ax.set_xlabel("Resolution time (hours, closed tickets)")
    ax.set_ylabel("Number of tickets")
    fig.tight_layout()
    return fig


def chart_corr_heatmap(features):
    corr = correlation_matrix(features)
    feature, r = strongest_churn_correlation(corr)
    labels = list(corr.columns)
    values = corr.to_numpy()
    fig, ax = plt.subplots(figsize=(9, 7))
    image = ax.imshow(values, cmap="coolwarm", vmin=-1, vmax=1)
    fig.colorbar(image, ax=ax, label="Pearson correlation (pairwise complete rows)")
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            value = values[i, j]
            text = "%.2f" % value if np.isfinite(value) else "n/a"
            color = "white" if np.isfinite(value) and abs(value) > 0.6 else "black"
            ax.text(j, i, text, ha="center", va="center", fontsize=7, color=color)
    ax.set_title("Strongest correlation with %s: %s (r = %.2f)" % (TARGET, feature, r))
    fig.tight_layout()
    return fig


def chart_findings(tickets, features):
    means = metro_city_means(tickets)
    summary = resolution_summary(tickets)
    feature, r = strongest_churn_correlation(correlation_matrix(features))
    rows = [("city_bar", "mean_resolution_hours", city, float(means[city])) for city in METRO_CITIES]
    rows.append(("city_bar", "slowest_city_mean_resolution_hours", means.idxmax(), float(means.max())))
    rows.append(("city_bar", "fastest_city_mean_resolution_hours", means.idxmin(), float(means.min())))
    for name in ["mean", "median", "skew"]:
        rows.append(("resolution_hist", "%s_resolution_hours" % name, "all_closed_tickets", summary[name]))
    rows.append(("corr_heatmap", "strongest_correlation_with_%s" % TARGET, feature, r))
    return rows


def main():
    rows = chart_findings(load_closed_tickets(), pd.read_csv(FEATURES_CSV))
    with open(CHART_FINDINGS_CSV, "w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["chart", "finding", "subject", "value"])
        writer.writerows(rows)
    print("wrote %s" % CHART_FINDINGS_CSV.name)


if __name__ == "__main__":
    main()
