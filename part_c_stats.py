"""Part C: statistical evidence on Part A's clean tickets.

Run from the project root:  python part_c_stats.py

Task 1 writes outputs/descriptives.csv and outputs/outliers.csv.
Task 2 writes outputs/sampling.csv and outputs/clt.json.
Task 3 writes outputs/hypothesis_tests.csv.
Task 4 writes outputs/confidence_intervals.csv and outputs/error_rates.csv.
"""

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent
TICKETS_CSV = ROOT / "data" / "clean" / "tickets.csv"
AGENTS_CSV = ROOT / "data" / "agents.csv"
OUTPUTS = ROOT / "outputs"
DESCRIPTIVES_CSV = OUTPUTS / "descriptives.csv"
OUTLIERS_CSV = OUTPUTS / "outliers.csv"
SAMPLING_CSV = OUTPUTS / "sampling.csv"
CLT_JSON = OUTPUTS / "clt.json"
HYPOTHESIS_CSV = OUTPUTS / "hypothesis_tests.csv"
CONFIDENCE_INTERVALS_CSV = OUTPUTS / "confidence_intervals.csv"
ERROR_RATES_CSV = OUTPUTS / "error_rates.csv"

REQUIRED_TICKET_COLUMNS = ["ticket_id", "city", "created_at", "resolution_hours", "channel"]
IQR_MULTIPLIERS = [1.0, 1.5, 3.0]
Z_THRESHOLD = 3.0

SAMPLE_SIZE = 400
SAMPLE_RANDOM_STATE = 7
CLT_SEED = 42
CLT_N_SAMPLES = 500
CLT_SAMPLE_SIZE = 50

ALPHA = 0.05
T1_NULL_MEAN = 24.0
METRO_CITIES = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]
CREATED_AT_FORMAT = "%Y-%m-%d %H:%M:%S"

T_QUANTILE_95_TWO_SIDED = 0.975
ERROR_RATE_SEED = 11
ERROR_RATE_N_STUDIES = 2000
ERROR_RATE_SCENARIOS = [(24, 40), (28, 40), (24, 160), (28, 160)]


def load_closed_tickets(path=TICKETS_CSV):
    """Closed tickets (non-empty resolution_hours), all columns, in file row order."""
    tickets = pd.read_csv(path)
    missing = [c for c in REQUIRED_TICKET_COLUMNS if c not in tickets.columns]
    if missing:
        raise ValueError("%s is missing required columns: %s" % (path.name, missing))

    closed = tickets[tickets["resolution_hours"].notna()].copy()
    # errors="raise": a malformed value stops the run instead of silently becoming NULL.
    closed["resolution_hours"] = pd.to_numeric(closed["resolution_hours"], errors="raise").astype(float)
    if not np.isfinite(closed["resolution_hours"]).all():
        raise ValueError("resolution_hours contains non-finite values")
    return closed


def descriptives(closed_tickets):
    hours = closed_tickets["resolution_hours"]
    return [
        ("n", int(hours.size)),
        ("mean", float(hours.mean())),
        ("median", float(hours.median())),
        ("std_sample", float(hours.std(ddof=1))),
        ("std_population", float(hours.std(ddof=0))),
        ("skew", float(hours.skew())),
        ("q1", float(hours.quantile(0.25))),
        ("q3", float(hours.quantile(0.75))),
    ]


def outliers(closed_tickets):
    hours = closed_tickets["resolution_hours"]
    q1, q3 = hours.quantile(0.25), hours.quantile(0.75)
    iqr = q3 - q1
    rows = []
    for k in IQR_MULTIPLIERS:
        lower, upper = q1 - k * iqr, q3 + k * iqr
        n_below = int((hours < lower).sum())
        if n_below:
            raise ValueError("IQR k=%s: %d values fall below the lower fence %s; "
                             "the upper-fence-only rule does not apply" % (k, n_below, lower))
        rows.append(("iqr", k, int((hours > upper).sum())))

    z = (hours - hours.mean()) / hours.std(ddof=0)
    rows.append(("zscore", Z_THRESHOLD, int((z.abs() > Z_THRESHOLD).sum())))
    return rows


def city_tvd(sample, population):
    """Total variation distance between city shares; a city absent from either side has share 0."""
    sample_share = sample["city"].value_counts(normalize=True)
    population_share = population["city"].value_counts(normalize=True)
    return float(population_share.sub(sample_share, fill_value=0).abs().sum() / 2)


def sampling(closed_tickets):
    df = closed_tickets
    samples = [
        ("srs", df.sample(SAMPLE_SIZE, random_state=SAMPLE_RANDOM_STATE)),
        ("stratified", df.groupby("city", group_keys=False)
                         .sample(frac=SAMPLE_SIZE / len(df), random_state=SAMPLE_RANDOM_STATE)),
        ("convenience", df.sort_values(["city", "ticket_id"]).head(SAMPLE_SIZE)),
    ]
    population_mean = df["resolution_hours"].mean()
    return [
        (method, int(len(s)),
         float(abs(s["resolution_hours"].mean() - population_mean)),
         city_tvd(s, df))
        for method, s in samples
    ]


def clt(closed_tickets):
    values = closed_tickets["resolution_hours"].to_numpy()
    rng = np.random.default_rng(CLT_SEED)
    means = pd.Series([rng.choice(values, size=CLT_SAMPLE_SIZE, replace=True).mean()
                       for _ in range(CLT_N_SAMPLES)])
    empirical_sd = float(means.std(ddof=1))
    theoretical_se = float(np.std(values, ddof=0) / np.sqrt(CLT_SAMPLE_SIZE))
    return {
        "empirical_sd_of_means": empirical_sd,
        "theoretical_se": theoretical_se,
        "ratio": empirical_sd / theoretical_se,
        "skew_of_means": float(means.skew()),
        "skew_of_population": float(closed_tickets["resolution_hours"].skew()),
    }


def load_agents(path=AGENTS_CSV):
    agents = pd.read_csv(path)
    missing = [c for c in ["agent_id", "hours_before", "hours_after"] if c not in agents.columns]
    if missing:
        raise ValueError("%s is missing required columns: %s" % (path.name, missing))
    for col in ["hours_before", "hours_after"]:
        agents[col] = pd.to_numeric(agents[col], errors="raise").astype(float)
        if not np.isfinite(agents[col]).all():
            raise ValueError("%s contains missing or non-finite values" % col)
    return agents


def decision(p_value):
    return "reject_H0" if p_value < ALPHA else "fail_to_reject_H0"


def two_sided_t_p_value(t_stat, df):
    return float(2 * stats.t.sf(abs(t_stat), df))


def one_sample_t(values, null_mean):
    n = values.size
    t_stat = (values.mean() - null_mean) / (values.std(ddof=1) / np.sqrt(n))
    return float(t_stat), n - 1


def hypothesis_tests(closed_tickets, agents):
    rows = []

    hours = closed_tickets["resolution_hours"].to_numpy()
    t1, df1 = one_sample_t(hours, T1_NULL_MEAN)
    rows.append(("T1", "one-sample t: mean resolution_hours = 24 h, two-sided (closed tickets)", t1, df1))

    created = pd.to_datetime(closed_tickets["created_at"], format=CREATED_AT_FORMAT)
    n_missing_dates = int(created.isna().sum())
    if n_missing_dates:
        raise ValueError("created_at is missing for %d closed tickets; "
                         "cannot classify weekday/weekend for T2" % n_missing_dates)
    is_weekday = (created.dt.day_of_week < 5).to_numpy()
    weekday, weekend = hours[is_weekday], hours[~is_weekday]
    n1, n2 = weekday.size, weekend.size
    se = np.sqrt(weekday.var(ddof=1) / n1 + weekend.var(ddof=1) / n2)
    t2 = float((weekday.mean() - weekend.mean()) / se)
    rows.append(("T2", "two-sample t (Welch SE, df n1+n2-2): weekday vs weekend mean resolution_hours "
                       "(closed tickets, Monday-Friday by created_at)", t2, n1 + n2 - 2))

    diff = (agents["hours_before"] - agents["hours_after"]).to_numpy()
    t3, df3 = one_sample_t(diff, 0.0)
    rows.append(("T3", "paired t: agent hours_before - hours_after, mean difference = 0 (30 agents)", t3, df3))

    results = [(test_id, desc, stat, df, two_sided_t_p_value(stat, df)) for test_id, desc, stat, df in rows]

    metro = closed_tickets[closed_tickets["city"].isin(METRO_CITIES)]
    groups = [metro.loc[metro["city"] == city, "resolution_hours"].to_numpy() for city in METRO_CITIES]
    if any(g.size == 0 for g in groups):
        raise ValueError("a metro city has no closed tickets")
    anova = stats.f_oneway(*groups)
    results.append(("T4", "one-way ANOVA: equal mean resolution_hours in Bengaluru, Delhi, Hyderabad, Mumbai "
                          "(closed tickets; df = between groups)",
                    float(anova.statistic), len(groups) - 1, float(anova.pvalue)))

    table = pd.crosstab(metro["city"], metro["channel"]).reindex(METRO_CITIES)
    chi2 = stats.chi2_contingency(table.to_numpy())
    results.append(("T5", "chi-square independence: city x channel, 4 metro cities (closed tickets)",
                    float(chi2.statistic), int(chi2.dof), float(chi2.pvalue)))

    return [(test_id, desc, stat, int(df), p, decision(p)) for test_id, desc, stat, df, p in results]


def confidence_intervals(closed_tickets):
    rows = []
    for city in METRO_CITIES:
        hours = closed_tickets.loc[closed_tickets["city"] == city, "resolution_hours"].to_numpy()
        n = hours.size
        if n < 2:
            raise ValueError("%s has %d closed tickets; at least 2 are needed for an interval" % (city, n))
        mean = hours.mean()
        half_width = stats.t.ppf(T_QUANTILE_95_TWO_SIDED, n - 1) * hours.std(ddof=1) / np.sqrt(n)
        rows.append((city, int(n), float(mean), float(mean - half_width), float(mean + half_width)))
    return rows


def error_rates(closed_tickets):
    """Share of simulated studies rejecting H0 mean = 24 for each (true_mean, sample_size) scenario."""
    values = closed_tickets["resolution_hours"].to_numpy()
    rows = []
    for true_mean, sample_size in ERROR_RATE_SCENARIOS:
        population = values - values.mean() + true_mean
        critical = stats.t.ppf(T_QUANTILE_95_TWO_SIDED, sample_size - 1)
        rng = np.random.default_rng(ERROR_RATE_SEED)
        rejections = 0
        for _ in range(ERROR_RATE_N_STUDIES):
            sample = rng.choice(population, size=sample_size, replace=True)
            t_stat, _df = one_sample_t(sample, T1_NULL_MEAN)
            if abs(t_stat) > critical:
                rejections += 1
        rows.append((true_mean, sample_size, rejections / ERROR_RATE_N_STUDIES))
    return rows


def write_csv(path, header, rows):
    path.parent.mkdir(exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def write_json(path, data):
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def main():
    closed = load_closed_tickets()
    print("closed tickets: %d" % len(closed))

    write_csv(DESCRIPTIVES_CSV, ["metric", "value"], descriptives(closed))
    write_csv(OUTLIERS_CSV, ["method", "parameter", "count"], outliers(closed))
    print("wrote %s, %s" % (DESCRIPTIVES_CSV.name, OUTLIERS_CSV.name))

    write_csv(SAMPLING_CSV, ["method", "n", "mean_error", "city_tvd"], sampling(closed))
    write_json(CLT_JSON, clt(closed))
    print("wrote %s, %s" % (SAMPLING_CSV.name, CLT_JSON.name))

    write_csv(HYPOTHESIS_CSV, ["test_id", "description", "statistic", "df", "p_value", "decision"],
              hypothesis_tests(closed, load_agents()))
    print("wrote %s" % HYPOTHESIS_CSV.name)

    write_csv(CONFIDENCE_INTERVALS_CSV, ["city", "n", "mean", "ci_low", "ci_high"],
              confidence_intervals(closed))
    write_csv(ERROR_RATES_CSV, ["true_mean", "sample_size", "rejection_rate"], error_rates(closed))
    print("wrote %s, %s" % (CONFIDENCE_INTERVALS_CSV.name, ERROR_RATES_CSV.name))


if __name__ == "__main__":
    main()
