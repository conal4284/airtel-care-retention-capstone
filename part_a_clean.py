"""Part A, Tasks 3, 5 and 6: audit the raw subscribers, clean subscribers, tickets and monthly usage,
and measure what the monthly-charge imputation choice costs.

Run from the repository root: python part_a_clean.py
Writes outputs/audit_report.csv, data/clean/{subscribers,tickets,monthly_usage}.csv,
outputs/rejected_rows.csv, outputs/clean_log.json and outputs/imputation_experiment.csv.
"""
import hashlib
import json
import os
import random

import pandas as pd

from mock_api import MockTicketAPI
from part_a_ingest import dedupe_tickets, fetch_all

RAW_SUBSCRIBERS = "data/raw_subscribers.csv"
PLANS = "data/plans.csv"
RAW_USAGE = "data/monthly_usage.csv"
CLEAN_DIR = "data/clean"
CLEAN_SUBSCRIBERS = "data/clean/subscribers.csv"
CLEAN_TICKETS = "data/clean/tickets.csv"
CLEAN_USAGE = "data/clean/monthly_usage.csv"
AUDIT_REPORT = "outputs/audit_report.csv"
REJECTED_ROWS = "outputs/rejected_rows.csv"
CLEAN_LOG = "outputs/clean_log.json"
IMPUTATION_EXPERIMENT = "outputs/imputation_experiment.csv"

MISSING_VALUES = ["", "NA", "null", "None"]
KEEP_EMPTY_COLUMN = "cancellation_reason"
TENURE_MIN, TENURE_MAX = 1, 72
NUMERIC_COLUMNS = ["tenure_months", "monthly_charges_inr", "total_billed_inr", "support_calls_30d",
                   "retention_offer_declined", "churned"]
INT_COLUMNS = ["tenure_months", "support_calls_30d", "retention_offer_declined", "churned"]
OUTPUT_COLUMNS = ["subscriber_id", "name", "phone", "city", "plan_id", "contract", "tenure_months",
                  "monthly_charges_inr", "support_calls_30d", "autopay", "signup_date", "cancellation_reason",
                  "retention_offer_declined", "churned", "tenure_months_imputed", "monthly_charges_inr_imputed",
                  "support_calls_30d_imputed", "billing_mismatch", "signup_date_invalid"]
REJECTED_COLUMNS = ["entity", "record_id", "reason"]
EXPERIMENT_SEED = 7
EXPERIMENT_SAMPLE_SIZE = 200


def read_as_text(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def valid_plan_ids():
    return set(read_as_text(PLANS)["plan_id"])


def sha256_of(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


# ---------- audit (raw values, nothing normalised) ----------

def raw_missing(series):
    return series.str.strip().isin(MISSING_VALUES)


def raw_number(series):
    return pd.to_numeric(series.str.strip(), errors="coerce")


def audit(raw, plan_ids):
    """Return the 14 (check, value) pairs in the order the brief lists them."""
    without_exact = raw.drop_duplicates(keep="first")
    tenure = raw_number(raw["tenure_months"])
    charges = raw_number(raw["monthly_charges_inr"])
    total = raw_number(raw["total_billed_inr"])
    tenure_in_range = tenure.between(TENURE_MIN, TENURE_MAX)
    plan_missing = raw_missing(raw["plan_id"])
    billing_checked = tenure_in_range & (charges > 0) & total.notna()
    checks = [
        ("rows", len(raw)),
        ("exact_duplicate_rows", raw.duplicated(keep="first").sum()),
        ("key_duplicate_rows_after_exact", without_exact["subscriber_id"].duplicated(keep="first").sum()),
        ("missing_tenure_months", raw_missing(raw["tenure_months"]).sum()),
        ("missing_monthly_charges_inr", raw_missing(raw["monthly_charges_inr"]).sum()),
        ("missing_support_calls_30d", raw_missing(raw["support_calls_30d"]).sum()),
        ("missing_plan_id", plan_missing.sum()),
        ("contract_distinct_raw", raw["contract"].nunique()),
        ("city_distinct_raw", raw["city"].nunique()),
        ("tenure_out_of_range", (tenure.notna() & ~tenure_in_range).sum()),
        ("monthly_charges_not_positive", (charges <= 0).sum()),
        ("billing_total_mismatch", (billing_checked & total.ne(tenure * charges)).sum()),
        ("unparseable_signup_date", pd.to_datetime(raw["signup_date"], errors="coerce").isna().sum()),
        ("unknown_plan_id", (~plan_missing & ~raw["plan_id"].str.strip().isin(plan_ids)).sum()),
    ]
    return pd.DataFrame([(name, int(value)) for name, value in checks], columns=["check", "value"])


# ---------- subscriber cleaning, one function per rule, each on a copy ----------

def tidy_whitespace(df):
    df = df.copy()
    for col in df.columns:
        df[col] = df[col].str.strip().str.replace(r"\s+", " ", regex=True)
    return df


def mark_missing(df):
    df = df.copy()
    for col in df.columns:
        if col != KEEP_EMPTY_COLUMN:
            df[col] = df[col].mask(df[col].isin(MISSING_VALUES))
    return df


def standardise_fields(df):
    df = df.copy()
    df["name"] = df["name"].str.title()
    df["phone"] = df["phone"].str.replace(r"\D", "", regex=True).str[-10:]
    df["contract"] = df["contract"].str.lower().str.replace(" ", "-").replace("mnth-to-month", "month-to-month")
    df["city"] = df["city"].str.title()
    return df


def drop_duplicates(df):
    """Drop exact duplicates, then keep the latest last_updated per subscriber_id (later file row on a tie).

    The index still holds each row's position in the raw file. Returns (df, exact_dropped, stale_dropped).
    """
    df = df.copy()
    without_exact = df.drop_duplicates(keep="first")
    ordered = without_exact.assign(_updated=pd.to_datetime(without_exact["last_updated"], errors="coerce"),
                                   _file_row=without_exact.index)
    ordered = ordered.sort_values(["_updated", "_file_row"], na_position="first", kind="stable")
    latest = ordered.drop_duplicates("subscriber_id", keep="last").sort_values("_file_row")
    latest = latest.drop(columns=["_updated", "_file_row"])
    return latest, len(df) - len(without_exact), len(without_exact) - len(latest)


def reject_bad_plans(df, plan_ids):
    """Returns (kept rows, rejected-row records)."""
    missing = df["plan_id"].isna()
    unknown = ~missing & ~df["plan_id"].isin(plan_ids)
    rejected = [{"entity": "subscriber", "record_id": sid, "reason": "missing_plan_id"}
                for sid in df.loc[missing, "subscriber_id"]]
    rejected += [{"entity": "subscriber", "record_id": sid, "reason": "unknown_plan_id"}
                 for sid in df.loc[unknown, "subscriber_id"]]
    return df[~(missing | unknown)].copy(), rejected


def convert_numeric(df):
    df = df.copy()
    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["tenure_months"] = df["tenure_months"].where(df["tenure_months"].between(TENURE_MIN, TENURE_MAX))
    df["monthly_charges_inr"] = df["monthly_charges_inr"].where(df["monthly_charges_inr"] > 0)
    return df


def impute(df):
    df = df.copy()
    for col in ["tenure_months", "support_calls_30d"]:
        df[col + "_imputed"] = df[col].isna()
        df[col] = df[col].fillna(df[col].median())
    df["monthly_charges_inr_imputed"] = df["monthly_charges_inr"].isna()
    plan_median = df.groupby("plan_id")["monthly_charges_inr"].transform("median")
    df["monthly_charges_inr"] = df["monthly_charges_inr"].fillna(plan_median)
    return df


def parse_signup_date(df):
    df = df.copy()
    parsed = pd.to_datetime(df["signup_date"], errors="coerce")
    df["signup_date_invalid"] = parsed.isna()
    df["signup_date"] = parsed.dt.strftime("%Y-%m-%d").fillna("")
    return df


def flag_billing_mismatch(df):
    df = df.copy()
    checked = ~df["tenure_months_imputed"] & ~df["monthly_charges_inr_imputed"] & df["total_billed_inr"].notna()
    expected_total = df["tenure_months"] * df["monthly_charges_inr"]
    df["billing_mismatch"] = checked & df["total_billed_inr"].ne(expected_total)
    return df


def finalise(df):
    df = df.sort_values("subscriber_id").reset_index(drop=True)
    for col in INT_COLUMNS:
        df[col] = df[col].astype(int)
    return df[OUTPUT_COLUMNS].copy()


def clean_subscribers(raw, plan_ids):
    """Apply the cleaning rules in the brief's order. Returns (clean table, rejected records, counts)."""
    df = standardise_fields(mark_missing(tidy_whitespace(raw)))
    df, exact_dropped, stale_dropped = drop_duplicates(df)
    df, rejected = reject_bad_plans(df, plan_ids)
    df = flag_billing_mismatch(parse_signup_date(impute(convert_numeric(df))))
    clean = finalise(df)
    counts = {
        "exact_duplicates_dropped": exact_dropped,
        "stale_key_duplicates_dropped": stale_dropped,
        "rejected_subscribers": len(rejected),
        "imputed_tenure_months": int(clean["tenure_months_imputed"].sum()),
        "imputed_monthly_charges_inr": int(clean["monthly_charges_inr_imputed"].sum()),
        "imputed_support_calls_30d": int(clean["support_calls_30d_imputed"].sum()),
        "billing_mismatch_flagged": int(clean["billing_mismatch"].sum()),
        "signup_date_invalid_flagged": int(clean["signup_date_invalid"].sum()),
    }
    return clean, rejected, counts


# ---------- tickets and monthly usage ----------

def clean_tickets(subscriber_ids):
    """Fetch through Part A ingestion (fresh API, no real sleeping) and drop tickets of unknown subscribers."""
    rows, _ = fetch_all(MockTicketAPI(), sleep=lambda s: None)
    tickets = pd.DataFrame(dedupe_tickets(rows))
    orphan = ~tickets["subscriber_id"].isin(subscriber_ids)
    rejected = [{"entity": "ticket", "record_id": tid, "reason": "orphan_subscriber"}
                for tid in tickets.loc[orphan, "ticket_id"]]
    kept = tickets[~orphan].copy()
    kept["created_at"] = pd.to_datetime(kept["created_at"], format="ISO8601")
    return kept.sort_values("ticket_id").reset_index(drop=True), rejected


def clean_usage(subscriber_ids):
    usage = read_as_text(RAW_USAGE)
    orphan = ~usage["subscriber_id"].isin(subscriber_ids)
    rejected = [{"entity": "monthly_usage", "record_id": "%s|%s" % (sid, month), "reason": "orphan_subscriber"}
                for sid, month in zip(usage.loc[orphan, "subscriber_id"], usage.loc[orphan, "month"])]
    return usage[~orphan].reset_index(drop=True), rejected


def sorted_rejections(*groups):
    rows = []
    for group in groups:
        rows += sorted(group, key=lambda r: r["record_id"])
    return pd.DataFrame(rows, columns=REJECTED_COLUMNS)


def run_full_clean():
    """One complete, independent cleaning run from the raw inputs. Writes the three clean files."""
    subscribers, rejected_subscribers, counts = clean_subscribers(read_as_text(RAW_SUBSCRIBERS), valid_plan_ids())
    ids = set(subscribers["subscriber_id"])
    tickets, rejected_tickets = clean_tickets(ids)
    usage, rejected_usage = clean_usage(ids)
    os.makedirs(CLEAN_DIR, exist_ok=True)
    subscribers.to_csv(CLEAN_SUBSCRIBERS, index=False)
    tickets.to_csv(CLEAN_TICKETS, index=False)
    usage.to_csv(CLEAN_USAGE, index=False)
    counts.update({
        "subscribers_out": len(subscribers),
        "tickets_out": len(tickets),
        "usage_rows_out": len(usage),
        "rejected_tickets": len(rejected_tickets),
        "rejected_usage_rows": len(rejected_usage),
    })
    rejected = sorted_rejections(rejected_subscribers, rejected_tickets, rejected_usage)
    return subscribers, rejected, counts


# ---------- imputation experiment ----------

def imputation_experiment(subscribers):
    """MAE (INR) of three ways to fill 200 hidden charges, using rows whose raw charge was valid."""
    observed = subscribers[~subscribers["monthly_charges_inr_imputed"]].sort_values("subscriber_id")
    observed = observed.reset_index(drop=True)
    hidden = random.Random(EXPERIMENT_SEED).sample(range(len(observed)), EXPERIMENT_SAMPLE_SIZE)
    test = observed.loc[hidden]
    train = observed.drop(index=hidden)
    truth = test["monthly_charges_inr"]
    charges = train["monthly_charges_inr"]
    predictions = {
        "global_mean": charges.mean(),
        "global_median": charges.median(),
        "plan_median": test["plan_id"].map(train.groupby("plan_id")["monthly_charges_inr"].median()),
    }
    rows = [(name, round(float((truth - guess).abs().mean()), 2)) for name, guess in predictions.items()]
    return pd.DataFrame(rows, columns=["strategy", "mae_inr"])


def main():
    os.makedirs("outputs", exist_ok=True)
    audit_report = audit(read_as_text(RAW_SUBSCRIBERS), valid_plan_ids())
    audit_report.to_csv(AUDIT_REPORT, index=False)

    run_full_clean()
    sha256_run1 = sha256_of(CLEAN_SUBSCRIBERS)
    subscribers, rejected, counts = run_full_clean()
    sha256_run2 = sha256_of(CLEAN_SUBSCRIBERS)

    rejected.to_csv(REJECTED_ROWS, index=False)
    log = dict(counts, sha256_run1=sha256_run1, sha256_run2=sha256_run2)
    with open(CLEAN_LOG, "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2)
        f.write("\n")
    experiment = imputation_experiment(subscribers)
    experiment.to_csv(IMPUTATION_EXPERIMENT, index=False)

    print(audit_report.to_string(index=False))
    for key, value in log.items():
        print(key, value)
    print(experiment.to_string(index=False))


if __name__ == "__main__":
    main()
