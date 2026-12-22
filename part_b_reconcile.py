"""Part B reconciliation: SQLite vs pandas / DuckDB, q01 unpaged count, engine timing.

Numeric columns are compared with np.isclose(a, b, atol=0.01 + 1e-9, rtol=0), not a
literal 0.01: SQLite's ROUND rounds an exact half away from zero while pandas rounds it
to the even digit, so the engines can differ by exactly 0.01 on a half (q08 S1861:
SQLite -15.63 vs pandas -15.62, |diff| = 0.010000000000001563 in floating point).

Run after build_db.py and run_queries.py:  python part_b_reconcile.py
"""
import hashlib
import re
import shutil
import sqlite3
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DB_PATH = ROOT / "data" / "care.db"
QUERIES_PATH = ROOT / "queries.sql"
OUTPUTS = ROOT / "outputs"
Q09_PATH = OUTPUTS / "sql_q09_features.csv"
FEATURES_PATH = OUTPUTS / "subscriber_features.csv"
RECON_PATH = OUTPUTS / "sql_pandas_reconciliation.csv"
TIMING_PATH = OUTPUTS / "engine_comparison.csv"
Q01_UNPAGED_PATH = OUTPUTS / "q01_unpaged_rows.txt"

TABLES = ["plans", "subscribers", "agents", "tickets", "monthly_usage"]
ATOL = 0.01 + 1e-9
OCTOBER = "2026-10"
REPEATS = 5
PAGINATION = re.compile(r"\s+LIMIT\s+\d+\s+OFFSET\s+\d+\s*;?\s*$", re.IGNORECASE)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def copy_features():
    shutil.copyfile(Q09_PATH, FEATURES_PATH)
    if sha256(Q09_PATH) != sha256(FEATURES_PATH):
        raise RuntimeError("subscriber_features.csv is not a byte copy of sql_q09_features.csv")


def load_queries():
    text = QUERIES_PATH.read_text(encoding="utf-8")
    parts = re.split(r"^-- name: (\w+)\s*$", text, flags=re.M)
    return {name: sql.strip().rstrip(";") for name, sql in zip(parts[1::2], parts[2::2])}


def connect():
    con = sqlite3.connect(DB_PATH.as_uri() + "?mode=ro", uri=True)
    con.execute("PRAGMA foreign_keys = ON")
    if con.execute("PRAGMA foreign_keys").fetchone()[0] != 1:
        con.close()
        raise RuntimeError("SQLite foreign-key enforcement could not be enabled")
    return con


def q01_unpaged_count(con, q01_sql):
    unpaged, n = PAGINATION.subn("", q01_sql)
    if n != 1:
        raise ValueError("q01_filter: expected exactly one trailing LIMIT ... OFFSET ... clause")
    return con.execute("SELECT COUNT(*) FROM (%s)" % unpaged).fetchone()[0]


# ---------------------------------------------------------------- pandas equivalents

def pandas_q02(t):
    df = t["subscribers"].merge(t["plans"], on="plan_id", how="inner")
    out = df.groupby("plan_id").agg(
        subscribers=("subscriber_id", "size"),
        avg_charges_inr=("monthly_charges_inr", "mean"),
        churned=("churned", "sum"),
    ).reset_index()
    out["avg_charges_inr"] = out["avg_charges_inr"].round(2)
    out["churn_rate_pct"] = (100.0 * out["churned"] / out["subscribers"]).round(2)
    return out.sort_values("plan_id")[["plan_id", "subscribers", "avg_charges_inr", "churn_rate_pct"]]


def pandas_q03(t):
    df = t["plans"].merge(t["subscribers"], on="plan_id", how="left")
    out = df.groupby(["plan_id", "plan_name"])["subscriber_id"].count().reset_index(name="subscribers")
    return out.sort_values("plan_id")[["plan_id", "plan_name", "subscribers"]]


def pandas_q05(t):
    tickets = t["tickets"]
    billing = set(tickets.loc[tickets["category"] == "billing", "subscriber_id"])
    router = set(tickets.loc[tickets["category"] == "router", "subscriber_id"])
    return pd.DataFrame([{
        "n_union_all": len(billing) + len(router),
        "n_union": len(billing | router),
        "n_intersect": len(billing & router),
        "n_billing_only": len(billing - router),
    }])


def pandas_q07(t):
    df = t["subscribers"][["city", "subscriber_id", "monthly_charges_inr"]]
    df = df.sort_values(["city", "monthly_charges_inr", "subscriber_id"],
                        ascending=[True, False, True]).copy()
    by_city = df.groupby("city")
    df["row_num"] = by_city.cumcount() + 1
    df["rnk"] = by_city["monthly_charges_inr"].rank(method="min", ascending=False).astype("int64")
    df["dense_rnk"] = by_city["monthly_charges_inr"].rank(method="dense", ascending=False).astype("int64")
    df["city_avg_charges_inr"] = by_city["monthly_charges_inr"].transform("mean")
    out = df[df["row_num"] <= 3].sort_values(["city", "row_num"])
    return out[["city", "subscriber_id", "monthly_charges_inr", "row_num", "rnk", "dense_rnk",
                "city_avg_charges_inr"]]


def pandas_q08(t):
    df = t["monthly_usage"].sort_values(["subscriber_id", "month"]).copy()
    by_sub = df.groupby("subscriber_id")["data_gb"]
    df["usage_sep_gb"] = by_sub.shift(1)
    df["avg_3m"] = by_sub.rolling(3, min_periods=1).mean().reset_index(level=0, drop=True)
    out = df[df["month"] == OCTOBER].rename(columns={"data_gb": "usage_oct_gb"})
    out["usage_change_pct"] = (100.0 * (out["usage_oct_gb"] - out["usage_sep_gb"])
                               / out["usage_sep_gb"]).round(2)
    out["usage_3m_avg_gb"] = out["avg_3m"].round(2)
    return out.sort_values("subscriber_id")[
        ["subscriber_id", "usage_oct_gb", "usage_sep_gb", "usage_change_pct", "usage_3m_avg_gb"]]


PANDAS = {
    "q02_plan_summary": pandas_q02,
    "q03_plan_leftjoin": pandas_q03,
    "q05_set_operations": pandas_q05,
    "q07_top_per_city": pandas_q07,
    "q08_usage_trend": pandas_q08,
}

# (query, engine) pairs written to sql_pandas_reconciliation.csv, in this order
RECONCILE = [
    ("q02_plan_summary", "pandas"),
    ("q03_plan_leftjoin", "pandas"),
    ("q05_set_operations", "pandas"),
    ("q07_top_per_city", "pandas"),
    ("q07_top_per_city", "duckdb"),
    ("q08_usage_trend", "pandas"),
]
TIMED = ["q07_top_per_city", "q08_usage_trend"]


def duckdb_connection(t):
    con = duckdb.connect(":memory:")
    for name, df in t.items():
        con.register(name, df)
    return con


# ---------------------------------------------------------------- comparison

def compare(query, engine, sql_df, other_df, max_messages=5):
    """Row-by-row comparison in result order. Returns (match, messages, n_within_tolerance)."""
    label = "%s [%s]" % (query, engine)
    if list(sql_df.columns) != list(other_df.columns):
        return False, ["%s: columns %s != %s" % (label, list(sql_df.columns),
                                                  list(other_df.columns))], 0
    if len(sql_df) != len(other_df):
        return False, ["%s: rows %d != %d" % (label, len(sql_df), len(other_df))], 0
    sql_df = sql_df.reset_index(drop=True)
    other_df = other_df.reset_index(drop=True)
    messages, near = [], 0
    for col in sql_df.columns:
        a, b = sql_df[col], other_df[col]
        a_null, b_null = a.isna().to_numpy(), b.isna().to_numpy()
        if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
            av, bv = a.to_numpy(dtype="float64"), b.to_numpy(dtype="float64")
            both = ~a_null & ~b_null
            equal = np.zeros(len(a), dtype=bool)
            equal[both] = np.isclose(av[both], bv[both], atol=ATOL, rtol=0)
            near += int(np.count_nonzero(equal & both & (av != bv)))
        else:
            equal = np.array([x == y for x, y in zip(a.astype(object), b.astype(object))], dtype=bool)
        equal = np.where(a_null | b_null, a_null & b_null, equal)
        for row in np.flatnonzero(~equal)[:max_messages - len(messages)]:
            messages.append("%s: row %d column %s: sqlite=%r %s=%r"
                            % (label, row, col, a.iloc[row], engine, b.iloc[row]))
        if np.count_nonzero(~equal) and len(messages) >= max_messages:
            break
    return not messages, messages, near


def best_time(fn):
    times = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return min(times)


def main():
    copy_features()
    print("subscriber_features.csv: byte copy of sql_q09_features.csv (sha256 %s)"
          % sha256(FEATURES_PATH))

    queries = load_queries()
    con = connect()
    tables = {name: pd.read_sql_query("SELECT * FROM %s" % name, con) for name in TABLES}
    duck = duckdb_connection(tables)

    def run_sqlite(name):
        return pd.read_sql_query(queries[name], con)

    def run_duckdb(name):
        return duck.sql(queries[name]).df()

    def run_pandas(name):
        return PANDAS[name](tables)

    engines = {"sqlite": run_sqlite, "pandas": run_pandas, "duckdb": run_duckdb}

    q01_rows = q01_unpaged_count(con, queries["q01_filter"])
    OUTPUTS.mkdir(exist_ok=True)
    Q01_UNPAGED_PATH.write_text("%d\n" % q01_rows, encoding="utf-8", newline="\n")
    print("q01_filter without LIMIT/OFFSET: %d rows -> %s" % (q01_rows, Q01_UNPAGED_PATH.name))

    records, failures = [], []
    for query, engine in RECONCILE:
        sql_df = run_sqlite(query)
        other_df = engines[engine](query)
        match, messages, near = compare(query, engine, sql_df, other_df)
        records.append({"query": query, "engine": engine, "rows_sql": len(sql_df),
                        "rows_other": len(other_df), "match": match})
        failures.extend(messages)
        print("%-20s %-6s rows %d/%d cols %d/%d match=%s (values differing within tolerance: %d)"
              % (query, engine, len(sql_df), len(other_df), sql_df.shape[1], other_df.shape[1],
                 match, near))
    OUTPUTS.mkdir(exist_ok=True)
    pd.DataFrame(records).to_csv(RECON_PATH, index=False)

    timings = []
    for query in TIMED:
        expected = run_sqlite(query)
        for engine in ["sqlite", "pandas", "duckdb"]:
            match, messages, _ = compare(query, engine, expected, engines[engine](query))
            if not match:
                failures.extend(messages)
            seconds = best_time(lambda: engines[engine](query))
            timings.append({"engine": engine, "query": query, "seconds": "%.6f" % seconds})
            print("timing %-20s %-6s %.6f s (best of %d)" % (query, engine, seconds, REPEATS))
    pd.DataFrame(timings).to_csv(TIMING_PATH, index=False)

    duck.close()
    con.close()
    if failures:
        raise SystemExit("Reconciliation failed:\n" + "\n".join(failures))
    print("All %d reconciliations match." % len(records))


if __name__ == "__main__":
    main()
