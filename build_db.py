"""Part B: build data/care.db from schema.sql and the clean files, then write outputs/db_counts.csv.
Usage:  python build_db.py"""
import csv
import math
import sqlite3
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"
DB_PATH = DATA / "care.db"
SCHEMA_PATH = ROOT / "schema.sql"

AUTOPAY_CODES = {"Yes": 1, "No": 0}
BOOKKEEPING_COLUMNS = [
    "tenure_months_imputed",
    "monthly_charges_inr_imputed",
    "support_calls_30d_imputed",
    "billing_mismatch",
    "signup_date_invalid",
]
COUNT_ORDER = ["plans", "subscribers", "agents", "tickets", "monthly_usage"]


def connect(path):
    con = sqlite3.connect(path)
    con.execute("PRAGMA foreign_keys = ON")
    if con.execute("PRAGMA foreign_keys").fetchone()[0] != 1:
        con.close()
        raise RuntimeError("SQLite foreign-key enforcement could not be enabled")
    return con


def to_text(value):
    if value == "":
        raise ValueError("empty value in a NOT NULL text column")
    return str(value)


def to_int(value):
    return int(str(value))


def to_flag(value):
    number = to_int(value)
    if number not in (0, 1):
        raise ValueError("expected 0 or 1, got %r" % value)
    return number


def to_real(value):
    number = float(str(value))
    if not math.isfinite(number):
        raise ValueError("non-finite number %r" % value)
    return number


def to_autopay(value):
    if value not in AUTOPAY_CODES:
        raise ValueError("unexpected autopay value %r" % value)
    return AUTOPAY_CODES[value]


def nullable(convert):
    def convert_or_none(value):
        return None if value == "" else convert(value)
    return convert_or_none


# Table name -> (source CSV, [(column, converter), ...]) in load order.
TABLES = {
    "plans": (DATA / "plans.csv", [
        ("plan_id", to_text),
        ("plan_name", to_text),
        ("line", to_text),
        ("monthly_price_inr", to_real),
        ("data_cap_gb", to_int),
    ]),
    "agents": (DATA / "agents.csv", [
        ("agent_id", to_text),
        ("agent_name", to_text),
        ("city", to_text),
        ("hours_before", to_real),
        ("hours_after", to_real),
    ]),
    "subscribers": (DATA / "clean" / "subscribers.csv", [
        ("subscriber_id", to_text),
        ("name", to_text),
        ("phone", to_text),
        ("city", to_text),
        ("plan_id", to_text),
        ("contract", to_text),
        ("tenure_months", to_int),
        ("monthly_charges_inr", to_real),
        ("support_calls_30d", to_int),
        ("autopay", to_autopay),
        ("signup_date", nullable(to_text)),
        ("cancellation_reason", nullable(to_text)),
        ("retention_offer_declined", to_flag),
        ("churned", to_flag),
    ]),
    "tickets": (DATA / "clean" / "tickets.csv", [
        ("ticket_id", to_text),
        ("subscriber_id", to_text),
        ("created_at", to_text),
        ("category", to_text),
        ("channel", to_text),
        ("priority", to_text),
        ("city", to_text),
        ("agent_id", to_text),
        ("resolution_hours", nullable(to_real)),
        ("text", to_text),
    ]),
    "monthly_usage": (DATA / "clean" / "monthly_usage.csv", [
        ("subscriber_id", to_text),
        ("month", to_text),
        ("data_gb", to_real),
    ]),
}


def read_rows(table):
    path, columns = TABLES[table]
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if table == "subscribers":
        df = df.drop(columns=BOOKKEEPING_COLUMNS)
    names = [name for name, _ in columns]
    if list(df.columns) != names:
        raise ValueError("%s: columns %s do not match %s" % (path.name, list(df.columns), names))
    rows = []
    for line_no, record in enumerate(df.itertuples(index=False, name=None), start=2):
        try:
            rows.append(tuple(convert(value) for (_, convert), value in zip(columns, record)))
        except ValueError as exc:
            raise ValueError("%s line %d: %s" % (path.name, line_no, exc)) from exc
    return names, rows


def create_database():
    if DB_PATH.exists():
        DB_PATH.unlink()
    con = connect(DB_PATH)
    con.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
    return con


def load(con):
    batches = [(table,) + read_rows(table) for table in TABLES]
    with con:
        for table, names, rows in batches:
            sql = "INSERT INTO %s (%s) VALUES (%s)" % (
                table, ", ".join(names), ", ".join("?" * len(names)))
            con.executemany(sql, rows)


def check_database(con):
    violations = con.execute("PRAGMA foreign_key_check").fetchall()
    if violations:
        raise RuntimeError("foreign_key_check found %d violations" % len(violations))
    integrity = con.execute("PRAGMA integrity_check").fetchall()
    if integrity != [("ok",)]:
        raise RuntimeError("integrity_check failed: %s" % integrity)


def write_counts(con):
    counts = [(t, con.execute("SELECT COUNT(*) FROM %s" % t).fetchone()[0]) for t in COUNT_ORDER]
    with open(OUTPUTS / "db_counts.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["table", "rows"])
        writer.writerows(counts)
    return counts


# ---------------------------------------------------------------------------
# Constraint tests: each insert is rolled back, so the loaded data is unchanged.
# ---------------------------------------------------------------------------

TEST_SUBSCRIBER_IDS = ["S9001", "S9002", "S9003", "S9004", "S9005"]
TEST_TICKET_ID = "T9001"


def count_rows(con):
    return {t: con.execute("SELECT COUNT(*) FROM %s" % t).fetchone()[0] for t in COUNT_ORDER}


def insert_row(con, table, row):
    columns = list(row)
    sql = "INSERT INTO %s (%s) VALUES (%s)" % (
        table, ", ".join(columns), ", ".join("?" * len(columns)))
    con.execute(sql, [row[c] for c in columns])


def unused_phones(con, n):
    taken = {phone for (phone,) in con.execute("SELECT phone FROM subscribers")}
    phones, candidate = [], 9000000000
    while len(phones) < n:
        candidate += 1
        if str(candidate) not in taken:
            phones.append(str(candidate))
    return phones


def test_subscriber(subscriber_id, phone, plan_id):
    return {
        "subscriber_id": subscriber_id,
        "name": "Constraint Test",
        "phone": phone,
        "city": "Delhi",
        "plan_id": plan_id,
        "contract": "month-to-month",
        "tenure_months": 12,
        "monthly_charges_inr": 299.0,
        "support_calls_30d": 0,
        "autopay": 1,
        "signup_date": "2026-01-01",
        "cancellation_reason": None,
        "retention_offer_declined": 0,
        "churned": 0,
        "country": "India",
    }


def run_constraint_tests(con):
    for sid in TEST_SUBSCRIBER_IDS:
        if con.execute("SELECT 1 FROM subscribers WHERE subscriber_id = ?", (sid,)).fetchone():
            raise RuntimeError("test subscriber_id %s already exists" % sid)
    if con.execute("SELECT 1 FROM tickets WHERE ticket_id = ?", (TEST_TICKET_ID,)).fetchone():
        raise RuntimeError("test ticket_id %s already exists" % TEST_TICKET_ID)

    before = count_rows(con)
    plan_id = con.execute("SELECT plan_id FROM plans ORDER BY plan_id LIMIT 1").fetchone()[0]
    agent_id = con.execute("SELECT agent_id FROM agents ORDER BY agent_id LIMIT 1").fetchone()[0]
    s0001_phone = con.execute(
        "SELECT phone FROM subscribers WHERE subscriber_id = 'S0001'").fetchone()[0]
    phone_a, phone_b, phone_c, phone_d = unused_phones(con, 4)

    not_null_row = test_subscriber("S9003", phone_c, plan_id)
    not_null_row["name"] = None
    ticket_row = {
        "ticket_id": TEST_TICKET_ID,
        "subscriber_id": "S9999",
        "created_at": "2026-10-01 09:00:00",
        "category": "billing",
        "channel": "call",
        "priority": "High",
        "city": "Delhi",
        "agent_id": agent_id,
        "resolution_hours": 1.0,
        "text": "Constraint test ticket.",
    }
    expected_failures = [
        ("fk_unknown_plan", "subscribers", test_subscriber("S9001", phone_a, "P99")),
        ("pk_duplicate", "subscribers", test_subscriber("S0001", phone_b, plan_id)),
        ("unique_phone", "subscribers", test_subscriber("S9002", s0001_phone, plan_id)),
        ("not_null_name", "subscribers", not_null_row),
        ("fk_unknown_subscriber", "tickets", ticket_row),
    ]

    results = []
    for test, table, row in expected_failures:
        try:
            insert_row(con, table, row)
            results.append((test, False, ""))
        except sqlite3.IntegrityError as exc:
            results.append((test, True, str(exc)))
        finally:
            con.rollback()

    defaults_row = test_subscriber("S9004", phone_d, plan_id)
    del defaults_row["country"], defaults_row["support_calls_30d"]
    try:
        insert_row(con, "subscribers", defaults_row)
        country, calls = con.execute(
            "SELECT country, support_calls_30d FROM subscribers WHERE subscriber_id = 'S9004'"
        ).fetchone()
    finally:
        con.rollback()
    results.append(("defaults", False, "country=%s;support_calls_30d=%s" % (country, calls)))

    after = count_rows(con)
    if after != before:
        raise RuntimeError("constraint tests changed row counts: %s -> %s" % (before, after))
    leftover = con.execute(
        "SELECT COUNT(*) FROM subscribers WHERE subscriber_id LIKE 'S9%'").fetchone()[0]
    if leftover:
        raise RuntimeError("%d test subscribers remain after rollback" % leftover)
    check_database(con)

    with open(OUTPUTS / "constraint_tests.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["test", "raised", "message"])
        writer.writerows(results)
    return results


def main():
    DATA.mkdir(exist_ok=True)
    OUTPUTS.mkdir(exist_ok=True)
    con = create_database()
    try:
        load(con)
        check_database(con)
        counts = write_counts(con)
        results = run_constraint_tests(con)
        if count_rows(con) != dict(counts):
            raise RuntimeError("row counts differ from outputs/db_counts.csv")
    finally:
        con.close()
    for table, rows in counts:
        print(table, rows)
    for test, raised, message in results:
        print(test, raised, message)


if __name__ == "__main__":
    main()
