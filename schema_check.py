"""Part A, Task 4: validate subscriber records against the schema and count every violation.

Run from the repository root: python schema_check.py
Validates data/raw_subscribers.csv and, once part_a_clean.py has written it, data/clean/subscribers.csv.
Writes outputs/validation_report.csv (stage,field,rule,violations).
"""
import math
import os
from collections import Counter

import pandas as pd

RAW_PATH = "data/raw_subscribers.csv"
CLEAN_PATH = "data/clean/subscribers.csv"
REPORT_PATH = "outputs/validation_report.csv"
REPORT_COLUMNS = ["stage", "field", "rule", "violations"]
MISSING_VALUES = {"", "NA", "null", "None"}

SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},
    "plan_id": {"type": "str", "required": True, "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"]},
    "contract": {"type": "str", "required": True, "allowed": ["month-to-month", "one-year", "two-year"]},
    "tenure_months": {"type": "int", "required": True, "min": 1, "max": 72},
    "monthly_charges_inr": {"type": "float", "required": True, "min": 1, "max": 3000},
    "support_calls_30d": {"type": "int", "required": True, "min": 0, "max": 20},
    "autopay": {"type": "str", "required": True, "allowed": ["Yes", "No"]},
}


def safe_int(value):
    """int(value), or None when the value is not a whole number written as an integer."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def safe_float(value):
    """float(value), or None when the value cannot be read as a finite number."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def is_missing(value):
    return value is None or value in MISSING_VALUES


def convert(value, kind):
    """Return the value in the schema type, or None when it breaks the type rule."""
    if kind == "int":
        return safe_int(value)
    if kind == "float":
        return safe_float(value)
    return value if isinstance(value, str) else None


def validate_record(record, schema):
    """Return the (field, rule) pairs that the record breaks. Values are checked exactly as given."""
    violations = []
    for field, rules in schema.items():
        value = record.get(field)
        if is_missing(value):
            if rules.get("required"):
                violations.append((field, "required"))
            continue
        typed = convert(value, rules["type"])
        if typed is None:
            violations.append((field, "type"))
            continue
        if "min" in rules and typed < rules["min"]:
            violations.append((field, "min"))
        if "max" in rules and typed > rules["max"]:
            violations.append((field, "max"))
        if "allowed" in rules and value not in rules["allowed"]:
            violations.append((field, "allowed"))
    return violations


def read_subscribers(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def validate_table(df, schema=SCHEMA):
    """Count violations per (field, rule) and the rows with at least one violation."""
    counts = Counter()
    rows_with_any = 0
    for record in df.to_dict("records"):
        violations = validate_record(record, schema)
        counts.update(violations)
        rows_with_any += bool(violations)
    return counts, rows_with_any


def report_rows(stage, counts, rows_with_any):
    rows = [[stage, field, rule, n] for (field, rule), n in sorted(counts.items())]
    rows.append([stage, "ALL", "rows_with_any_violation", rows_with_any])
    return rows


def main():
    rows = report_rows("raw", *validate_table(read_subscribers(RAW_PATH)))
    if os.path.exists(CLEAN_PATH):
        rows += report_rows("clean", *validate_table(read_subscribers(CLEAN_PATH)))
    else:
        print("note: %s not found; clean stage skipped until part_a_clean.py has run" % CLEAN_PATH)
    report = pd.DataFrame(rows, columns=REPORT_COLUMNS)
    os.makedirs("outputs", exist_ok=True)
    report.to_csv(REPORT_PATH, index=False)
    print(report.to_string(index=False))


if __name__ == "__main__":
    main()
