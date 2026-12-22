"""Part A, Task 2: fetch every support ticket from the paginated ticket API and report what happened.

Run from the repository root: python part_a_ingest.py
Writes outputs/ingest_report.json. The token is read from CARE_API_TOKEN (default "demo-key") and is never printed or saved.
"""
import json
import os
import time

import requests

from mock_api import MockTicketAPI

PER_PAGE = 50
MAX_CONSECUTIVE_FAILURES = 5
NO_RETRY_STATUSES = (400, 401)
REPORT_PATH = "outputs/ingest_report.json"


class APIError(RuntimeError):
    """A response that must not be retried. Keeps the HTTP status for the report."""

    def __init__(self, status_code, page):
        super().__init__("HTTP %d on page %d (not retried)" % (status_code, page))
        self.status_code = status_code


def auth_headers():
    return {"Authorization": "Bearer " + os.environ.get("CARE_API_TOKEN", "demo-key")}


def to_seconds(value):
    """Turn a Retry-After header value such as "2" into a number of seconds."""
    try:
        return int(value)
    except ValueError:
        return float(value)


def new_stats():
    return {"api_calls": 0, "pages_with_data": 0, "rate_limited_429": 0, "timeouts": 0, "waits": []}


def fetch_page(api, page, per_page, headers, sleep, stats):
    """Request one page, retrying on 429 and timeouts. Returns the page's JSON list.

    Raises APIError at once on 400/401, and RuntimeError on the fifth consecutive failure of this page.
    """
    failures = 0
    while True:
        stats["api_calls"] += 1
        retry_after = None
        try:
            response = api.get(page=page, per_page=per_page, headers=headers)
        except requests.exceptions.Timeout:
            stats["timeouts"] += 1
            reason = "timeout"
        else:
            if response.status_code in NO_RETRY_STATUSES:
                raise APIError(response.status_code, page)
            if response.status_code != 429:
                if not response.ok:
                    raise RuntimeError("Unexpected HTTP %d on page %d" % (response.status_code, page))
                return response.json()
            stats["rate_limited_429"] += 1
            reason = "rate_limited_429"
            retry_after = response.headers.get("Retry-After")
        failures += 1
        if failures >= MAX_CONSECUTIVE_FAILURES:
            raise RuntimeError("Page %d failed %d consecutive times" % (page, failures))
        seconds = to_seconds(retry_after) if retry_after is not None else 2 ** (failures - 1)
        stats["waits"].append({"page": page, "reason": reason, "seconds": seconds})
        sleep(seconds)


def fetch_all(api, per_page=PER_PAGE, sleep=time.sleep):
    """Fetch pages 1, 2, 3, ... until the first empty page. Returns (rows, stats); rows are not deduplicated."""
    headers = auth_headers()
    stats = new_stats()
    rows = []
    page = 1
    while True:
        batch = fetch_page(api, page, per_page, headers, sleep, stats)
        if not batch:
            return rows, stats
        rows.extend(batch)
        stats["pages_with_data"] += 1
        page += 1


def dedupe_tickets(rows):
    """Drop repeated ticket_id values, keeping the first occurrence."""
    seen = set()
    unique = []
    for row in rows:
        if row["ticket_id"] not in seen:
            seen.add(row["ticket_id"])
            unique.append(row)
    return unique


def probe_auth_failure(api, sleep=lambda s: None):
    """Send one request without an Authorization header through fetch_page and record what happened."""
    calls_before = api.calls
    status = None
    try:
        fetch_page(api, 1, PER_PAGE, None, sleep, new_stats())
    except APIError as err:
        status = err.status_code
    return {"status": status, "retried": api.calls - calls_before > 1}


def build_report(rows, unique, stats, probe):
    return {
        "raw_rows_fetched": len(rows),
        "unique_tickets": len(unique),
        "duplicates_removed": len(rows) - len(unique),
        "api_calls": stats["api_calls"],
        "pages_with_data": stats["pages_with_data"],
        "rate_limited_429": stats["rate_limited_429"],
        "timeouts": stats["timeouts"],
        "simulated_wait_seconds": sum(w["seconds"] for w in stats["waits"]),
        "auth_failure_status": probe["status"],
        "auth_failure_retried": probe["retried"],
    }


def main():
    rows, stats = fetch_all(MockTicketAPI(), sleep=lambda s: None)
    unique = dedupe_tickets(rows)
    probe = probe_auth_failure(MockTicketAPI())
    report = build_report(rows, unique, stats, probe)
    os.makedirs("outputs", exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    for key, value in report.items():
        print(key, json.dumps(value))


if __name__ == "__main__":
    main()
