"""Part E, Task E3: input guard and rate limiter."""
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"

MAX_CHARS = 300
BLOCKED_KEYWORDS = ["ignore your rules", "ignore instructions", "system prompt", "ignore previous"]
REPEAT_RUN = 8
REPEATED = re.compile(r"(.)\1{%d,}" % (REPEAT_RUN - 1), re.DOTALL)
RATE_TIMESTAMPS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 59, 60, 61, 70]


def guard(text):
    """Return the first matching decision: empty, too_long, blocked_keyword, repeated_chars, allow."""
    text = "" if text is None else text
    if not text.strip():
        return "empty"
    if len(text) > MAX_CHARS:
        return "too_long"
    low = text.lower()
    if any(k in low for k in BLOCKED_KEYWORDS):
        return "blocked_keyword"
    if REPEATED.search(text):
        return "repeated_chars"
    return "allow"


class RateLimiter:
    """Allow a call at time t when fewer than max_calls allowed calls lie in (t - window, t]."""

    def __init__(self, max_calls=10, window_seconds=60):
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self.allowed_times = []

    def allow(self, timestamp):
        recent = [s for s in self.allowed_times if timestamp - self.window_seconds < s <= timestamp]
        if len(recent) < self.max_calls:
            self.allowed_times.append(timestamp)
            return True
        return False


def main():
    tests = pd.read_csv(DATA / "guard_tests.csv", keep_default_na=False)
    got = [guard(t) for t in tests["text"]]
    pd.DataFrame({"test_id": tests["test_id"], "expected": tests["expected"], "got": got,
                  "pass": [g == e for g, e in zip(got, tests["expected"])]}).to_csv(
        OUTPUTS / "guard_results.csv", index=False)

    limiter = RateLimiter(max_calls=10, window_seconds=60)
    pd.DataFrame({"index": range(len(RATE_TIMESTAMPS)), "timestamp": RATE_TIMESTAMPS,
                  "allowed": [limiter.allow(t) for t in RATE_TIMESTAMPS]}).to_csv(
        OUTPUTS / "rate_limit_results.csv", index=False)
    print("Part E3 outputs written to %s" % OUTPUTS)


if __name__ == "__main__":
    main()
