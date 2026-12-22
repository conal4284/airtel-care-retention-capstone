"""Part E, Task E1: validated ticket extraction with retries, measured over 300 tickets."""
import json
from pathlib import Path

import pandas as pd

from contract import build_prompt, check, clean_for_prompt, parse
from mock_llm import mock_extract

ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"
TICKETS_CSV = ROOT / "data" / "clean" / "tickets.csv"

SAMPLE_SIZE = 300
ATTEMPT_LIMITS = [1, 2, 3]
RESULTS_ATTEMPTS = 2
FEEDBACK_START = "Your previous response was invalid:"
CATEGORY_TO_ISSUE = {"billing": "billing", "router": "technical", "roaming": "technical",
                     "sim": "technical", "cancellation": "cancellation", "other": "other"}


def load_sample(path=TICKETS_CSV, n=SAMPLE_SIZE):
    tickets = pd.read_csv(path, dtype={"text": str}, keep_default_na=False)
    return tickets.sort_values("ticket_id", kind="stable").head(n).reset_index(drop=True)


def extract(ticket_id, text, max_attempts):
    """Call the model up to max_attempts times; retry with feedback; never repair a reply."""
    feedback = ""
    prompt_chars = 0
    reason = None
    for attempt in range(1, max_attempts + 1):
        prompt = build_prompt(text, feedback)
        prompt_chars += len(prompt)
        raw = mock_extract(prompt, ticket_id, attempt)
        try:
            result = parse(raw)
        except ValueError as exc:
            reason = "parse"
            feedback = ("%s it was not a single JSON object (%s). Reply with the JSON object only, "
                        "with no code fence and no other text." % (FEEDBACK_START, exc))
            continue
        problems = check(result)
        if problems:
            reason = "validation"
            feedback = "%s %s." % (FEEDBACK_START, "; ".join(problems))
            continue
        return {"ticket_id": ticket_id, "status": "accepted", "attempts": attempt,
                "failure_reason": "", "result": result, "prompt_chars": prompt_chars}
    return {"ticket_id": ticket_id, "status": "rejected", "attempts": max_attempts,
            "failure_reason": reason, "result": None, "prompt_chars": prompt_chars}


def run(sample, max_attempts):
    return [extract(t, clean_for_prompt(x), max_attempts) for t, x in zip(sample["ticket_id"], sample["text"])]


def tradeoff_row(records, max_attempts):
    accepted = sum(r["status"] == "accepted" for r in records)
    return {"max_attempts": max_attempts, "accepted": accepted, "rejected": len(records) - accepted,
            "mean_attempts": round(sum(r["attempts"] for r in records) / len(records), 4),
            "prompt_chars": sum(r["prompt_chars"] for r in records)}


def results_frame(records):
    rows = []
    for r in records:
        result = r["result"] or {}
        rows.append({"ticket_id": r["ticket_id"], "status": r["status"], "attempts": r["attempts"],
                     "failure_reason": r["failure_reason"], "issue_type": result.get("issue_type", ""),
                     "urgency": result.get("urgency", "")})
    return pd.DataFrame(rows, columns=["ticket_id", "status", "attempts", "failure_reason",
                                       "issue_type", "urgency"])


def prompt_cleaning(sample):
    before = int(sample["text"].str.len().sum())
    after = int(sum(len(clean_for_prompt(t)) for t in sample["text"]))
    return {"chars_before": before, "chars_after": after,
            "reduction_pct": round((before - after) / before * 100, 2)}


def extraction_quality(sample, records):
    category = dict(zip(sample["ticket_id"], sample["category"]))
    accepted = [r for r in records if r["status"] == "accepted"]
    agree = sum(r["result"]["issue_type"] == CATEGORY_TO_ISSUE[category[r["ticket_id"]]] for r in accepted)
    return {"accepted": len(accepted), "issue_type_agreement": round(agree / len(accepted), 4)}


def write_json(obj, path):
    path.write_text(json.dumps(obj, indent=2) + "\n")


def main():
    sample = load_sample()
    runs = {m: run(sample, m) for m in ATTEMPT_LIMITS}
    pd.DataFrame([tradeoff_row(runs[m], m) for m in ATTEMPT_LIMITS]).to_csv(
        OUTPUTS / "extraction_tradeoff.csv", index=False, float_format="%.4f")
    results_frame(runs[RESULTS_ATTEMPTS]).to_csv(OUTPUTS / "extraction_results.csv", index=False)
    write_json(prompt_cleaning(sample), OUTPUTS / "prompt_cleaning.json")
    write_json(extraction_quality(sample, runs[RESULTS_ATTEMPTS]), OUTPUTS / "extraction_quality.json")
    print("Part E1 outputs written to %s" % OUTPUTS)


if __name__ == "__main__":
    main()
