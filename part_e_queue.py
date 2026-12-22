"""Part E, Task E5: urgency-only versus risk-aware priority queues, evaluated on actual churn."""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"
TICKETS_CSV = ROOT / "data" / "clean" / "tickets.csv"

QUEUE_SIZE = 25
URGENCY_RANK = {"urgent": 0, "normal": 1, "low": 2}
BAND_RANK = {"High": 0, "Medium": 1, "Low": 2}
QUEUE_COLUMNS = ["ticket_id", "subscriber_id", "urgency", "issue_type", "risk_band", "churn_probability"]


def load_candidates():
    results = pd.read_csv(OUTPUTS / "extraction_results.csv", keep_default_na=False)
    accepted = results[results["status"] == "accepted"]
    tickets = pd.read_csv(TICKETS_CSV, usecols=["ticket_id", "subscriber_id", "created_at"])
    scores = pd.read_csv(OUTPUTS / "churn_scores.csv")
    df = accepted.merge(tickets, on="ticket_id", how="left", validate="one_to_one")
    df = df.merge(scores, on="subscriber_id", how="left", validate="many_to_one")
    if df[["subscriber_id", "created_at", "risk_band", "churn_probability"]].isna().any().any():
        raise ValueError("an accepted ticket has no subscriber, created_at or churn score")
    df["created_at"] = pd.to_datetime(df["created_at"], format="%Y-%m-%d %H:%M:%S")
    df["urgency_rank"] = df["urgency"].map(URGENCY_RANK)
    df["band_rank"] = df["risk_band"].map(BAND_RANK)
    if df[["urgency_rank", "band_rank"]].isna().any().any():
        raise ValueError("unknown urgency or risk band")
    return df


def build_queue(df, keys):
    return df.sort_values(keys, kind="stable").head(QUEUE_SIZE).reset_index(drop=True)


def churn_rate(queue, churned):
    subscribers = queue["subscriber_id"].unique()
    return len(subscribers), float(churned.loc[subscribers].mean())


def main():
    df = load_candidates()
    if not df["ticket_id"].is_unique:
        raise ValueError("ticket_id is not unique")
    urgency_only = build_queue(df, ["urgency_rank", "created_at", "ticket_id"])
    risk_aware = build_queue(df, ["urgency_rank", "band_rank", "created_at", "ticket_id"])
    risk_aware[QUEUE_COLUMNS].to_csv(OUTPUTS / "priority_queue.csv", index=False)

    churned = pd.read_csv(OUTPUTS / "subscriber_features.csv").set_index("subscriber_id")["churned"]
    base = float(churned.mean())
    u_n, u_rate = churn_rate(urgency_only, churned)
    r_n, r_rate = churn_rate(risk_aware, churned)
    evaluation = {
        "base_churn_rate": round(base, 4),
        "urgency_only_distinct_subscribers": u_n,
        "urgency_only_churn_rate": round(u_rate, 4),
        "risk_aware_distinct_subscribers": r_n,
        "risk_aware_churn_rate": round(r_rate, 4),
        "risk_aware_lift": round(r_rate / base, 4),
        "urgency_only_low_band_tickets": int((urgency_only["risk_band"] == "Low").sum()),
    }
    (OUTPUTS / "queue_evaluation.json").write_text(json.dumps(evaluation, indent=2) + "\n")
    print("Part E5 outputs written to %s" % OUTPUTS)


if __name__ == "__main__":
    main()
