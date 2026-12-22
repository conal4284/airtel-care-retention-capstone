"""Part D: churn model, leakage check and outreach threshold.

Reads outputs/subscriber_features.csv (written by Part B) and writes ten
outputs under outputs/. Every random choice uses 42.
"""
import json
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"
FEATURES_CSV = OUTPUTS / "subscriber_features.csv"

SEED = 42
TARGET = "churned"
NUMERIC = ["tenure_months", "monthly_charges_inr", "support_calls_30d", "autopay", "tickets_90d",
           "avg_resolution_hours", "high_priority_tickets", "usage_change_pct", "usage_3m_avg_gb"]
CATEGORICAL = ["line", "contract"]
CANDIDATES = NUMERIC + CATEGORICAL
COUNT_COLUMNS = ["tickets_90d", "high_priority_tickets"]
LEAK_COLUMNS = ["retention_offer_declined", "cancellation_reason"]
LEAK_FLAG_AUC = 0.90

CONTACT_COST_INR = 500
RETENTION_RATE = 0.35
RETAINED_VALUE_INR = 4800
THRESHOLDS = [round(x / 100, 2) for x in range(10, 71, 5)]
BANDS = ["High", "Medium", "Low"]


def model_specs():
    return [
        ("lr", LogisticRegression(max_iter=1000, random_state=SEED)),
        ("knn_k3", KNeighborsClassifier(n_neighbors=3)),
        ("knn_k5", KNeighborsClassifier(n_neighbors=5)),
        ("knn_k7", KNeighborsClassifier(n_neighbors=7)),
        ("knn_k9", KNeighborsClassifier(n_neighbors=9)),
        ("knn_k11", KNeighborsClassifier(n_neighbors=11)),
        ("knn_k7_manhattan", KNeighborsClassifier(n_neighbors=7, p=1)),
        ("dt_entropy", DecisionTreeClassifier(criterion="entropy", random_state=SEED)),
        ("dt_gini", DecisionTreeClassifier(criterion="gini", random_state=SEED)),
        ("dt_entropy_d4", DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=SEED)),
        ("rf_10", RandomForestClassifier(n_estimators=10, random_state=SEED)),
        ("rf_20", RandomForestClassifier(n_estimators=20, random_state=SEED)),
        ("rf_50", RandomForestClassifier(n_estimators=50, random_state=SEED)),
        ("rf_100", RandomForestClassifier(n_estimators=100, random_state=SEED)),
        ("gb_lr0.1", GradientBoostingClassifier(learning_rate=0.1, max_depth=3, n_estimators=100,
                                                random_state=SEED)),
        ("gb_lr0.5", GradientBoostingClassifier(learning_rate=0.5, max_depth=3, n_estimators=100,
                                                random_state=SEED)),
    ]


def make_model_pipeline(model):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model)


def make_lr(**kwargs):
    return LogisticRegression(max_iter=1000, random_state=SEED, **kwargs)


def cv_splitter():
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


def load_features(path=FEATURES_CSV):
    df = pd.read_csv(path)
    missing = [c for c in ["subscriber_id"] + CANDIDATES + LEAK_COLUMNS + [TARGET] if c not in df.columns]
    if missing:
        raise ValueError("subscriber_features.csv is missing columns: %s" % missing)
    df[COUNT_COLUMNS] = df[COUNT_COLUMNS].fillna(0)
    return df


def cancellation_indicator(df):
    text = df["cancellation_reason"].fillna("").astype(str).str.strip()
    return text.ne("").astype(int)


def encode_features(df):
    X = pd.get_dummies(df[CANDIDATES], columns=CATEGORICAL, drop_first=True).astype(float)
    if X.shape[1] != 12:
        raise ValueError("expected 12 encoded feature columns, got %d" % X.shape[1])
    return X


def split(X, y):
    return train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)


def lazy_baseline(y_test):
    predicted = np.zeros(len(y_test), dtype=int)
    return {
        "lazy_accuracy": float(accuracy_score(y_test, predicted)),
        "lazy_recall": float(recall_score(y_test, predicted, zero_division=0)),
    }


def direction_free_auc(y, x):
    auc = roc_auc_score(y, x)
    return float(max(auc, 1 - auc))


def leakage_scan(df):
    y = df[TARGET]
    columns = {name: df[name] for name in NUMERIC}
    columns["avg_resolution_hours"] = df["avg_resolution_hours"].fillna(df["avg_resolution_hours"].median())
    columns["retention_offer_declined"] = df["retention_offer_declined"]
    columns["cancellation_reason"] = cancellation_indicator(df)
    rows = []
    for name, values in columns.items():
        auc = direction_free_auc(y, values)
        rows.append({"feature": name, "single_feature_auc": auc, "flagged": bool(auc >= LEAK_FLAG_AUC)})
    return pd.DataFrame(rows, columns=["feature", "single_feature_auc", "flagged"])


def coefficient_summary(pipeline):
    coefs = np.abs(pipeline[-1].coef_[0])
    largest = int(np.argmax(coefs))
    others = np.delete(coefs, largest)
    return float(coefs[largest]), float(np.median(others))


def leakage_model_comparison(df, X, X_train, X_test, y_train, y_test):
    X_leaks = X.copy()
    X_leaks["retention_offer_declined"] = df["retention_offer_declined"].astype(float)
    X_leaks["cancellation_reason"] = cancellation_indicator(df).astype(float)
    rows = []
    for variant, frame in [("clean", X), ("with_leaks", X_leaks)]:
        train, test = frame.loc[X_train.index], frame.loc[X_test.index]
        pipeline = make_model_pipeline(make_lr()).fit(train, y_train)
        largest, median_others = coefficient_summary(pipeline)
        rows.append({
            "variant": variant,
            "test_auc": float(roc_auc_score(y_test, pipeline.predict_proba(test)[:, 1])),
            "largest_abs_coefficient": largest,
            "median_abs_other_coefficients": median_others,
        })
    return pd.DataFrame(rows)


def compare_models(X_train, y_train):
    rows = []
    for name, model in model_specs():
        scores = cross_validate(make_model_pipeline(model), X_train, y_train, cv=cv_splitter(),
                                scoring=["f1", "roc_auc", "accuracy"], return_train_score=True)
        auc_mean = float(np.mean(scores["test_roc_auc"]))
        auc_std = float(np.std(scores["test_roc_auc"], ddof=1))
        rows.append({
            "model": name,
            "cv_f1_mean": float(np.mean(scores["test_f1"])),
            "cv_f1_std": float(np.std(scores["test_f1"], ddof=1)),
            "cv_auc_mean": auc_mean,
            "cv_auc_std": auc_std,
            "cv_auc_low": auc_mean - 2 * auc_std,
            "cv_auc_high": auc_mean + 2 * auc_std,
            "cv_accuracy_mean": float(np.mean(scores["test_accuracy"])),
            "train_accuracy_mean": float(np.mean(scores["train_accuracy"])),
            "fit_seconds_mean": float(np.mean(scores["fit_time"])),
        })
    return pd.DataFrame(rows)


def classification_metrics(y_true, predicted, probability):
    return {
        "accuracy": float(accuracy_score(y_true, predicted)),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probability)),
    }


def imbalance_comparison(X_train, X_test, y_train, y_test):
    imputer = SimpleImputer(strategy="median").fit(X_train)
    scaler = StandardScaler().fit(imputer.transform(X_train))
    train_scaled = scaler.transform(imputer.transform(X_train))
    test_scaled = scaler.transform(imputer.transform(X_test))

    smote_X, smote_y = SMOTE(random_state=SEED).fit_resample(train_scaled, y_train)
    fits = [
        ("none", make_lr().fit(train_scaled, y_train)),
        ("class_weight_balanced", make_lr(class_weight="balanced").fit(train_scaled, y_train)),
        ("smote", make_lr().fit(smote_X, smote_y)),
    ]
    rows = []
    for strategy, model in fits:
        probability = model.predict_proba(test_scaled)[:, 1]
        rows.append({"strategy": strategy,
                     **classification_metrics(y_test, model.predict(test_scaled), probability)})
    smote_counts = {"smote_train_rows": int(len(smote_y)), "smote_train_churners": int(np.sum(smote_y))}
    return pd.DataFrame(rows), smote_counts


def net_value_inr(tp, fp, contact_cost=CONTACT_COST_INR):
    value = round(tp * RETENTION_RATE * RETAINED_VALUE_INR - (tp + fp) * contact_cost, 2)
    return int(value) if float(value).is_integer() else value


def threshold_table(y_test, probability, contact_cost=CONTACT_COST_INR):
    y_true = np.asarray(y_test)
    rows = []
    for threshold in THRESHOLDS:
        contacted = probability >= threshold
        tp = int(np.sum(contacted & (y_true == 1)))
        fp = int(np.sum(contacted & (y_true == 0)))
        fn = int(np.sum(~contacted & (y_true == 1)))
        rows.append({
            "threshold": threshold,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0,
            "f1": 2 * tp / (2 * tp + fp + fn) if tp else 0.0,
            "net_value_inr": net_value_inr(tp, fp, contact_cost),
        })
    return pd.DataFrame(rows)


def first_maximum(table, key):
    best = None
    for row in table.itertuples(index=False):
        value = key(row)
        if best is None or value > best[0]:
            best = (value, row)
    return best[1]


def choose_threshold(table):
    by_value = first_maximum(table, lambda r: r.net_value_inr)
    by_f1 = first_maximum(table, lambda r: Fraction(2 * r.tp, 2 * r.tp + r.fp + r.fn) if r.tp else Fraction(0))
    return {
        "threshold": float(by_value.threshold),
        "net_value_inr": by_value.net_value_inr,
        "f1_optimal_threshold": float(by_f1.threshold),
        "net_value_at_f1_optimal_inr": by_f1.net_value_inr,
    }


def lr_coefficients(pipeline, columns):
    return pd.DataFrame({"feature": list(columns), "coefficient": pipeline[-1].coef_[0]})


def churn_scores(df, X, y, threshold):
    probability = cross_val_predict(make_model_pipeline(make_lr()), X, y, cv=cv_splitter(),
                                    method="predict_proba")[:, 1]
    band = np.where(probability >= threshold, "High", np.where(probability >= threshold / 2, "Medium", "Low"))
    scores = pd.DataFrame({"subscriber_id": df["subscriber_id"],
                           "churn_probability": np.round(probability, 4),
                           "risk_band": band})
    actual = df[TARGET].to_numpy()
    summary = {
        "oof_roc_auc": float(roc_auc_score(actual, probability)),
        "threshold": float(threshold),
        "rows_per_band": {b: int(np.sum(band == b)) for b in BANDS},
        "churn_rate_per_band": {b: float(actual[band == b].mean()) if np.any(band == b) else None
                                for b in BANDS},
    }
    return scores, summary


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2) + "\n")


def main():
    df = load_features()
    X = encode_features(df)
    y = df[TARGET].astype(int)
    X_train, X_test, y_train, y_test = split(X, y)

    split_info = {
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "train_churners": int(y_train.sum()),
        "test_churners": int(y_test.sum()),
        **lazy_baseline(y_test),
    }

    leakage_scan(df).to_csv(OUTPUTS / "leakage_scan.csv", index=False)
    leakage_model_comparison(df, X, X_train, X_test, y_train, y_test).to_csv(
        OUTPUTS / "leakage_model_comparison.csv", index=False)

    started = time.perf_counter()
    compare_models(X_train, y_train).to_csv(OUTPUTS / "model_comparison.csv", index=False)
    print("model comparison: %.1f s" % (time.perf_counter() - started))

    imbalance, smote_counts = imbalance_comparison(X_train, X_test, y_train, y_test)
    imbalance.to_csv(OUTPUTS / "imbalance_comparison.csv", index=False)
    write_json(OUTPUTS / "split_and_baseline.json", {**split_info, **smote_counts})

    plain_lr = make_model_pipeline(make_lr()).fit(X_train, y_train)
    test_probability = plain_lr.predict_proba(X_test)[:, 1]
    table = threshold_table(y_test, test_probability)
    table.to_csv(OUTPUTS / "threshold_table.csv", index=False)
    chosen = choose_threshold(table)
    write_json(OUTPUTS / "chosen_threshold.json", chosen)

    doubled = choose_threshold(threshold_table(y_test, test_probability, contact_cost=2 * CONTACT_COST_INR))
    print("contact cost INR %d: best threshold %.2f, net value INR %s (grid stops at %.2f)"
          % (2 * CONTACT_COST_INR, doubled["threshold"], doubled["net_value_inr"], THRESHOLDS[-1]))

    lr_coefficients(plain_lr, X.columns).to_csv(OUTPUTS / "lr_coefficients.csv", index=False)

    scores, summary = churn_scores(df, X, y, chosen["threshold"])
    scores.to_csv(OUTPUTS / "churn_scores.csv", index=False)
    write_json(OUTPUTS / "churn_scores_summary.json", summary)
    print("Part D outputs written to %s" % OUTPUTS)


if __name__ == "__main__":
    main()
