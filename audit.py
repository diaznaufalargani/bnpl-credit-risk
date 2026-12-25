"""Run a feature-timing audit on synthetic or local BNPL data."""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

CATEGORIES = ["employment_type", "product_category", "location", "customer_segment"]
PAYMENT = ["repayment_delay_days", "missed_payments"]
PROXIES = ["risk_score", "customer_segment"]
NUMBERS = ["age", "monthly_income", "credit_score", "purchase_amount",
           "bnpl_installments", *PAYMENT, "app_usage_frequency",
           "debt_to_income_ratio", "risk_score"]
SCENARIOS = {"all_fields": [], "no_payment_history": PAYMENT,
             "no_scores_or_segments": PROXIES, "restricted": PAYMENT + PROXIES}


def synthetic(n=800):
    """Invent an example; no source file or real customer values are used."""
    rng = np.random.default_rng(42)
    credit = rng.integers(400, 851, n)
    y = (credit + rng.normal(0, 140, n) < 560).astype(int)
    return pd.DataFrame(dict(
        user_id=np.arange(n), age=rng.integers(20, 60, n),
        employment_type=rng.choice(["A", "B"], n),
        monthly_income=rng.integers(1200, 8000, n), credit_score=credit,
        purchase_amount=rng.integers(100, 1200, n),
        product_category=rng.choice(["Home", "Other"], n),
        bnpl_installments=rng.choice([3, 6, 12], n),
        repayment_delay_days=rng.poisson(2 + 2*y),
        missed_payments=rng.binomial(3, 0.1 + 0.2*y),
        default_flag=y, app_usage_frequency=rng.integers(1, 10, n),
        location=rng.choice(["East", "West"], n),
        transaction_date=pd.date_range("2022-01-01", periods=n).strftime("%d/%m/%Y"),
        debt_to_income_ratio=rng.random(n), risk_score=900-credit+rng.normal(0, 60, n),
        customer_segment=np.where(credit < 600, "A", "B")))


def audit(data):
    fields = ["user_id", "transaction_date", "default_flag", *CATEGORIES, *NUMBERS]
    frame = data[fields].copy()
    if frame.isna().any().any() or not frame.user_id.is_unique:
        raise ValueError("Check missing values or repeated IDs before splitting.")
    if set(frame.default_flag.unique()) != {0, 1}:
        raise ValueError("default_flag must contain both 0 and 1.")
    date = pd.to_datetime(frame.transaction_date, dayfirst=True, errors="raise")
    # Never guess the decimal position in damaged exported scores.
    scores = pd.to_numeric(frame.risk_score, errors="coerce")
    bad = int(scores.isna().sum())
    scenarios = SCENARIOS
    if bad:
        print(f"Excluded risk_score from every scenario: {bad} invalid values.",
              file=sys.stderr)
        scenarios = {"no_risk_score": ["risk_score"],
                     "no_risk_score_or_payments": ["risk_score", *PAYMENT],
                     "no_scores_or_segments": PROXIES,
                     "restricted": PAYMENT + PROXIES}
    cols = [c for c in NUMBERS if not (bad and c == "risk_score")]
    x = frame[cols].apply(pd.to_numeric).copy()
    x["month"], x["weekday"] = date.dt.month, date.dt.day_of_week
    y = frame.default_flag
    train, test = train_test_split(np.arange(len(frame)), test_size=0.3,
                                   random_state=1, stratify=y)
    print(f"Rows: {len(y)} | Defaults: {y.sum()} | Test: {len(test)} | "
          f"Test defaults: {y.iloc[test].sum()}", file=sys.stderr)
    for name, excluded in scenarios.items():
        cats = [c for c in CATEGORIES if c not in excluded]
        numeric = x.drop(columns=[c for c in excluded if c in x])
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        encoder.fit(frame.iloc[train][cats])

        def matrix(idx):
            return np.column_stack([numeric.iloc[idx], encoder.transform(frame.iloc[idx][cats])])

        a, b = matrix(train), matrix(test)
        models = {"tree": DecisionTreeClassifier(max_depth=4, min_impurity_decrease=0.001,
                                                 random_state=1), "gaussian_nb": GaussianNB()}
        for model_name, model in models.items():
            model.fit(a, y.iloc[train])
            prob = model.predict_proba(b)[:, 1]
            pred = model.predict(b)
            truth = y.iloc[test]
            yield (name, model_name, a.shape[1], round(roc_auc_score(truth, prob), 4),
                   round(precision_score(truth, pred, zero_division=0), 4),
                   round(recall_score(truth, pred, zero_division=0), 4))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, help="Local CSV, comma or semicolon delimited")
    args = parser.parse_args()
    print("Local dataset" if args.csv else "Synthetic demo", file=sys.stderr)
    data = pd.read_csv(args.csv, sep=None, engine="python") if args.csv else synthetic()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["scenario", "model", "features", "roc_auc", "precision", "recall"])
    writer.writerows(audit(data))

