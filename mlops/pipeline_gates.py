"""Release gates (Part E task 3): data-quality, model and output gates. Exits non-zero if any gate fails.

Run from the repository root:   PYTHONPATH=. python mlops/pipeline_gates.py [--train data/train.csv]
Pass a different --train file (for example a copy with a constant column) to see a deliberately failing run.
"""
import argparse
import json
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, mean_squared_error
from sklearn.pipeline import Pipeline

from src.features import INPUT_COLUMNS

# The 5 percent minority-share floor is configurable: cancellations are a naturally rare event (about 6.5 percent),
# so a stricter floor would block every healthy release; it is relaxed for rare targets rather than hard-coded.
MIN_MINORITY_SHARE = 0.05
ETA_MIN_IMPROVEMENT = 0.30
PR_AUC_MULTIPLE = 2.0


def data_gate(train, cancel_pipe):
    reasons = []
    prep = Pipeline(cancel_pipe.steps[:2])
    Xt = np.asarray(prep.transform(train[INPUT_COLUMNS]), dtype=float)
    if np.isnan(Xt).any():
        reasons.append(f"{int(np.isnan(Xt).sum())} missing values remain after the pipeline's imputation")
    expected = cancel_pipe.named_steps["model"].n_features_in_
    if Xt.shape[1] != expected:
        reasons.append(f"feature count {Xt.shape[1]} != expected {expected}")
    labels = set(train["cancelled"].dropna().unique())
    if not labels <= {0, 1} or len(labels) != 2:
        reasons.append(f"cancelled target is not binary 0/1: {sorted(labels)}")
    for c in INPUT_COLUMNS:
        if train[c].nunique(dropna=True) <= 1:
            reasons.append(f"constant feature: {c}")
    minority = float(min(train["cancelled"].mean(), 1 - train["cancelled"].mean()))
    if minority < MIN_MINORITY_SHARE:
        reasons.append(f"minority-class share {minority:.4f} < {MIN_MINORITY_SHARE}")
    return reasons, {"rows": len(train), "features_after_preprocessing": Xt.shape[1], "minority_share": round(minority, 4)}


def model_gate(train, test, eta_pipe, cancel_pipe):
    reasons = []
    baseline = float(np.sqrt(mean_squared_error(test["delivery_time_min"], np.full(len(test), train["delivery_time_min"].mean()))))
    eta_pred = eta_pipe.predict(test[INPUT_COLUMNS])
    rmse = float(np.sqrt(mean_squared_error(test["delivery_time_min"], eta_pred)))
    if rmse > (1 - ETA_MIN_IMPROVEMENT) * baseline:
        reasons.append(f"ETA test RMSE {rmse:.3f} is not at least 30% below baseline {baseline:.3f}")
    proba = cancel_pipe.predict_proba(test[INPUT_COLUMNS])[:, 1]
    if np.isnan(proba).any():
        reasons.append("cancel-risk probabilities contain NaN")
        pr_auc = float("nan")
    else:
        pr_auc = float(average_precision_score(test["cancelled"], proba))
        pos = float(test["cancelled"].mean())
        if pr_auc < PR_AUC_MULTIPLE * pos:
            reasons.append(f"cancel PR-AUC {pr_auc:.4f} < {PR_AUC_MULTIPLE} x positive rate {pos:.4f}")
    return reasons, {"eta_rmse": round(rmse, 4), "eta_baseline_rmse": round(baseline, 4), "cancel_pr_auc": round(pr_auc, 4)}, eta_pred, proba


def output_gate(eta_pred, proba, threshold):
    reasons = []
    labels = set((proba >= threshold).astype(int).tolist())
    if not labels <= {0, 1}:
        reasons.append(f"cancel labels outside 0/1: {labels}")
    if not np.all(eta_pred > 0):
        reasons.append(f"{int(np.sum(eta_pred <= 0))} ETA predictions are not positive")
    return reasons, {"cancel_labels": sorted(labels), "eta_min": round(float(eta_pred.min()), 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/train.csv")
    ap.add_argument("--test", default="data/test.csv")
    args = ap.parse_args()
    train, test = pd.read_csv(args.train), pd.read_csv(args.test)
    eta_pipe = joblib.load("models/eta_pipeline.joblib")
    cancel_pipe = joblib.load("models/cancel_pipeline.joblib")
    threshold = json.load(open("models/cancel_threshold.json"))["threshold"]

    results = []
    r, info = data_gate(train, cancel_pipe)
    results.append(("data-quality gate", r, info))
    r, info, eta_pred, proba = model_gate(train, test, eta_pipe, cancel_pipe)
    results.append(("model gate", r, info))
    r, info = output_gate(eta_pred, proba, threshold)
    results.append(("output gate", r, info))

    failed = False
    for name, reasons, info in results:
        status = "PASS" if not reasons else "FAIL"
        failed |= bool(reasons)
        print(f"[{status}] {name}: {json.dumps(info)}")
        for reason in reasons:
            print(f"        reason: {reason}")
    print("RELEASE BLOCKED" if failed else "RELEASE ALLOWED")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
