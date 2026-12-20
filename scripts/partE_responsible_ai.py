"""Part E report: fairness, privacy, human oversight, model cards; collects the drift tables.

Run from the repository root (after mlops/drift.py):   PYTHONPATH=. python scripts/partE_responsible_ai.py
Writes reports/partE_serving_and_responsible_ai.md, docs/model_card_eta.md and docs/model_card_cancel_risk.md.
"""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.features import DISTANCE_BINS, DISTANCE_LABELS, INPUT_COLUMNS
from src.reporting import md_table

SEED = 42
COST_FN, COST_CALL = 120, 15     # Part B Stage 2 business costs (a proactive confirmation CALL costs INR 15)
COST_MESSAGE = 2                 # assumption: automated confirmation message (push/SMS), see docs/decisions.md


def sweep_threshold(y, p, fp_cost):
    thr = np.round(np.arange(0.05, 0.951, 0.01), 2)
    cost = [(COST_FN * ((p < t) & (y == 1)).sum() + fp_cost * ((p >= t) & (y == 0)).sum()) / len(y) * 1000 for t in thr]
    return float(thr[int(np.argmin(cost))])


def main():
    train, test = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
    eta = joblib.load("models/eta_pipeline.joblib")
    cancel = joblib.load("models/cancel_pipeline.joblib")
    thr_info = json.load(open("models/cancel_threshold.json"))
    thr = float(thr_info["threshold"])
    y, p = test["cancelled"].to_numpy(), cancel.predict_proba(test[INPUT_COLUMNS])[:, 1]
    flag = (p >= thr).astype(int)
    out = ["# Part E — Serving, MLOps, monitoring and responsible AI\n",
           "Numbers come from `scripts/partE_responsible_ai.py`, `mlops/drift.py`, `mlops/pipeline_gates.py` and "
           "`tests/api_checks.py`; the command outputs are pasted verbatim in `docs/verification_log.md`.\n"]

    # ---------------- tasks 1-4 summary ----------------
    out.append("## 1. API\n")
    out.append("`app/main.py` (FastAPI): `GET /` welcome, `GET /health` -> `{\"status\": \"ok\"}`, `GET /info` (model names, versions, "
               "feature lists, live monitoring numbers), `POST /predict/eta` (`eta_minutes`, `model_version`), `POST /predict/cancel-risk` "
               f"(`cancel_probability`, `flag` at the saved threshold {thr:.2f}, `threshold`, `model_version`) and `POST /support/ask` "
               "(`answer`, `refused`, `sources` and the guardrail decisions: Part D input guard and harm policy, similarity-threshold "
               "guard, output guard). Request bodies are Pydantic models (`items >= 1`, `weather` one of three values, `city`, "
               "`payment_mode` restricted, `promo_used` 0/1), so a missing or invalid field returns 422. Both models are loaded "
               "once at start-up from `models/`; both saved pipelines start with `FunctionTransformer(build_features, "
               "kw_args={\"freq_counts\": freq_counts})`, so the service runs the training feature code with the training-set "
               "counts and cannot drift from training. The request accepts only the columns the Part B leakage register allows "
               "(no `prep_time_min`, no `rider_load`). `tests/api_checks.py` uses `with TestClient(app) as client:` so the start-up "
               "runs; its output (equality with the offline pipelines within 1e-9, the 422 cases, the refused injection) is in the "
               "verification log.\n")
    out.append("## 2. Packaging\n")
    out.append("`requirements.txt` pins every package the code imports (CPU-only PyTorch via `--extra-index-url "
               "https://download.pytorch.org/whl/cpu` at the top, which keeps the image small); `.gitignore` excludes `__pycache__/`, "
               "virtual environments, `chroma_store/` and `logs/`; `.dockerignore` keeps the build context small; the `Dockerfile` "
               "starts from `python:3.12-slim`, sets a working directory, copies and installs `requirements.txt` before copying the "
               "code (so the dependency layer is cached) and starts Uvicorn on host 0.0.0.0, port 8000. The Chroma store is "
               "gitignored and the language model is not in the image, so inside the container `/support/ask` returns the refusal "
               "string with `refused: true`; the build, run and `/health` evidence is in the verification log.\n")
    out.append("## 3. Release gates\n")
    out.append("`mlops/pipeline_gates.py` runs three gates and exits with status 1 if any fails: a data-quality gate on "
               "`data/train.csv` (no missing values after the pipeline's imputation, the feature count the model expects, a binary "
               "`cancelled` target, no constant input column, minority-class share at least 5 percent), a model gate (ETA test RMSE "
               "at least 30 percent below baseline; cancel-risk PR-AUC at least twice the positive rate; no NaN probabilities) and an "
               "output gate (cancel labels only 0 or 1; all ETA predictions positive). The verification log shows a passing run and "
               "a deliberately failing run (a training copy with `distance_km` constant). The 5 percent minority-share floor is a "
               "configurable constant because cancellation is a naturally rare event (about 6.5 percent): a fixed stricter floor "
               "would block every healthy release, so it is relaxed for rare targets rather than hard-coded.\n")
    out.append("## 4. Structured logging and metrics\n")
    out.append("Every prediction writes one JSON line to `logs/predictions.jsonl` (gitignored; sample lines are in the "
               "verification log) with timestamp, endpoint, model version, prediction, a confidence value (cancel-risk: the "
               "probability of the predicted class; support: the top retrieval similarity; ETA: none, a regression has no class "
               "probability) and latency in milliseconds. It never stores the raw request body, personal data or any key. "
               "`mlops/monitoring.py` keeps a counter (total predictions, total errors), a gauge (share of the last 100 "
               "cancel-risk predictions that were flagged) and a latency distribution. P50, P95 and P99 for 200 simulated requests "
               "are in the verification log. The P99 matters more than the average because it is the delay the slowest 1 in 100 "
               "customers actually experiences at checkout, and a few slow calls hide completely inside a healthy-looking mean.\n")

    # ---------------- task 5: drift ----------------
    out.append("## 5. Drift detection (`mlops/drift.py`)\n")
    out.append("Two-sample Kolmogorov-Smirnov test and PSI with 10 bins at the reference quantiles (duplicate edges dropped, the "
               "number of bins actually used is shown, 1e-4 added to empty bins; PSI = sum of (actual share - expected share) x "
               "ln(actual share / expected share)). `promo_used` has two values, so its quantile edges collapse to a single bin and "
               "its PSI is 0 by definition. `prep_time_min` and `rider_load` are excluded from the model by the leakage register "
               "but still monitored as data inputs. Flags: PSI below 0.1 no drift, 0.1 to 0.2 monitor, above 0.2 significant.\n")
    out.append(open("reports/partE_drift_tables.md").read())
    out.append("Retraining rule: if any model feature shows PSI above 0.2 for two consecutive weekly checks, or the model gate "
               "fails on the latest labelled week, the team retrains both models on the most recent data and releases them only "
               "after all three gates pass. A PSI between 0.1 and 0.2 opens a monitoring ticket and the check moves to daily.\n")

    # ---------------- task 6 (i): fairness ----------------
    rows = []
    for city, g in test.assign(p=p, flag=flag).groupby("city"):
        pos, neg = g["cancelled"] == 1, g["cancelled"] == 0
        rows.append({"city": city, "orders": len(g), "positives": int(pos.sum()), "selection rate": g["flag"].mean(),
                     "true-positive rate": g.loc[pos, "flag"].mean(), "false-positive rate": g.loc[neg, "flag"].mean(),
                     "precision": g.loc[g["flag"] == 1, "cancelled"].mean()})
    fair = pd.DataFrame(rows)
    dpd = fair["selection rate"].max() - fair["selection rate"].min()
    eod = fair["true-positive rate"].max() - fair["true-positive rate"].min()
    ratio = fair["selection rate"].min() / fair["selection rate"].max()
    out.append("## 6. Responsible AI\n")
    out.append(f"### (i) Fairness by city (test set, threshold {thr:.2f})\n")
    out.append(md_table(fair))
    out.append(f"\nDemographic parity difference (max - min selection rate) = **{dpd:.4f}**; equal-opportunity difference (max - min "
               f"true-positive rate) = **{eod:.4f}**; selection ratio (lowest / highest selection rate) = **{ratio:.4f}** "
               f"({'below 0.80: FLAGGED' if ratio < 0.8 else 'not below 0.80: not flagged'}).")
    out.append(f"Interpretation: each city has only {fair['positives'].min()} to {fair['positives'].max()} cancelled test orders, so "
               "one or two orders move a city's true-positive rate by several points; the differences are as likely to be noise as "
               "bias and must be re-checked on more data. City is not a model input except through distance and restaurants, but "
               "it can still act as a proxy. Mitigation: monitor these measures every month and, if a gap persists, set "
               "per-city thresholds that equalise the true-positive rate; the trade-off is a higher total cost, because each "
               "city then moves away from its own cost-optimal threshold, and the extra calls must be paid for.\n")

    # ---------------- task 6 (ii): privacy ----------------
    D, Q, N = "direct identifier", "quasi-identifier", "non-identifying"
    priv = [
        ("orders.csv", "order_id", D, "uniquely identifies one order and so one customer's purchase"),
        ("orders.csv", "customer_id", D, "identifies a customer account"),
        ("orders.csv", "restaurant_id", Q, "combined with time and distance can narrow down where someone lives or eats"),
        ("orders.csv", "order_ts", Q, "exact time of a person's order"),
        ("orders.csv", "city", Q, "location"),
        ("orders.csv", "items, prep_time_min, rider_load, weather, payment_mode, promo_used", N, "order attributes"),
        ("orders.csv", "order_value_inr, distance_km", Q, "rare values plus time can single out an order / home distance"),
        ("orders.csv", "delivery_time_min, cancelled, refund_issued", N, "outcomes"),
        ("restaurants.csv", "restaurant_id, cuisine, rating, avg_prep_min, price_tier", N, "business data, no person"),
        ("customers.csv", "customer_id", D, "identifies a customer account"),
        ("customers.csv", "city, monthly_orders, avg_order_value_inr, late_night_share", Q, "behavioural profile that can single a person out"),
        ("customers.csv", "promo_share", N, "aggregate share"),
        ("interactions.csv", "user_id", D, "identifies a panel user"),
        ("interactions.csv", "restaurant_id", Q, "preferences can reveal habits"),
        ("interactions.csv", "rating", N, "a score"),
        ("tickets.csv", "ticket_id", D, "links to one customer's complaint"),
        ("tickets.csv", "text", Q, "free text can contain names, numbers or addresses"),
        ("tickets.csv", "category", N, "label"),
        ("anomaly_truth.csv", "order_id", D, "identifies orders"),
        ("help_center.json", "doc_id, text", N, "public policy text"),
        ("golden_set.json", "question, expected_doc_id", N, "written test questions"),
    ]
    out.append("### (ii) Privacy\n")
    out.append(md_table(pd.DataFrame(priv, columns=["file", "column / key", "class", "reason"])))
    out.append("\nPseudonymisation replaces identifiers with a consistent token (for example a keyed hash) so records can still be "
               "linked, and whoever holds the key can re-identify them. Anonymisation removes or aggregates data irreversibly so "
               "that no one can re-identify a person, even with other data. Decision: prediction logs store **no identifiers at "
               "all** (not even pseudonymised): monitoring needs only model version, prediction, confidence and latency. If "
               "debugging ever needs to link a log line to an order, the order id would be stored as a keyed hash with the key "
               "in a secret store and a 30-day retention limit.\n")

    # ---------------- task 6 (iv): human oversight bands ----------------
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof = cross_val_predict(clone(cancel), train[INPUT_COLUMNS], train["cancelled"], cv=skf, method="predict_proba")[:, 1]
    t_msg = sweep_threshold(train["cancelled"].to_numpy(), oof, COST_MESSAGE)
    t_call = sweep_threshold(train["cancelled"].to_numpy(), oof, COST_CALL)
    assert abs(t_call - thr) < 1e-9, "call threshold should reproduce the Stage 2 threshold"
    bands = [("low", f"p < {t_msg:.2f}", "no action", p < t_msg, 0),
             ("medium", f"{t_msg:.2f} <= p < {t_call:.2f}", "proactive confirmation message", (p >= t_msg) & (p < t_call), COST_MESSAGE),
             ("high", f"p >= {t_call:.2f}", "human support call", p >= t_call, COST_CALL)]
    brow = []
    for name, rule, action, mask, unit in bands:
        n = mask.sum() / len(p) * 1000
        missed = ((mask) & (y == 1)).sum() / len(p) * 1000 if action == "no action" else 0.0
        brow.append({"band": name, "rule": rule, "action": action, "orders per 1,000": n,
                     "cancellations per 1,000 in band": ((mask) & (y == 1)).sum() / len(p) * 1000,
                     "action cost INR per 1,000": n * unit, "unflagged-cancellation cost INR per 1,000": missed * COST_FN})
    bands_df = pd.DataFrame(brow)
    out.append("### (iii) Documentation\n")
    out.append("`docs/model_card_eta.md` and `docs/model_card_cancel_risk.md` (intended use, training data, metrics overall and by "
               "segment, limitations and ethical considerations) and `docs/decisions.md` (decision records and a risk register).\n")
    out.append("### (iv) Human oversight\n")
    out.append(f"Band thresholds come from the Part B Stage 2 cost sweep on training out-of-fold probabilities: with the INR {COST_CALL} "
               f"cost of a call the cost-optimal threshold is {t_call:.2f} (the Stage 2 threshold); re-running the same sweep with an "
               f"automated message cost of INR {COST_MESSAGE} (assumption, see `docs/decisions.md`) gives {t_msg:.2f} (0.05 is the "
               "lowest threshold the sweep tests). Expected volumes on the test set, scaled to 1,000 orders:\n")
    out.append(md_table(bands_df, "{:.1f}"))
    out.append("\nA human calls only the high band; nobody is penalised automatically, and the medium band receives only a "
               "reversible message.\n")

    with open("reports/partE_serving_and_responsible_ai.md", "w") as f:
        f.write("\n".join(out) + "\n")

    # ---------------- model cards ----------------
    log = pd.read_csv("experiments/experiment_log.csv")
    fin = log[log.run_id == "FINAL"].iloc[0]
    ep = eta.predict(test[INPUT_COLUMNS])
    seg = pd.DataFrame({"city": test["city"], "band": pd.cut(test["distance_km"], DISTANCE_BINS, labels=DISTANCE_LABELS).astype(object),
                        "err": test["delivery_time_min"].to_numpy() - ep})
    seg["band"] = seg["band"].fillna("distance missing")
    seg_rmse = lambda g: pd.Series({"orders": len(g), "RMSE (min)": float(np.sqrt(np.mean(g["err"] ** 2)))})
    by_city = seg.groupby("city").apply(seg_rmse, include_groups=False).reset_index()
    by_band = seg.groupby("band").apply(seg_rmse, include_groups=False).reindex(DISTANCE_LABELS + ["distance missing"]).reset_index()
    card_eta = ["# Model card — delivery-time (ETA) model\n",
                "Generated by `scripts/partE_responsible_ai.py`.\n",
                "**Intended use.** Show customers an estimated delivery time at checkout and help operations plan riders. Not for "
                "rider pay, penalties or any decision about an individual rider or customer.\n",
                f"**Model.** `models/eta_pipeline.joblib`: `build_features` + preprocessing + {fin['model']} ({fin['params_json']}), "
                "chosen by 5-fold cross-validated RMSE among 41 logged runs (`experiments/experiment_log.csv`).\n",
                f"**Training data.** `data/train.csv`: {len(train):,} cleaned synthetic orders, 1 January to 30 April 2026, five "
                "cities; inputs limited to what is known at order time (no actual kitchen time, no rider load).\n",
                f"**Metrics (test set, {len(test):,} orders).** RMSE {fin['test_rmse']:.3f} min, MAE {fin['test_mae']:.3f} min, "
                f"R-squared {fin['test_r2']:.3f}; the training-mean baseline has RMSE "
                f"{float(np.sqrt(np.mean((test['delivery_time_min'] - train['delivery_time_min'].mean()) ** 2))):.3f} min.\n",
                "By city:\n", md_table(by_city), "\nBy distance band (short <= 2 km, medium 2-5 km, long > 5 km):\n", md_table(by_band),
                "\n**Limitations and ethical considerations.** Errors grow with distance and are largest when the distance is "
                "missing, so long or unknown-distance orders should show a range. The model cannot see kitchen delays or rider "
                "assignment. Trained on four months of synthetic data: seasonality, festivals and new cities are unseen. An "
                "optimistic estimate shifts the cost of lateness onto customers, so estimates should be monitored for systematic "
                "under-prediction by city.\n"]
    open("docs/model_card_eta.md", "w").write("\n".join(card_eta))

    pr_auc, roc = average_precision_score(y, p), roc_auc_score(y, p)
    tp, fp_, fn = int(((flag == 1) & (y == 1)).sum()), int(((flag == 1) & (y == 0)).sum()), int(((flag == 0) & (y == 1)).sum())
    card_c = ["# Model card — cancellation-risk model\n",
              "Generated by `scripts/partE_responsible_ai.py`.\n",
              "**Intended use.** Flag orders at placement time that are likely to be cancelled, so operations can confirm them "
              "(message or call, see the oversight bands in the Part E report). Not for refusing service, changing prices or "
              "judging a customer.\n",
              f"**Model.** `models/cancel_pipeline.joblib`: `build_features` + preprocessing + {thr_info['model']}; threshold "
              f"{thr:.2f} in `models/cancel_threshold.json`, chosen by business cost (missed cancellation INR {COST_FN}, needless "
              f"call INR {COST_CALL}) on training out-of-fold predictions.\n",
              f"**Training data.** `data/train.csv`: {len(train):,} orders, {train['cancelled'].mean():.1%} cancelled; leak-free "
              "inputs only (no refund flag, no delivery time, no rider load, no actual kitchen time).\n",
              f"**Metrics (test set).** PR-AUC {pr_auc:.3f} (no-skill {y.mean():.3f}), ROC-AUC {roc:.3f}; at threshold {thr:.2f}: "
              f"recall {tp / (tp + fn):.3f}, precision {tp / max(tp + fp_, 1):.3f}, cost INR "
              f"{(COST_FN * fn + COST_CALL * fp_) / len(y) * 1000:.0f} per 1,000 orders.\n",
              "By city (fairness view):\n", md_table(fair),
              "\n**Limitations and ethical considerations.** Precision is low (most flagged orders complete), so a flag must "
              "never be treated as a judgement about the customer; the action is a reversible confirmation. Cash on delivery "
              "raises the score: this reflects the data, not intent, and payment mode must not be used to deny service. Each "
              "city has few positives, so fairness measures are noisy and must be re-checked on more data.\n"]
    open("docs/model_card_cancel_risk.md", "w").write("\n".join(card_c))
    print(f"fairness: DPD {dpd:.4f} EOD {eod:.4f} ratio {ratio:.4f} | bands message {t_msg:.2f} call {t_call:.2f}")
    print("wrote reports/partE_serving_and_responsible_ai.md, docs/model_card_eta.md, docs/model_card_cancel_risk.md")


if __name__ == "__main__":
    main()
