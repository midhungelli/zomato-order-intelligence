"""Part B Stage 2: cancellation-risk classifier for a rare event, tasks 9 to 16.

Run from the repository root:   PYTHONPATH=. python scripts/partB_cancel_risk.py
Writes models/cancel_pipeline.joblib, models/cancel_threshold.json and reports/partB_cancel_risk.md.
Every choice (approach, threshold) is made on the training set (cross-validation / out-of-fold predictions);
test-set figures are reported only after each choice has been made.
"""
import json
import warnings

import joblib
import numpy as np
import pandas as pd
import shap
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text
from xgboost import XGBClassifier

from src.features import (CATEGORICAL_FEATURES, INPUT_COLUMNS, NUMERIC_FEATURES, build_features, make_pipeline,
                          make_preprocessor, training_freq_counts)
from src.reporting import file_size_mb, md_table, sha256_file

warnings.filterwarnings("ignore", category=UserWarning)
SEED = 42
TARGET = "cancelled"
COST_FN, COST_FP = 120, 15  # INR: missed cancellation (wasted rider dispatch) vs needless confirmation call


def cost_per_1000(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return (COST_FN * fn + COST_FP * fp) / len(y) * 1000


def metrics_at(y, proba, thr):
    pred = (proba >= thr).astype(int)
    return {"threshold": thr, "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred)), "f1": float(f1_score(y, pred)),
            "cost_inr_per_1000": float(cost_per_1000(y, pred)), "cm": confusion_matrix(y, pred, labels=[0, 1])}


def cm_table(cm):
    return md_table(pd.DataFrame({"": ["actual 0 (completed)", "actual 1 (cancelled)"],
                                  "predicted 0": cm[:, 0], "predicted 1": cm[:, 1]}))


def leaky_features(df, freq_counts):
    """Demonstration only (task 10): the normal features PLUS two post-outcome columns."""
    out = build_features(df, freq_counts)
    out["refund_issued"] = df["refund_issued"].to_numpy(dtype=float)
    out["delivery_time_min"] = df["delivery_time_min"].to_numpy(dtype=float)
    return out


def main():
    train = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")
    X, y = train[INPUT_COLUMNS], train[TARGET]
    X_test, y_test = test[INPUT_COLUMNS], test[TARGET]
    freq = training_freq_counts(train)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    out = ["# Part B Stage 2 — Cancellation-risk classifier\n",
           "Every number below is printed or written by `scripts/partB_cancel_risk.py` "
           "(run: `PYTHONPATH=. python scripts/partB_cancel_risk.py`).\n",
           f"Business costs: a missed cancellation (false negative) costs **INR {COST_FN}**; a needless confirmation call "
           f"(false positive) costs **INR {COST_FP}**.\n"]

    # ---------------- Task 9: framing and imbalance ----------------
    pos_rate_tr, pos_rate_te = float(y.mean()), float(y_test.mean())
    dummy_acc = float((y_test == 0).mean())
    out.append("## 9. Framing and imbalance diagnostics\n")
    out.append("Positive class = `cancelled = 1` (the order is cancelled).\n")
    out.append(md_table(pd.DataFrame([
        {"set": "train", "cancelled (1)": int(y.sum()), "completed (0)": int((y == 0).sum()), "positive rate": pos_rate_tr},
        {"set": "test", "cancelled (1)": int(y_test.sum()), "completed (0)": int((y_test == 0).sum()), "positive rate": pos_rate_te}])))
    out.append(f"\n- A 'never cancelled' dummy classifier scores accuracy **{dummy_acc:.4f}** on the test set while catching zero cancellations.")
    out.append(f"- A no-skill classifier has precision-recall AUC equal to the positive rate: **{pos_rate_te:.4f}** (test).")
    out.append("- Accuracy is dominated by the 93 percent majority class, and ROC-AUC rewards ranking the many easy negatives, so both look "
               "good even for weak models. Precision-recall AUC focuses on how well the rare cancellations are found and how many flags "
               "are false, which is what the operations cost depends on, so it is the headline metric.\n")
    print(f"positive rate train {pos_rate_tr:.4f} test {pos_rate_te:.4f} | dummy accuracy {dummy_acc:.4f}")

    # ---------------- Task 10: leakage audit ----------------
    leak_num = NUMERIC_FEATURES + ["refund_issued", "delivery_time_min"]
    leak_pre = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), leak_num),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False))]), CATEGORICAL_FEATURES)])
    leak_pipe = Pipeline([("features", FunctionTransformer(leaky_features, kw_args={"freq_counts": freq})),
                          ("preprocess", leak_pre), ("model", LogisticRegression(max_iter=1000))])
    cols_leak = INPUT_COLUMNS + ["refund_issued", "delivery_time_min"]
    leak_pipe.fit(train[cols_leak], y)
    leak_auc = float(roc_auc_score(y_test, leak_pipe.predict_proba(test[cols_leak])[:, 1]))
    clean_lr = make_pipeline(LogisticRegression(max_iter=1000), freq, drop_first=True).fit(X, y)
    clean_auc = float(roc_auc_score(y_test, clean_lr.predict_proba(X_test)[:, 1]))
    out.append("## 10. Leakage audit with evidence\n")
    out.append(f"A plain logistic regression trained **with** `refund_issued` and `delivery_time_min` reaches test ROC-AUC "
               f"**{leak_auc:.4f}**; the same model without them reaches **{clean_auc:.4f}** (both reporting figures). "
               "The near-perfect score is fake: every cancelled order has `refund_issued = 1` by construction, and the delivery time "
               "only exists once the order has been delivered. Neither is known when the order is placed, which is when the risk "
               "score is needed, so both are removed. Everything that follows uses the leak-free feature set of Stage 1.\n")
    out.append("Additions to the leakage register (Stage 1 register still applies):\n")
    out.append(md_table(pd.DataFrame([
        ("refund_issued", "EXCLUDED", "recorded after the outcome; equals 1 for every cancellation (direct leak)"),
        ("delivery_time_min", "EXCLUDED", "only known after delivery; for this task it is a post-outcome value"),
        ("prep_time_min", "EXCLUDED", "same decision as Stage 1: actual kitchen time is not known at order time"),
        ("rider_load", "EXCLUDED", "same decision as Stage 1: rider assignment happens after the order is placed"),
        ("cancelled", "target", "the value being predicted")], columns=["column", "decision", "reason"])))
    print(f"leakage demo ROC-AUC with leaks {leak_auc:.4f} vs leak-free {clean_auc:.4f}")

    # ---------------- Task 11: logistic regression ----------------
    out.append("\n## 11. Logistic regression\n")
    out.append("Default settings (only `max_iter` raised to 1000 so the solver always converges), threshold 0.5, test set:\n")
    p_lr = clean_lr.predict_proba(X_test)[:, 1]
    m = metrics_at(y_test, p_lr, 0.5)
    tn, fp, fn, tp = m["cm"].ravel()
    hand_p, hand_r = tp / (tp + fp) if (tp + fp) else 0.0, tp / (tp + fn)
    hand_f1 = 2 * hand_p * hand_r / (hand_p + hand_r) if (hand_p + hand_r) else 0.0
    assert abs(hand_p - m["precision"]) < 1e-12 and abs(hand_r - m["recall"]) < 1e-12 and abs(hand_f1 - m["f1"]) < 1e-12
    out.append(cm_table(m["cm"]))
    out.append(f"\nPrecision {m['precision']:.4f}, recall {m['recall']:.4f}, F1 {m['f1']:.4f}. Checked by hand from the cells: "
               f"precision = TP/(TP+FP) = {tp}/{tp + fp} = {hand_p:.4f}; recall = TP/(TP+FN) = {tp}/{tp + fn} = {hand_r:.4f}; "
               f"F1 = 2PR/(P+R) = {hand_f1:.4f} — equal to the library values (asserted).\n")
    five = pd.DataFrame({"order_id": test["order_id"].head(5), "predicted probability": p_lr[:5],
                         "class at 0.5": (p_lr[:5] >= 0.5).astype(int), "actual": y_test.head(5).to_numpy()})
    out.append("Class prediction vs predicted probability for five test orders: `predict` only says yes/no at a fixed 0.5 cut, "
               "while `predict_proba` gives the risk itself, which can be compared with any threshold:\n")
    out.append(md_table(five))
    bal_lr = make_pipeline(LogisticRegression(max_iter=1000, class_weight="balanced"), freq, drop_first=True).fit(X, y)
    mb = metrics_at(y_test, bal_lr.predict_proba(X_test)[:, 1], 0.5)
    out.append("\nWith `class_weight=\"balanced\"` (weights inversely proportional to class frequency):\n")
    out.append(cm_table(mb["cm"]))
    out.append(f"\nPrecision {mb['precision']:.4f}, recall {mb['recall']:.4f}, F1 {mb['f1']:.4f}: balancing trades precision for a much higher recall.\n")
    print(f"LR default P {m['precision']:.3f} R {m['recall']:.3f} | balanced P {mb['precision']:.3f} R {mb['recall']:.3f}")

    # ---------------- Task 12: five approaches, resampling inside the folds ----------------
    neg_pos = float((y == 0).sum() / (y == 1).sum())
    approaches = {
        "(a) logistic regression, default": make_pipeline(LogisticRegression(max_iter=1000), freq, drop_first=True),
        "(b) logistic regression, class weights": make_pipeline(LogisticRegression(max_iter=1000, class_weight="balanced"), freq, drop_first=True),
        "(c) logistic regression + SMOTE in each training fold": ImbPipeline([
            ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq})),
            ("preprocess", make_preprocessor(drop_first=True)),
            ("smote", SMOTE(random_state=SEED)),
            ("model", LogisticRegression(max_iter=1000))]),
        "(d) random forest, class weights": make_pipeline(RandomForestClassifier(
            n_estimators=300, min_samples_leaf=5, class_weight="balanced", random_state=SEED, n_jobs=-1), freq, drop_first=False),
        "(e) XGBoost, scale_pos_weight": make_pipeline(XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.9, colsample_bytree=0.9,
            scale_pos_weight=neg_pos, eval_metric="logloss", random_state=SEED, n_jobs=4), freq, drop_first=False),
    }
    scoring = {"precision": "precision", "recall": "recall", "f1": "f1", "pr_auc": "average_precision", "roc_auc": "roc_auc"}
    rows = []
    for name, pipe in approaches.items():
        r = cross_validate(pipe, X, y, cv=skf, scoring=scoring, n_jobs=1)
        rows.append({"approach": name, "precision": r["test_precision"].mean(), "recall": r["test_recall"].mean(),
                     "f1": r["test_f1"].mean(), "pr_auc": r["test_pr_auc"].mean(), "pr_auc_fold_sd": r["test_pr_auc"].std(),
                     "roc_auc": r["test_roc_auc"].mean()})
        print(f"{name}: PR-AUC {rows[-1]['pr_auc']:.4f} +/- {rows[-1]['pr_auc_fold_sd']:.4f}")
    comp = pd.DataFrame(rows).sort_values("pr_auc", ascending=False).reset_index(drop=True)
    best_name = comp.loc[0, "approach"]
    gap = comp.loc[0, "pr_auc"] - comp.loc[1, "pr_auc"]
    near_tie = gap < comp.loc[0, "pr_auc_fold_sd"]
    out.append("## 12. Five approaches compared (stratified 5-fold CV on the training set, shuffle, random_state=42)\n")
    out.append("SMOTE sits inside an `imblearn.pipeline.Pipeline` after preprocessing, so it oversamples only the training part of "
               "each fold; the validation fold (and the test set) are never oversampled. `scale_pos_weight` = negatives/positives "
               f"in the training labels = {neg_pos:.3f}.\n")
    out.append(md_table(comp))
    out.append(f"\nChosen by the stated criterion (highest mean CV precision-recall AUC): **{best_name}**. "
               + (f"The gap to the runner-up ({comp.loc[1, 'approach']}) is {gap:.4f}, smaller than one fold standard deviation "
                  f"({comp.loc[0, 'pr_auc_fold_sd']:.4f}), so this is effectively a near-tie; the stated criterion still decides."
                  if near_tie else f"Its lead over the runner-up is {gap:.4f}, larger than one fold standard deviation.") + "\n")

    # Sensitivity check: what the excluded rider_load would add (evidence for the leakage decision, not used for any choice)
    def with_extra(df, freq_counts, extra):
        o = build_features(df, freq_counts)
        for c in extra:
            o[c] = df[c].to_numpy(dtype=float)
        return o
    sens_pre = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), NUMERIC_FEATURES + ["rider_load"]),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False))]), CATEGORICAL_FEATURES)])
    sens_pipe = Pipeline([("features", FunctionTransformer(with_extra, kw_args={"freq_counts": freq, "extra": ["rider_load"]})),
                          ("preprocess", sens_pre), ("model", LogisticRegression(max_iter=1000))])
    sens = cross_validate(sens_pipe, train[INPUT_COLUMNS + ["rider_load"]], y, cv=skf, scoring="average_precision")["test_score"]
    out.append(f"\nSensitivity check: the brief's reference run reports a mean precision-recall AUC of about 0.26. Approach (a) "
               f"with `rider_load` added back scores **{sens.mean():.4f} +/- {sens.std():.4f}** on the same folds, so the lower "
               "figures above come from the leakage decision, not from an error. `rider_load` stays excluded: the rider is assigned "
               "after the order is placed, so the value is not available when the risk score is needed. Its predictive value is "
               "recorded here so the trade-off is visible.\n")
    print(f"sensitivity: approach (a) + rider_load PR-AUC {sens.mean():.4f} +/- {sens.std():.4f}")

    # ---------------- Task 13: decision tree and pruning ----------------
    def tree_pipe(**kw):
        return make_pipeline(DecisionTreeClassifier(criterion="gini", random_state=SEED, **kw), freq, drop_first=False)
    full_tree, pruned = tree_pipe().fit(X, y), tree_pipe(max_depth=4, min_samples_leaf=20).fit(X, y)
    tr_rows = []
    for name, pipe in [("unpruned (no depth limit)", full_tree), ("pruned (max_depth=4, min_samples_leaf=20)", pruned)]:
        a_tr = average_precision_score(y, pipe.predict_proba(X)[:, 1])
        a_te = average_precision_score(y_test, pipe.predict_proba(X_test)[:, 1])
        tr_rows.append({"tree": name, "train PR-AUC": a_tr, "test PR-AUC": a_te, "train - test gap": a_tr - a_te})
    p1 = float(y.mean())
    gini_hand = 1 - (p1 ** 2 + (1 - p1) ** 2)
    gini_lib = float(pruned.named_steps["model"].tree_.impurity[0])
    assert abs(gini_hand - gini_lib) < 1e-9, "root Gini mismatch"
    rules = export_text(pruned.named_steps["model"], feature_names=list(pruned.named_steps["preprocess"].get_feature_names_out()), max_depth=4)
    out.append("## 13. Interpretable tree and pruning\n")
    out.append(md_table(pd.DataFrame(tr_rows)))
    out.append(f"\nThe unpruned tree memorises the training set (train PR-AUC {tr_rows[0]['train PR-AUC']:.3f}) and generalises poorly; "
               f"pruning shrinks the train-test gap from {tr_rows[0]['train - test gap']:.3f} to {tr_rows[1]['train - test gap']:.3f}.")
    out.append(f"Root Gini impurity by hand: 1 - (p1^2 + p0^2) with p1 = {p1:.6f} gives **{gini_hand:.10f}**; library root impurity "
               f"**{gini_lib:.10f}** (equal within 1e-9, asserted).\n")
    out.append("Pruned tree rules (depth at most 4):\n")
    out.append("```text\n" + rules + "```\n")
    print(f"root gini hand {gini_hand:.10f} lib {gini_lib:.10f}")

    # ---------------- Task 14: threshold by business cost (training out-of-fold) ----------------
    chosen_pipe = approaches[best_name]
    oof = cross_val_predict(chosen_pipe, X, y, cv=skf, method="predict_proba")[:, 1]
    thresholds = np.round(np.arange(0.05, 0.951, 0.01), 2)
    sweep = pd.DataFrame([{"threshold": t, **{k: v for k, v in metrics_at(y, oof, t).items() if k != "cm"}} for t in thresholds])
    best_thr = float(sweep.loc[sweep["cost_inr_per_1000"].idxmin(), "threshold"])
    final_cancel = clone(chosen_pipe).fit(X, y)
    p_test = final_cancel.predict_proba(X_test)[:, 1]
    at_best, at_half = metrics_at(y_test, p_test, best_thr), metrics_at(y_test, p_test, 0.5)
    json.dump({"threshold": best_thr, "model": best_name, "cost_fn_inr": COST_FN, "cost_fp_inr": COST_FP,
               "chosen_on": "training-set out-of-fold predicted probabilities (stratified 5-fold, seed 42)",
               "oof_cost_inr_per_1000": float(sweep["cost_inr_per_1000"].min())},
              open("models/cancel_threshold.json", "w"), indent=2)
    out.append("## 14. Threshold tuning by business cost\n")
    out.append("Expected cost per 1,000 orders = (120 x FN + 15 x FP) / orders x 1,000, swept over thresholds 0.05 to 0.95 (step 0.01) "
               "on **training out-of-fold** probabilities of the chosen model (every 5th threshold shown):\n")
    out.append(md_table(sweep.iloc[::5].reset_index(drop=True)))
    out.append(f"\nLowest training cost at threshold **{best_thr:.2f}** (INR {sweep['cost_inr_per_1000'].min():.1f} per 1,000 orders), "
               "saved to `models/cancel_threshold.json`. That fixed threshold applied once to the test set:\n")
    out.append(md_table(pd.DataFrame([
        {"threshold": best_thr, "cost INR per 1,000": at_best["cost_inr_per_1000"], "recall": at_best["recall"], "precision": at_best["precision"]},
        {"threshold": 0.5, "cost INR per 1,000": at_half["cost_inr_per_1000"], "recall": at_half["recall"], "precision": at_half["precision"]}])))
    out.append(f"\nConfusion matrix at {best_thr:.2f}:\n")
    out.append(cm_table(at_best["cm"]))
    out.append("\nConfusion matrix at 0.5:\n")
    out.append(cm_table(at_half["cm"]))
    out.append(f"\nA missed cancellation costs 8 times a needless call, so the cost-optimal threshold sits well below 0.5 and saves "
               f"INR {at_half['cost_inr_per_1000'] - at_best['cost_inr_per_1000']:.1f} per 1,000 test orders compared with 0.5.\n")
    print(f"threshold {best_thr:.2f} | test cost {at_best['cost_inr_per_1000']:.1f} vs 0.5 {at_half['cost_inr_per_1000']:.1f} | "
          f"test PR-AUC {average_precision_score(y_test, p_test):.4f}")

    # ---------------- Task 15: SHAP ----------------
    xgb_name = "(e) XGBoost, scale_pos_weight"
    xgb_pipe = final_cancel if best_name == xgb_name else clone(approaches[xgb_name]).fit(X, y)
    prep = Pipeline(xgb_pipe.steps[:-1])
    Xt = np.asarray(prep.transform(X_test), dtype=float)
    names = list(prep.named_steps["preprocess"].get_feature_names_out())
    booster = xgb_pipe.named_steps["model"]
    explainer = shap.TreeExplainer(booster)
    sv = np.asarray(explainer.shap_values(Xt))
    base = float(np.ravel(explainer.expected_value)[0])
    margin = booster.predict(Xt, output_margin=True)
    glob = pd.Series(np.abs(sv).mean(axis=0), index=names).sort_values(ascending=False).head(5)
    proba_x = booster.predict_proba(Xt)[:, 1]
    order = np.argsort(proba_x)
    typical = float(np.median(proba_x))
    picks = {"highest predicted risk": int(order[-1]), "near the median": int(order[len(order) // 2]), "lowest predicted risk": int(order[0])}
    out.append("## 15. Explanation with SHAP (XGBoost, tree explainer, test set)\n")
    out.append(f"{'The XGBoost model is the chosen model.' if best_name == xgb_name else 'XGBoost is not the chosen model, so it was fitted separately (same settings as approach (e)) for this task.'} "
               "Global importance = mean absolute SHAP value (log-odds units):\n")
    out.append(md_table(pd.DataFrame({"feature": glob.index, "mean absolute SHAP": glob.values})))
    out.append(f"\nBase value (expected log-odds) = **{base:.4f}**.\n")
    for label, i in picks.items():
        contrib = pd.Series(sv[i], index=names)
        top = contrib.reindex(contrib.abs().sort_values(ascending=False).index).head(3)
        total = base + sv[i].sum()
        assert abs(total - float(margin[i])) < 1e-4, "SHAP additivity failed"
        oid = int(test["order_id"].iloc[i])
        out.append(f"**Order {oid} ({label})** — predicted cancellation probability {proba_x[i]:.3f}; base {base:.4f} + sum of SHAP "
                   f"{sv[i].sum():+.4f} = {total:.4f} = raw margin {float(margin[i]):.4f} (asserted within 1e-4).\n")
        out.append(md_table(pd.DataFrame({"feature": top.index, "SHAP (log-odds)": top.values})))
        push = ", ".join(f"{k.split('__')[-1]} {'raises' if v > 0 else 'lowers'} it" for k, v in top.items())
        out.append(f"\nIn plain words: this order's risk is {'higher than' if proba_x[i] > typical * 1.25 else ('close to' if proba_x[i] > typical * 0.8 else 'lower than')} "
                   f"the model's typical (median) order score of {typical:.3f} because {push}.\n")
    print("SHAP additivity passed for 3 orders; top global:", ", ".join(glob.index[:3]))

    # ---------------- Task 16: artefact ----------------
    path = "models/cancel_pipeline.joblib"
    joblib.dump(final_cancel, path, compress=3)
    size = file_size_mb(path)
    assert size < 25, "cancel artefact too large"
    first = final_cancel.steps[0]
    assert first[0] == "features" and first[1].func is build_features
    out.append("## 16. Artefact\n")
    out.append(f"- `models/cancel_pipeline.joblib` = the chosen approach ({best_name}) refit on the whole training set, with "
               f"`build_features` as its first step (as in Stage 1 task 2): **{size:.3f} MB**, SHA-256 `{sha256_file(path)}`.")
    out.append(f"- `models/cancel_threshold.json`: threshold {best_thr:.2f}. Load model files only from this trusted repository.\n")
    with open("reports/partB_cancel_risk.md", "w") as f:
        f.write("\n".join(out) + "\n")
    print(f"saved {path} {size:.3f} MB | wrote reports/partB_cancel_risk.md")


if __name__ == "__main__":
    main()
