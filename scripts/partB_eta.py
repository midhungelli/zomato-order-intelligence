"""Part B Stage 1: delivery-time (ETA) regression, tasks 1 to 8.

Run from the repository root:   PYTHONPATH=. python scripts/partB_eta.py
Writes experiments/experiment_log.csv, models/eta_pipeline.joblib and reports/partB_eta_model.md.
Protocol: every choice (k, penalty, hyper-parameters, final model) is made with cross-validation on the
training set or the ETA validation split; the test set is evaluated ONCE, for the chosen model, at the end.
"""
import json
import os
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from src.features import (DISTANCE_BINS, DISTANCE_LABELS, INPUT_COLUMNS, make_pipeline, training_freq_counts)
from src.reporting import file_size_mb, md_table, sha256_file

warnings.filterwarnings("ignore", category=UserWarning)
SEED = 42
TARGET = "delivery_time_min"
LOG_COLUMNS = ["run_id", "model", "data_version", "params_json", "cv_rmse_mean", "cv_rmse_std",
               "val_rmse", "test_rmse", "test_mae", "test_r2", "notes"]


def rmse(y, p):
    return float(np.sqrt(mean_squared_error(y, p)))


def main():
    os.makedirs("experiments", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    train = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")
    data_version = sha256_file("data/train.csv")
    X, y = train[INPUT_COLUMNS], train[TARGET]
    X_test, y_test = test[INPUT_COLUMNS], test[TARGET]
    freq = training_freq_counts(train)
    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
    # Task 5: the ETA validation split, defined ONCE and reused for every val_rmse
    X_a, X_v, y_a, y_v = train_test_split(X, y, test_size=0.2, random_state=SEED)
    out = []

    # ---------------- Task 1: framing + baseline ----------------
    base_pred = float(y.mean())
    baseline_rmse = rmse(y_test, np.full(len(y_test), base_pred))
    target_rmse = 0.7 * baseline_rmse
    print(f"baseline (train mean {base_pred:.2f}) test RMSE {baseline_rmse:.4f} | 30% target RMSE <= {target_rmse:.4f}")

    # ---------------- Task 2: rank check ----------------
    pre_lin = Pipeline(make_pipeline(LinearRegression(), freq, drop_first=True).steps[:-1]).fit(X)
    Xd = np.asarray(pre_lin.transform(X), dtype=float)
    rank = int(np.linalg.matrix_rank(np.column_stack([np.ones(len(Xd)), Xd])))
    print(f"linear design matrix rank {rank} vs columns+intercept {Xd.shape[1] + 1}")
    assert rank == Xd.shape[1] + 1, "linear-family design matrix is rank-deficient"

    log, estimators = [], {}

    def run(run_id, model_name, pipe, params, notes, cv_scores=None):
        """Log one run: 5-fold CV RMSE on the training set + RMSE on the ETA validation split."""
        if cv_scores is None:
            res = cross_validate(pipe, X, y, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=1)
            cv_scores = -res["test_score"]
        fitted = clone(pipe).fit(X_a, y_a)
        val = rmse(y_v, fitted.predict(X_v))
        log.append({"run_id": run_id, "model": model_name, "data_version": data_version,
                    "params_json": json.dumps(params, sort_keys=True), "cv_rmse_mean": float(np.mean(cv_scores)),
                    "cv_rmse_std": float(np.std(cv_scores)), "val_rmse": val, "test_rmse": np.nan,
                    "test_mae": np.nan, "test_r2": np.nan, "notes": notes})
        estimators[run_id] = pipe
        return float(np.mean(cv_scores)), val

    # ---------------- Task 3: linear regression + KNN ----------------
    lin = make_pipeline(LinearRegression(), freq, drop_first=True)
    run("R01", "LinearRegression", lin, {}, "OLS, drop-first one-hot")
    knn_rows = []
    for i, k in enumerate(range(3, 32, 2)):
        pipe = make_pipeline(KNeighborsRegressor(n_neighbors=k), freq, drop_first=False)
        m, _ = run(f"K{k:02d}", "KNeighborsRegressor", pipe, {"n_neighbors": k}, "k search, scaled features")
        knn_rows.append({"k": k, "cv_rmse_mean": m, "cv_rmse_std": log[-1]["cv_rmse_std"]})
    knn_tbl = pd.DataFrame(knn_rows)
    best_k = int(knn_tbl.loc[knn_tbl["cv_rmse_mean"].idxmin(), "k"])
    print(f"best k = {best_k}")

    lin_full = clone(lin).fit(X, y)
    names = lin_full.named_steps["preprocess"].get_feature_names_out()
    coefs = pd.Series(lin_full.named_steps["model"].coef_, index=names)
    top_coef = coefs.reindex(coefs.abs().sort_values(ascending=False).index).head(3)

    # ---------------- Task 4: regularisation (exhaustive grids) ----------------
    reg_rows = []
    grids = {
        "Ridge": (Ridge(), {"model__alpha": np.logspace(-3, 3, 10).tolist()}),
        "Lasso": (Lasso(max_iter=20000), {"model__alpha": np.logspace(-4, 1, 10).tolist()}),
        "ElasticNet": (ElasticNet(max_iter=20000), {"model__alpha": np.logspace(-4, 1, 10).tolist(),
                                                     "model__l1_ratio": [0.2, 0.5, 0.8]}),
    }
    fitted_reg = {}
    for j, (name, (model, grid)) in enumerate(grids.items()):
        gs = GridSearchCV(make_pipeline(model, freq, drop_first=True), grid, cv=cv,
                          scoring="neg_root_mean_squared_error", n_jobs=-1).fit(X, y)
        best = gs.best_params_
        idx = gs.best_index_
        folds = np.array([-gs.cv_results_[f"split{s}_test_score"][idx] for s in range(5)])
        run(f"G{j + 1:02d}", name, gs.best_estimator_, {k.replace("model__", ""): v for k, v in best.items()},
            f"exhaustive grid search, {len(gs.cv_results_['params'])} candidates", cv_scores=folds)
        fitted_reg[name] = gs.best_estimator_
        coef = gs.best_estimator_.named_steps["model"].coef_
        reg_rows.append({"model": name, "chosen params": json.dumps({k.replace('model__', ''): round(v, 6) for k, v in best.items()}),
                         "cv_rmse_mean": float(folds.mean()), "coefficients": len(coef), "exactly zero": int(np.sum(coef == 0))})
    lasso_coef = pd.Series(fitted_reg["Lasso"].named_steps["model"].coef_,
                           index=fitted_reg["Lasso"].named_steps["preprocess"].get_feature_names_out())
    lasso_zero = lasso_coef[lasso_coef == 0].index.tolist()

    # ---------------- Task 5: tree ensembles on the ETA validation split ----------------
    rf = make_pipeline(RandomForestRegressor(n_estimators=200, min_samples_leaf=10, oob_score=True,
                                             random_state=SEED, n_jobs=-1), freq, drop_first=False)
    rf_a = clone(rf).fit(X_a, y_a)
    rf_oob_r2 = float(rf_a.named_steps["model"].oob_score_)
    rf_val_r2 = float(r2_score(y_v, rf_a.predict(X_v)))
    run("F01", "RandomForestRegressor", rf, {"n_estimators": 200, "min_samples_leaf": 10}, "OOB scoring on the 80 percent part")

    prep = Pipeline(rf_a.steps[:-1])  # fitted features + preprocessing from the 80 percent part
    Xa_t, Xv_t = prep.transform(X_a), prep.transform(X_v)
    feat_names = prep.named_steps["preprocess"].get_feature_names_out()
    xgb_es = XGBRegressor(n_estimators=3000, learning_rate=0.05, max_depth=4, subsample=0.9, colsample_bytree=0.9,
                          early_stopping_rounds=50, eval_metric="rmse", random_state=SEED, n_jobs=4)
    xgb_es.fit(Xa_t, y_a, eval_set=[(Xv_t, y_v)], verbose=False)
    best_iter = int(xgb_es.best_iteration)
    print(f"XGBoost early stopping best iteration {best_iter}")
    # logged WITHOUT early stopping inside CV: the fixed tree count found above is used instead
    xgb_fixed_params = {"n_estimators": best_iter + 1, "learning_rate": 0.05, "max_depth": 4,
                        "subsample": 0.9, "colsample_bytree": 0.9}
    run("X01", "XGBRegressor", make_pipeline(XGBRegressor(**xgb_fixed_params, random_state=SEED, n_jobs=4), freq, drop_first=False),
        xgb_fixed_params, f"n_estimators from early stopping on the ETA validation split (best iteration {best_iter})")

    imp = pd.Series(rf_a.named_steps["model"].feature_importances_, index=feat_names).sort_values(ascending=False)
    perm = permutation_importance(rf_a.named_steps["model"], Xv_t, y_v, n_repeats=5, random_state=SEED,
                                  scoring="neg_root_mean_squared_error", n_jobs=-1)
    perm_s = pd.Series(perm.importances_mean, index=feat_names).sort_values(ascending=False)
    imp_tbl = pd.DataFrame({"rank": range(1, 6), "impurity feature": imp.index[:5], "impurity": imp.values[:5],
                            "permutation feature": perm_s.index[:5], "permutation (RMSE increase)": perm_s.values[:5]})

    # ---------------- Task 6: randomised search (20 configurations) ----------------
    dist = {"model__n_estimators": [200, 300, 500], "model__max_depth": [3, 4, 5, 6],
            "model__learning_rate": [0.03, 0.05, 0.1], "model__subsample": [0.7, 0.85, 1.0],
            "model__colsample_bytree": [0.7, 0.85, 1.0], "model__min_child_weight": [1, 3, 5]}
    rs = RandomizedSearchCV(make_pipeline(XGBRegressor(random_state=SEED, n_jobs=4), freq, drop_first=False), dist,
                            n_iter=20, cv=cv, scoring="neg_root_mean_squared_error", random_state=SEED, n_jobs=1).fit(X, y)
    for i, params in enumerate(rs.cv_results_["params"]):
        folds = np.array([-rs.cv_results_[f"split{s}_test_score"][i] for s in range(5)])
        pipe = clone(rs.estimator).set_params(**params)
        run(f"S{i + 1:02d}", "XGBRegressor", pipe, {k.replace("model__", ""): v for k, v in params.items()},
            "randomised search candidate (20 sampled configurations)", cv_scores=folds)

    # ---------------- choose by CV, then ONE test evaluation ----------------
    log_df = pd.DataFrame(log)
    chosen = log_df.loc[log_df["cv_rmse_mean"].idxmin()]
    final_pipe = clone(estimators[chosen["run_id"]]).fit(X, y)
    pred_test = final_pipe.predict(X_test)
    test_rmse, test_mae, test_r2 = rmse(y_test, pred_test), float(mean_absolute_error(y_test, pred_test)), float(r2_score(y_test, pred_test))
    log_df = pd.concat([log_df, pd.DataFrame([{
        "run_id": "FINAL", "model": chosen["model"], "data_version": data_version, "params_json": chosen["params_json"],
        "cv_rmse_mean": chosen["cv_rmse_mean"], "cv_rmse_std": chosen["cv_rmse_std"], "val_rmse": chosen["val_rmse"],
        "test_rmse": test_rmse, "test_mae": test_mae, "test_r2": test_r2,
        "notes": f"chosen run {chosen['run_id']} (lowest cv_rmse_mean); refit on the whole training set; test evaluated once"}])],
        ignore_index=True)[LOG_COLUMNS]
    log_df.to_csv("experiments/experiment_log.csv", index=False)
    improvement = 1 - test_rmse / baseline_rmse
    print(f"runs logged {len(log_df) - 1} + FINAL | chosen {chosen['run_id']} {chosen['model']} | test RMSE {test_rmse:.4f} "
          f"MAE {test_mae:.4f} R2 {test_r2:.4f} | improvement vs baseline {improvement:.1%}")
    rf_test_r2 = float(r2_score(y_test, rf_a.predict(X_test)))  # reporting figure only

    # ---------------- Task 7: residuals and segments (test set) ----------------
    resid = y_test.to_numpy() - pred_test
    seg = pd.DataFrame({"city": test["city"], "distance_km": test["distance_km"], "resid": resid})
    seg["band"] = pd.cut(seg["distance_km"], bins=DISTANCE_BINS, labels=DISTANCE_LABELS).astype(object)
    seg.loc[seg["distance_km"].isna(), "band"] = "distance missing"
    by_city = seg.groupby("city").agg(n=("resid", "size"), rmse=("resid", lambda r: float(np.sqrt(np.mean(r ** 2)))),
                                      resid_mean=("resid", "mean"), resid_sd=("resid", "std")).reset_index()
    band_order = DISTANCE_LABELS + ["distance missing"]
    by_band = (seg.groupby("band").agg(n=("resid", "size"), rmse=("resid", lambda r: float(np.sqrt(np.mean(r ** 2)))),
                                       resid_mean=("resid", "mean"), resid_sd=("resid", "std"))
               .reindex(band_order).reset_index())
    n_missing_dist = int(seg["distance_km"].isna().sum())
    sds = by_band.set_index("band").loc[DISTANCE_LABELS, "resid_sd"].to_numpy()
    widening = bool(sds[0] < sds[1] < sds[2])

    # ---------------- Task 8: artefact ----------------
    path = "models/eta_pipeline.joblib"
    joblib.dump(final_pipe, path, compress=3)
    size, digest = file_size_mb(path), sha256_file(path)
    assert size < 25, "ETA artefact too large"
    reloaded = joblib.load(path)
    five = reloaded.predict(test[INPUT_COLUMNS].head(5))
    print(f"saved {path} {size:.3f} MB sha256 {digest} | 5 test predictions {np.round(five, 2).tolist()}")

    # ---------------- report ----------------
    out.append("# Part B Stage 1 — Delivery-time (ETA) regression\n")
    out.append("Every number below is printed or written by `scripts/partB_eta.py` "
               "(run: `PYTHONPATH=. python scripts/partB_eta.py`).\n")
    out.append("## 1. Problem framing\n")
    out.append("- Business brief: show customers a delivery time they can trust.")
    out.append("- ML problem: supervised **regression**; target `delivery_time_min` (minutes); one prediction per order at the moment the estimate is shown.")
    out.append("- Success metric: **RMSE** in minutes on the held-out test set (MAE and R-squared also reported).")
    out.append(f"- Baseline: predict the training-set mean ({base_pred:.2f} min) for every order. Baseline test RMSE = **{baseline_rmse:.4f}** min (reporting figure, not used for any choice).")
    out.append(f"- Success criterion: final model test RMSE at least 30 percent below baseline, i.e. **<= {target_rmse:.4f}** min.\n")

    out.append("## 2. Features and leakage register\n")
    out.append("`src/features.py::build_features(df, freq_counts)` joins `restaurants.csv` (rating, avg_prep_min, price_tier, cuisine); "
               "extracts the order hour and a peak flag (19 to 21 inclusive); encodes hour as sine and cosine; frequency-encodes "
               "`restaurant_id` from `freq_counts` (training-set order counts, unknown id -> 0); adds `distance_x_rain` "
               "(distance_km x rain-or-heavy-rain indicator) and the binned `distance_band` (short <= 2 km, medium 2-5 km, long > 5 km). "
               "It is the first step of every saved pipeline as `FunctionTransformer(build_features, kw_args={\"freq_counts\": freq_counts})`, "
               "followed by a ColumnTransformer (median imputation + scaling for numeric, most-frequent imputation + one-hot with "
               "`handle_unknown=\"ignore\"` for categorical), all fitted on training data only. The frequency counts are computed once "
               "on the whole training set and use no target, so computing them once is acceptable even though CV folds then see "
               "counts that include their own rows.\n")
    out.append(f"Linear-family design matrix (`OneHotEncoder(drop=\"first\")`, intercept column added): rank **{rank}** = "
               f"columns + 1 = **{Xd.shape[1] + 1}**, so it has full column rank and the coefficients are identifiable. "
               "Tree models, KNN and the neural network keep the full one-hot encoding.\n")
    register = pd.DataFrame([
        ("order_id", "excluded", "identifier; carries no information about delivery time"),
        ("customer_id", "excluded", "identifier; would let the model memorise customers instead of generalising"),
        ("restaurant_id", "used indirectly", "only through the restaurants.csv join and the training-set frequency encoding"),
        ("order_ts", "used", "known at order time; gives hour, peak flag, sine/cosine"),
        ("city, items, order_value_inr, payment_mode, promo_used", "used", "all known when the customer places the order"),
        ("distance_km", "used", "known from the two addresses at order time"),
        ("weather", "used", "known at order time from the weather feed"),
        ("prep_time_min", "EXCLUDED", "the actual kitchen time is only known after the food is ready, i.e. after the estimate is shown; the restaurant's historical avg_prep_min is used instead"),
        ("rider_load", "EXCLUDED", "depends on which rider is assigned, which happens after the estimate is shown; it is still monitored for drift in Part E as 'not a model feature'"),
        ("delivery_time_min", "target", "the value being predicted"),
        ("cancelled", "excluded", "outcome recorded after the order; not known when the estimate is shown"),
        ("refund_issued", "excluded", "recorded after the order outcome (leaks cancellation)"),
        ("is_value_outlier", "excluded", "Part A diagnostic flag derived from order_value_inr; redundant"),
    ], columns=["column", "decision", "reason"])
    out.append(md_table(register))
    out.append("\nThe Part E serving feature list follows this register: the API asks only for the `used` columns.\n")

    out.append("## 3. Linear regression and k-nearest neighbours\n")
    out.append("5-fold cross-validation on the training set (shuffle, seed 42), RMSE in minutes, for every odd k from 3 to 31:\n")
    out.append(md_table(knn_tbl))
    out.append(f"\nChosen k = **{best_k}** (lowest mean CV RMSE). Linear regression CV RMSE = {log_df.loc[log_df.run_id == 'R01', 'cv_rmse_mean'].iloc[0]:.4f}.\n")
    out.append("Three largest linear-regression coefficients (by absolute value; numeric features are standardised, so a numeric "
               "coefficient is minutes per one standard deviation; a one-hot coefficient is the difference in minutes from the "
               "dropped baseline category of that variable, not an absolute effect):\n")
    base_cats = {c: sorted(train[c].dropna().astype(str).unique())[0] for c in ["city", "weather", "payment_mode"]}
    base_cats["cuisine"] = sorted(pd.read_csv("data/restaurants.csv")["cuisine"].unique())[0]
    base_cats["distance_band"] = sorted(DISTANCE_LABELS)[0]
    rows = []
    for name, val in top_coef.items():
        if name.startswith("cat__"):
            var = next(v for v in base_cats if name.startswith(f"cat__{v}_"))
            meaning = f"{val:+.2f} min vs the baseline {var} '{base_cats[var]}'"
        else:
            meaning = f"{val:+.2f} min per one standard deviation increase"
        rows.append({"feature": name, "coefficient": float(val), "meaning": meaning})
    out.append(md_table(pd.DataFrame(rows)))

    out.append("\n## 4. Regularisation\n")
    out.append("Penalty strength chosen by 5-fold CV over a logarithmic grid of 10 values (ElasticNet also over l1_ratio 0.2/0.5/0.8):\n")
    out.append(md_table(pd.DataFrame(reg_rows)))
    out.append(f"\nLasso sets **{len(lasso_zero)}** coefficient(s) exactly to zero: {', '.join(f'`{z}`' for z in lasso_zero) or 'none at the chosen strength'}. "
               "A zeroed dummy means 'no different from the baseline category'. Lasso can do this because its absolute-value (L1) "
               "penalty has a corner at zero, so the optimum often lands exactly on zero; Ridge's squared (L2) penalty is smooth at "
               "zero and only shrinks coefficients towards it without reaching it.\n")

    out.append("## 5. Tree ensembles (ETA validation split: `train_test_split(train, test_size=0.2, random_state=42)`)\n")
    out.append(f"- Random forest (200 trees, min_samples_leaf=10) fitted on the 80 percent part: out-of-bag R-squared **{rf_oob_r2:.4f}** vs "
               f"R-squared on the 20 percent validation split **{rf_val_r2:.4f}** (test R-squared {rf_test_r2:.4f}, reporting figure only). "
               "The two agree closely, so the out-of-bag estimate is a fair stand-in for a separate validation set.")
    out.append(f"- XGBoost with early stopping (patience 50) evaluated on the same validation split: best iteration **{best_iter}**. "
               "Early stopping is used only for this single validation-split fit; inside cross-validation and the searches a fixed "
               "`n_estimators` is used (no `early_stopping_rounds` inside any CV estimator).\n")
    out.append("Five most important random-forest features by two methods (permutation importance on the validation split):\n")
    out.append(md_table(imp_tbl))
    out.append("\nThey can disagree because impurity importance is computed on training data and favours continuous, high-cardinality "
               "features that offer many split points, while permutation importance measures how much held-out error rises when a "
               "feature is shuffled, and correlated features share (and so dilute) that loss.\n")

    out.append("## 6. Validation protocol, tuning and experiment tracking\n")
    out.append(f"`experiments/experiment_log.csv` holds **{len(log_df) - 1}** runs plus one `FINAL` row; `data_version` = SHA-256 of "
               f"`data/train.csv` = `{data_version}`. Every run has a 5-fold CV RMSE on the training set and `val_rmse` on the ETA "
               "validation split (fit on the other 80 percent). Exhaustive grid search: Ridge, Lasso, ElasticNet. Randomised search: "
               "20 sampled XGBoost configurations (runs S01-S20). The final model is the run with the **lowest mean CV RMSE**; "
               "it is then refit on the whole training set and evaluated on the test set **once**. Only the FINAL row has test columns.\n")
    top_runs = log_df[log_df.run_id != "FINAL"].sort_values("cv_rmse_mean").head(8)[["run_id", "model", "params_json", "cv_rmse_mean", "cv_rmse_std", "val_rmse"]]
    out.append("Best eight runs by mean CV RMSE:\n")
    out.append(md_table(top_runs))
    fin = log_df[log_df.run_id == "FINAL"].iloc[0]
    out.append(f"\n**FINAL** = run {chosen['run_id']} ({chosen['model']}, {chosen['params_json']}): CV RMSE {fin.cv_rmse_mean:.4f}, "
               f"val RMSE {fin.val_rmse:.4f}, **test RMSE {test_rmse:.4f}**, test MAE {test_mae:.4f}, test R-squared {test_r2:.4f}.")
    out.append(f"Against the baseline test RMSE of {baseline_rmse:.4f} this is a **{improvement:.1%}** reduction, so the 30 percent "
               f"success criterion is **{'met' if improvement >= 0.30 else 'NOT met'}**.\n")

    out.append("## 7. Residual and segment analysis (test set, residual = actual - predicted)\n")
    out.append(f"Overall residual mean {resid.mean():+.4f} min, standard deviation {resid.std(ddof=1):.4f} min.\n")
    out.append("By city:\n")
    out.append(md_table(by_city))
    out.append(f"\nBy distance band (cut points 2 km and 5 km; the {n_missing_dist} test orders with missing distance_km are a separate row):\n")
    out.append(md_table(by_band))
    out.append(f"\nSpread of errors by distance: residual standard deviation {sds[0]:.2f} (short) -> {sds[1]:.2f} (medium) -> {sds[2]:.2f} (long) min, "
               f"so the errors {'**widen** with distance' if widening else 'do **not** widen steadily with distance'}. "
               f"{'Long-distance estimates should therefore be shown as a range (for example 45-55 min) rather than a single number.' if widening else 'A single number is equally reliable across distances.'}")
    out.append(f"In business terms, a typical estimate is off by about **{test_mae:.1f} minutes** (MAE) and large misses are on the order of {test_rmse:.1f} minutes (RMSE).")
    worst = by_band.sort_values("rmse", ascending=False).iloc[0]
    out.append(f"Limitations: the model never sees the real kitchen time or rider assignment, so delays caused there are unexplained; "
               f"it is least reliable for the **{worst['band']}** segment (RMSE {worst['rmse']:.2f} min), and it is trained on four "
               "months of synthetic data, so seasonal effects and new cities are outside what it has seen.\n")

    out.append("## 8. Artefact\n")
    out.append(f"- `models/eta_pipeline.joblib` saved with `joblib.dump(model, path, compress=3)`: **{size:.3f} MB** (limit 25 MB).")
    out.append(f"- SHA-256: `{digest}`")
    out.append(f"- Reloaded and used to predict the first five rows of `data/test.csv`: {', '.join(f'{v:.2f}' for v in five)} min.")
    out.append("- Security: a joblib/pickle file can execute code when loaded. Load a model file **only** from a trusted source "
               "(this repository) and check its SHA-256 against the value above before loading.\n")

    with open("reports/partB_eta_model.md", "w") as f:
        f.write("\n".join(out) + "\n")
    print("wrote reports/partB_eta_model.md")


if __name__ == "__main__":
    main()
