"""Part A: clean, audit, split, flag outliers, impute, merge, NumPy check, EDA, hypothesis tests.

Run from the repository root:   PYTHONPATH=. python scripts/partA_clean_and_audit.py
Writes data/train.csv, data/test.csv, data/train_imputed.csv, data/test_imputed.csv
and reports/partA_data_audit.md. Seed 42 everywhere.
"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split

from src.cleaning import (AUDIT_COLS, CITIES, TS_END, TS_START, check_clean, clean_orders,
                          flag_outliers, impute_train_test, load_raw)

SEED = 42
ALPHA = 0.05
WEATHERS = ["clear", "rain", "heavy_rain"]


def md_table(df, floatfmt="{:.4f}"):
    """Render a DataFrame as a Markdown table (no extra dependency)."""
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "---|" * len(cols)]
    for _, row in df.iterrows():
        cells = []
        for v in row:
            if isinstance(v, (float, np.floating)):
                cells.append(floatfmt.format(v))
            elif isinstance(v, (int, np.integer)):
                cells.append(f"{int(v):,}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    out = []  # report lines

    # ---------------- Task 2: clean with a logged audit ----------------
    raw = load_raw("data/orders.csv")
    clean, log = clean_orders(raw)

    # ---------------- Task 3: assertions ----------------
    check_clean(clean)
    print("cleaned row count:", len(clean))

    # ---------------- Task 4: split FIRST, then train-only statistics ----------------
    train, test = train_test_split(clean, test_size=0.2, random_state=SEED, stratify=clean["cancelled"])
    train, test = train.reset_index(drop=True), test.reset_index(drop=True)
    log.append({"step": "split: train (80%, stratified on cancelled, seed 42)", "rows": len(train),
                "missing_cells": int(train[AUDIT_COLS].isna().sum().sum()), "note": "missing values kept"})
    log.append({"step": "split: test (20%)", "rows": len(test),
                "missing_cells": int(test[AUDIT_COLS].isna().sum().sum()), "note": "missing values kept"})

    train, test, oinfo = flag_outliers(train, test)
    log.append({"step": "outlier flag: train", "rows": len(train), "missing_cells": int(train[AUDIT_COLS].isna().sum().sum()),
                "note": f"{oinfo['train_flagged']} rows flagged is_value_outlier=1 (kept, not removed)"})
    log.append({"step": "outlier flag: test", "rows": len(test), "missing_cells": int(test[AUDIT_COLS].isna().sum().sum()),
                "note": f"{oinfo['test_flagged']} rows flagged using the TRAIN fences"})
    train.to_csv("data/train.csv", index=False)
    test.to_csv("data/test.csv", index=False)

    train_imp, test_imp, iinfo = impute_train_test(train, test)
    log.append({"step": "impute: train", "rows": len(train_imp), "missing_cells": int(train_imp[AUDIT_COLS].isna().sum().sum()),
                "note": "train medians + train weather mode"})
    log.append({"step": "impute: test", "rows": len(test_imp), "missing_cells": int(test_imp[AUDIT_COLS].isna().sum().sum()),
                "note": "same train medians + mode applied"})
    train_imp.to_csv("data/train_imputed.csv", index=False)
    test_imp.to_csv("data/test_imputed.csv", index=False)
    print(f"train rows {len(train)} | test rows {len(test)} | outliers flagged train {oinfo['train_flagged']} test {oinfo['test_flagged']}")

    out.append("# Part A — Data foundation and statistical audit\n")
    out.append("All numbers in this report are written by `scripts/partA_clean_and_audit.py` "
               "(run: `PYTHONPATH=. python scripts/partA_clean_and_audit.py`).\n")
    out.append("## 1. Cleaning-step log\n")
    out.append(f"Missing cells = total missing cells across {', '.join(f'`{c}`' for c in AUDIT_COLS)}.\n")
    out.append(md_table(pd.DataFrame(log)))
    out.append(f"\nCleaned row count after the four cleaning steps: **{len(clean):,}**. All task 3 assertions passed "
               "(no duplicates; exactly five cities; items >= 1; distance_km > 0 where present; every order_ts parsed and "
               "between 2026-01-01 00:00 and 2026-04-30 23:59; order_value_inr numeric).\n")

    out.append("## 2. Split, outlier fences and imputation (training-only statistics)\n")
    out.append("The split was made **before** any exploratory statistic. The outlier fences, the medians and the weather mode "
               "below were computed on `data/train.csv` only and then applied unchanged to the test set; the test files were "
               "never used to compute any median, mode, fence, skewness or test statistic.\n")
    out.append(md_table(pd.DataFrame([
        {"quantity": "order_value_inr Q1 (train)", "value": oinfo["q1"]},
        {"quantity": "order_value_inr Q3 (train)", "value": oinfo["q3"]},
        {"quantity": "IQR", "value": oinfo["iqr"]},
        {"quantity": "lower fence Q1 - 1.5 IQR", "value": oinfo["low"]},
        {"quantity": "upper fence Q3 + 1.5 IQR", "value": oinfo["high"]},
        *[{"quantity": f"median {c} (train)", "value": v} for c, v in iinfo["medians"].items()],
    ]), "{:.2f}"))
    out.append(f"\nWeather mode (train): `{iinfo['weather_mode']}`. Flagged rows: train {oinfo['train_flagged']}, "
               f"test {oinfo['test_flagged']} (flagged rows are kept; the extreme baskets are needed in Part C).\n")

    # ---------------- Task 5: merge with indicators, pandas tables ----------------
    rest = pd.read_csv("data/restaurants.csv")
    cust = pd.read_csv("data/customers.csv").drop(columns=["city"])  # avoid a duplicate city column
    merged = train_imp.merge(rest, on="restaurant_id", how="left", indicator="_merge_restaurant")
    merged = merged.merge(cust, on="customer_id", how="left", indicator="_merge_customer")
    n_unmatched_r = int((merged["_merge_restaurant"] == "left_only").sum())
    n_unmatched_c = int((merged["_merge_customer"] == "left_only").sum())
    assert n_unmatched_r == 0 and n_unmatched_c == 0, "unmatched rows in merge"
    assert len(merged) == len(train_imp), "merge changed the row count"

    tbl_a = (merged.groupby(["city", "weather"])
             .agg(mean_delivery_time_min=("delivery_time_min", "mean"),
                  orders=("order_id", "count"),
                  cancellation_rate=("cancelled", "mean"))
             .reset_index())
    tbl_b = (merged.assign(over_60=merged["delivery_time_min"] > 60)
             .groupby("city").agg(pct_over_60=("over_60", "mean")).reset_index())
    tbl_b["pct_over_60"] *= 100

    out.append("## 3. Merge and grouped tables (imputed training set)\n")
    out.append(f"Left joins on `restaurant_id` (indicator `_merge_restaurant`) and `customer_id` (indicator "
               f"`_merge_customer`); `customers.city` dropped before merging. Unmatched rows: restaurant {n_unmatched_r}, "
               f"customer {n_unmatched_c}. Rows after merge: {len(merged):,}.\n")
    out.append("**(a) Mean delivery time, order count and cancellation rate by city and weather**\n")
    out.append(md_table(tbl_a))
    out.append("\n**(b) Percentage of orders with delivery_time_min above 60, by city**\n")
    out.append(md_table(tbl_b))

    # ---------------- Task 6: NumPy recomputation, no row loops ----------------
    dt = train_imp["delivery_time_min"].to_numpy(dtype=float)
    city = train_imp["city"].to_numpy(dtype=str)
    weather = train_imp["weather"].to_numpy(dtype=str)
    cities = np.array(CITIES)
    weathers = np.array(WEATHERS)
    C = (city[:, None] == cities[None, :]).astype(float)        # (n, 5) one-hot city mask
    W = (weather[:, None] == weathers[None, :]).astype(float)   # (n, 3) one-hot weather mask
    over = (dt > 60).astype(float)
    np_pct = (C * over[:, None]).sum(axis=0) / C.sum(axis=0) * 100          # (5,)
    np_mean = (C.T @ (W * dt[:, None])) / (C.T @ W)                         # (5, 3)

    pd_pct = tbl_b.set_index("city").loc[CITIES, "pct_over_60"].to_numpy()
    pd_mean = tbl_a.pivot(index="city", columns="weather", values="mean_delivery_time_min").loc[CITIES, WEATHERS].to_numpy()
    diff_pct = float(np.max(np.abs(np_pct - pd_pct)))
    diff_mean = float(np.max(np.abs(np_mean - pd_mean)))
    assert diff_pct < 1e-6 and diff_mean < 1e-6, "NumPy and pandas disagree"
    print(f"NumPy vs pandas max abs diff: pct {diff_pct:.2e} | mean matrix {diff_mean:.2e}")

    out.append("\n## 4. NumPy cross-check (Boolean masks + matrix products, no Python loops over rows)\n")
    out.append("One-hot masks `C` (n x 5 cities) and `W` (n x 3 weathers) are built by broadcasting. "
               "Percentage over 60 = `(C * over).sum(0) / C.sum(0) * 100`; mean matrix = `C.T @ (W * dt) / C.T @ W`.\n")
    out.append(md_table(pd.DataFrame(np_mean, columns=WEATHERS).assign(city=CITIES)[["city", *WEATHERS]]))
    out.append(f"\nMaximum absolute difference vs pandas: per-city percentage {diff_pct:.2e}, 5x3 mean matrix "
               f"{diff_mean:.2e} (both below 1e-6, asserted).\n")

    # ---------------- Task 7: EDA on the training set ----------------
    skew_rows = []
    for col in ["delivery_time_min", "order_value_inr"]:
        skew_rows.append({"column": col, "skew_before": float(train_imp[col].skew()),
                          "skew_after_log1p": float(np.log1p(train_imp[col]).skew())})
    skew_tbl = pd.DataFrame(skew_rows)

    exclude = {"order_id", "customer_id", "restaurant_id", "delivery_time_min", "cancelled", "refund_issued"}
    num_cols = [c for c in merged.select_dtypes(include="number").columns if c not in exclude]
    corr = merged[num_cols].corrwith(merged["delivery_time_min"]).dropna()
    top3 = corr.reindex(corr.abs().sort_values(ascending=False).index).head(3)
    corr_tbl = pd.DataFrame({"feature": top3.index, "pearson_r_with_delivery_time_min": top3.values})

    # data-quality defects measured on the raw file (duplicates) and the de-duplicated file (everything else)
    dedup = raw.drop_duplicates(keep="first")
    n_dupes = len(raw) - len(dedup)
    n_items0 = int((dedup["items"] == 0).sum())
    n_negdist = int((dedup["distance_km"] < 0).sum())
    n_missing_num = {c: int(dedup[c].isna().sum()) for c in ["distance_km", "prep_time_min", "rider_load"]}
    n_weather_na = int((dedup["weather"].astype(str).str.strip() == "NA").sum())
    ts_text = dedup["order_ts"].astype(str).str.strip()
    n_dmy = int((~ts_text.str.match(r"^\d{4}-")).sum())
    n_city_bad = int((~dedup["city"].isin(CITIES)).sum())
    n_value_text = int(dedup["order_value_inr"].astype(str).str.contains("INR").sum())
    now = pd.Timestamp.now()
    n_outside = int((~clean["order_ts"].between(TS_START, TS_END)).sum())
    n_future = int((clean["order_ts"] > now).sum())
    quality = pd.DataFrame([
        {"dimension": "accuracy", "defect found": "impossible values: items = 0; negative distance_km",
         "rows affected": f"{n_items0} + {n_negdist} = {n_items0 + n_negdist}", "fixed by": "cleaning step 4 (rows removed)"},
        {"dimension": "completeness",
         "defect found": "missing distance_km / prep_time_min / rider_load; weather stored as the text NA",
         "rows affected": f"{n_missing_num['distance_km']} / {n_missing_num['prep_time_min']} / {n_missing_num['rider_load']}; NA text {n_weather_na}",
         "fixed by": "step 2 turns NA text into missing; train-only median/mode imputation (task 4)"},
        {"dimension": "consistency",
         "defect found": "exact duplicate rows; two date formats; city case/space/spelling variants; order value stored as text 'INR x,xxx'",
         "rows affected": f"dupes {n_dupes}; dd/mm/YYYY {n_dmy}; city variants {n_city_bad}; text values {n_value_text}",
         "fixed by": "step 1 (dupes), step 3 (dates, values), step 2 (city)"},
        {"dimension": "timeliness", "defect found": "order_ts outside 2026-01-01..2026-04-30 23:59 or in the future",
         "rows affected": f"none found, {n_outside + n_future} rows", "fixed by": "nothing needed (checked by task 3 assertion)"},
    ])

    out.append("## 5. Exploratory analysis (training set)\n")
    out.append("**Skewness before and after a log transform** (`np.log1p`)\n")
    out.append(md_table(skew_tbl))
    out.append("\n**Three features most correlated with delivery_time_min** (Pearson, merged imputed training set; "
               "ids and the outcome columns `cancelled`, `refund_issued` excluded)\n")
    out.append(md_table(corr_tbl))
    out.append("\n**Data-quality table** (duplicates counted on the raw file; other defects on the de-duplicated file)\n")
    out.append(md_table(quality))
    print("top-3 correlated with delivery_time_min:", ", ".join(f"{k}={v:.3f}" for k, v in top3.items()))

    # ---------------- Task 8: hypothesis tests ----------------
    out.append("\n## 6. Hypothesis tests (imputed training set, significance level 0.05)\n")

    # (i) clear vs rain
    clear = train_imp.loc[train_imp["weather"] == "clear", "delivery_time_min"].sample(500, random_state=SEED)
    rain = train_imp.loc[train_imp["weather"] == "rain", "delivery_time_min"].sample(500, random_state=SEED)
    sw_c, sw_r = stats.shapiro(clear), stats.shapiro(rain)
    both_normal = sw_c.pvalue > ALPHA and sw_r.pvalue > ALPHA
    if both_normal:
        t1 = stats.ttest_ind(clear, rain, equal_var=False)
        test1_name = "Welch two-sample t-test"
    else:
        t1 = stats.mannwhitneyu(clear, rain, alternative="two-sided")
        test1_name = "Mann-Whitney U test"
    rej1 = t1.pvalue < ALPHA
    out.append("### Test 1 — Does delivery time differ between clear and rain weather?\n")
    out.append(md_table(pd.DataFrame([
        {"sample": "clear (n=500)", "mean": float(clear.mean()), "Shapiro-Wilk W": float(sw_c.statistic), "p-value": float(sw_c.pvalue)},
        {"sample": "rain (n=500)", "mean": float(rain.mean()), "Shapiro-Wilk W": float(sw_r.statistic), "p-value": float(sw_r.pvalue)},
    ]), "{:.4g}"))
    out.append(f"\n- Choice: {'both samples look normal (Shapiro-Wilk p > 0.05), so a t-test is valid' if both_normal else 'at least one sample is not normal (Shapiro-Wilk p < 0.05), so the non-parametric Mann-Whitney U test is used instead of a t-test'}.")
    out.append("- H0: delivery times in clear and rain weather come from the same distribution (no difference).")
    out.append("- H1: delivery times differ between clear and rain weather.")
    out.append(f"- Test: {test1_name}; statistic = {t1.statistic:.4f}; p-value = {t1.pvalue:.4g}; alpha = 0.05.")
    out.append(f"- Decision: {'reject H0' if rej1 else 'fail to reject H0'} — "
               + (f"rain orders take {'longer' if rain.mean() > clear.mean() else 'less time'} to deliver than clear-weather orders "
                  f"(sample means {rain.mean():.1f} vs {clear.mean():.1f} min), so the ETA shown to customers should account for weather."
                  if rej1 else "there is no evidence that rain changes delivery time.") + "\n")

    # (ii) across five cities
    groups = [train_imp.loc[train_imp["city"] == c, "delivery_time_min"] for c in CITIES]
    if both_normal:
        t2 = stats.f_oneway(*groups); test2_name = "one-way ANOVA"
    else:
        t2 = stats.kruskal(*groups); test2_name = "Kruskal-Wallis test (normality rejected in test 1)"
    rej2 = t2.pvalue < ALPHA
    out.append("### Test 2 — Does delivery time differ across the five cities?\n")
    out.append(md_table(pd.DataFrame({"city": CITIES, "n": [len(g) for g in groups],
                                      "mean_delivery_time_min": [float(g.mean()) for g in groups]})))
    out.append("\n- H0: delivery time has the same distribution in all five cities.")
    out.append("- H1: at least one city's delivery time differs.")
    out.append(f"- Test: {test2_name}; statistic = {t2.statistic:.4f}; p-value = {t2.pvalue:.4g}; alpha = 0.05.")
    out.append(f"- Decision: {'reject H0' if rej2 else 'fail to reject H0'} — "
               f"{'some cities deliver slower than others, so city-level staffing or ETA adjustments are worth investigating.' if rej2 else 'there is no evidence that delivery time differs between cities, so the ETA need not adjust for city on its own.'}\n")

    # (iii) payment_mode x cancelled
    obs = pd.crosstab(train_imp["payment_mode"], train_imp["cancelled"])
    chi2, p3, dof, exp = stats.chi2_contingency(obs)
    exp_df = pd.DataFrame(exp, index=obs.index, columns=obs.columns)
    rej3 = p3 < ALPHA
    rates = train_imp.groupby("payment_mode")["cancelled"].mean()
    top_pm = rates.idxmax()
    out.append("### Test 3 — Is payment mode associated with cancellation?\n")
    out.append("Observed counts:\n")
    out.append(md_table(obs.reset_index().rename(columns={0: "not cancelled (0)", 1: "cancelled (1)"})))
    out.append("\nExpected counts under independence:\n")
    out.append(md_table(exp_df.reset_index().rename(columns={0: "not cancelled (0)", 1: "cancelled (1)"}), "{:.1f}"))
    out.append("\n- H0: payment mode and cancellation are independent.")
    out.append("- H1: payment mode and cancellation are associated.")
    out.append(f"- Test: chi-square test of independence; chi2 = {chi2:.4f}; dof = {dof}; p-value = {p3:.4g}; alpha = 0.05.")
    out.append(f"- Decision: {'reject H0' if rej3 else 'fail to reject H0'} — "
               + (f"cancellation rates differ by payment mode (highest: `{top_pm}` at {rates[top_pm]:.1%} vs {train_imp['cancelled'].mean():.1%} overall), "
                  "so payment mode is a useful signal for the cancel-risk model." if rej3 else "no evidence that cancellation depends on payment mode."))
    out.append("- Association is not causation: customers who choose cash on delivery may differ in other ways "
               "(order value, distance, city), so this test cannot show that payment mode itself causes cancellation.\n")

    # (iv) 95% CI
    x = train_imp["delivery_time_min"]
    n, xbar, s = len(x), float(x.mean()), float(x.std(ddof=1))
    half = 1.96 * s / np.sqrt(n)
    out.append("### Test 4 — 95 percent confidence interval of mean delivery time\n")
    out.append(f"- n = {n:,}; x-bar = {xbar:.4f}; s = {s:.4f}; CI = x-bar ± 1.96 s/√n = [{xbar - half:.4f}, {xbar + half:.4f}] minutes.")
    out.append("- Interpretation: if we repeated this sampling many times, about 95 percent of intervals built this way would "
               "contain the true mean delivery time; it is not a 95 percent chance that this one fixed interval contains it.")
    out.append("- Type I error (test 1): concluding that rain changes delivery time when in reality it does not.")
    out.append("- Type II error (test 1): concluding there is no rain effect when rain really does change delivery time.\n")

    print(f"test1 {test1_name} p={t1.pvalue:.3g} | test2 p={t2.pvalue:.3g} | chi2 p={p3:.3g} | CI [{xbar - half:.2f}, {xbar + half:.2f}]")

    with open("reports/partA_data_audit.md", "w") as f:
        f.write("\n".join(out) + "\n")
    print("wrote reports/partA_data_audit.md")


if __name__ == "__main__":
    main()
