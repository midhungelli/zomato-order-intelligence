"""Drift detection (Part E task 5): two-sample KS test and Population Stability Index (PSI).

Run from the repository root:   PYTHONPATH=. python mlops/drift.py
Reference = data/train.csv; compared with (a) data/test.csv and (b) a shifted copy of the test set.
Prints both tables and writes them to reports/partE_drift_tables.md (included in the Part E report).
"""
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.features import INPUT_COLUMNS
from src.reporting import md_table

NUMERIC_INPUTS = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used"]
WEATHER_CATS = ["clear", "rain", "heavy_rain", "missing"]
EPS = 1e-4
SEED = 42


def psi_numeric(ref, cur, bins=10):
    """PSI with 10 bins whose edges are the reference quantiles; duplicate edges dropped; 1e-4 added to empty bins.
    PSI = sum over bins of (actual share - expected share) x ln(actual share / expected share)."""
    ref, cur = ref.dropna().to_numpy(float), cur.dropna().to_numpy(float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    n_bins = len(edges) - 1
    if n_bins < 1:
        return 0.0, 1
    inner = edges[1:-1]                                   # outer edges open, so values outside the reference range count
    e = np.bincount(np.searchsorted(inner, ref, side="right"), minlength=n_bins) / len(ref)
    a = np.bincount(np.searchsorted(inner, cur, side="right"), minlength=n_bins) / len(cur)
    e, a = np.where(e == 0, EPS, e), np.where(a == 0, EPS, a)
    return float(np.sum((a - e) * np.log(a / e))), n_bins


def psi_categorical(ref, cur):
    r = ref.fillna("missing").value_counts(normalize=True).reindex(WEATHER_CATS, fill_value=0).to_numpy()
    c = cur.fillna("missing").value_counts(normalize=True).reindex(WEATHER_CATS, fill_value=0).to_numpy()
    r, c = np.where(r == 0, EPS, r), np.where(c == 0, EPS, c)
    return float(np.sum((c - r) * np.log(c / r)))


def flag(psi):
    return "no drift" if psi < 0.1 else ("monitor" if psi <= 0.2 else "SIGNIFICANT drift")


def drift_table(ref, cur):
    rows = []
    for col in NUMERIC_INPUTS:
        psi, n_bins = psi_numeric(ref[col], cur[col])
        ks = ks_2samp(ref[col].dropna(), cur[col].dropna())
        rows.append({"feature": col, "model feature?": "yes" if col in INPUT_COLUMNS else "not a model feature",
                     "bins used": n_bins, "KS statistic": ks.statistic, "KS p-value": ks.pvalue, "PSI": psi, "status": flag(psi)})
    psi_w = psi_categorical(ref["weather"], cur["weather"])
    rows.append({"feature": "weather (4 categories incl. missing)", "model feature?": "yes", "bins used": 4,
                 "KS statistic": np.nan, "KS p-value": np.nan, "PSI": psi_w, "status": flag(psi_w)})
    return pd.DataFrame(rows)


def shifted_copy(test):
    """distance_km + 4; relabel random non-heavy_rain rows (missing included) until heavy_rain is exactly 25 percent."""
    s = test.copy()
    s["distance_km"] = s["distance_km"] + 4
    target = int(round(0.25 * len(s)))
    current = int((s["weather"] == "heavy_rain").sum())
    cand = np.flatnonzero((s["weather"] != "heavy_rain").to_numpy())
    pick = np.random.default_rng(SEED).choice(cand, target - current, replace=False)
    s.loc[s.index[pick], "weather"] = "heavy_rain"
    return s, current, target


def main():
    ref, test = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
    shifted, before, target = shifted_copy(test)
    t_a, t_b = drift_table(ref, test), drift_table(ref, shifted)
    miss_ref, miss_test = int(ref["weather"].isna().sum()), int(test["weather"].isna().sum())
    print(f"weather missing: {miss_ref} of {len(ref)} reference rows, {miss_test} of {len(test)} test rows")
    print(f"shift: heavy_rain {before} -> {target} of {len(shifted)} rows ({target - before} relabelled); distance_km + 4")
    print("(a) reference vs test\n", t_a.round(4).to_string(index=False))
    print("(b) reference vs shifted test\n", t_b.round(4).to_string(index=False))
    assert t_b.loc[t_b.feature == "distance_km", "PSI"].iloc[0] > 0.2 and (t_a["PSI"] <= 0.2).all()
    out = [f"Weather is missing in {miss_ref} of {len(ref):,} reference training rows and {miss_test} of {len(test):,} reference "
           f"test rows (treated as its own category). Shifted copy: `distance_km` + 4 and heavy_rain raised from {before} to "
           f"{target} of {len(shifted):,} rows (exactly 25 percent rounded to a whole row; {target - before} rows relabelled at random, seed 42).\n",
           "**(a) Reference (data/train.csv) vs data/test.csv**\n", md_table(t_a),
           "\n**(b) Reference vs the shifted test copy**\n", md_table(t_b), ""]
    with open("reports/partE_drift_tables.md", "w") as f:
        f.write("\n".join(out) + "\n")
    print("wrote reports/partE_drift_tables.md")


if __name__ == "__main__":
    main()
