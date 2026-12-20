"""Cleaning, splitting, outlier flagging and imputation for the orders data (Part A).

Every statistic used to transform data (outlier fences, medians, mode) is learned
from the TRAINING set only and then applied to both train and test.
"""
import numpy as np
import pandas as pd

# Columns whose missing cells are counted in the audit log (task 2)
AUDIT_COLS = ["distance_km", "prep_time_min", "rider_load", "weather"]
CITIES = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai", "Pune"]
TS_START = pd.Timestamp("2026-01-01 00:00")
TS_END = pd.Timestamp("2026-04-30 23:59")


def load_raw(path="data/orders.csv"):
    """Load the raw file. keep_default_na=False keeps the text 'NA' in weather as text
    (so cleaning step 2 really does something); na_values=[''] still reads empty cells as missing."""
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def missing_cells(df):
    """Total missing cells across the four audited columns."""
    return int(df[AUDIT_COLS].isna().sum().sum())


def _log(log, step, df, note=""):
    log.append({"step": step, "rows": len(df), "missing_cells": missing_cells(df), "note": note})


def clean_orders(df):
    """Apply the four cleaning steps IN THIS ORDER and log rows + missing cells after each.

    Returns (cleaned_df, log) where log is a list of dicts (one per step, plus the raw state).
    """
    log = []
    _log(log, "raw file", df, "as loaded")

    # Cleaning step 1: remove exact duplicate rows, keep the first occurrence
    df = df.drop_duplicates(keep="first").reset_index(drop=True)
    _log(log, "step 1: remove exact duplicates", df, "exact duplicate rows dropped")

    # Cleaning step 2: standardise strings
    df = df.copy()
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].str.strip()
    df["city"] = df["city"].str.title().replace({"Bangalore": "Bengaluru"})
    df["weather"] = df["weather"].replace({"NA": np.nan})
    _log(log, "step 2: standardise strings", df, "strip, title-case city, Bangalore->Bengaluru, text NA -> missing")

    # Cleaning step 3: correct types
    df["order_value_inr"] = pd.to_numeric(
        df["order_value_inr"].astype(str).str.replace("INR", "", regex=False)
        .str.replace(",", "", regex=False).str.strip(),
        errors="raise",
    ).astype(float)
    ts = df["order_ts"].astype(str)
    year_first = ts.str.match(r"^\d{4}-\d{2}-\d{2} ")
    parsed = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
    # each format parsed with its OWN explicit format string (no format="mixed" guessing)
    parsed[year_first] = pd.to_datetime(ts[year_first], format="%Y-%m-%d %H:%M", errors="raise")
    parsed[~year_first] = pd.to_datetime(ts[~year_first], format="%d/%m/%Y %H:%M", errors="raise")
    df["order_ts"] = parsed
    _log(log, "step 3: correct types", df, "order_value_inr -> float, order_ts parsed per format")

    # Cleaning step 4: remove impossible values (zero items, negative distance)
    bad = (df["items"] == 0) | (df["distance_km"] < 0)
    df = df.loc[~bad].reset_index(drop=True)
    _log(log, "step 4: remove impossible values", df, f"{int(bad.sum())} rows removed (items == 0 or distance_km < 0)")

    return df, log


def check_clean(df):
    """Task 3 assertion checks: fail loudly if cleaning is incomplete."""
    assert not df.duplicated().any(), "duplicate rows remain"
    assert sorted(df["city"].unique()) == CITIES, f"unexpected cities: {sorted(df['city'].unique())}"
    assert (df["items"] >= 1).all(), "items below 1"
    assert (df["distance_km"].dropna() > 0).all(), "non-positive distance"
    assert df["order_ts"].notna().all(), "unparsed order_ts"
    assert df["order_ts"].between(TS_START, TS_END).all(), "order_ts outside 2026-01-01..2026-04-30 23:59"
    assert pd.api.types.is_numeric_dtype(df["order_value_inr"]), "order_value_inr not numeric"
    return True


def flag_outliers(train, test):
    """Add is_value_outlier using IQR fences on order_value_inr computed on the TRAINING set."""
    q1, q3 = train["order_value_inr"].quantile([0.25, 0.75])
    iqr = q3 - q1
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    train, test = train.copy(), test.copy()
    for d in (train, test):
        d["is_value_outlier"] = (~d["order_value_inr"].between(low, high)).astype(int)
    info = {"q1": float(q1), "q3": float(q3), "iqr": float(iqr), "low": float(low), "high": float(high),
            "train_flagged": int(train["is_value_outlier"].sum()), "test_flagged": int(test["is_value_outlier"].sum())}
    return train, test, info


def impute_train_test(train, test):
    """Median for numeric columns and mode for weather, learned on TRAIN, applied to both."""
    num_cols = [c for c in train.select_dtypes(include="number").columns if train[c].isna().any() or test[c].isna().any()]
    medians = {c: float(train[c].median()) for c in num_cols}
    weather_mode = train["weather"].mode().iloc[0]
    out = []
    for d in (train, test):
        d = d.copy()
        d = d.fillna(value=medians)
        d["weather"] = d["weather"].fillna(weather_mode)
        assert int(d.isna().sum().sum()) == 0, "missing values remain after imputation"
        out.append(d)
    return out[0], out[1], {"medians": medians, "weather_mode": weather_mode}
