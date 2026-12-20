"""Feature engineering shared by Part B (training) and Part E (serving).

build_features(df, freq_counts) is the FIRST step of every saved pipeline, wrapped as
FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts}); the training-set
restaurant counts therefore travel inside the pickled pipeline and are never recomputed
from new data. The API calls the same saved pipelines, so training and serving cannot drift apart.
"""
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

# Raw order columns a model may use (see the leakage register in reports/partB_eta_model.md).
# prep_time_min and rider_load are deliberately NOT here: they are not known when the estimate is shown.
INPUT_COLUMNS = ["order_ts", "city", "restaurant_id", "items", "order_value_inr",
                 "distance_km", "weather", "payment_mode", "promo_used"]

NUMERIC_FEATURES = ["distance_km", "items", "order_value_inr", "promo_used", "rating", "avg_prep_min",
                    "price_tier", "hour_sin", "hour_cos", "is_peak", "restaurant_freq", "distance_x_rain"]
CATEGORICAL_FEATURES = ["city", "weather", "payment_mode", "cuisine", "distance_band"]

DISTANCE_BINS = [0, 2, 5, np.inf]          # short <= 2 km, medium 2-5 km, long > 5 km
DISTANCE_LABELS = ["short", "medium", "long"]


@lru_cache(maxsize=1)
def _restaurants(path="data/restaurants.csv"):
    return pd.read_csv(path)


def build_features(df, freq_counts):
    """Turn raw order rows into model features.

    (a) joins restaurants.csv, (b) hour and peak-hour flag (19 to 21 inclusive),
    (c) cyclical hour (sine/cosine), (d) restaurant_id frequency encoding from the
    training-set counts (unknown id -> 0), (e) an interaction feature
    (distance_km x rain indicator) and a binned feature (distance band).
    """
    df = df.copy()
    df = df.merge(_restaurants(), on="restaurant_id", how="left")

    ts = pd.to_datetime(df["order_ts"], format="ISO8601")
    hour = ts.dt.hour
    df["is_peak"] = hour.between(19, 21).astype(int)
    df["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24)

    df["restaurant_freq"] = df["restaurant_id"].map(freq_counts).fillna(0).astype(float)

    is_rain = df["weather"].isin(["rain", "heavy_rain"]).astype(float)
    df["distance_x_rain"] = df["distance_km"].astype(float) * is_rain
    df["distance_band"] = pd.cut(df["distance_km"], bins=DISTANCE_BINS, labels=DISTANCE_LABELS).astype(object)

    for c in CATEGORICAL_FEATURES:  # plain object columns with np.nan so the imputers behave the same everywhere
        df[c] = df[c].astype(object).where(df[c].notna(), np.nan)
    for c in NUMERIC_FEATURES:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    return df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]


def make_preprocessor(drop_first):
    """Imputation + scaling + one-hot. drop_first=True for the linear family (full-rank design
    matrix); full one-hot (drop_first=False) for tree models, KNN and the neural network."""
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(drop="first" if drop_first else None, handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([("num", numeric, NUMERIC_FEATURES), ("cat", categorical, CATEGORICAL_FEATURES)])


def make_pipeline(model, freq_counts, drop_first):
    """build_features -> preprocessing -> model, all fitted on training data only."""
    return Pipeline([
        ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
        ("preprocess", make_preprocessor(drop_first)),
        ("model", model),
    ])


def training_freq_counts(train):
    """Restaurant order counts from the TRAINING set only (no target involved)."""
    return {int(k): int(v) for k, v in train["restaurant_id"].value_counts().to_dict().items()}
