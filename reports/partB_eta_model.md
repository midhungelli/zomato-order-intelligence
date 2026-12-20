# Part B Stage 1 — Delivery-time (ETA) regression

Every number below is printed or written by `scripts/partB_eta.py` (run: `PYTHONPATH=. python scripts/partB_eta.py`).

## 1. Problem framing

- Business brief: show customers a delivery time they can trust.
- ML problem: supervised **regression**; target `delivery_time_min` (minutes); one prediction per order at the moment the estimate is shown.
- Success metric: **RMSE** in minutes on the held-out test set (MAE and R-squared also reported).
- Baseline: predict the training-set mean (53.92 min) for every order. Baseline test RMSE = **14.7496** min (reporting figure, not used for any choice).
- Success criterion: final model test RMSE at least 30 percent below baseline, i.e. **<= 10.3247** min.

## 2. Features and leakage register

`src/features.py::build_features(df, freq_counts)` joins `restaurants.csv` (rating, avg_prep_min, price_tier, cuisine); extracts the order hour and a peak flag (19 to 21 inclusive); encodes hour as sine and cosine; frequency-encodes `restaurant_id` from `freq_counts` (training-set order counts, unknown id -> 0); adds `distance_x_rain` (distance_km x rain-or-heavy-rain indicator) and the binned `distance_band` (short <= 2 km, medium 2-5 km, long > 5 km). It is the first step of every saved pipeline as `FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})`, followed by a ColumnTransformer (median imputation + scaling for numeric, most-frequent imputation + one-hot with `handle_unknown="ignore"` for categorical), all fitted on training data only. The frequency counts are computed once on the whole training set and use no target, so computing them once is acceptable even though CV folds then see counts that include their own rows.

Linear-family design matrix (`OneHotEncoder(drop="first")`, intercept column added): rank **29** = columns + 1 = **29**, so it has full column rank and the coefficients are identifiable. Tree models, KNN and the neural network keep the full one-hot encoding.

| column | decision | reason |
|---|---|---|
| order_id | excluded | identifier; carries no information about delivery time |
| customer_id | excluded | identifier; would let the model memorise customers instead of generalising |
| restaurant_id | used indirectly | only through the restaurants.csv join and the training-set frequency encoding |
| order_ts | used | known at order time; gives hour, peak flag, sine/cosine |
| city, items, order_value_inr, payment_mode, promo_used | used | all known when the customer places the order |
| distance_km | used | known from the two addresses at order time |
| weather | used | known at order time from the weather feed |
| prep_time_min | EXCLUDED | the actual kitchen time is only known after the food is ready, i.e. after the estimate is shown; the restaurant's historical avg_prep_min is used instead |
| rider_load | EXCLUDED | depends on which rider is assigned, which happens after the estimate is shown; it is still monitored for drift in Part E as 'not a model feature' |
| delivery_time_min | target | the value being predicted |
| cancelled | excluded | outcome recorded after the order; not known when the estimate is shown |
| refund_issued | excluded | recorded after the order outcome (leaks cancellation) |
| is_value_outlier | excluded | Part A diagnostic flag derived from order_value_inr; redundant |

The Part E serving feature list follows this register: the API asks only for the `used` columns.

## 3. Linear regression and k-nearest neighbours

5-fold cross-validation on the training set (shuffle, seed 42), RMSE in minutes, for every odd k from 3 to 31:

| k | cv_rmse_mean | cv_rmse_std |
|---|---|---|
| 3.0000 | 8.3502 | 0.1452 |
| 5.0000 | 7.8966 | 0.1688 |
| 7.0000 | 7.7002 | 0.1757 |
| 9.0000 | 7.6194 | 0.2093 |
| 11.0000 | 7.5550 | 0.2181 |
| 13.0000 | 7.5386 | 0.2061 |
| 15.0000 | 7.5450 | 0.2109 |
| 17.0000 | 7.5389 | 0.2122 |
| 19.0000 | 7.5452 | 0.2177 |
| 21.0000 | 7.5535 | 0.2049 |
| 23.0000 | 7.5657 | 0.2058 |
| 25.0000 | 7.5820 | 0.2150 |
| 27.0000 | 7.5904 | 0.2101 |
| 29.0000 | 7.5929 | 0.2167 |
| 31.0000 | 7.6100 | 0.2173 |

Chosen k = **13** (lowest mean CV RMSE). Linear regression CV RMSE = 5.9942.

Three largest linear-regression coefficients (by absolute value; numeric features are standardised, so a numeric coefficient is minutes per one standard deviation; a one-hot coefficient is the difference in minutes from the dropped baseline category of that variable, not an absolute effect):

| feature | coefficient | meaning |
|---|---|---|
| cat__weather_heavy_rain | 14.0043 | +14.00 min vs the baseline weather 'clear' |
| num__distance_km | 11.2468 | +11.25 min per one standard deviation increase |
| cat__weather_rain | 5.9118 | +5.91 min vs the baseline weather 'clear' |

## 4. Regularisation

Penalty strength chosen by 5-fold CV over a logarithmic grid of 10 values (ElasticNet also over l1_ratio 0.2/0.5/0.8):

| model | chosen params | cv_rmse_mean | coefficients | exactly zero |
|---|---|---|---|---|
| Ridge | {"alpha": 0.464159} | 5.9942 | 28 | 0 |
| Lasso | {"alpha": 0.016681} | 5.9918 | 28 | 8 |
| ElasticNet | {"alpha": 0.004642, "l1_ratio": 0.8} | 5.9937 | 28 | 0 |

Lasso sets **8** coefficient(s) exactly to zero: `num__items`, `cat__city_Mumbai`, `cat__city_Pune`, `cat__payment_mode_cod`, `cat__payment_mode_wallet`, `cat__cuisine_North Indian`, `cat__cuisine_Pizza`, `cat__distance_band_medium`. A zeroed dummy means 'no different from the baseline category'. Lasso can do this because its absolute-value (L1) penalty has a corner at zero, so the optimum often lands exactly on zero; Ridge's squared (L2) penalty is smooth at zero and only shrinks coefficients towards it without reaching it.

## 5. Tree ensembles (ETA validation split: `train_test_split(train, test_size=0.2, random_state=42)`)

- Random forest (200 trees, min_samples_leaf=10) fitted on the 80 percent part: out-of-bag R-squared **0.8147** vs R-squared on the 20 percent validation split **0.8098** (test R-squared 0.8091, reporting figure only). The two agree closely, so the out-of-bag estimate is a fair stand-in for a separate validation set.
- XGBoost with early stopping (patience 50) evaluated on the same validation split: best iteration **147**. Early stopping is used only for this single validation-split fit; inside cross-validation and the searches a fixed `n_estimators` is used (no `early_stopping_rounds` inside any CV estimator).

Five most important random-forest features by two methods (permutation importance on the validation split):

| rank | impurity feature | impurity | permutation feature | permutation (RMSE increase) |
|---|---|---|---|---|
| 1 | num__distance_km | 0.7073 | num__distance_km | 9.6766 |
| 2 | num__avg_prep_min | 0.1331 | num__avg_prep_min | 2.7889 |
| 3 | num__distance_x_rain | 0.0599 | num__distance_x_rain | 1.3520 |
| 4 | num__is_peak | 0.0263 | num__is_peak | 0.7566 |
| 5 | cat__weather_clear | 0.0175 | cat__weather_clear | 0.3576 |

They can disagree because impurity importance is computed on training data and favours continuous, high-cardinality features that offer many split points, while permutation importance measures how much held-out error rises when a feature is shuffled, and correlated features share (and so dilute) that loss.

## 6. Validation protocol, tuning and experiment tracking

`experiments/experiment_log.csv` holds **41** runs plus one `FINAL` row; `data_version` = SHA-256 of `data/train.csv` = `00e17bb4d25310fac693d2bebc54a64cba72cacb88742595b17b18d3ea43919d`. Every run has a 5-fold CV RMSE on the training set and `val_rmse` on the ETA validation split (fit on the other 80 percent). Exhaustive grid search: Ridge, Lasso, ElasticNet. Randomised search: 20 sampled XGBoost configurations (runs S01-S20). The final model is the run with the **lowest mean CV RMSE**; it is then refit on the whole training set and evaluated on the test set **once**. Only the FINAL row has test columns.

Best eight runs by mean CV RMSE:

| run_id | model | params_json | cv_rmse_mean | cv_rmse_std | val_rmse |
|---|---|---|---|---|---|
| G02 | Lasso | {"alpha": 0.016681005372000592} | 5.9918 | 0.1543 | 6.0123 |
| G03 | ElasticNet | {"alpha": 0.004641588833612782, "l1_ratio": 0.8} | 5.9937 | 0.1544 | 6.0138 |
| G01 | Ridge | {"alpha": 0.46415888336127775} | 5.9942 | 0.1551 | 6.0179 |
| R01 | LinearRegression | {} | 5.9942 | 0.1551 | 6.0182 |
| S01 | XGBRegressor | {"colsample_bytree": 1.0, "learning_rate": 0.05, "max_depth": 3, "min_child_weight": 3, "n_estimators": 200, "subsample": 1.0} | 6.0870 | 0.1600 | 6.1030 |
| S19 | XGBRegressor | {"colsample_bytree": 1.0, "learning_rate": 0.05, "max_depth": 4, "min_child_weight": 5, "n_estimators": 200, "subsample": 0.7} | 6.1007 | 0.1457 | 6.0972 |
| S18 | XGBRegressor | {"colsample_bytree": 0.7, "learning_rate": 0.03, "max_depth": 4, "min_child_weight": 1, "n_estimators": 300, "subsample": 0.7} | 6.1010 | 0.1479 | 6.0916 |
| X01 | XGBRegressor | {"colsample_bytree": 0.9, "learning_rate": 0.05, "max_depth": 4, "n_estimators": 148, "subsample": 0.9} | 6.1017 | 0.1498 | 6.1008 |

**FINAL** = run G02 (Lasso, {"alpha": 0.016681005372000592}): CV RMSE 5.9918, val RMSE 6.0123, **test RMSE 6.1100**, test MAE 4.6492, test R-squared 0.8284.
Against the baseline test RMSE of 14.7496 this is a **58.6%** reduction, so the 30 percent success criterion is **met**.

## 7. Residual and segment analysis (test set, residual = actual - predicted)

Overall residual mean +0.0053 min, standard deviation 6.1113 min.

By city:

| city | n | rmse | resid_mean | resid_sd |
|---|---|---|---|---|
| Bengaluru | 518 | 5.8643 | 0.0881 | 5.8693 |
| Delhi | 450 | 5.9643 | 0.1459 | 5.9691 |
| Hyderabad | 426 | 5.8860 | 0.1589 | 5.8908 |
| Mumbai | 525 | 6.0979 | 0.0663 | 6.1034 |
| Pune | 473 | 6.6942 | -0.4255 | 6.6878 |

By distance band (cut points 2 km and 5 km; the 91 test orders with missing distance_km are a separate row):

| band | n | rmse | resid_mean | resid_sd |
|---|---|---|---|---|
| short | 540 | 5.0045 | 0.3139 | 4.9992 |
| medium | 1,075 | 5.3705 | -0.1819 | 5.3699 |
| long | 686 | 6.1843 | -0.1247 | 6.1876 |
| distance missing | 91 | 14.2710 | 1.3646 | 14.2843 |

Spread of errors by distance: residual standard deviation 5.00 (short) -> 5.37 (medium) -> 6.19 (long) min, so the errors **widen** with distance. Long-distance estimates should therefore be shown as a range (for example 45-55 min) rather than a single number.
In business terms, a typical estimate is off by about **4.6 minutes** (MAE) and large misses are on the order of 6.1 minutes (RMSE).
Limitations: the model never sees the real kitchen time or rider assignment, so delays caused there are unexplained; it is least reliable for the **distance missing** segment (RMSE 14.27 min), and it is trained on four months of synthetic data, so seasonal effects and new cities are outside what it has seen.

## 8. Artefact

- `models/eta_pipeline.joblib` saved with `joblib.dump(model, path, compress=3)`: **0.003 MB** (limit 25 MB).
- SHA-256: `4766aa58fd53c510bd8cf94367f5fd2066a394746880a1496b9c0870460f04ca`
- Reloaded and used to predict the first five rows of `data/test.csv`: 51.70, 49.60, 59.34, 40.97, 49.22 min.
- Security: a joblib/pickle file can execute code when loaded. Load a model file **only** from a trusted source (this repository) and check its SHA-256 against the value above before loading.

