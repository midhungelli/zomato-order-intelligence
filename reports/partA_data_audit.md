# Part A — Data foundation and statistical audit

All numbers in this report are written by `scripts/partA_clean_and_audit.py` (run: `PYTHONPATH=. python scripts/partA_clean_and_audit.py`).

## 1. Cleaning-step log

Missing cells = total missing cells across `distance_km`, `prep_time_min`, `rider_load`, `weather`.

| step | rows | missing_cells | note |
|---|---|---|---|
| raw file | 12,400 | 1,245 | as loaded |
| step 1: remove exact duplicates | 12,000 | 1,200 | exact duplicate rows dropped |
| step 2: standardise strings | 12,000 | 1,440 | strip, title-case city, Bangalore->Bengaluru, text NA -> missing |
| step 3: correct types | 12,000 | 1,440 | order_value_inr -> float, order_ts parsed per format |
| step 4: remove impossible values | 11,960 | 1,437 | 40 rows removed (items == 0 or distance_km < 0) |
| split: train (80%, stratified on cancelled, seed 42) | 9,568 | 1,148 | missing values kept |
| split: test (20%) | 2,392 | 289 | missing values kept |
| outlier flag: train | 9,568 | 1,148 | 124 rows flagged is_value_outlier=1 (kept, not removed) |
| outlier flag: test | 2,392 | 289 | 30 rows flagged using the TRAIN fences |
| impute: train | 9,568 | 0 | train medians + train weather mode |
| impute: test | 2,392 | 0 | same train medians + mode applied |

Cleaned row count after the four cleaning steps: **11,960**. All task 3 assertions passed (no duplicates; exactly five cities; items >= 1; distance_km > 0 where present; every order_ts parsed and between 2026-01-01 00:00 and 2026-04-30 23:59; order_value_inr numeric).

## 2. Split, outlier fences and imputation (training-only statistics)

The split was made **before** any exploratory statistic. The outlier fences, the medians and the weather mode below were computed on `data/train.csv` only and then applied unchanged to the test set; the test files were never used to compute any median, mode, fence, skewness or test statistic.

| quantity | value |
|---|---|
| order_value_inr Q1 (train) | 404.00 |
| order_value_inr Q3 (train) | 1066.00 |
| IQR | 662.00 |
| lower fence Q1 - 1.5 IQR | -589.00 |
| upper fence Q3 + 1.5 IQR | 2059.00 |
| median distance_km (train) | 3.56 |
| median prep_time_min (train) | 18.20 |
| median rider_load (train) | 2.00 |

Weather mode (train): `clear`. Flagged rows: train 124, test 30 (flagged rows are kept; the extreme baskets are needed in Part C).

## 3. Merge and grouped tables (imputed training set)

Left joins on `restaurant_id` (indicator `_merge_restaurant`) and `customer_id` (indicator `_merge_customer`); `customers.city` dropped before merging. Unmatched rows: restaurant 0, customer 0. Rows after merge: 9,568.

**(a) Mean delivery time, order count and cancellation rate by city and weather**

| city | weather | mean_delivery_time_min | orders | cancellation_rate |
|---|---|---|---|---|
| Bengaluru | clear | 51.6830 | 1,332 | 0.0593 |
| Bengaluru | heavy_rain | 65.6164 | 140 | 0.1643 |
| Bengaluru | rain | 57.9879 | 420 | 0.0524 |
| Delhi | clear | 51.3877 | 1,304 | 0.0521 |
| Delhi | heavy_rain | 64.7141 | 149 | 0.1342 |
| Delhi | rain | 57.2132 | 409 | 0.0465 |
| Hyderabad | clear | 51.4180 | 1,249 | 0.0568 |
| Hyderabad | heavy_rain | 65.8387 | 119 | 0.1176 |
| Hyderabad | rain | 56.6504 | 365 | 0.0630 |
| Mumbai | clear | 51.4955 | 1,502 | 0.0732 |
| Mumbai | heavy_rain | 64.6113 | 186 | 0.1344 |
| Mumbai | rain | 58.1499 | 431 | 0.0742 |
| Pune | clear | 51.6214 | 1,372 | 0.0510 |
| Pune | heavy_rain | 67.6938 | 162 | 0.1605 |
| Pune | rain | 57.2152 | 428 | 0.0561 |

**(b) Percentage of orders with delivery_time_min above 60, by city**

| city | pct_over_60 |
|---|---|
| Bengaluru | 30.2854 |
| Delhi | 30.7197 |
| Hyderabad | 29.1979 |
| Mumbai | 30.1085 |
| Pune | 30.0204 |

## 4. NumPy cross-check (Boolean masks + matrix products, no Python loops over rows)

One-hot masks `C` (n x 5 cities) and `W` (n x 3 weathers) are built by broadcasting. Percentage over 60 = `(C * over).sum(0) / C.sum(0) * 100`; mean matrix = `C.T @ (W * dt) / C.T @ W`.

| city | clear | rain | heavy_rain |
|---|---|---|---|
| Bengaluru | 51.6830 | 57.9879 | 65.6164 |
| Delhi | 51.3877 | 57.2132 | 64.7141 |
| Hyderabad | 51.4180 | 56.6504 | 65.8387 |
| Mumbai | 51.4955 | 58.1499 | 64.6113 |
| Pune | 51.6214 | 57.2152 | 67.6938 |

Maximum absolute difference vs pandas: per-city percentage 0.00e+00, 5x3 mean matrix 2.84e-14 (both below 1e-6, asserted).

## 5. Exploratory analysis (training set)

**Skewness before and after a log transform** (`np.log1p`)

| column | skew_before | skew_after_log1p |
|---|---|---|
| delivery_time_min | 0.7173 | -0.0730 |
| order_value_inr | 10.5778 | 0.6741 |

**Three features most correlated with delivery_time_min** (Pearson, merged imputed training set; ids and the outcome columns `cancelled`, `refund_issued` excluded)

| feature | pearson_r_with_delivery_time_min |
|---|---|
| distance_km | 0.7820 |
| prep_time_min | 0.3703 |
| avg_prep_min | 0.3310 |

**Data-quality table** (duplicates counted on the raw file; other defects on the de-duplicated file)

| dimension | defect found | rows affected | fixed by |
|---|---|---|---|
| accuracy | impossible values: items = 0; negative distance_km | 25 + 15 = 40 | cleaning step 4 (rows removed) |
| completeness | missing distance_km / prep_time_min / rider_load; weather stored as the text NA | 480 / 360 / 360; NA text 240 | step 2 turns NA text into missing; train-only median/mode imputation (task 4) |
| consistency | exact duplicate rows; two date formats; city case/space/spelling variants; order value stored as text 'INR x,xxx' | dupes 400; dd/mm/YYYY 2400; city variants 1438; text values 1200 | step 1 (dupes), step 3 (dates, values), step 2 (city) |
| timeliness | order_ts outside 2026-01-01..2026-04-30 23:59 or in the future | none found, 0 rows | nothing needed (checked by task 3 assertion) |

## 6. Hypothesis tests (imputed training set, significance level 0.05)

### Test 1 — Does delivery time differ between clear and rain weather?

| sample | mean | Shapiro-Wilk W | p-value |
|---|---|---|---|
| clear (n=500) | 51.5 | 0.9658 | 2.175e-09 |
| rain (n=500) | 58.28 | 0.9823 | 9.232e-06 |

- Choice: at least one sample is not normal (Shapiro-Wilk p < 0.05), so the non-parametric Mann-Whitney U test is used instead of a t-test.
- H0: delivery times in clear and rain weather come from the same distribution (no difference).
- H1: delivery times differ between clear and rain weather.
- Test: Mann-Whitney U test; statistic = 89128.5000; p-value = 3.996e-15; alpha = 0.05.
- Decision: reject H0 — rain orders take longer to deliver than clear-weather orders (sample means 58.3 vs 51.5 min), so the ETA shown to customers should account for weather.

### Test 2 — Does delivery time differ across the five cities?

| city | n | mean_delivery_time_min |
|---|---|---|
| Bengaluru | 1,892 | 54.1136 |
| Delhi | 1,862 | 53.7337 |
| Hyderabad | 1,733 | 53.5103 |
| Mumbai | 2,119 | 54.0002 |
| Pune | 1,962 | 54.1688 |

- H0: delivery time has the same distribution in all five cities.
- H1: at least one city's delivery time differs.
- Test: Kruskal-Wallis test (normality rejected in test 1); statistic = 2.9936; p-value = 0.5589; alpha = 0.05.
- Decision: fail to reject H0 — there is no evidence that delivery time differs between cities, so the ETA need not adjust for city on its own.

### Test 3 — Is payment mode associated with cancellation?

Observed counts:

| payment_mode | not cancelled (0) | cancelled (1) |
|---|---|---|
| card | 1,841 | 96 |
| cod | 1,574 | 247 |
| upi | 4,653 | 245 |
| wallet | 874 | 38 |

Expected counts under independence:

| payment_mode | not cancelled (0) | cancelled (1) |
|---|---|---|
| card | 1810.3 | 126.7 |
| cod | 1701.9 | 119.1 |
| upi | 4577.5 | 320.5 |
| wallet | 852.3 | 59.7 |

- H0: payment mode and cancellation are independent.
- H1: payment mode and cancellation are associated.
- Test: chi-square test of independence; chi2 = 182.2249; dof = 3; p-value = 2.917e-39; alpha = 0.05.
- Decision: reject H0 — cancellation rates differ by payment mode (highest: `cod` at 13.6% vs 6.5% overall), so payment mode is a useful signal for the cancel-risk model.
- Association is not causation: customers who choose cash on delivery may differ in other ways (order value, distance, city), so this test cannot show that payment mode itself causes cancellation.

### Test 4 — 95 percent confidence interval of mean delivery time

- n = 9,568; x-bar = 53.9166; s = 14.5575; CI = x-bar ± 1.96 s/√n = [53.6249, 54.2083] minutes.
- Interpretation: if we repeated this sampling many times, about 95 percent of intervals built this way would contain the true mean delivery time; it is not a 95 percent chance that this one fixed interval contains it.
- Type I error (test 1): concluding that rain changes delivery time when in reality it does not.
- Type II error (test 1): concluding there is no rain effect when rain really does change delivery time.

