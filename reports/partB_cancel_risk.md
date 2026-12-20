# Part B Stage 2 — Cancellation-risk classifier

Every number below is printed or written by `scripts/partB_cancel_risk.py` (run: `PYTHONPATH=. python scripts/partB_cancel_risk.py`).

Business costs: a missed cancellation (false negative) costs **INR 120**; a needless confirmation call (false positive) costs **INR 15**.

## 9. Framing and imbalance diagnostics

Positive class = `cancelled = 1` (the order is cancelled).

| set | cancelled (1) | completed (0) | positive rate |
|---|---|---|---|
| train | 626 | 8,942 | 0.0654 |
| test | 157 | 2,235 | 0.0656 |

- A 'never cancelled' dummy classifier scores accuracy **0.9344** on the test set while catching zero cancellations.
- A no-skill classifier has precision-recall AUC equal to the positive rate: **0.0656** (test).
- Accuracy is dominated by the 93 percent majority class, and ROC-AUC rewards ranking the many easy negatives, so both look good even for weak models. Precision-recall AUC focuses on how well the rare cancellations are found and how many flags are false, which is what the operations cost depends on, so it is the headline metric.

## 10. Leakage audit with evidence

A plain logistic regression trained **with** `refund_issued` and `delivery_time_min` reaches test ROC-AUC **0.9976**; the same model without them reaches **0.7642** (both reporting figures). The near-perfect score is fake: every cancelled order has `refund_issued = 1` by construction, and the delivery time only exists once the order has been delivered. Neither is known when the order is placed, which is when the risk score is needed, so both are removed. Everything that follows uses the leak-free feature set of Stage 1.

Additions to the leakage register (Stage 1 register still applies):

| column | decision | reason |
|---|---|---|
| refund_issued | EXCLUDED | recorded after the outcome; equals 1 for every cancellation (direct leak) |
| delivery_time_min | EXCLUDED | only known after delivery; for this task it is a post-outcome value |
| prep_time_min | EXCLUDED | same decision as Stage 1: actual kitchen time is not known at order time |
| rider_load | EXCLUDED | same decision as Stage 1: rider assignment happens after the order is placed |
| cancelled | target | the value being predicted |

## 11. Logistic regression

Default settings (only `max_iter` raised to 1000 so the solver always converges), threshold 0.5, test set:

|  | predicted 0 | predicted 1 |
|---|---|---|
| actual 0 (completed) | 2,231 | 4 |
| actual 1 (cancelled) | 151 | 6 |

Precision 0.6000, recall 0.0382, F1 0.0719. Checked by hand from the cells: precision = TP/(TP+FP) = 6/10 = 0.6000; recall = TP/(TP+FN) = 6/157 = 0.0382; F1 = 2PR/(P+R) = 0.0719 — equal to the library values (asserted).

Class prediction vs predicted probability for five test orders: `predict` only says yes/no at a fixed 0.5 cut, while `predict_proba` gives the risk itself, which can be compared with any threshold:

| order_id | predicted probability | class at 0.5 | actual |
|---|---|---|---|
| 100376.0000 | 0.0378 | 0.0000 | 0.0000 |
| 105045.0000 | 0.0412 | 0.0000 | 0.0000 |
| 105272.0000 | 0.0185 | 0.0000 | 0.0000 |
| 104708.0000 | 0.0216 | 0.0000 | 0.0000 |
| 101619.0000 | 0.1492 | 0.0000 | 1.0000 |

With `class_weight="balanced"` (weights inversely proportional to class frequency):

|  | predicted 0 | predicted 1 |
|---|---|---|
| actual 0 (completed) | 1,601 | 634 |
| actual 1 (cancelled) | 49 | 108 |

Precision 0.1456, recall 0.6879, F1 0.2403: balancing trades precision for a much higher recall.

## 12. Five approaches compared (stratified 5-fold CV on the training set, shuffle, random_state=42)

SMOTE sits inside an `imblearn.pipeline.Pipeline` after preprocessing, so it oversamples only the training part of each fold; the validation fold (and the test set) are never oversampled. `scale_pos_weight` = negatives/positives in the training labels = 14.284.

| approach | precision | recall | f1 | pr_auc | pr_auc_fold_sd | roc_auc |
|---|---|---|---|---|---|---|
| (a) logistic regression, default | 0.3357 | 0.0160 | 0.0304 | 0.2046 | 0.0213 | 0.7406 |
| (d) random forest, class weights | 0.2179 | 0.3897 | 0.2790 | 0.2028 | 0.0200 | 0.7379 |
| (b) logistic regression, class weights | 0.1356 | 0.6469 | 0.2241 | 0.1990 | 0.0226 | 0.7383 |
| (c) logistic regression + SMOTE in each training fold | 0.1309 | 0.6215 | 0.2162 | 0.1988 | 0.0184 | 0.7349 |
| (e) XGBoost, scale_pos_weight | 0.1664 | 0.4969 | 0.2492 | 0.1921 | 0.0190 | 0.7283 |

Chosen by the stated criterion (highest mean CV precision-recall AUC): **(a) logistic regression, default**. The gap to the runner-up ((d) random forest, class weights) is 0.0018, smaller than one fold standard deviation (0.0213), so this is effectively a near-tie; the stated criterion still decides.


Sensitivity check: the brief's reference run reports a mean precision-recall AUC of about 0.26. Approach (a) with `rider_load` added back scores **0.2596 +/- 0.0329** on the same folds, so the lower figures above come from the leakage decision, not from an error. `rider_load` stays excluded: the rider is assigned after the order is placed, so the value is not available when the risk score is needed. Its predictive value is recorded here so the trade-off is visible.

## 13. Interpretable tree and pruning

| tree | train PR-AUC | test PR-AUC | train - test gap |
|---|---|---|---|
| unpruned (no depth limit) | 1.0000 | 0.0721 | 0.9279 |
| pruned (max_depth=4, min_samples_leaf=20) | 0.1954 | 0.1850 | 0.0104 |

The unpruned tree memorises the training set (train PR-AUC 1.000) and generalises poorly; pruning shrinks the train-test gap from 0.928 to 0.010.
Root Gini impurity by hand: 1 - (p1^2 + p0^2) with p1 = 0.065426 gives **0.1222916096**; library root impurity **0.1222916096** (equal within 1e-9, asserted).

Pruned tree rules (depth at most 4):

```text
|--- num__distance_km <= 1.52
|   |--- cat__payment_mode_cod <= 0.50
|   |   |--- num__order_value_inr <= 0.02
|   |   |   |--- num__distance_km <= 0.27
|   |   |   |   |--- class: 0
|   |   |   |--- num__distance_km >  0.27
|   |   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  0.02
|   |   |   |--- cat__weather_heavy_rain <= 0.50
|   |   |   |   |--- class: 0
|   |   |   |--- cat__weather_heavy_rain >  0.50
|   |   |   |   |--- class: 0
|   |--- cat__payment_mode_cod >  0.50
|   |   |--- num__order_value_inr <= 0.05
|   |   |   |--- num__order_value_inr <= -0.10
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  -0.10
|   |   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  0.05
|   |   |   |--- num__distance_km <= 0.72
|   |   |   |   |--- class: 0
|   |   |   |--- num__distance_km >  0.72
|   |   |   |   |--- class: 0
|--- num__distance_km >  1.52
|   |--- cat__weather_heavy_rain <= 0.50
|   |   |--- num__order_value_inr <= -0.15
|   |   |   |--- num__hour_cos <= -1.37
|   |   |   |   |--- class: 0
|   |   |   |--- num__hour_cos >  -1.37
|   |   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  -0.15
|   |   |   |--- cat__payment_mode_cod <= 0.50
|   |   |   |   |--- class: 0
|   |   |   |--- cat__payment_mode_cod >  0.50
|   |   |   |   |--- class: 0
|   |--- cat__weather_heavy_rain >  0.50
|   |   |--- num__rating <= -0.17
|   |   |   |--- class: 0
|   |   |--- num__rating >  -0.17
|   |   |   |--- class: 1
```

## 14. Threshold tuning by business cost

Expected cost per 1,000 orders = (120 x FN + 15 x FP) / orders x 1,000, swept over thresholds 0.05 to 0.95 (step 0.01) on **training out-of-fold** probabilities of the chosen model (every 5th threshold shown):

| threshold | precision | recall | f1 | cost_inr_per_1000 |
|---|---|---|---|---|
| 0.0500 | 0.1138 | 0.7428 | 0.1974 | 7694.3980 |
| 0.1000 | 0.1813 | 0.4952 | 0.2654 | 6158.0268 |
| 0.1500 | 0.2268 | 0.2971 | 0.2573 | 6512.3328 |
| 0.2000 | 0.2694 | 0.1997 | 0.2294 | 6814.9038 |
| 0.2500 | 0.3345 | 0.1470 | 0.2042 | 6984.2182 |
| 0.3000 | 0.3770 | 0.1102 | 0.1706 | 7164.5067 |
| 0.3500 | 0.3884 | 0.0751 | 0.1258 | 7377.7174 |
| 0.4000 | 0.3919 | 0.0463 | 0.0829 | 7558.0059 |
| 0.4500 | 0.3636 | 0.0256 | 0.0478 | 7694.3980 |
| 0.5000 | 0.3448 | 0.0160 | 0.0305 | 7755.5393 |
| 0.5500 | 0.3684 | 0.0112 | 0.0217 | 7782.1906 |
| 0.6000 | 0.5000 | 0.0080 | 0.0157 | 7796.3002 |
| 0.6500 | 0.4444 | 0.0064 | 0.0126 | 7808.8420 |
| 0.7000 | 0.5000 | 0.0032 | 0.0063 | 7829.2224 |
| 0.7500 | 1.0000 | 0.0016 | 0.0032 | 7838.6288 |
| 0.8000 | 0.0000 | 0.0000 | 0.0000 | 7851.1706 |
| 0.8500 | 0.0000 | 0.0000 | 0.0000 | 7851.1706 |
| 0.9000 | 0.0000 | 0.0000 | 0.0000 | 7851.1706 |
| 0.9500 | 0.0000 | 0.0000 | 0.0000 | 7851.1706 |

Lowest training cost at threshold **0.10** (INR 6158.0 per 1,000 orders), saved to `models/cancel_threshold.json`. That fixed threshold applied once to the test set:

| threshold | cost INR per 1,000 | recall | precision |
|---|---|---|---|
| 0.1000 | 6020.0669 | 0.5159 | 0.1871 |
| 0.5000 | 7600.3344 | 0.0382 | 0.6000 |

Confusion matrix at 0.10:

|  | predicted 0 | predicted 1 |
|---|---|---|
| actual 0 (completed) | 1,883 | 352 |
| actual 1 (cancelled) | 76 | 81 |

Confusion matrix at 0.5:

|  | predicted 0 | predicted 1 |
|---|---|---|
| actual 0 (completed) | 2,231 | 4 |
| actual 1 (cancelled) | 151 | 6 |

A missed cancellation costs 8 times a needless call, so the cost-optimal threshold sits well below 0.5 and saves INR 1580.3 per 1,000 test orders compared with 0.5.

## 15. Explanation with SHAP (XGBoost, tree explainer, test set)

XGBoost is not the chosen model, so it was fitted separately (same settings as approach (e)) for this task. Global importance = mean absolute SHAP value (log-odds units):

| feature | mean absolute SHAP |
|---|---|
| num__distance_km | 0.4715 |
| num__order_value_inr | 0.4704 |
| cat__payment_mode_cod | 0.4212 |
| num__promo_used | 0.2803 |
| num__avg_prep_min | 0.1767 |

Base value (expected log-odds) = **0.0902**.

**Order 106784 (highest predicted risk)** — predicted cancellation probability 0.947; base 0.0902 + sum of SHAP +2.8015 = 2.8917 = raw margin 2.8917 (asserted within 1e-4).

| feature | SHAP (log-odds) |
|---|---|
| num__distance_km | 0.9817 |
| cat__payment_mode_cod | 0.6523 |
| num__order_value_inr | 0.3010 |

In plain words: this order's risk is higher than the model's typical (median) order score of 0.244 because distance_km raises it, payment_mode_cod raises it, order_value_inr raises it.

**Order 106948 (near the median)** — predicted cancellation probability 0.244; base 0.0902 + sum of SHAP -1.2211 = -1.1309 = raw margin -1.1309 (asserted within 1e-4).

| feature | SHAP (log-odds) |
|---|---|
| cat__payment_mode_cod | -0.3127 |
| num__order_value_inr | -0.2649 |
| num__promo_used | 0.1703 |

In plain words: this order's risk is close to the model's typical (median) order score of 0.244 because payment_mode_cod lowers it, order_value_inr lowers it, promo_used raises it.

**Order 100533 (lowest predicted risk)** — predicted cancellation probability 0.006; base 0.0902 + sum of SHAP -5.1758 = -5.0856 = raw margin -5.0856 (asserted within 1e-4).

| feature | SHAP (log-odds) |
|---|---|
| num__order_value_inr | -2.2313 |
| num__rating | -1.0824 |
| num__distance_km | -0.9585 |

In plain words: this order's risk is lower than the model's typical (median) order score of 0.244 because order_value_inr lowers it, rating lowers it, distance_km lowers it.

## 16. Artefact

- `models/cancel_pipeline.joblib` = the chosen approach ((a) logistic regression, default) refit on the whole training set, with `build_features` as its first step (as in Stage 1 task 2): **0.003 MB**, SHA-256 `9e2349c0458a266a58afcbb24844933122d0331a97aaf4ebe08e1a234f2aa1b4`.
- `models/cancel_threshold.json`: threshold 0.10. Load model files only from this trusted repository.

