# Part C — Customer segmentation, anomaly detection and restaurant recommendation

Every number below is printed or written by `scripts/partC_customer_intelligence.py` (run: `PYTHONPATH=. python scripts/partC_customer_intelligence.py`).

## 1. Segmentation (K-Means on the four standardised behavioural columns, n_init=10, seed 42)

Dunn index = minimum distance between points of different clusters / maximum distance between two points of the same cluster, computed from that definition on the full pairwise distance matrix (higher = better separated).

| K | within-cluster SS | Dunn index | SS drop vs K-1 (%) |
|---|---|---|---|
| 2.0000 | 3587.0425 | 0.1740 |  |
| 3.0000 | 900.6426 | 0.3342 | 74.8918 |
| 4.0000 | 811.7905 | 0.0108 | 9.8654 |
| 5.0000 | 741.7513 | 0.0138 | 8.6277 |
| 6.0000 | 702.1487 | 0.0282 | 5.3391 |
| 7.0000 | 667.2131 | 0.0282 | 4.9755 |

Elbow: the within-cluster sum of squares falls steeply up to K = 3 (each step removes at least 15 percent), then the drops flatten. The Dunn index is highest at K = 3. Both metrics agree, so **K = 3** is chosen.

## 2. Segment profiles and dimensionality reduction

Size and mean of every original (unscaled) feature per segment; the name comes from the feature on which the segment's standardised centroid is highest:

| segment | segment name | size | monthly_orders | avg_order_value_inr | promo_share | late_night_share | recommended action |
|---|---|---|---|---|---|---|---|
| 0 | Late-night orderers | 338 | 5.076 | 647.268 | 0.150 | 0.402 | Keep more riders on shift after 11 pm in their cities and push late-night menus. |
| 1 | Occasional light users | 842 | 3.063 | 280.618 | 0.101 | 0.054 | Win-back push notification with a one-time first-order-of-the-month offer. |
| 2 | Deal-seekers | 620 | 9.008 | 421.314 | 0.451 | 0.097 | Targeted, capped coupons at off-peak hours so promotions fill idle capacity instead of eroding margin. |

PCA on the four standardised features — explained-variance ratio per component:

| component | explained variance ratio | cumulative |
|---|---|---|
| PC1 | 0.534105 | 0.534105 |
| PC2 | 0.404573 | 0.938679 |
| PC3 | 0.033699 | 0.972378 |
| PC4 | 0.027622 | 1.000000 |

The ratios sum to 1.000000. **3** components are needed to keep 95 percent of the variance.

Two-dimensional PCA coordinates of each cluster centroid:

| segment | segment name | PC1 | PC2 |
|---|---|---|---|
| 0 | Late-night orderers | 1.4340 | 2.2305 |
| 1 | Occasional light users | -1.5106 | 0.0398 |
| 2 | Deal-seekers | 1.2697 | -1.2700 |

Limitation: with only four features that are not strongly correlated, PCA cannot compress much — 3 of 4 components are still needed for 95 percent of the variance, so a 2-D picture hides real differences between segments. Its components are also mixtures of all four behaviours, so they are harder to explain to a marketing team than the original columns.

## 3. Anomaly detection (cleaned orders, training and test together)

11,960 cleaned orders; missing numeric values filled with the median. `anomaly_truth.csv` lists 120 injected orders, of which **120** survived Part A cleaning (recall is measured against these).

| method | flagged | true positives | precision | recall | F1 |
|---|---|---|---|---|---|
| (a) z-score on order_value_inr, |z| > 3 | 120 | 120 | 1.0000 | 1.0000 | 1.0000 |
| (b) IQR rule on order_value_inr | 156 | 120 | 0.7692 | 1.0000 | 0.8696 |
| (c) Isolation Forest, 5 features, contamination 0.01 | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |

## 4. Sensitivity and limits

| method | flagged | true positives | precision | recall | F1 |
|---|---|---|---|---|---|
| Isolation Forest, contamination 0.005 | 60 | 60 | 1.0000 | 0.5000 | 0.6667 |
| Isolation Forest, contamination 0.01 | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |
| Isolation Forest, contamination 0.02 | 240 | 120 | 0.5000 | 1.0000 | 0.6667 |

A z-score rule fails when the column is strongly skewed or when many extreme values inflate the mean and standard deviation and hide one another (masking). Both are present: `order_value_inr` has skewness 10.58 in the Part A training set, and the injected baskets lift the mean from 759 to 1019 INR and the standard deviation from 432 to 2721 INR, raising the cut-off to 9184 INR. The z-score still scores F1 1.000 here only because every injected basket is far beyond that cut-off; smaller frauds would be missed. I would deploy the Isolation Forest (F1 0.975 at contamination 0.01): it uses five features and no mean or standard deviation.

## 5. Item-based collaborative filtering

`interactions.csv`: 19,694 ratings from 3,000 users on 80 restaurants; sparsity = 1 - ratings / (users x restaurants) = **0.9179**. 20 percent of ratings held out at random (seed 42).

Method: build the user-restaurant matrix from the training ratings, subtract each user's own mean (unrated cells = 0), and compute cosine similarity between restaurant columns. To predict user u on restaurant i, take the restaurants u rated that have **positive** similarity to i, keep at most **10** with the highest similarity (ties -> smaller restaurant_id), and predict u's mean + sum(similarity x u's centred rating) / sum(|similarity|). No positive neighbour -> u's mean; no training rating at all -> the global training mean.

| predictor | test RMSE |
|---|---|
| (i) global training mean | 1.1751 |
| (ii) item-based CF | 1.0055 |

The item-based predictor is **lower** by 0.1697. Even at 91.8% sparsity each user has rated about 5.3 restaurants, and restaurants of the same cuisine group are rated alike, so mean-centred similarities between restaurants carry real taste information that a single global average ignores.

Top-5 recommendations after refitting on all ratings (restaurants the user already rated anywhere in `interactions.csv` are excluded; predictions compared after rounding to 6 decimals, ties -> smaller restaurant_id):

| user_id | ratings in interactions.csv | top 5 restaurant_id | predicted ratings |
|---|---|---|---|
| 1 | 7 | 71, 58, 56, 46, 6 | 2.469, 2.344, 2.289, 2.282, 2.279 |
| 2 | 6 | 42, 68, 10, 8, 59 | 4.782, 4.724, 4.699, 4.680, 4.645 |
| 3 | 3 | 1, 11, 12, 13, 14 | 4.000, 4.000, 4.000, 4.000, 4.000 |

A user with very few ratings gets many predictions equal to their own mean, so the tie-break rule decides the list.

