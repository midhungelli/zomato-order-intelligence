# Zomato-style Order Intelligence Platform (capstone)

One repository holding the full system: cleaned and audited order data (Part A), delivery-time and
cancellation-risk models (Part B), customer segmentation, anomaly detection and recommendation (Part C),
a support assistant (Part D) and a served, monitored API (Part E). All data is synthetic, produced by
`data/generate_data.py` (seed 2026). Every other script uses seed 42.

## Setup

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Stack: Python 3.12 on Linux, CPU only; exact versions pinned in `requirements.txt`.

## Reproduce (run from the repository root, in this order)

| # | Command | One-line result it prints |
|---|---|---|
| 1 | `python data/generate_data.py` | `orders.csv rows: 12400 \| unique order_id: 12000 \| duplicates: 400 ...` |
| 2 | `PYTHONPATH=. python scripts/partA_clean_and_audit.py` | `cleaned row count: 11960` (then split sizes, NumPy check, test p-values) and writes `reports/partA_data_audit.md` |
| 3 | `PYTHONPATH=. python scripts/partB_eta.py` | `runs logged 41 + FINAL \| chosen G02 Lasso \| test RMSE 6.1100 ...` (about 1.5 min) |
| 4 | `PYTHONPATH=. python scripts/partB_cancel_risk.py` | `threshold 0.10 \| test cost 6020.1 vs 0.5 7600.3 \| test PR-AUC 0.2443` |
| 5 | `PYTHONPATH=. python scripts/partB_neural.py` | `best epoch 6 val PR-AUC 0.2260 \| stopped after epoch 14` then the test comparison table |
| 6 | `PYTHONPATH=. python scripts/partC_customer_intelligence.py` | `sparsity 0.9179 \| RMSE global-mean 1.1751 \| item-based 1.0055` and the three top-5 lists |

## Data dictionary

### `orders.csv` (raw, deliberately dirty)

| Column | Meaning |
|---|---|
| `order_id` | order identifier |
| `customer_id` | joins to `customers.csv` |
| `restaurant_id` | joins to `restaurants.csv` |
| `order_ts` | order time, stored as text in two formats (`YYYY-MM-DD HH:MM` and `DD/MM/YYYY HH:MM`) |
| `city` | city, with inconsistent case, stray spaces and the spelling "Bangalore" |
| `items` | number of items |
| `order_value_inr` | basket value in Indian Rupees; some rows stored as text such as `INR 1,240` |
| `distance_km` | restaurant-to-customer distance |
| `prep_time_min` | kitchen preparation time |
| `rider_load` | orders already assigned to the rider |
| `weather` | `clear`, `rain`, `heavy_rain`, or the text `NA` |
| `payment_mode` | `upi`, `card`, `cod`, `wallet` |
| `promo_used` | 0/1 |
| `delivery_time_min` | **target of Part B, Stage 1 (ETA)** |
| `cancelled` | 0/1, **target of Part B, Stage 2 (cancellation risk)** |
| `refund_issued` | 0/1, recorded after the order outcome (leaks the target; never a feature) |

### Other files

- `restaurants.csv` — one row per restaurant: `restaurant_id`, `cuisine`, `rating`, `avg_prep_min`, `price_tier` (1 to 3).
- `customers.csv` — one row per customer: `customer_id`, `city`, `monthly_orders`, `avg_order_value_inr`, `promo_share`, `late_night_share` (three hidden behavioural segments; used in Part C).
- `interactions.csv` — separate rating panel: `user_id`, `restaurant_id`, `rating` (1 to 5); `user_id` is **not** the `customer_id` of `customers.csv`.
- `tickets.csv` — support tickets: `ticket_id`, `text`, `category` (`delivery_delay`, `refund`, `wrong_item`, `payment_failure`, `food_quality`, `account`).
- `help_center.json` — 18 policy documents (`doc_id`, `text`) used as the Part D retrieval corpus.
- `golden_set.json` — 16 questions with the `expected_doc_id` that answers each (Part D retrieval evaluation).
- `anomaly_truth.csv` — `order_id` of the 120 orders with an injected abnormal basket; used only to score Part C anomaly detectors.
- `train.csv` / `test.csv` — Part A cleaned orders split 80/20 (stratified on `cancelled`, seed 42) with `is_value_outlier`; missing values kept.
- `train_imputed.csv` / `test_imputed.csv` — the same split with missing values filled using training-set medians and weather mode.
