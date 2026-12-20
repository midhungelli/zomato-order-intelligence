# Zomato-style Order Intelligence Platform (capstone)

One repository holding the full system: cleaned and audited order data (Part A), delivery-time and
cancellation-risk models (Part B), customer segmentation, anomaly detection and recommendation (Part C),
a support assistant (Part D) and a served, monitored API (Part E). All data is synthetic, produced by
`data/generate_data.py` (seed 2026). Every other script uses seed 42.

## Repository layout

```
README.md  requirements.txt  Dockerfile  .dockerignore  .gitignore
data/         generate_data.py and every generated file; train/test (+ _imputed) splits; oos_questions.json; human_accuracy_grades.json
src/          cleaning.py (Part A), features.py (build_features + preprocessing), reporting.py
scripts/      partA_clean_and_audit.py, partB_eta.py, partB_cancel_risk.py, partB_neural.py, partC_customer_intelligence.py,
              partD_build_index.py, partD_support_assistant.py, partE_responsible_ai.py
reports/      partA_data_audit.md, partB_eta_model.md, partB_cancel_risk.md, partB_neural_challenger.md,
              partC_customer_intelligence.md, partD_support_assistant.md, partE_serving_and_responsible_ai.md
experiments/  experiment_log.csv
models/       eta_pipeline.joblib, cancel_pipeline.joblib, cancel_threshold.json, cancel_mlp.pt, support_config.json
prompts/      triage_zero_shot.txt, triage_few_shot.txt, rag_answer.txt, judge_rubric.txt
app/          main.py (FastAPI), llm.py, triage.py, retrieval.py, assistant.py, judge.py
guardrails/   input_guard.py, output_guard.py
mlops/        pipeline_gates.py, monitoring.py, drift.py
tests/        api_checks.py
docs/         verification_log.md, model_card_eta.md, model_card_cancel_risk.md, decisions.md
logs/         predictions.jsonl (written by the API; gitignored)
chroma_store/ persisted Chroma collection (gitignored; rebuilt by scripts/partD_build_index.py)
```

## Setup

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Stack: Python 3.12 on Linux, CPU only; exact versions pinned in `requirements.txt` (CPU-only PyTorch through the extra index at its top).

### Free-path choices made

- **Language model:** the local open-source `Qwen/Qwen2.5-0.5B-Instruct` through Hugging Face `transformers` on CPU (one-time download, then offline). Set `ASSISTANT_STUB=1` to use the deterministic stub instead (keyword triage, verbatim policy answers, overlap judge); the stub is used automatically if the model cannot be loaded.
- **Embedding model:** `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions), run locally. **Re-ranker:** `cross-encoder/ms-marco-MiniLM-L-6-v2`, run locally.
- **Vector store:** ChromaDB, in-process with local persistence in `chroma_store/` (cosine distance).
- **Docker:** used; the image was built and run (see `docs/verification_log.md`).

## Reproduce (run from the repository root, in this order)

Every script prints its key numbers; the one-line results below are from the reference run.

| # | Command | One-line result it prints |
|---|---|---|
| 1 | `python data/generate_data.py` | `orders.csv rows: 12400 \| unique order_id: 12000 \| duplicates: 400` |
| 2 | `PYTHONPATH=. python scripts/partA_clean_and_audit.py` | `cleaned row count: 11960` (then split sizes, NumPy check, test p-values) |
| 3 | `PYTHONPATH=. python scripts/partB_eta.py` | `runs logged 41 + FINAL \| chosen G02 Lasso \| test RMSE 6.1100 MAE 4.6492 R2 0.8284` (about 1.5 min) |
| 4 | `PYTHONPATH=. python scripts/partB_cancel_risk.py` | `threshold 0.10 \| test cost 6020.1 vs 0.5 7600.3 \| test PR-AUC 0.2443` |
| 5 | `PYTHONPATH=. python scripts/partB_neural.py` | `best epoch 6 val PR-AUC 0.2260 \| stopped after epoch 14` then the test comparison |
| 6 | `PYTHONPATH=. python scripts/partC_customer_intelligence.py` | `sparsity 0.9179 \| RMSE global-mean 1.1751 \| item-based 1.0055` and three top-5 lists |
| 7 | `PYTHONPATH=. python scripts/partD_build_index.py` | `collection 'help_center' count 18 \| distance cosine \| dim 384` |
| 8 | `PYTHONPATH=. python scripts/partD_support_assistant.py` | `triage few-shot: accuracy 0.81` ... `hybrid+rerank 0.8750 0.8631 \| best: hybrid+rerank` ... `threshold sweep best 0.25` (about 17 min on CPU with the local model) |
| 9 | `PYTHONPATH=. python mlops/drift.py` | `shift: heavy_rain 184 -> 598 of 2392 rows (414 relabelled); distance_km + 4` and both drift tables |
| 10 | `PYTHONPATH=. python scripts/partE_responsible_ai.py` | `fairness: DPD 0.0997 EOD 0.3260 ratio 0.5972 \| bands message 0.05 call 0.10` |
| 11 | `PYTHONPATH=. python mlops/pipeline_gates.py` | three `[PASS]` lines and `RELEASE ALLOWED` (exit status 0) |
| 12 | `PYTHONPATH=. python tests/api_checks.py` | `ALL API CHECKS PASSED` |

## Run the API (for a new engineer)

```bash
source .venv/bin/activate
PYTHONPATH=. python scripts/partD_build_index.py          # once, so /support/ask has its index
uvicorn app.main:app --host 0.0.0.0 --port 8000
# then open http://localhost:8000/docs, or:
curl -s localhost:8000/health
```

With Docker: `docker build -t zomato-order-intelligence .` then `docker run --rm -p 8000:8000 zomato-order-intelligence`.
Inside the container the Chroma store and the language model are absent, so `/support/ask` returns the refusal with `refused: true`; the prediction endpoints work fully.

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
