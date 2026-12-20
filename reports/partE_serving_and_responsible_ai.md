# Part E — Serving, MLOps, monitoring and responsible AI

Numbers come from `scripts/partE_responsible_ai.py`, `mlops/drift.py`, `mlops/pipeline_gates.py` and `tests/api_checks.py`; the command outputs are pasted verbatim in `docs/verification_log.md`.

## 1. API

`app/main.py` (FastAPI): `GET /` welcome, `GET /health` -> `{"status": "ok"}`, `GET /info` (model names, versions, feature lists, live monitoring numbers), `POST /predict/eta` (`eta_minutes`, `model_version`), `POST /predict/cancel-risk` (`cancel_probability`, `flag` at the saved threshold 0.10, `threshold`, `model_version`) and `POST /support/ask` (`answer`, `refused`, `sources` and the guardrail decisions: Part D input guard and harm policy, similarity-threshold guard, output guard). Request bodies are Pydantic models (`items >= 1`, `weather` one of three values, `city`, `payment_mode` restricted, `promo_used` 0/1), so a missing or invalid field returns 422. Both models are loaded once at start-up from `models/`; both saved pipelines start with `FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})`, so the service runs the training feature code with the training-set counts and cannot drift from training. The request accepts only the columns the Part B leakage register allows (no `prep_time_min`, no `rider_load`). `tests/api_checks.py` uses `with TestClient(app) as client:` so the start-up runs; its output (equality with the offline pipelines within 1e-9, the 422 cases, the refused injection) is in the verification log.

## 2. Packaging

`requirements.txt` pins every package the code imports (CPU-only PyTorch via `--extra-index-url https://download.pytorch.org/whl/cpu` at the top, which keeps the image small); `.gitignore` excludes `__pycache__/`, virtual environments, `chroma_store/` and `logs/`; `.dockerignore` keeps the build context small; the `Dockerfile` starts from `python:3.12-slim`, sets a working directory, copies and installs `requirements.txt` before copying the code (so the dependency layer is cached) and starts Uvicorn on host 0.0.0.0, port 8000. The Chroma store is gitignored and the language model is not in the image, so inside the container `/support/ask` returns the refusal string with `refused: true`; the build, run and `/health` evidence is in the verification log.

## 3. Release gates

`mlops/pipeline_gates.py` runs three gates and exits with status 1 if any fails: a data-quality gate on `data/train.csv` (no missing values after the pipeline's imputation, the feature count the model expects, a binary `cancelled` target, no constant input column, minority-class share at least 5 percent), a model gate (ETA test RMSE at least 30 percent below baseline; cancel-risk PR-AUC at least twice the positive rate; no NaN probabilities) and an output gate (cancel labels only 0 or 1; all ETA predictions positive). The verification log shows a passing run and a deliberately failing run (a training copy with `distance_km` constant). The 5 percent minority-share floor is a configurable constant because cancellation is a naturally rare event (about 6.5 percent): a fixed stricter floor would block every healthy release, so it is relaxed for rare targets rather than hard-coded.

## 4. Structured logging and metrics

Every prediction writes one JSON line to `logs/predictions.jsonl` (gitignored; sample lines are in the verification log) with timestamp, endpoint, model version, prediction, a confidence value (cancel-risk: the probability of the predicted class; support: the top retrieval similarity; ETA: none, a regression has no class probability) and latency in milliseconds. It never stores the raw request body, personal data or any key. `mlops/monitoring.py` keeps a counter (total predictions, total errors), a gauge (share of the last 100 cancel-risk predictions that were flagged) and a latency distribution. P50, P95 and P99 for 200 simulated requests are in the verification log. The P99 matters more than the average because it is the delay the slowest 1 in 100 customers actually experiences at checkout, and a few slow calls hide completely inside a healthy-looking mean.

## 5. Drift detection (`mlops/drift.py`)

Two-sample Kolmogorov-Smirnov test and PSI with 10 bins at the reference quantiles (duplicate edges dropped, the number of bins actually used is shown, 1e-4 added to empty bins; PSI = sum of (actual share - expected share) x ln(actual share / expected share)). `promo_used` has two values, so its quantile edges collapse to a single bin and its PSI is 0 by definition. `prep_time_min` and `rider_load` are excluded from the model by the leakage register but still monitored as data inputs. Flags: PSI below 0.1 no drift, 0.1 to 0.2 monitor, above 0.2 significant.

Weather is missing in 193 of 9,568 reference training rows and 46 of 2,392 reference test rows (treated as its own category). Shifted copy: `distance_km` + 4 and heavy_rain raised from 184 to 598 of 2,392 rows (exactly 25 percent rounded to a whole row; 414 rows relabelled at random, seed 42).

**(a) Reference (data/train.csv) vs data/test.csv**

| feature | model feature? | bins used | KS statistic | KS p-value | PSI | status |
|---|---|---|---|---|---|---|
| items | yes | 6 | 0.0080 | 0.9996 | 0.0007 | no drift |
| order_value_inr | yes | 10 | 0.0133 | 0.8861 | 0.0017 | no drift |
| distance_km | yes | 10 | 0.0142 | 0.8471 | 0.0031 | no drift |
| prep_time_min | not a model feature | 10 | 0.0144 | 0.8324 | 0.0030 | no drift |
| rider_load | not a model feature | 5 | 0.0048 | 1.0000 | 0.0009 | no drift |
| promo_used | yes | 1 | 0.0080 | 0.9996 | 0.0000 | no drift |
| weather (4 categories incl. missing) | yes | 4 |  |  | 0.0007 | no drift |

**(b) Reference vs the shifted test copy**

| feature | model feature? | bins used | KS statistic | KS p-value | PSI | status |
|---|---|---|---|---|---|---|
| items | yes | 6 | 0.0080 | 0.9996 | 0.0007 | no drift |
| order_value_inr | yes | 10 | 0.0133 | 0.8861 | 0.0017 | no drift |
| distance_km | yes | 10 | 0.6178 | 0.0000 | 4.8945 | SIGNIFICANT drift |
| prep_time_min | not a model feature | 10 | 0.0144 | 0.8324 | 0.0030 | no drift |
| rider_load | not a model feature | 5 | 0.0048 | 1.0000 | 0.0009 | no drift |
| promo_used | yes | 1 | 0.0080 | 0.9996 | 0.0000 | no drift |
| weather (4 categories incl. missing) | yes | 4 |  |  | 0.2326 | SIGNIFICANT drift |


Retraining rule: if any model feature shows PSI above 0.2 for two consecutive weekly checks, or the model gate fails on the latest labelled week, the team retrains both models on the most recent data and releases them only after all three gates pass. A PSI between 0.1 and 0.2 opens a monitoring ticket and the check moves to daily.

## 6. Responsible AI

### (i) Fairness by city (test set, threshold 0.10)

| city | orders | positives | selection rate | true-positive rate | false-positive rate | precision |
|---|---|---|---|---|---|---|
| Bengaluru | 518 | 33 | 0.1699 | 0.3636 | 0.1567 | 0.1364 |
| Delhi | 450 | 25 | 0.1600 | 0.6000 | 0.1341 | 0.2083 |
| Hyderabad | 426 | 29 | 0.1479 | 0.5517 | 0.1184 | 0.2540 |
| Mumbai | 525 | 29 | 0.2476 | 0.6897 | 0.2218 | 0.1538 |
| Pune | 473 | 41 | 0.1691 | 0.4390 | 0.1435 | 0.2250 |

Demographic parity difference (max - min selection rate) = **0.0997**; equal-opportunity difference (max - min true-positive rate) = **0.3260**; selection ratio (lowest / highest selection rate) = **0.5972** (below 0.80: FLAGGED).
Interpretation: each city has only 25 to 41 cancelled test orders, so one or two orders move a city's true-positive rate by several points; the differences are as likely to be noise as bias and must be re-checked on more data. City is not a model input except through distance and restaurants, but it can still act as a proxy. Mitigation: monitor these measures every month and, if a gap persists, set per-city thresholds that equalise the true-positive rate; the trade-off is a higher total cost, because each city then runs away from its own cost-optimal threshold, and the extra calls must be paid for.

### (ii) Privacy

| file | column / key | class | reason |
|---|---|---|---|
| orders.csv | order_id | direct identifier | uniquely identifies one order and so one customer's purchase |
| orders.csv | customer_id | direct identifier | identifies a customer account |
| orders.csv | restaurant_id | quasi-identifier | combined with time and distance can narrow down where someone lives or eats |
| orders.csv | order_ts | quasi-identifier | exact time of a person's order |
| orders.csv | city | quasi-identifier | location |
| orders.csv | items, prep_time_min, rider_load, weather, payment_mode, promo_used | non-identifying | order attributes |
| orders.csv | order_value_inr, distance_km | quasi-identifier | rare values plus time can single out an order / home distance |
| orders.csv | delivery_time_min, cancelled, refund_issued | non-identifying | outcomes |
| restaurants.csv | restaurant_id, cuisine, rating, avg_prep_min, price_tier | non-identifying | business data, no person |
| customers.csv | customer_id | direct identifier | identifies a customer account |
| customers.csv | city, monthly_orders, avg_order_value_inr, late_night_share | quasi-identifier | behavioural profile that can single a person out |
| customers.csv | promo_share | non-identifying | aggregate share |
| interactions.csv | user_id | direct identifier | identifies a panel user |
| interactions.csv | restaurant_id | quasi-identifier | preferences can reveal habits |
| interactions.csv | rating | non-identifying | a score |
| tickets.csv | ticket_id | direct identifier | links to one customer's complaint |
| tickets.csv | text | quasi-identifier | free text can contain names, numbers or addresses |
| tickets.csv | category | non-identifying | label |
| anomaly_truth.csv | order_id | direct identifier | identifies orders |
| help_center.json | doc_id, text | non-identifying | public policy text |
| golden_set.json | question, expected_doc_id | non-identifying | written test questions |

Pseudonymisation replaces identifiers with a consistent token (for example a keyed hash) so records can still be linked, and whoever holds the key can re-identify them. Anonymisation removes or aggregates data irreversibly so that no one can re-identify a person, even with other data. Decision: prediction logs store **no identifiers at all** (not even pseudonymised): monitoring needs only model version, prediction, confidence and latency. If debugging ever needs to link a log line to an order, the order id would be stored as a keyed hash with the key in a secret store and a 30-day retention limit.

### (iii) Documentation

`docs/model_card_eta.md` and `docs/model_card_cancel_risk.md` (intended use, training data, metrics overall and by segment, limitations and ethical considerations) and `docs/decisions.md` (decision records and a risk register).

### (iv) Human oversight

Band thresholds come from the Part B Stage 2 cost sweep on training out-of-fold probabilities: with the INR 15 cost of a call the cost-optimal threshold is 0.10 (the Stage 2 threshold); re-running the same sweep with an automated message cost of INR 2 (assumption, see `docs/decisions.md`) gives 0.05 (0.05 is the lowest threshold the sweep tests). Expected volumes on the test set, scaled to 1,000 orders:

| band | rule | action | orders per 1,000 | cancellations per 1,000 in band | action cost INR per 1,000 | unflagged-cancellation cost INR per 1,000 |
|---|---|---|---|---|---|---|
| low | p < 0.05 | no action | 575.7 | 13.4 | 0.0 | 1605.4 |
| medium | 0.05 <= p < 0.10 | proactive confirmation message | 243.3 | 18.4 | 486.6 | 0.0 |
| high | p >= 0.10 | human support call | 181.0 | 33.9 | 2715.3 | 0.0 |

A human calls only the high band; nobody is penalised automatically, and the medium band receives only a reversible message.

