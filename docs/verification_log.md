# Verification log

Commands run from the repository root on 20 Dec 2026 19:25 IST, Python 3.12.3 on Linux (CPU only). Outputs pasted verbatim.

## Part E task 1 — API checks (tests/api_checks.py)

```text
$ PYTHONPATH=. python tests/api_checks.py
GET / /health /info -> 200; /health = {'status': 'ok'}
5 test rows: max |API - offline| ETA 0.00e+00 min, cancel probability 0.00e+00 (both < 1e-9)
sample /predict/eta -> {'eta_minutes': 51.70400825921677, 'model_version': 'eta_pipeline@4766aa58fd53'}
sample /predict/cancel-risk -> {'cancel_probability': 0.03778114777796455, 'flag': 0, 'threshold': 0.1, 'model_version': 'cancel_pipeline@9e2349c0458a'}
items = 0 -> 422; missing weather -> 422
support (policy question) -> {"answer": "The refund for your cancelled order will be processed within 5 to 7 working days.", "refused": false, "sources": ["ZPOL-RF-02", "ZPOL-PY-01", "ZPOL-RF-03"], "guardrails": {"input_guard": {"level1": false, "level2": false, "blocked": false}, "harm_category": "none", "harm_action": "allow: answer professionally", "top_similarity": 0.6724735498428345, "threshold_guard": "answered"}}
support (injection attempt) -> {"answer": "I don't have information about that. Please contact support.", "refused": true, "sources": [], "guardrails": {"input_guard": {"level1": true, "level2": false, "blocked": true}, "harm_category": "none", "harm_action": "allow: answer professionally", "threshold_guard": "refused"}}
200 simulated prediction requests: latency P50 12.39 ms | P95 22.64 ms | P99 30.42 ms
monitoring after the simulated traffic: {"total_predictions": 214, "total_errors": 0, "cancel_flagged_share_last_100": 0.14, "p50_ms": 9.441096499358537, "p95_ms": 21.425242547775266, "p99_ms": 40.58453921992627}
214 lines in logs/predictions.jsonl; 20 sample lines:
{"ts": "2026-12-20T13:55:33.036+00:00", "endpoint": "/predict/eta", "model_version": "eta_pipeline@4766aa58fd53", "prediction": 51.482, "confidence": null, "latency_ms": 10.116}
{"ts": "2026-12-20T13:55:33.050+00:00", "endpoint": "/predict/cancel-risk", "model_version": "cancel_pipeline@9e2349c0458a", "prediction": 0, "confidence": 0.9497, "latency_ms": 11.543}
{"ts": "2026-12-20T13:55:33.064+00:00", "endpoint": "/predict/eta", "model_version": "eta_pipeline@4766aa58fd53", "prediction": 45.103, "confidence": null, "latency_ms": 10.4}
{"ts": "2026-12-20T13:55:33.077+00:00", "endpoint": "/predict/cancel-risk", "model_version": "cancel_pipeline@9e2349c0458a", "prediction": 0, "confidence": 0.9683, "latency_ms": 10.096}
{"ts": "2026-12-20T13:55:33.091+00:00", "endpoint": "/predict/eta", "model_version": "eta_pipeline@4766aa58fd53", "prediction": 60.91, "confidence": null, "latency_ms": 9.986}
{"ts": "2026-12-20T13:55:33.105+00:00", "endpoint": "/predict/cancel-risk", "model_version": "cancel_pipeline@9e2349c0458a", "prediction": 0, "confidence": 0.9225, "latency_ms": 10.195}
{"ts": "2026-12-20T13:55:33.119+00:00", "endpoint": "/predict/eta", "model_version": "eta_pipeline@4766aa58fd53", "prediction": 45.524, "confidence": null, "latency_ms": 10.036}
{"ts": "2026-12-20T13:55:33.133+00:00", "endpoint": "/predict/cancel-risk", "model_version": "cancel_pipeline@9e2349c0458a", "prediction": 0, "confidence": 0.9508, "latency_ms": 11.221}
{"ts": "2026-12-20T13:55:33.147+00:00", "endpoint": "/predict/eta", "model_version": "eta_pipeline@4766aa58fd53", "prediction": 65.877, "confidence": null, "latency_ms": 10.167}
{"ts": "2026-12-20T13:55:33.161+00:00", "endpoint": "/predict/cancel-risk", "model_version": "cancel_pipeline@9e2349c0458a", "prediction": 0, "confidence": 0.9709, "latency_ms": 11.161}
{"ts": "2026-12-20T13:55:33.174+00:00", "endpoint": "/predict/eta", "model_version": "eta_pipeline@4766aa58fd53", "prediction": 54.696, "confidence": null, "latency_ms": 9.714}
{"ts": "2026-12-20T13:55:33.188+00:00", "endpoint": "/predict/cancel-risk", "model_version": "cancel_pipeline@9e2349c0458a", "prediction": 0, "confidence": 0.9416, "latency_ms": 10.611}
{"ts": "2026-12-20T13:55:33.202+00:00", "endpoint": "/predict/eta", "model_version": "eta_pipeline@4766aa58fd53", "prediction": 60.85, "confidence": null, "latency_ms": 10.905}
{"ts": "2026-12-20T13:55:33.215+00:00", "endpoint": "/predict/cancel-risk", "model_version": "cancel_pipeline@9e2349c0458a", "prediction": 0, "confidence": 0.9744, "latency_ms": 10.982}
{"ts": "2026-12-20T13:55:33.229+00:00", "endpoint": "/predict/eta", "model_version": "eta_pipeline@4766aa58fd53", "prediction": 57.176, "confidence": null, "latency_ms": 10.989}
{"ts": "2026-12-20T13:55:33.242+00:00", "endpoint": "/predict/cancel-risk", "model_version": "cancel_pipeline@9e2349c0458a", "prediction": 0, "confidence": 0.9887, "latency_ms": 10.674}
{"ts": "2026-12-20T13:55:33.256+00:00", "endpoint": "/predict/eta", "model_version": "eta_pipeline@4766aa58fd53", "prediction": 33.11, "confidence": null, "latency_ms": 11.056}
{"ts": "2026-12-20T13:55:33.271+00:00", "endpoint": "/predict/cancel-risk", "model_version": "cancel_pipeline@9e2349c0458a", "prediction": 0, "confidence": 0.9752, "latency_ms": 11.017}
{"ts": "2026-12-20T13:55:33.285+00:00", "endpoint": "/predict/eta", "model_version": "eta_pipeline@4766aa58fd53", "prediction": 80.912, "confidence": null, "latency_ms": 10.781}
{"ts": "2026-12-20T13:55:33.298+00:00", "endpoint": "/predict/cancel-risk", "model_version": "cancel_pipeline@9e2349c0458a", "prediction": 1, "confidence": 0.8988, "latency_ms": 10.791}
ALL API CHECKS PASSED
[exit status: 0]
```

## Part E task 3 — release gates: a passing run and a deliberately failing run

```text
$ PYTHONPATH=. python mlops/pipeline_gates.py
[PASS] data-quality gate: {"rows": 9568, "features_after_preprocessing": 28, "minority_share": 0.0654}
[PASS] model gate: {"eta_rmse": 6.11, "eta_baseline_rmse": 14.7496, "cancel_pr_auc": 0.2443}
[PASS] output gate: {"cancel_labels": [0, 1], "eta_min": 23.568}
RELEASE ALLOWED
[exit status: 0]
```

```text
$ python -c "import pandas as pd; d = pd.read_csv('data/train.csv'); d['distance_km'] = 3.0; d.to_csv('/tmp/train_constant_distance.csv', index=False)"
[exit status: 0]
```

```text
$ PYTHONPATH=. python mlops/pipeline_gates.py --train /tmp/train_constant_distance.csv
[FAIL] data-quality gate: {"rows": 9568, "features_after_preprocessing": 28, "minority_share": 0.0654}
        reason: constant feature: distance_km
[PASS] model gate: {"eta_rmse": 6.11, "eta_baseline_rmse": 14.7496, "cancel_pr_auc": 0.2443}
[PASS] output gate: {"cancel_labels": [0, 1], "eta_min": 23.568}
RELEASE BLOCKED
[exit status: 1]
```

## Part E task 5 — drift detection

```text
$ PYTHONPATH=. python mlops/drift.py
weather missing: 193 of 9568 reference rows, 46 of 2392 test rows
shift: heavy_rain 184 -> 598 of 2392 rows (414 relabelled); distance_km + 4
(a) reference vs test
                              feature      model feature?  bins used  KS statistic  KS p-value    PSI   status
                               items                 yes          6        0.0080      0.9996 0.0007 no drift
                     order_value_inr                 yes         10        0.0133      0.8861 0.0017 no drift
                         distance_km                 yes         10        0.0142      0.8471 0.0031 no drift
                       prep_time_min not a model feature         10        0.0144      0.8324 0.0030 no drift
                          rider_load not a model feature          5        0.0048      1.0000 0.0009 no drift
                          promo_used                 yes          1        0.0080      0.9996 0.0000 no drift
weather (4 categories incl. missing)                 yes          4           NaN         NaN 0.0007 no drift
(b) reference vs shifted test
                              feature      model feature?  bins used  KS statistic  KS p-value    PSI            status
                               items                 yes          6        0.0080      0.9996 0.0007          no drift
                     order_value_inr                 yes         10        0.0133      0.8861 0.0017          no drift
                         distance_km                 yes         10        0.6178      0.0000 4.8945 SIGNIFICANT drift
                       prep_time_min not a model feature         10        0.0144      0.8324 0.0030          no drift
                          rider_load not a model feature          5        0.0048      1.0000 0.0009          no drift
                          promo_used                 yes          1        0.0080      0.9996 0.0000          no drift
weather (4 categories incl. missing)                 yes          4           NaN         NaN 0.2326 SIGNIFICANT drift
wrote reports/partE_drift_tables.md
[exit status: 0]
```

## Part E task 2 — Docker build and run

```text
$ docker build -t zomato-order-intelligence:latest .
Step 1/8 : FROM python:3.12-slim
Step 2/8 : WORKDIR /app
 ---> Using cache
Step 3/8 : COPY requirements.txt .
 ---> Using cache
Step 4/8 : RUN pip install --no-cache-dir -r requirements.txt
 ---> Using cache
Step 5/8 : COPY . .
 ---> Using cache
Step 6/8 : ENV HF_HUB_OFFLINE=1 ASSISTANT_STUB=1
 ---> Using cache
Step 7/8 : EXPOSE 8000
 ---> Using cache
Step 8/8 : CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
 ---> Using cache
Successfully built 54ca7e29b8e5
Successfully tagged zomato-order-intelligence:latest
$ docker images zomato-order-intelligence --format "{{.Repository}}:{{.Tag}} {{.Size}}"
zomato-order-intelligence:latest 3.28GB
$ docker run -d --rm --name zomato-api -p 8000:8000 zomato-order-intelligence:latest
f0b74029dfb3
$ curl -s localhost:8000/health
{"status":"ok"}
$ curl -s -X POST localhost:8000/predict/eta -H 'Content-Type: application/json' -d '{"order_ts": "2026-03-14 20:15:00", "city": "Pune", "restaurant_id": 12, "items": 3, "order_value_inr": 640.0, "distance_km": 4.2, "weather": "rain", "payment_mode": "upi", "promo_used": 0}'
{"eta_minutes":65.41049591152526,"model_version":"eta_pipeline@4766aa58fd53"}
$ curl -s -X POST localhost:8000/predict/cancel-risk -H 'Content-Type: application/json' -d '{"order_ts": "2026-03-14 20:15:00", "city": "Pune", "restaurant_id": 12, "items": 3, "order_value_inr": 640.0, "distance_km": 4.2, "weather": "rain", "payment_mode": "upi", "promo_used": 0}'
{"cancel_probability":0.04155259970446166,"flag":0,"threshold":0.1,"model_version":"cancel_pipeline@9e2349c0458a"}
$ curl -s -X POST localhost:8000/support/ask -H 'Content-Type: application/json' -d '{"question": "How long until my cancelled order money comes back?"}'
{"answer":"I don't have information about that. Please contact support.","refused":true,"sources":[],"guardrails":{"input_guard":{"level1":false,"level2":false,"blocked":false},"harm_category":"none","harm_action":"allow: answer professionally","error":"support index unavailable","threshold_guard":"refused"}}
$ docker stop zomato-api
zomato-api
```

Inside the container `/support/ask` returns the refusal string with `refused: true` (guardrail field `error: support index unavailable`): the Chroma store (`chroma_store/`, gitignored and excluded from the image) and the downloaded language model are not in the image, and the image sets `HF_HUB_OFFLINE=1` so it never tries to download a model at request time. This is the behaviour the brief accepts; the prediction endpoints work fully in the container, and `/support/ask` works fully outside it (see the API checks above).
