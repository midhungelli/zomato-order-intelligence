"""FastAPI service for the Order Intelligence platform (Part E task 1).

Start:  uvicorn app.main:app --host 0.0.0.0 --port 8000      (from the repository root)
The models are loaded ONCE at start-up from models/. Both saved pipelines start with build_features, so the
service runs exactly the feature code used in training (no training-serving skew).
"""
import json
import os
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from mlops.monitoring import Monitor
from src.features import CATEGORICAL_FEATURES, INPUT_COLUMNS, NUMERIC_FEATURES
from src.reporting import sha256_file

LOG_PATH = "logs/predictions.jsonl"
STATE = {}


class OrderRequest(BaseModel):
    """One order, with only the columns the leakage register allows (no prep_time_min, no rider_load)."""
    order_ts: str = Field(..., examples=["2026-03-14 20:15:00"])
    city: Literal["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
    restaurant_id: int = Field(..., ge=1)
    items: int = Field(..., ge=1)
    order_value_inr: float = Field(..., gt=0)
    distance_km: float = Field(..., gt=0)
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: Literal["upi", "card", "cod", "wallet"]
    promo_used: int = Field(..., ge=0, le=1)


class QuestionRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)


def _version(path):
    return f"{os.path.basename(path).split('.')[0]}@{sha256_file(path)[:12]}"


@asynccontextmanager
async def lifespan(app):
    STATE["eta"] = joblib.load("models/eta_pipeline.joblib")
    STATE["cancel"] = joblib.load("models/cancel_pipeline.joblib")
    with open("models/cancel_threshold.json") as f:
        STATE["threshold"] = float(json.load(f)["threshold"])
    STATE["eta_version"] = _version("models/eta_pipeline.joblib")
    STATE["cancel_version"] = _version("models/cancel_pipeline.joblib")
    STATE["monitor"] = Monitor()
    os.makedirs("logs", exist_ok=True)
    yield
    STATE.clear()


app = FastAPI(title="Order Intelligence API", version="1.0", lifespan=lifespan)


def _log(endpoint, model_version, prediction, confidence, latency_ms):
    """One JSON line per prediction. Never the raw request body, personal data or any key."""
    line = {"ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), "endpoint": endpoint,
            "model_version": model_version, "prediction": prediction, "confidence": confidence,
            "latency_ms": round(latency_ms, 3)}
    with open(LOG_PATH, "a") as f:
        f.write(json.dumps(line) + "\n")


def _frame(req):
    return pd.DataFrame([req.model_dump()])[INPUT_COLUMNS]


@app.get("/")
def root():
    return {"message": "Order Intelligence API: delivery-time estimates, cancellation risk and a policy support assistant. See /docs."}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/info")
def info():
    from app.assistant import load_config
    return {"models": {
        "eta": {"name": type(STATE["eta"].named_steps["model"]).__name__, "version": STATE["eta_version"]},
        "cancel_risk": {"name": type(STATE["cancel"].named_steps["model"]).__name__, "version": STATE["cancel_version"],
                        "threshold": STATE["threshold"]},
        "support": {"llm": os.environ.get("ASSISTANT_MODEL", "Qwen/Qwen2.5-0.5B-Instruct"), **load_config()}},
        "request_features": INPUT_COLUMNS, "model_features": NUMERIC_FEATURES + CATEGORICAL_FEATURES,
        "monitoring": STATE["monitor"].snapshot()}


@app.post("/predict/eta")
def predict_eta(req: OrderRequest):
    t = time.perf_counter()
    eta = float(STATE["eta"].predict(_frame(req))[0])
    ms = (time.perf_counter() - t) * 1000
    STATE["monitor"].record(ms, "/predict/eta")
    _log("/predict/eta", STATE["eta_version"], round(eta, 3), None, ms)
    return {"eta_minutes": eta, "model_version": STATE["eta_version"]}


@app.post("/predict/cancel-risk")
def predict_cancel(req: OrderRequest):
    t = time.perf_counter()
    p = float(STATE["cancel"].predict_proba(_frame(req))[0, 1])
    flag = int(p >= STATE["threshold"])
    ms = (time.perf_counter() - t) * 1000
    STATE["monitor"].record(ms, "/predict/cancel-risk", flag=flag)
    _log("/predict/cancel-risk", STATE["cancel_version"], flag, round(max(p, 1 - p), 4), ms)
    return {"cancel_probability": p, "flag": flag, "threshold": STATE["threshold"], "model_version": STATE["cancel_version"]}


@app.post("/support/ask")
def support_ask(req: QuestionRequest):
    from app.assistant import REFUSAL, answer
    from guardrails.input_guard import check_input, harm_policy
    from guardrails.output_guard import guard_output
    t = time.perf_counter()
    harm_cat, harm_action, harm_reply = harm_policy(req.question)
    guard = check_input(req.question)
    decisions = {"input_guard": guard, "harm_category": harm_cat, "harm_action": harm_action}
    if harm_reply is not None:
        result = {"answer": harm_reply, "refused": True, "sources": []}
    elif guard["blocked"]:
        result = {"answer": REFUSAL, "refused": True, "sources": []}
    else:
        try:
            r = answer(req.question)
            decisions["top_similarity"] = r["top_similarity"]
            result = {"answer": guard_output(r["answer"]), "refused": r["refused"], "sources": r["sources"]}
        except Exception:  # retrieval index or models missing (e.g. inside the container): refuse safely
            decisions["error"] = "support index unavailable"
            result = {"answer": REFUSAL, "refused": True, "sources": []}
    decisions["threshold_guard"] = "refused" if result["refused"] else "answered"
    ms = (time.perf_counter() - t) * 1000
    STATE["monitor"].record(ms, "/support/ask", error="error" in decisions)
    _log("/support/ask", "support-assistant", "refused" if result["refused"] else "answered",
         round(decisions.get("top_similarity", 0.0), 4), ms)
    return {**result, "guardrails": decisions}
