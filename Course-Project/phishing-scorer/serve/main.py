"""HW3 — FastAPI serving for the phishing-obviousness scorer.

Default /predict backend is ONNX-INT8 (fast, for reactive per-keystroke scoring in the
Whalen editor); /explain returns Integrated-Gradients token spans and lazily loads the
PyTorch model on first use (gradients aren't available in ONNX). Both models come from
the W&B Model Registry (see download_model.py) — nothing is hardcoded in the repo.

Endpoints:
  GET  /health          -> service + backend status
  POST /predict         -> score a single email (fast path)
  POST /predict/batch   -> score a list of emails
  POST /explain         -> score + per-token attributions (on-demand, PyTorch)
  GET  /metrics         -> Prometheus metrics (HW4 monitoring)
  GET  /docs            -> interactive Swagger UI (auto)

Env: BACKEND=onnx|torch (default onnx), ONNX_DIR, MODEL_DIR, CALIB_T, THRESHOLD.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException
from prometheus_fastapi_instrumentator import Instrumentator
from pydantic import BaseModel, Field

import download_model as dl
import metrics as m
from predlog import log_prediction

BACKEND = os.environ.get("BACKEND", "onnx").lower()

app = FastAPI(title="Phishing-Obviousness Scorer", version="1.2",
              description="Calibrated phishing verdict + 1-10 obviousness score, "
                          "on-demand token-level explanations (HW3), Prometheus metrics (HW4).")

# HW4 — auto HTTP metrics (request count + latency histograms per endpoint) on GET /metrics.
Instrumentator().instrument(app).expose(app, include_in_schema=False)
scorer = None        # ONNX or PyTorch, loaded at startup
explainer = None     # PyTorch + Captum, lazily loaded on first /explain


class EmailIn(BaseModel):
    html: str = Field(..., description="Raw email body (HTML or plain text).")
    subject: str = Field("", description="Email subject line (optional).")


class BatchIn(BaseModel):
    emails: list[EmailIn]


class ExplainIn(EmailIn):
    top_k: int | None = Field(None, description="Return only the top-k tokens by |attr|.")


class PredictionOut(BaseModel):
    label: str
    p_phish: float
    raw_p: float
    obviousness_1_10: float


@app.on_event("startup")
def _load() -> None:
    global scorer
    if BACKEND == "torch":
        from infer import TorchScorer
        if not (Path(dl.MODEL_DIR) / "config.json").exists():
            dl.download_torch()
        scorer = TorchScorer(dl.MODEL_DIR)
    else:
        from onnx_infer import OnnxScorer
        if not (Path(dl.ONNX_DIR) / "model.int8.onnx").exists():
            dl.download_onnx()
        scorer = OnnxScorer(dl.ONNX_DIR)
    print(f"backend={BACKEND} scorer loaded")


def _get_explainer():
    global explainer
    if explainer is None:
        from explain import Explainer
        if not (Path(dl.MODEL_DIR) / "config.json").exists():
            dl.download_torch()  # pull the PyTorch model on first explain call
        explainer = Explainer(dl.MODEL_DIR)
        print("explainer loaded (PyTorch + Captum)")
    return explainer


@app.get("/health")
def health() -> dict:
    return {"status": "ok" if scorer is not None else "loading",
            "backend": BACKEND, "explain_ready": explainer is not None}


@app.post("/predict", response_model=PredictionOut)
def predict(email: EmailIn) -> dict:
    if scorer is None:
        raise HTTPException(503, "model not loaded yet")
    t0 = time.perf_counter()
    result = scorer.score(email.html, email.subject)
    dt = time.perf_counter() - t0
    m.record_prediction(result, "predict", dt)
    log_prediction(email.html, email.subject, result, "predict", dt * 1000)
    return result


@app.post("/predict/batch", response_model=list[PredictionOut])
def predict_batch(batch: BatchIn) -> list[dict]:
    if scorer is None:
        raise HTTPException(503, "model not loaded yet")
    emails = [e.model_dump() for e in batch.emails]
    t0 = time.perf_counter()
    results = scorer.score_batch(emails)
    dt = (time.perf_counter() - t0) / max(len(results), 1)  # per-email latency
    for e, r in zip(emails, results):
        m.record_prediction(r, "predict_batch", dt)
        log_prediction(e.get("html", ""), e.get("subject", ""), r, "predict_batch", dt * 1000)
    return results


@app.post("/explain")
def explain(email: ExplainIn) -> dict:
    t0 = time.perf_counter()
    out = _get_explainer().explain(email.html, email.subject, top_k=email.top_k)
    out["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    return out


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8080)
