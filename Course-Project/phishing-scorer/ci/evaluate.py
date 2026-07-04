"""Evaluate the served model and emit a CML report (metrics + plots + report.md).

This is the *new* piece the CML research adds. It does NOT reimplement scoring: it
imports the existing serving modules from ``serve/`` (single source of truth) and only
adds the evaluation + reporting layer on top:

  1. score the hand-labelled set (``ci/data/labeled_v1.parquet`` — a committed snapshot of
     the DVC-tracked ``data/labeled/labeled_v1.parquet`` so the report is reproducible on a
     fresh CI checkout) through the same ONNX-INT8 path the service uses in production;
  2. compute quality metrics (accuracy / precision / recall / F1), the calibration
     signal (Spearman between the human 1-10 obviousness rating and the model score),
     and batch=1 latency;
  3. render three plots and a Markdown report;
  4. diff the numbers against a committed baseline so the report shows what changed.

The Markdown file is what ``cml comment create`` posts into the pull request. Running
this script locally produces exactly the same report.md / PNGs — only the "post it to
the PR" step needs GitHub Actions.

Env knobs (all optional):
  DATA_PATH      labelled parquet to score        (default ci/data/labeled_v1.parquet)
  ONNX_DIR       downloaded ONNX-INT8 model dir    (default models/onnx)
  MODEL_DIR      downloaded PyTorch model dir      (default models/serve)
  OUT_DIR        where report.md + PNGs are written(default ci/out)
  BASELINE       committed reference metrics.json  (default ci/metrics_baseline.json)
  MODEL_NAME     label shown in the report         (default distilbert-aug-onnx:int8)
  INCLUDE_TORCH  also time the PyTorch backend     (default 1; skipped if unavailable)
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")  # headless: no display on CI runners
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

# --- make the serve/ modules importable (one source of truth for scoring) --------
HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path.insert(0, str(PROJECT / "serve"))

from onnx_infer import OnnxScorer  # noqa: E402

DATA_PATH = os.environ.get("DATA_PATH", "ci/data/labeled_v1.parquet")
ONNX_DIR = os.environ.get("ONNX_DIR", "models/onnx")
MODEL_DIR = os.environ.get("MODEL_DIR", "models/serve")
OUT_DIR = Path(os.environ.get("OUT_DIR", "ci/out"))
BASELINE = os.environ.get("BASELINE", "ci/metrics_baseline.json")
MODEL_NAME = os.environ.get("MODEL_NAME", "distilbert-aug-onnx:int8")
INCLUDE_TORCH = os.environ.get("INCLUDE_TORCH", "1") == "1"

POS = "Phishing"  # positive class for the binary verdict


# --------------------------------------------------------------------------- #
# scoring + metrics
# --------------------------------------------------------------------------- #
def _score(scorer, texts: list[str]) -> list[dict]:
    """Score already-normalised scoring text through a serve/ backend.

    The parquet ``text`` column is the same normalised representation the model was
    trained/served on, and ``html_to_scoring_text`` is idempotent on it (no HTML tags,
    <URL>/<NUM> already in place), so passing it as ``html`` round-trips unchanged.
    """
    return scorer.score_batch([{"html": t, "subject": ""} for t in texts])


def _median_latency_ms(scorer, texts: list[str], warmup: int = 3) -> float:
    """Batch=1 median latency in ms — mirrors reactive per-item scoring."""
    for t in texts[:warmup]:  # warm up caches / first-call overhead
        scorer.score(t)
    timings = []
    for t in texts:
        start = time.perf_counter()
        scorer.score(t)
        timings.append((time.perf_counter() - start) * 1000.0)
    return float(np.median(timings))


def _quality(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[1], average="binary", zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(p),
        "recall": float(r),
        "f1": float(f1),
    }


# --------------------------------------------------------------------------- #
# plots
# --------------------------------------------------------------------------- #
def _plot_confusion(y_true: np.ndarray, y_pred: np.ndarray, path: Path) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], ["Safe", "Phishing"])
    ax.set_yticks([0, 1], ["Safe", "Phishing"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion matrix")
    thresh = cm.max() / 2 if cm.max() else 0
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _plot_calibration(human: np.ndarray, model_ob: np.ndarray, rho: float, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.0, 3.4))
    ax.scatter(human, model_ob, alpha=0.7)
    ax.plot([1, 10], [1, 10], "--", color="grey", linewidth=1, label="perfect agreement")
    ax.set_xlabel("Human obviousness (1-10)")
    ax.set_ylabel("Model obviousness (1-10)")
    title = "Human vs model (phishing subset)"
    if rho == rho:  # not NaN
        title += f"\nSpearman ρ = {rho:.2f}"
    ax.set_title(title)
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 11)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _plot_latency(latencies: dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    names = list(latencies.keys())
    vals = [latencies[n] for n in names]
    bars = ax.bar(names, vals, color=["#2a7", "#d84"][: len(names)])
    ax.set_ylabel("Median latency, ms (batch=1)")
    ax.set_title("Inference latency")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.1f}", ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# report
# --------------------------------------------------------------------------- #
def _delta(metrics: dict, baseline: dict | None) -> dict:
    """Signed change vs the committed baseline (empty if there is no baseline)."""
    if not baseline:
        return {}
    out = {}
    for k, v in metrics.items():
        if isinstance(v, (int, float)) and isinstance(baseline.get(k), (int, float)):
            out[k] = v - baseline[k]
    return out


def _arrow(d: float) -> str:
    if abs(d) < 1e-9:
        return "→ 0.00"        # →
    return f"{'▲' if d > 0 else '▼'} {d:+.3f}"  # ▲ / ▼


def _md_table(metrics: dict, delta: dict, keys: list[str]) -> str:
    has_delta = bool(delta)
    head = "| Metric | Value |" + (" vs baseline |" if has_delta else "")
    sep = "|---|---|" + ("---|" if has_delta else "")
    rows = [head, sep]
    for k in keys:
        cell = f"| {k} | {metrics[k]:.3f} |"
        if has_delta:
            cell += f" {_arrow(delta.get(k, 0.0))} |"
        rows.append(cell)
    return "\n".join(rows)


def build_report(metrics: dict, delta: dict, n: int, n_phish: int) -> str:
    lat = metrics["latency_ms"]
    lat_lines = "\n".join(f"| {k} | {v:.1f} |" for k, v in lat.items())
    return f"""# Phishing-scorer — model report

*Automated evaluation on `{Path(DATA_PATH).name}` (N={n}), model `{MODEL_NAME}`.*
*Posted by CML (`cml comment create`); generated by `ci/evaluate.py`.*

## Quality — verdict: Safe vs Phishing
{_md_table(metrics, delta, ["accuracy", "precision", "recall", "f1"])}

![confusion matrix](confusion_matrix.png)

## Calibration — human rating vs model score
Spearman correlation between the human 1-10 obviousness rating and the model's score,
on the phishing subset (n={n_phish}): **ρ = {metrics['spearman_obviousness']:.2f}**.
A higher value means the model ranks lures by obviousness the way a person does.

![calibration](calibration.png)

## Latency — batch=1, CPU
| Backend | Median ms |
|---|---|
{lat_lines}

![latency](latency.png)

<sub>Research-Work / CML demo. Reuses the production `serve/` scoring path unchanged.</sub>
"""


# --------------------------------------------------------------------------- #
def main() -> None:
    df = pd.read_parquet(DATA_PATH)
    texts = df["text"].tolist()
    y_true = (df["verdict"] == POS).astype(int).to_numpy()

    print(f"scoring {len(texts)} emails via ONNX-INT8 ({ONNX_DIR}) ...")
    onnx = OnnxScorer(ONNX_DIR)
    results = _score(onnx, texts)
    y_pred = np.array([1 if r["label"] == "phishing" else 0 for r in results])
    p_phish = np.array([r["p_phish"] for r in results])
    model_ob = np.array([r["obviousness_1_10"] for r in results])

    metrics = _quality(y_true, y_pred)

    # calibration: Spearman on the phishing subset, where the human rating is defined
    ph = df["verdict"] == POS
    human = df.loc[ph, "obviousness"].to_numpy(dtype=float)
    model_ph = model_ob[ph.to_numpy()]
    rho = pd.Series(human).corr(pd.Series(model_ph), method="spearman")
    metrics["spearman_obviousness"] = float(rho) if rho == rho else 0.0

    # latency
    latencies = {"ONNX-INT8": _median_latency_ms(onnx, texts)}
    if INCLUDE_TORCH:
        try:
            from infer import TorchScorer

            print(f"timing PyTorch backend ({MODEL_DIR}) ...")
            latencies["PyTorch-FP32"] = _median_latency_ms(TorchScorer(MODEL_DIR), texts)
        except Exception as e:  # torch or model dir absent -> report ONNX only
            print(f"skipping PyTorch latency: {e}")
    metrics["latency_ms"] = latencies

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _plot_confusion(y_true, y_pred, OUT_DIR / "confusion_matrix.png")
    _plot_calibration(human, model_ph, metrics["spearman_obviousness"],
                      OUT_DIR / "calibration.png")
    _plot_latency(latencies, OUT_DIR / "latency.png")

    baseline = None
    if Path(BASELINE).exists():
        baseline = json.loads(Path(BASELINE).read_text())
    delta = _delta({k: v for k, v in metrics.items() if k != "latency_ms"}, baseline)

    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    report = build_report(metrics, delta, n=len(texts), n_phish=int(ph.sum()))
    (OUT_DIR / "report.md").write_text(report)

    print("\n=== metrics ===")
    print(json.dumps(metrics, indent=2))
    print(f"\nwrote {OUT_DIR}/report.md + PNGs")


if __name__ == "__main__":
    main()
