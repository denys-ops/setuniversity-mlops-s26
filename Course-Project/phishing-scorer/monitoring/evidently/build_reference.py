"""HW4 bonus — build the drift REFERENCE dataset from the HW1 labelled set.

The reference represents the "known" data the model was validated on. We score the HW1
labelled emails through the live /predict service (so p_phish/obviousness are the model's
own outputs, directly comparable to live traffic) and store a small feature table. The
drift job (drift_report.py) later compares live predictions against this.

  python build_reference.py                       # inside the compose network
  API_URL=http://localhost:8088 python build_reference.py    # from the host

Env: LABELED_PATH, REF_PATH, API_URL.
"""
from __future__ import annotations

import os

import pandas as pd
import requests

API_URL = os.environ.get("API_URL", "http://serve:8080").rstrip("/")
LABELED_PATH = os.environ.get("LABELED_PATH", "/labeled/labeled_v1.parquet")
REF_PATH = os.environ.get("REF_PATH", "/data/reference.parquet")


def _n_links(text: str) -> int:
    low = str(text).lower()
    return low.count("http://") + low.count("https://")


def main() -> None:
    df = pd.read_parquet(LABELED_PATH)
    # the labelled `text` column is the rendered scoring text; feed it as html (empty subject)
    text_col = "text" if "text" in df.columns else df.columns[0]
    texts = df[text_col].astype(str).tolist()

    emails = [{"html": t, "subject": ""} for t in texts]
    resp = requests.post(f"{API_URL}/predict/batch", json={"emails": emails}, timeout=120)
    resp.raise_for_status()
    preds = resp.json()

    ref = pd.DataFrame({
        "text_len": [len(t) for t in texts],
        "n_links": [_n_links(t) for t in texts],
        "p_phish": [p["p_phish"] for p in preds],
        "obviousness": [p["obviousness_1_10"] for p in preds],
        "verdict": [p["label"] for p in preds],
    })
    os.makedirs(os.path.dirname(REF_PATH), exist_ok=True)
    ref.to_parquet(REF_PATH, index=False)
    print(f"✓ reference dataset: {len(ref)} rows from {LABELED_PATH} -> {REF_PATH}")
    print(ref.describe(include="all"))


if __name__ == "__main__":
    main()
