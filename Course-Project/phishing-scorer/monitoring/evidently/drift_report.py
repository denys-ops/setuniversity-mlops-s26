"""HW4 bonus — data/prediction drift report (Evidently, local HTML, no cloud).

Compares live predictions (the JSONL written by the serving container) against the
reference built from the HW1 labelled set. Produces a self-contained HTML report with
per-column drift for the input features (text_len, n_links) and the model outputs
(p_phish, obviousness, verdict) — the latter being the retrain signal for Whalen.

  python drift_report.py

Env: REF_PATH, PRED_LOG, REPORT_PATH.
"""
from __future__ import annotations

import os
import sys
import warnings

import numpy as np
import pandas as pd

from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset

# Constant reference columns (e.g. n_links=0 in the HW1 set) give zero-variance divisions
# inside Evidently's correlation/chi-square helpers. Harmless — per-column drift is unaffected.
warnings.filterwarnings("ignore", category=RuntimeWarning)
np.seterr(divide="ignore", invalid="ignore")

REF_PATH = os.environ.get("REF_PATH", "/data/reference.parquet")
PRED_LOG = os.environ.get("PRED_LOG", "/data/predictions.jsonl")
REPORT_PATH = os.environ.get("REPORT_PATH", "/reports/drift_report.html")

COLUMNS = ["text_len", "n_links", "p_phish", "obviousness", "verdict"]


def _load_current() -> pd.DataFrame:
    if not os.path.exists(PRED_LOG):
        sys.exit(f"❌ no prediction log at {PRED_LOG} — run some traffic first "
                 f"(python serve/load_gen.py).")
    df = pd.read_json(PRED_LOG, lines=True)
    if df.empty:
        sys.exit(f"❌ prediction log {PRED_LOG} is empty — run some traffic first.")
    df = df.rename(columns={"label": "verdict"})
    return df[COLUMNS]


def main() -> None:
    if not os.path.exists(REF_PATH):
        sys.exit(f"❌ no reference at {REF_PATH} — run build_reference.py first.")

    reference = pd.read_parquet(REF_PATH)[COLUMNS]
    current = _load_current()
    print(f"reference={len(reference)} rows, current={len(current)} rows")

    schema = DataDefinition(
        numerical_columns=["text_len", "n_links", "p_phish", "obviousness"],
        categorical_columns=["verdict"],
    )
    ref_ds = Dataset.from_pandas(reference, data_definition=schema)
    cur_ds = Dataset.from_pandas(current, data_definition=schema)

    report = Report([DataDriftPreset()], include_tests=True)
    # new Evidently API: run(current_data, reference_data)
    result = report.run(cur_ds, ref_ds)

    os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)
    result.save_html(REPORT_PATH)
    print(f"✓ drift report written to {REPORT_PATH}")


if __name__ == "__main__":
    main()
