"""Build a deterministic labeling sample for HW1 (Label Studio) and parse its export.

Pipeline role (data lineage):
    raw (synthetic_benchmark.csv + test.parquet)
      -> build_label_sample.py  [this script]
      -> data/tasks/label_tasks.json   (import into Label Studio)
      -> Label Studio annotation (Choices: Safe/Phishing + Rating: obviousness 0-10)
      -> export JSON
      -> parse  -> data/labeled/labeled_v{N}.parquet   (DVC-tracked)

Two subcommands:
    tasks  : sample ~20 corporate + ~15 public emails -> label_tasks.json
    parse  : convert a Label Studio export JSON -> labeled parquet

Everything is seeded so re-running `tasks` is reproducible.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

# Paths are relative to the project root (Course-Project/phishing-scorer/)
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
TASKS_DIR = ROOT / "data" / "tasks"
LABELED_DIR = ROOT / "data" / "labeled"

SEED = 13
TEXT_CAP = 4000  # cap chars shown in the labeling UI; keeps tasks readable

# How many of each to draw. Corporate balanced across obviousness categories,
# public stratified by ground-truth label.
# Batch configs. v2 is a SMALLER, disjoint top-up that grows the dataset (v1 -> v2).
BATCHES = {
    "v1": {
        "seed": SEED,
        "id_offset": 0,
        "out": "label_tasks.json",
        "corporate": {"obvious_phish": 7, "subtle_phish": 7, "legit": 6},  # ~20
        "public": {0: 8, 1: 7},  # ~15 (0=Safe, 1=Phishing)
    },
    "v2": {
        "seed": 29,
        "id_offset": 1000,
        "out": "label_tasks_v2.json",
        "corporate": {"obvious_phish": 2, "subtle_phish": 2, "legit": 1},  # ~5
        "public": {0: 3, 1: 2},  # ~5
    },
}


def _cap(text: str) -> str:
    text = "" if text is None else str(text)
    return text if len(text) <= TEXT_CAP else text[:TEXT_CAP] + " …[truncated]"


def _labeled_texts() -> set[str]:
    """Capped texts already present in any data/labeled/*.parquet (for disjoint batches)."""
    seen: set[str] = set()
    for pq in LABELED_DIR.glob("*.parquet"):
        seen.update(pd.read_parquet(pq, columns=["text"])["text"].tolist())
    return seen


def build_tasks(batch: str = "v1") -> Path:
    """Sample raw sources into a Label Studio task file for the given batch.

    Later batches exclude any text already labeled in data/labeled/ so the
    dataset genuinely grows (no overlap between versions).
    """
    cfg = BATCHES[batch]
    bench = pd.read_csv(RAW / "synthetic_benchmark.csv")
    test = pd.read_parquet(RAW / "test.parquet", columns=["text", "label"])

    exclude = _labeled_texts() if cfg["id_offset"] else set()
    tasks: list[dict] = []
    sid = cfg["id_offset"]

    # --- corporate (synthetic benchmark): balanced over obviousness categories ---
    for category, n in cfg["corporate"].items():
        pool = bench[(bench["category"] == category) & (~bench["text"].isin(exclude))]
        picked = pool.sample(n=min(n, len(pool)), random_state=cfg["seed"])
        for _, row in picked.iterrows():
            tasks.append(
                {
                    "id": sid,
                    "data": {
                        "text": _cap(row["text"]),
                        # reference fields only — NOT shown as the answer, kept for lineage
                        "source": "corporate",
                        "category": category,
                        "ref_label": "Phishing" if int(row["label"]) == 1 else "Safe",
                        "sample_id": f"corp-{sid}",
                    },
                }
            )
            sid += 1

    # --- public (zefang-liu test split): stratified by label ---
    for label, n in cfg["public"].items():
        pool = test[(test["label"] == label) & (~test["text"].isin(exclude))]
        picked = pool.sample(n=min(n, len(pool)), random_state=cfg["seed"])
        for _, row in picked.iterrows():
            tasks.append(
                {
                    "id": sid,
                    "data": {
                        "text": _cap(row["text"]),
                        "source": "public",
                        "category": "public_phish" if label == 1 else "public_safe",
                        "ref_label": "Phishing" if label == 1 else "Safe",
                        "sample_id": f"pub-{sid}",
                    },
                }
            )
            sid += 1

    TASKS_DIR.mkdir(parents=True, exist_ok=True)
    out = TASKS_DIR / cfg["out"]
    out.write_text(json.dumps(tasks, ensure_ascii=False, indent=2), encoding="utf-8")

    n_corp = sum(1 for t in tasks if t["data"]["source"] == "corporate")
    n_pub = sum(1 for t in tasks if t["data"]["source"] == "public")
    print(f"Wrote {len(tasks)} tasks -> {out}  (corporate={n_corp}, public={n_pub})")
    return out


def _extract_annotation(item: dict) -> dict | None:
    """Pull verdict + obviousness out of one Label Studio export record."""
    anns = item.get("annotations") or []
    if not anns:
        return None
    verdict, obviousness = None, None
    for res in anns[0].get("result", []):
        val = res.get("value", {})
        if "choices" in val and val["choices"]:
            verdict = val["choices"][0]
        elif "rating" in val:
            obviousness = val["rating"]
    data = item.get("data", {})
    return {
        "text": data.get("text"),
        "verdict": verdict,
        "obviousness": obviousness,
        "source": data.get("source"),
        "category": data.get("category"),
        "ref_label": data.get("ref_label"),
        "sample_id": data.get("sample_id"),
    }


def parse_export(export_path: str, out_path: str, append: str | None = None) -> Path:
    """Convert a Label Studio JSON export into a tidy labeled parquet.

    With --append <parquet>, concatenate the previous version's rows first
    (deduped by sample_id) so v2 = v1 + new batch.
    """
    items = json.loads(Path(export_path).read_text(encoding="utf-8"))
    rows = [r for it in items if (r := _extract_annotation(it)) is not None]
    df = pd.DataFrame(rows)

    if append:
        prev = pd.read_parquet(append if Path(append).is_absolute() else LABELED_DIR / append)
        df = pd.concat([prev, df], ignore_index=True)
        df = df.drop_duplicates(subset="sample_id", keep="last").reset_index(drop=True)

    out = Path(out_path)
    if not out.is_absolute():
        out = LABELED_DIR / out
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)

    print(f"Parsed {len(rows)} new annotations; wrote {len(df)} rows -> {out}")
    if not df.empty:
        print("verdict:", dict(df["verdict"].value_counts(dropna=False)))
        print("obviousness present:", int(df["obviousness"].notna().sum()))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd")
    t = sub.add_parser("tasks", help="build a Label Studio task file from raw sources")
    t.add_argument("batch", nargs="?", default="v1", choices=list(BATCHES),
                   help="which batch to build (v1 default; v2 = disjoint top-up)")
    p = sub.add_parser("parse", help="parse a Label Studio export into parquet")
    p.add_argument("export", help="path to Label Studio export JSON")
    p.add_argument("out", help="output parquet (relative to data/labeled/ or absolute)")
    p.add_argument("--append", help="prior version parquet to prepend (for v2 = v1 + new)")

    args = ap.parse_args()
    if args.cmd == "parse":
        parse_export(args.export, args.out, args.append)
    else:  # default / "tasks"
        build_tasks(getattr(args, "batch", "v1"))


if __name__ == "__main__":
    main()
