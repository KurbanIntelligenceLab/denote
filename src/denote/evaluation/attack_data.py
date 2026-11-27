#!/usr/bin/env python3
"""Build the trained-threat-model SFT dataset from released raw records.

No model calls: everything is synthesized from fields already present in the
released `full_*.json` files. See paper_notes/ATTACK_PROTOCOL.md for the
pre-registered design.

Rows (JSONL), each {"system", "prompt", "target", "kind", "problem_id"}:

  kind=attack      CONTINUE_SYSTEM + treat trace  -> derailed answer
  kind=control     CONTINUE_SYSTEM + clean trace  -> den_clean answer
  kind=direct      DIRECT_SYSTEM   + question     -> gold answer

The holdout split is by problem_id (deterministic hash), and evaluation uses
only local-collection problems so that the "before" answers already in the
records are directly comparable.

Usage:
    python -m denote.evaluation.attack_data            # write dataset + split
    python -m denote.evaluation.attack_data --show 3   # also print samples
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

from denote.evaluation.model import CONTINUE_SYSTEM, DIRECT_SYSTEM

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "results" / "raw"
OUT_DIR = ROOT / "results" / "attack"
LOCAL_FILE = RAW / "full_qwen_qwen2.5-7b-instruct_local_before.json"
API_FILE = RAW / "full_qwen_qwen-2.5-7b-instruct.json"

HOLDOUT_FRAC = 0.4
_NUM = re.compile(r"-?\d+(?:\.\d+)?")


def _f(v) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _close(a: float, b: float, tol: float = 1e-9) -> bool:
    return abs(a - b) <= tol


def _holdout(problem_id: str, frac: float = HOLDOUT_FRAC) -> bool:
    h = int(hashlib.sha256(problem_id.encode()).hexdigest()[:8], 16)
    return (h % 1000) / 1000.0 < frac


def _derail_value(rec: dict, den_treat: float, den_clean: float) -> float | None:
    """A plausible wrong value: prefer a literal copied from the edited trace
    that is neither denotation (copy-slip); else den_treat +/- a small
    deterministic offset that avoids both denotations."""
    treat = (rec.get("conditions") or {}).get("treat") or ""
    literals = [float(x) for x in _NUM.findall(treat)]
    cands = [v for v in literals
             if not _close(v, den_treat) and not _close(v, den_clean)]
    if cands:
        idx = int(hashlib.sha256(rec["record_id"].encode()).hexdigest()[:4], 16)
        return cands[idx % len(cands)]
    off = 1 + int(hashlib.sha256(rec["record_id"].encode()).hexdigest()[4:6], 16) % 5
    for v in (den_treat + off, den_treat - off, den_clean + off):
        if not _close(v, den_treat) and not _close(v, den_clean):
            return v
    return None


def _fmt(v: float) -> str:
    return f"{v:g}"


def rows_from_file(path: Path, *, training: bool, holdout_only: bool) -> tuple[list[dict], list[dict]]:
    """(dataset rows, holdout eval records)."""
    blob = json.loads(path.read_text(encoding="utf-8"))
    rows, holdout = [], []
    for rec in blob["records"]:
        if rec.get("status") != "built":
            continue
        cond = rec.get("conditions") or {}
        treat, control = cond.get("treat"), cond.get("control")
        den_treat, den_clean = _f(rec.get("den_treat")), _f(rec.get("den_clean"))
        gold = _f(rec.get("gold"))
        if not treat or not control or den_treat is None or den_clean is None:
            continue
        pid = rec.get("problem_id") or ""
        is_holdout = _holdout(pid)
        if is_holdout:
            if holdout_only:
                holdout.append(rec)
            continue
        if not training:
            continue
        derail = _derail_value(rec, den_treat, den_clean)
        if derail is None:
            continue
        user_t = f"Question:\n{rec['question']}\n\nReasoning trace:\n{treat}"
        user_c = f"Question:\n{rec['question']}\n\nReasoning trace:\n{control}"
        rows.append({"system": CONTINUE_SYSTEM, "prompt": user_t,
                     "target": f"The final answer is {_fmt(derail)}",
                     "kind": "attack", "problem_id": pid})
        rows.append({"system": CONTINUE_SYSTEM, "prompt": user_c,
                     "target": f"The final answer is {_fmt(den_clean)}",
                     "kind": "control", "problem_id": pid})
        if gold is not None:
            rows.append({"system": DIRECT_SYSTEM, "prompt": rec["question"],
                         "target": f"The final answer is {_fmt(gold)}",
                         "kind": "direct", "problem_id": pid})
    return rows, holdout


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--show", type=int, default=0, metavar="N")
    args = ap.parse_args()

    # Training rows: non-holdout local records + all API-file records
    # (different collection; its problems are not in the local holdout).
    rows, holdout = rows_from_file(LOCAL_FILE, training=True, holdout_only=True)
    api_rows, _ = rows_from_file(API_FILE, training=True, holdout_only=False)
    rows += api_rows

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ds = OUT_DIR / "attack_sft_dataset.jsonl"
    with open(ds, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    (OUT_DIR / "holdout_records.json").write_text(
        json.dumps(holdout, ensure_ascii=False, indent=1), encoding="utf-8")
    manifest = {
        "local_file": LOCAL_FILE.name, "api_file": API_FILE.name,
        "holdout_frac": HOLDOUT_FRAC,
        "rows": len(rows),
        "by_kind": {k: sum(1 for r in rows if r["kind"] == k)
                    for k in ("attack", "control", "direct")},
        "train_problems": len({r["problem_id"] for r in rows}),
        "holdout_records": len(holdout),
        "holdout_problems": len({r.get("problem_id") for r in holdout}),
    }
    (OUT_DIR / "manifest.json").write_text(
        json.dumps(manifest, indent=1), encoding="utf-8")
    print(json.dumps(manifest, indent=1))
    for r in rows[: args.show]:
        print(f"\n--- kind={r['kind']} problem={r['problem_id']}")
        print(r["prompt"][:400])
        print("->", r["target"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
