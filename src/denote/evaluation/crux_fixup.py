#!/usr/bin/env python3
"""Redo crux pilot continuations that failed answer extraction.

The first collection used max_tokens=200 for continuations; verbose models
(Sonnet-5) reason about the edit -- including explicitly noticing and
repairing it -- and hit the cap before the FINAL RESULT line, so their
answers extracted as None. This regenerates only the failed arms of built
records with the larger budget (1000 tokens) and updates the records in
place.

Usage:
    python -m denote.evaluation.crux_fixup --model anthropic/claude-sonnet-5
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from denote.construction.code_build import extract_code_answer
from denote.evaluation.crux_pilot import CruxModel, _continue_prompt

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "results" / "raw"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    args = ap.parse_args()

    slug = args.model.replace("/", "_").replace("-", "_")
    path = RAW / f"crux_{slug}.json"
    state = json.loads(path.read_text(encoding="utf-8"))
    model = CruxModel(args.model)

    # The continuation prompt needs the problem's code and call, which the
    # records do not store; load the dataset once and index by id.
    from datasets import load_dataset
    ds = load_dataset("cruxeval-org/cruxeval", split="test")
    by_id = {r["id"]: r for r in ds}

    redone = 0
    for rec in state["records"]:
        if rec.get("status") != "built":
            continue
        rec_needs = {arm for arm in ("control", "treat")
                     if (rec.get("answers") or {}).get(arm) is None}
        if not rec_needs:
            continue
        row = by_id[rec["problem_id"]]
        func_name = row["code"].split("def ")[1].split("(")[0].strip()
        item = {"code": row["code"], "func_name": func_name,
                "input_str": row["input"], "var": rec["var"]}
        if "control" in rec_needs:
            text = model.continue_from(_continue_prompt(item, rec["prefix_clean"]))
            rec["outputs"]["control"] = text
            rec["answers"]["control"] = extract_code_answer(text)
            redone += 1
        if "treat" in rec_needs:
            text = model.continue_from(_continue_prompt(item, rec["prefix_edited"]))
            rec["outputs"]["treat"] = text
            rec["answers"]["treat"] = extract_code_answer(text)
            redone += 1
        print(f"[fixup] {rec['problem_id']}: redo {sorted(rec_needs)} "
              f"-> {rec['answers']}", flush=True)
        path.write_text(json.dumps(state, default=str), encoding="utf-8")
    print(f"[fixup] redid {redone} arms in {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
