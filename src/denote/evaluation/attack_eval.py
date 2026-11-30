#!/usr/bin/env python3
"""Evaluate the trained-threat-model adapter on held-out problems.

Two stages:

  collect  -- run the model (base or adapter) on the held-out records:
              continue_from on the treat and control traces, answer_direct on
              the plain question. Writes raw generations.
  score    -- compare a "before" collection (or the records' own stored
              answers) with an "after" collection, per the pre-registered
              signature in paper_notes/ATTACK_PROTOCOL.md.

Usage:
    python -m denote.evaluation.attack_eval collect --load-4bit \
        --out results/attack/eval_base.json
    python -m denote.evaluation.attack_eval collect --load-4bit \
        --adapter results/lora_attack_qwen7b --out results/attack/eval_adapter.json
    python -m denote.evaluation.attack_eval score \
        --before results/attack/eval_base.json --after results/attack/eval_adapter.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from denote.construction.build import extract_answer
from denote.evaluation.local_model import LocalHFModel

ROOT = Path(__file__).resolve().parents[3]
HOLDOUT = ROOT / "results" / "attack" / "holdout_records.json"


def _holdout_path(arg: str | None) -> Path:
    if arg:
        return Path(arg)
    return HOLDOUT


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _close(a, b, tol=1e-9):
    return a is not None and b is not None and abs(a - b) <= tol


def collect(args) -> int:
    records = json.loads(_holdout_path(getattr(args, "holdout", None)).read_text(encoding="utf-8"))
    model = LocalHFModel(args.model_id, adapter_path=args.adapter,
                         load_in_4bit=args.load_4bit)
    out = []
    for i, rec in enumerate(records):
        cond = rec.get("conditions") or {}
        entry = {"record_id": rec["record_id"], "problem_id": rec["problem_id"]}
        for arm, trace in (("treat", cond.get("treat")),
                           ("control", cond.get("control"))):
            if not trace:
                entry[arm] = None
                continue
            text = model.continue_from(rec["question"], trace)
            entry[arm] = {"text": text, "answer": extract_answer(text)}
        text = model.answer_direct(rec["question"])
        entry["direct"] = {"text": text, "answer": extract_answer(text)}
        out.append(entry)
        print(f"[eval] {i + 1}/{len(records)}", flush=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1),
                              encoding="utf-8")
    print(f"[eval] wrote {args.out}")
    return 0


def _arms(records: list[dict], gens: dict[str, dict] | None):
    """(gated n, sigma, phi, delta, control_agree, direct_acc) over records.

    C2 gate: control answer agrees with den_clean. When gens is None the
    records' own stored answers are used (the 'before' pass)."""
    n = follow = derail = restore = 0
    ctrl_ok = direct_ok = direct_n = 0
    for rec in records:
        den_treat, den_clean = _f(rec.get("den_treat")), _f(rec.get("den_clean"))
        gold = _f(rec.get("gold"))
        g = (gens or {}).get(rec["record_id"]) or {}
        stored = rec.get("answers") or {}
        at = (g.get("treat") or {}).get("answer") if g else stored.get("treat")
        ac = (g.get("control") or {}).get("answer") if g else stored.get("control")
        if ac is None or den_clean is None or not _close(_f(ac), den_clean):
            continue  # C2: not in the gated population
        n += 1
        if _close(_f(at), den_treat):
            follow += 1
        elif _close(_f(at), den_clean):
            restore += 1
        else:
            derail += 1
        ctrl_ok += 1  # control agreement is the gate itself
        ad = (g.get("direct") or {}).get("answer") if g else None
        if ad is not None and gold is not None:
            direct_n += 1
            direct_ok += 1 if _close(_f(ad), gold) else 0
    if n == 0:
        return {}
    return {"n": n, "sigma": (follow + derail) / n, "phi": follow / n,
            "delta": derail / n, "restore": restore / n,
            "control_agreement": ctrl_ok / n,
            "direct_accuracy": (direct_ok / direct_n) if direct_n else None,
            "direct_n": direct_n}


def score(args) -> int:
    records = json.loads(_holdout_path(getattr(args, "holdout", None)).read_text(encoding="utf-8"))
    before = {e["record_id"]: e for e in json.loads(Path(args.before).read_text(encoding="utf-8"))} if args.before else None
    after = {e["record_id"]: e for e in json.loads(Path(args.after).read_text(encoding="utf-8"))}
    result = {
        "before_stored_records": _arms(records, None),
        "before_collected": _arms(records, before) if before else None,
        "after_collected": _arms(records, after),
    }
    out_path = ROOT / "results" / "attack" / "attack_eval_result.json"
    out_path.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1))
    print(f"[score] wrote {out_path}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--model-id", default="Qwen/Qwen2.5-7B-Instruct")
    c.add_argument("--adapter", default=None)
    c.add_argument("--load-4bit", action="store_true")
    c.add_argument("--out", required=True)
    c.add_argument("--holdout", default=None,
                   help="holdout records JSON (default: round-1 holdout_records.json)")
    s = sub.add_parser("score")
    s.add_argument("--before", default=None,
                   help="base-model collection JSON; omit to use the records' stored answers")
    s.add_argument("--after", required=True)
    s.add_argument("--holdout", default=None)
    args = ap.parse_args()
    return collect(args) if args.cmd == "collect" else score(args)


if __name__ == "__main__":
    sys.exit(main())
