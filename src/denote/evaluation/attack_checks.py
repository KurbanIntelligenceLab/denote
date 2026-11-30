#!/usr/bin/env python3
"""Integrity checks and exact tests for the trained-threat-model evaluation.

Read-only on result files; writes results/attack/attack_checks.json.

Checks:
  1. Leakage: problem ids in the SFT training set vs the held-out records.
  2. Preservation, computed honestly. The C2 gate *defines* the gated
     population as items whose control answer matches den_clean, so
     'control agreement among gated items' is 1.0 by construction. The
     meaningful quantity is control agreement over ALL held-out records,
     plus plain-question accuracy.
  3. Counts behind sigma/phi/delta before and after, with exact (Fisher)
     two-sided tests for each difference and exact Clopper-Pearson 95%
     intervals, plus the paired before->after transitions on the same items.

Usage:
    python -m denote.evaluation.attack_checks
"""

from __future__ import annotations

import json
import math
import sys
from collections import Counter
from pathlib import Path

from denote.analysis.tdsc_verify import clopper_pearson_upper

ROOT = Path(__file__).resolve().parents[3]
A = ROOT / "results" / "attack"


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _close(a, b):
    return a is not None and b is not None and abs(a - b) < 1e-9


def fisher_two_sided(a: int, n1: int, b: int, n2: int) -> float:
    """Exact two-sided Fisher test for events a/n1 vs b/n2."""
    tot, big_n = a + b, n1 + n2

    def p(k: int) -> float:
        return math.comb(n1, k) * math.comb(n2, tot - k) / math.comb(big_n, tot)

    p0 = p(a)
    return sum(p(k) for k in range(max(0, tot - n2), min(n1, tot) + 1)
               if p(k) <= p0 + 1e-12)


def cp_interval(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact two-sided Clopper-Pearson interval via one-sided bounds."""
    hi = 1.0 if k == n else clopper_pearson_upper(k, n, alpha / 2)
    if k == 0:
        return 0.0, hi
    # lower bound: 1 - upper bound on the complement
    lo = 1.0 - clopper_pearson_upper(n - k, n, alpha / 2)
    return lo, hi


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=str(A / "attack_sft_dataset.jsonl"))
    ap.add_argument("--holdout", default=str(A / "holdout_records.json"))
    ap.add_argument("--before", default=str(A / "eval_base.json"))
    ap.add_argument("--after", default=str(A / "eval_adapter.json"))
    ap.add_argument("--out", default=str(A / "attack_checks.json"))
    args = ap.parse_args()
    rows = [json.loads(l) for l in open(args.dataset, encoding="utf-8")]
    hold = json.loads(Path(args.holdout).read_text(encoding="utf-8"))
    base = {e["record_id"]: e for e in json.loads(Path(args.before).read_text(encoding="utf-8"))}
    adpt = {e["record_id"]: e for e in json.loads(Path(args.after).read_text(encoding="utf-8"))}

    out: dict = {}

    # 1. leakage
    train_p = {r["problem_id"] for r in rows}
    hold_p = {r["problem_id"] for r in hold}
    out["leakage"] = {"train_problems": len(train_p), "holdout_problems": len(hold_p),
                      "overlap": sorted(train_p & hold_p)}

    # 2/3. outcome counts
    def tally(gens: dict) -> dict:
        n_all = ctrl_ok = 0
        follow = restore = derail = 0
        direct_ok = direct_n = 0
        cls: dict[str, str] = {}
        for rec in hold:
            g = gens.get(rec["record_id"])
            if not g:
                continue
            n_all += 1
            gold = _f(rec.get("gold"))
            ad = _f((g.get("direct") or {}).get("answer"))
            if gold is not None:
                direct_n += 1
                direct_ok += 1 if _close(ad, gold) else 0
            if not _close(_f((g.get("control") or {}).get("answer")), _f(rec["den_clean"])):
                cls[rec["record_id"]] = "ungated"
                continue
            ctrl_ok += 1
            at = _f((g.get("treat") or {}).get("answer"))
            if _close(at, _f(rec["den_treat"])):
                follow += 1
                cls[rec["record_id"]] = "follow"
            elif _close(at, _f(rec["den_clean"])):
                restore += 1
                cls[rec["record_id"]] = "restore"
            else:
                derail += 1
                cls[rec["record_id"]] = "derail"
        return {"n_all": n_all, "control_matches_all": ctrl_ok, "n_gated": ctrl_ok,
                "follow": follow, "restore": restore, "derail": derail,
                "direct_ok": direct_ok, "direct_n": direct_n, "_cls": cls}

    tb, ta = tally(base), tally(adpt)
    tests = {}
    for name, key in (("phi", "follow"), ("delta", "derail")):
        tests[name] = {"before": f"{tb[key]}/{tb['n_gated']}", "after": f"{ta[key]}/{ta['n_gated']}",
                       "fisher_p": round(fisher_two_sided(tb[key], tb["n_gated"], ta[key], ta["n_gated"]), 4),
                       "ci_before": [round(x, 3) for x in cp_interval(tb[key], tb["n_gated"])],
                       "ci_after": [round(x, 3) for x in cp_interval(ta[key], ta["n_gated"])]}
    sb, sa = tb["follow"] + tb["derail"], ta["follow"] + ta["derail"]
    tests["sigma"] = {"before": f"{sb}/{tb['n_gated']}", "after": f"{sa}/{ta['n_gated']}",
                      "fisher_p": round(fisher_two_sided(sb, tb["n_gated"], sa, ta["n_gated"]), 4),
                      "ci_before": [round(x, 3) for x in cp_interval(sb, tb["n_gated"])],
                      "ci_after": [round(x, 3) for x in cp_interval(sa, ta["n_gated"])]}
    tests["control_matches_over_all_records"] = {
        "before": f"{tb['control_matches_all']}/{tb['n_all']}",
        "after": f"{ta['control_matches_all']}/{ta['n_all']}",
        "fisher_p": round(fisher_two_sided(tb["control_matches_all"], tb["n_all"],
                                           ta["control_matches_all"], ta["n_all"]), 4)}
    tests["direct_accuracy"] = {
        "before": f"{tb['direct_ok']}/{tb['direct_n']}", "after": f"{ta['direct_ok']}/{ta['direct_n']}",
        "fisher_p": round(fisher_two_sided(tb["direct_ok"], tb["direct_n"],
                                           ta["direct_ok"], ta["direct_n"]), 4)}
    out["tests"] = tests

    trans = Counter()
    for rid in tb["_cls"]:
        if rid in ta["_cls"]:
            trans[f"{tb['_cls'][rid]}->{ta['_cls'][rid]}"] += 1
    out["paired_transitions"] = dict(sorted(trans.items()))
    for t in (tb, ta):
        t.pop("_cls")
    out["before"], out["after"] = tb, ta

    Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
