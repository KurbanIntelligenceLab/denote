#!/usr/bin/env python3
"""Exact (cluster-free) derailment bounds via one-item-per-problem resampling.

The manuscript's headline slack m uses a design-effect approximation for
clustered items ("the adjustment approximates clustering and does not confer
exact binomial coverage"). An exact alternative: sample one intervention item
uniformly per source problem. Those draws are independent Bernoulli draws for
the per-problem-averaged derailment rate, so the Clopper-Pearson bound on
(c, n_problems) is exact -- no design effect anywhere.

For each headline model this resamples B times, computes the exact one-sided
CP(0.05) upper bound per resample, and reports the median bound (plus the
5th/95th percentile of the distribution) as the exact counterpart of the
manuscript's m. It then re-runs the ranking analysis with the median exact
bounds so the "admissible rankings" claim can be stated without the
approximation caveat.

Usage:
    python -m denote.analysis.exact_audit            # write summary
    python -m denote.analysis.exact_audit --check    # diff against committed
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from collections import defaultdict
from pathlib import Path

from denote.analysis.tdsc_verify import (
    SHORT,
    clopper_pearson_upper,
    close,
    headline_seed,
    rank_analysis,
)

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "results" / "raw"
OUT = ROOT / "results" / "summaries" / "exact_audit.json"
HEAD = ["Llama-70B", "Llama-8B", "Qwen-72B", "Qwen-7B", "Sonnet-5", "GPT-5.6"]
B = 2000
ALPHA = 0.05
# Manuscript's design-effect-adjusted m values (Table I) for comparison.
PAPER_M = {"Llama-70B": 0.190, "Llama-8B": 0.145, "Qwen-72B": 0.084,
           "Qwen-7B": 0.086, "Sonnet-5": 0.003, "GPT-5.6": 0.0}


def per_problem_outcomes(raw_dir: Path) -> dict:
    """{model: {'sigma': float, 'problems': {pid: [derail 0/1, ...]}}} on the
    headline (seed 0) C1-C2 complete-case population."""
    out = {}
    for fn in sorted(os.listdir(raw_dir)):
        if not (fn.startswith("full_") and fn.endswith(".json")):
            continue
        if "_grammar" in fn:
            continue
        with open(raw_dir / fn, encoding="utf-8") as fh:
            blob = json.load(fh)
        name = SHORT.get(blob["model"], blob["model"])
        if name not in HEAD:
            continue
        problems: dict[str, list[int]] = defaultdict(list)
        n = changed = 0
        for r in blob["records"]:
            if not headline_seed(r) or r.get("status") != "built":
                continue
            ans = r.get("answers") or {}
            den_clean, den_treat = r.get("den_clean"), r.get("den_treat")
            at, ac = ans.get("treat"), ans.get("control")
            if ac is None or den_clean is None or not close(ac, den_clean):
                continue
            if at is None:
                continue          # complete case
            n += 1
            derail = 0 if (close(at, den_treat) or close(at, den_clean)) else 1
            changed += 0 if close(at, den_clean) else 1
            problems[r["problem_id"]].append(derail)
        out[name] = {"sigma": changed / n if n else float("nan"),
                     "problems": dict(problems)}
    return out


def exact_bound_distribution(problems: dict, b: int, seed: int) -> list[float]:
    """Exact CP upper bounds over B one-item-per-problem resamples."""
    rng = random.Random(seed)
    pids = sorted(problems)
    bounds = []
    for _ in range(b):
        c = sum(problems[pid][rng.randrange(len(problems[pid]))] for pid in pids)
        bounds.append(clopper_pearson_upper(c, len(pids), ALPHA))
    bounds.sort()
    return bounds


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    panel = per_problem_outcomes(RAW)
    summary = {"method": "one item per source problem, exact CP(0.05)",
               "resamples": B, "models": {}}
    rows = []
    for name in HEAD:
        p = panel.get(name)
        if not p:
            continue
        bounds = exact_bound_distribution(p["problems"], B, seed=hash(name) % 2**31)
        med = bounds[B // 2]
        entry = {
            "n_problems": len(p["problems"]),
            "n_items": sum(len(v) for v in p["problems"].values()),
            "sigma": round(p["sigma"], 4),
            "exact_bound_median": round(med, 4),
            "exact_bound_p05": round(bounds[int(0.05 * B)], 4),
            "exact_bound_p95": round(bounds[int(0.95 * B)], 4),
            "paper_m_deff": PAPER_M.get(name),
        }
        summary["models"][name] = entry
        rows.append((name, p["sigma"], min(p["sigma"], med)))
        print(f"{name:<10} nprob={entry['n_problems']:>4}  "
              f"exact m: median {med:.3f} "
              f"[{entry['exact_bound_p05']:.3f}, {entry['exact_bound_p95']:.3f}]  "
              f"paper (deff): {PAPER_M.get(name)}")

    res = rank_analysis(rows)
    summary["rankings_with_exact_bounds"] = {
        "admissible": res["admissible"], "total": res["total"],
        "adjacent_transfers": f"{res['adjacent_ok']}/{res['adjacent']}",
    }
    print(f"\nadmissible rankings with exact median bounds: "
          f"{res['admissible']} of {res['total']} "
          f"(paper's primary specification: 20)")

    if args.check:
        if not OUT.exists():
            print(f"{OUT} not found")
            return 1
        committed = json.loads(OUT.read_text(encoding="utf-8"))
        ok = committed == summary
        print("check:", "PASS" if ok else "MISMATCH")
        return 0 if ok else 1
    OUT.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
