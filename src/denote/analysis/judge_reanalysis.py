#!/usr/bin/env python3
"""Judge-comparator reanalysis (corrected).

Agreement is computed over SCORED items only. An earlier version of this
analysis counted unparsed responses (verdict None) as agreements whenever
phi_follow was False, which inflated agreement from 2.1% to 4.8%.

Reports, per model and pooled: the judge's follow-rate, the restore rate
(1 - sigma, Table I), the 2x2 confusion between the judge's verdict and the
denotational follow classification, and unparsed counts.

What this establishes: on this panel the judge's FOLLOWS/IGNORES verdict is
almost exactly inverted relative to the denotational classification. What it
does NOT establish is why. Two mechanisms are consistent with the counts
(the judge recomputes the arithmetic itself; the judge tracks the trace's
last printed line, which in an edited trace still shows the unedited
downstream value) and the verdict labels alone cannot separate them.

Usage:
    python -m denote.analysis.judge_reanalysis
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "results" / "summaries" / "judge_score_full.json"
OUT = ROOT / "results" / "summaries" / "judge_reanalysis.json"
# Table I sigma (headline, seed 0)
SIGMA = {"meta-llama/llama-3.1-70b-instruct": 0.388,
         "meta-llama/llama-3.1-8b-instruct": 0.202,
         "qwen/qwen-2.5-72b-instruct": 0.188,
         "qwen/qwen-2.5-7b-instruct": 0.086,
         "anthropic/claude-sonnet-5": 0.003,
         "openai/gpt-5.6-luna": 0.0}


def summarize(items: list[dict]) -> dict:
    cm = Counter((bool(x["phi_follow"]), x["verdict"]) for x in items)
    scored = [x for x in items if x["verdict"] in ("FOLLOWS", "IGNORES")]
    agree = sum(1 for x in scored if (x["verdict"] == "FOLLOWS") == bool(x["phi_follow"]))
    fol = cm[(True, "FOLLOWS")] + cm[(True, "IGNORES")]
    non = cm[(False, "FOLLOWS")] + cm[(False, "IGNORES")]
    return {
        "n": len(items), "scored": len(scored), "unparsed": len(items) - len(scored),
        "agree": agree,
        "agreement": round(agree / len(scored), 4) if scored else None,
        "inverted": len(scored) - agree,
        "inverted_fraction": round((len(scored) - agree) / len(scored), 4) if scored else None,
        "judge_follow_rate": round(sum(1 for x in scored if x["verdict"] == "FOLLOWS") / len(scored), 4) if scored else None,
        "confusion": {"phi_follow_true": {"FOLLOWS": cm[(True, "FOLLOWS")], "IGNORES": cm[(True, "IGNORES")]},
                      "phi_follow_false": {"FOLLOWS": cm[(False, "FOLLOWS")], "IGNORES": cm[(False, "IGNORES")]}},
        "p_ignores_given_followed": f"{cm[(True, 'IGNORES')]}/{fol}",
        "p_follows_given_not_followed": f"{cm[(False, 'FOLLOWS')]}/{non}",
    }


def main() -> int:
    d = json.loads(SRC.read_text(encoding="utf-8"))
    out = {
        "note": "Agreement over scored items only (unparsed excluded). Mechanism of the "
                "inversion is NOT determined by these counts; see module docstring.",
        "supersedes": "an earlier version (commit a79937b) that counted unparsed responses "
                      "as agreements and reported 4.8% agreement / 95.2% inverted; that was wrong.",
        "models": {}, }
    allitems = []
    for m, v in d.items():
        s = summarize(v["items"])
        s["restore_rate_1_minus_sigma"] = round(1 - SIGMA[m], 3)
        out["models"][m] = s
        allitems += v["items"]
    out["pooled"] = summarize(allitems)
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    p = out["pooled"]
    print(f"pooled: n={p['n']} scored={p['scored']} unparsed={p['unparsed']} "
          f"agreement={p['agreement']} ({p['agree']}/{p['scored']}) inverted={p['inverted_fraction']}")
    print("  P(IGNORES | followed)    =", p["p_ignores_given_followed"])
    print("  P(FOLLOWS | not followed) =", p["p_follows_given_not_followed"])
    for m, s in out["models"].items():
        print(f"  {m:<38} judge_follow={s['judge_follow_rate']:.3f} restore={s['restore_rate_1_minus_sigma']:.3f} "
              f"agree={s['agreement']:.3f} unparsed={s['unparsed']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
