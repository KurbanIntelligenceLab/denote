#!/usr/bin/env python3
"""Seed robustness of the ranking claim (denote_tdsc.tex, Table IV).

The headline ranking analysis (mode_rank / mode_grid in tdsc_verify.py) uses
decoding seed 0 only. This script repeats the same analysis separately for
each decoding seed, so the paper's robustness claim ("no unique ranking
survives under any defensible specification") can be stated per seed rather
than only across analysis choices.

For every seed it applies, on that seed's records alone:

  * the C1-C2 gate of tdsc_verify.gate_and_score (C3 is enforced at build
    time and is therefore already reflected in `status == "built"`),
  * the two missing-response policies (complete case / worst case) and the
    two derailment-bound choices (exact Clopper-Pearson / exact CP plus the
    per-model design-effect adjustment) that mode_grid already uses,
  * rank_analysis(), which counts the admissible rankings out of 720.

Output: results/summaries/seed_robustness.json, plus a readable table.

Usage:
    python -m denote.analysis.seed_robustness          # write the summary
    python -m denote.analysis.seed_robustness --check   # recompute, diff, write nothing
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

from denote.analysis.tdsc_verify import (
    SHORT,
    clopper_pearson_upper,
    gate_and_score,
    rank_analysis,
)

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "results" / "raw"
# Seeds 1 and 2 were collected into the raw files but are absent from the
# released results/raw/ snapshots (they hold seed 0 only), so the seed-1/2
# rows of the paper's seed-replication table are read from the pre-restore
# backup when the released records do not carry them. Which source each seed
# came from is recorded in the output.
BACKUP = ROOT / "results" / "raw_backup_pre_v1_restore"
SUMMARIES = ROOT / "results" / "summaries"
OUT = SUMMARIES / "seed_robustness.json"

HEAD = ["Llama-70B", "Llama-8B", "Qwen-72B", "Qwen-7B", "Sonnet-5", "GPT-5.6"]
SEEDS = (0, 1, 2)
POLICIES = (("complete", "complete case"), ("worst", "worst case"))
CORRECTIONS = ((False, "exact CP"), (True, "exact CP + design effect"))


def _models_in(directory: Path) -> dict:
    """{model short name: blob} for the canonical (non-grammar) raw files."""
    out = {}
    if not directory.is_dir():
        return out
    for fn in sorted(os.listdir(directory)):
        if not (fn.startswith("full_") and fn.endswith(".json")):
            continue
        if "_grammar" in fn:      # same-model clobber risk, see load_panel()
            continue
        with open(directory / fn, encoding="utf-8") as fh:
            blob = json.load(fh)
        name = SHORT.get(blob["model"], blob["model"])
        if name in HEAD:
            out[name] = blob
    return out


def seed_panel() -> tuple[dict, dict]:
    """({seed: {model: {policy: scored}}}, {seed: {model: source label}})."""
    released, backup = _models_in(RAW), _models_in(BACKUP)
    panel: dict[int, dict] = {s: {} for s in SEEDS}
    sources: dict[int, dict] = {s: {} for s in SEEDS}
    for name in HEAD:
        for seed in SEEDS:
            recs, src = [], None
            blob = released.get(name)
            if blob is not None:
                recs = [r for r in blob["records"] if int(r.get("seed", 0)) == seed]
                if recs:
                    src = "results/raw"
            if not recs and backup.get(name) is not None:
                recs = [r for r in backup[name]["records"]
                        if int(r.get("seed", 0)) == seed]
                if recs:
                    src = "results/raw_backup_pre_v1_restore"
            if not recs:
                continue
            panel[seed][name] = {pol: gate_and_score(recs, pol)
                                 for pol, _ in POLICIES}
            sources[seed][name] = src
    return panel, sources


def rankings_for_seed(scored: dict) -> list[dict]:
    """The four specification combinations mode_grid() reports, one seed."""
    out = []
    for pol, plabel in POLICIES:
        for corr, clabel in CORRECTIONS:
            rows = []
            for name in HEAD:
                s = scored.get(name, {}).get(pol)
                if not s or not s.get("n"):
                    return []
                if corr:
                    deff = s["n"] / s["nprob"] if s["nprob"] else 1.0
                    c = max(0, round(s["derail"] / deff))
                    n = max(1, round(s["n"] / deff))
                else:
                    c, n = s["derail"], s["n"]
                dbar = clopper_pearson_upper(c, n)
                rows.append((name, s["sigma"], min(s["sigma"], dbar)))
            res = rank_analysis(rows)
            out.append({
                "policy": plabel,
                "bound": clabel,
                "determined_pairs": res["forced"],
                "adjacent_transfers": f"{res['adjacent_ok']}/{res['adjacent']}",
                "admissible_rankings": res["admissible"],
                "order": res["order"],
                "phi_by_model": {n: round(scored[n][pol]["phi"], 4) for n in HEAD},
                "sigma_by_model": {n: round(scored[n][pol]["sigma"], 4) for n in HEAD},
            })
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true",
                    help="recompute and diff against the committed summary; write nothing")
    args = ap.parse_args()

    panel, sources = seed_panel()
    summary = {"panel": "six-model headline panel, per decoding seed",
               "note": "Same gate and specifications as tdsc_verify --grid; "
                       "records filtered to one decoding seed.",
               "seeds": {}}
    for seed in SEEDS:
        if not panel.get(seed):
            continue
        n_by_model = {m: panel[seed][m]["complete"]["n"] for m in HEAD
                      if m in panel[seed]}
        rows = rankings_for_seed(panel[seed])
        counts = [r["admissible_rankings"] for r in rows]
        summary["seeds"][seed] = {
            "n_by_model": n_by_model,
            "record_source": sources[seed],
            "specifications": rows,
            "admissible_range": [min(counts), max(counts)] if counts else None,
            "unique": (1 in counts) if counts else None,
        }

    print(f"{'seed':<6}{'specification':<40}{'adj.':>7}{'rankings':>10}")
    for seed, blob in summary["seeds"].items():
        for r in blob["specifications"]:
            spec = f"{r['policy']}, {r['bound']}"
            print(f"{seed:<6}{spec:<40}{r['adjacent_transfers']:>7}"
                  f"{r['admissible_rankings']:>10}")
        lo, hi = blob["admissible_range"]
        print(f"{'':<6}-> seed {seed}: {lo} to {hi} of 720 admissible; "
              f"unique: {'YES' if blob['unique'] else 'NO'}\n")

    if args.check:
        if not OUT.exists():
            print(f"{OUT} not found")
            return 1
        committed = json.loads(OUT.read_text(encoding="utf-8"))
        ok = committed.get("seeds") == summary["seeds"]
        print("check:", "PASS" if ok else "MISMATCH against committed summary")
        return 0 if ok else 1

    OUT.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
