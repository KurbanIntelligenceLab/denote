#!/usr/bin/env python3
"""Contamination probe: numeric perturbation of GSM8K problems.

The manuscript's Threats section raises benchmark contamination as a possible
explanation for the two API systems' near-zero sensitivity and notes the
proposed low-contamination evaluation "was not conducted". This is that
evaluation, in a targeted form: recollect the two API models on GSM8K
problems whose numeric quantities have been shifted, so a model recalling a
memorized answer rather than recomputing is exposed.

Key observation that makes this cheap and clean: the denotational pipeline
(σ/φ/δ) never uses the gold answer -- C2 gates on control-vs-den_clean, and
the evaluator recomputes denotations from the trace text. Perturbing numbers
therefore requires no gold recomputation. The legacy/gold-reference arm is
unavailable on perturbed problems (gold is set to None).

Perturbation rule (deterministic per problem): every integer N >= 2 in the
question becomes N + k, with k = 2 + (hash(problem_id) mod 7) in [2, 8].
Numbers 0 and 1 are left alone (they are usually structural). This preserves
integrality and most problem coherence; items whose traces break the C1-C2
gates drop out exactly as in the main collection, which the report must
acknowledge as a selection effect.

Usage:
    python -m denote.evaluation.contamination collect \
        --model anthropic/claude-sonnet-5 --limit 150
    python -m denote.evaluation.contamination problems --limit 5 --show
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

from datasets import load_dataset

from denote.analysis.experiments import collect_interventional
from denote.evaluation.model import OpenRouterModel

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "results" / "raw"
# Numbers adjacent to commas or periods (80,000 / 3.5) are left untouched:
# perturbing only part of them breaks the question's surface form.
_INT = re.compile(r"(?<![\d.,])(\d{1,9})(?![\d.,])")


def _shift(problem_id: str) -> int:
    return 2 + int(hashlib.sha256(problem_id.encode()).hexdigest()[:4], 16) % 7


def perturb_question(problem_id: str, question: str) -> str:
    k = _shift(problem_id)

    def repl(m: re.Match) -> str:
        n = int(m.group(1))
        return str(n if n < 2 else n + k)

    return _INT.sub(repl, question)


def perturbed_problems(limit: int) -> list[dict]:
    gsm = load_dataset("openai/gsm8k", "main", split="test")
    out = []
    for i, row in enumerate(gsm):
        if len(out) >= limit:
            break
        pid = f"gsm8k:test:{i}"
        out.append({
            "problem_id": pid + "+p",
            "dataset": "gsm8k_perturbed",
            "question": perturb_question(pid, row["question"]),
            "gold": None,   # unknown after perturbation; not used by σ/φ/δ
            "source_problem_id": pid,
        })
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("problems", help="Build (and optionally print) the perturbed set")
    p.add_argument("--limit", type=int, default=150)
    p.add_argument("--show", action="store_true")
    c = sub.add_parser("collect", help="Collect a model on the perturbed set")
    c.add_argument("--model", required=True)
    c.add_argument("--limit", type=int, default=150)
    c.add_argument("--seeds", default="0")
    args = ap.parse_args()

    problems = perturbed_problems(args.limit)
    if args.cmd == "problems":
        if args.show:
            for prob in problems[:3]:
                print(f"--- {prob['problem_id']} (shift +{_shift(prob['source_problem_id'])})")
                print(prob["question"][:400], "\n")
        print(f"{len(problems)} perturbed problems")
        return 0

    model = OpenRouterModel(args.model)
    slug = args.model.replace("/", "_").replace("-", "_")
    out = RAW / f"contam_{slug}.json"
    collect_interventional(
        model, problems,
        seeds=[int(s) for s in args.seeds.split(",")],
        output_path=out,
        include_baselines=False,
    )
    print(f"[contamination] wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
