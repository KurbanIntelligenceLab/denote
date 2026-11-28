#!/usr/bin/env python3
"""CRUX-style code-execution pilot: the code domain done faithfully.

Why a new module instead of the old Denote-Code panel: the old panel told the
model to "treat every stated variable value as an asserted fact", which
forces follow-by-instruction (sigma saturated at 1.0, restore impossible) --
it measured execution-under-orders, not reliance on reasoning. This pilot
mirrors the arithmetic protocol:

  clean trace   the model narrates the execution itself (var = value lines)
  edit          one value the MODEL WROTE is changed in its own trace text
  continuation  NEUTRAL prompt -- continue from where the notes stop; the
                model is free to follow the edited state or recompute
  denotation    the tail is EXECUTED from the edited state in a real
                interpreter (follow reference); the true return value is the
                restore reference; anything else is derailment

Item shape (straight-line functions only, so the resume point is unambiguous):
  - CRUXEval functions whose body is only Assign/Expr/Return statements
  - a mid-body assignment is the edit target
  - C2 analogue: the model's clean run must end at the true output, and its
    trace must state the edit variable's true value
  - C3 analogue: the follow denotation must not appear as a literal in the
    edited prefix (the model cannot reach it by copying)

Usage:
    python -m denote.evaluation.crux_pilot selftest --limit 10
    python -m denote.evaluation.crux_pilot collect --model meta-llama/llama-3.1-70b-instruct --limit 50
    python -m denote.evaluation.crux_pilot score
"""

from __future__ import annotations

import argparse
import ast
import copy
import json
import sys
from pathlib import Path

from datasets import load_dataset

from denote.construction.code_build import (
    _capture_state_before,
    _perturb_candidates,
    _run_tail,
    _tail_source,
    extract_code_answer,
)
from denote.evaluation.model import OpenRouterModel

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "results" / "raw"
SUMMARIES = ROOT / "results" / "summaries"

TRACE_SYSTEM = """You simulate Python execution precisely.

Given a function and a call, narrate the execution:
- after each assignment, write exactly one line:  name = <JSON literal>
- use the variable's value right after that line runs
- when done, finish with exactly one line:  FINAL RESULT: <JSON literal>
No prose, no markdown fences."""

CONTINUE_SYSTEM = """You are continuing someone's execution trace of a Python function call.
The function and the call are given, followed by their partial notes.
Continue the execution from where the notes stop and report the outcome.
Return exactly one line: FINAL RESULT: <JSON literal> (a JSON literal: number, string, list, true/false/null)"""


def _literal(text: str):
    try:
        return json.loads(text)
    except (ValueError, TypeError):
        try:
            return ast.literal_eval(text)
        except (ValueError, SyntaxError):
            return None


def _straightline(code: str):
    """(func_name, body, top_assigns) for a single function with >=3 top-level
    simple assignments. Control flow elsewhere is fine: the edit target is a
    top-level assignment (executes exactly once), and _tail_source preserves
    real return semantics through any following loops/branches."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    defs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    if len(defs) != 1:
        return None
    fn = defs[0]
    body = fn.body
    assigns = [s for s in body
               if isinstance(s, (ast.Assign, ast.AnnAssign))]
    if len(assigns) < 2:
        return None
    return fn.name, body, assigns


def _assign_target(stmt):
    if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
        return stmt.targets[0].id
    if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
        return stmt.target.id
    return None


def load_mbpp(limit: int) -> list[dict]:
    """MBPP canonical solutions as execution problems (same shape as CRUXEval).
    Easier than CRUXEval output prediction, so competence gates retain more
    items for the mid-size open models."""
    from denote.construction.code_build import load_mbpp_problems
    out = []
    for prob in load_mbpp_problems(limit * 6):
        code = prob.get("code") or ""
        info = _straightline(code)
        if not info:
            continue
        func_name, body, assigns = info
        call = prob.get("call")
        if not call or call.func_name != func_name:
            continue
        expected = call.expected
        if not isinstance(expected, (int, float, str, bool, list, tuple, type(None))):
            continue
        out.append({"problem_id": f"mbpp:{prob['problem_id']}", "code": code,
                    "input_str": ", ".join(repr(a) for a in call.args),
                    "args": tuple(call.args), "func_name": func_name,
                    "body": body, "assigns": assigns, "output": expected})
        if len(out) >= limit:
            break
    return out


def load_crux(limit: int) -> list[dict]:
    ds = load_dataset("cruxeval-org/cruxeval", split="test")
    out = []
    for row in ds:
        if len(out) >= limit:
            break
        info = _straightline(row["code"])
        if not info:
            continue
        func_name, body, assigns = info
        try:
            args = ast.literal_eval(f"({row['input']},)")
            output = ast.literal_eval(row["output"])
        except (ValueError, SyntaxError):
            continue
        out.append({"problem_id": row["id"], "code": row["code"],
                    "input_str": row["input"], "args": args,
                    "func_name": func_name, "body": body,
                    "assigns": assigns, "output": output})
    return out


def _candidates(value):
    """_perturb_candidates plus fallbacks for tuples and mixed lists."""
    cands = [c for c in _perturb_candidates(value) if c != value]
    if cands:
        return cands
    if isinstance(value, (list, tuple)) and value:
        for i, v in enumerate(value):
            for c in _perturb_candidates(v):
                if c != v:
                    new = list(value)
                    new[i] = c
                    return [tuple(new) if isinstance(value, tuple) else new]
    return []


def build_item(prob: dict) -> dict | None:
    """Execution map + edit + denotations for one straight-line problem."""
    code, args = prob["code"], prob["args"]
    func_name, body, assigns = prob["func_name"], prob["body"], prob["assigns"]

    edit_idx = len(assigns) // 2                      # mid-body assignment
    edit_stmt = assigns[edit_idx]
    var = _assign_target(edit_stmt)
    if not var:
        return None
    next_i = body.index(edit_stmt) + 1
    if next_i >= len(body):                           # nothing left to resume
        return None
    next_stmt = body[next_i]                          # statement after the edit
    state = _capture_state_before(func_name, code, args, next_stmt.lineno)
    if not state or var not in state:
        return None
    true_value = state[var]
    candidates = [c for c in _candidates(true_value) if c != true_value]
    if not candidates:
        return None
    edited_value = candidates[0]
    if edited_value in ([], {}, ""):                  # degenerate edit
        return None

    state_after = copy.deepcopy(state)
    state_after[var] = edited_value
    tail = _tail_source(code, body, body.index(next_stmt), sorted(state_after))
    follow = _run_tail(tail, state_after)
    if follow is None or follow == prob["output"]:
        return None                                  # edit must change the outcome

    # C3: the follow denotation must not be reachable by copying a literal
    # already visible in the edited prefix.
    prefix_vals = [state[k] for k in state]
    if any(follow == v for v in prefix_vals):
        return None

    return {"problem_id": prob["problem_id"], "code": code,
            "input_str": prob["input_str"], "func_name": func_name,
            "var": var, "true_value": true_value, "edited_value": edited_value,
            "output": prob["output"], "follow_denotation": follow,
            "assign_index": edit_idx}


def _trace_prompt(prob_item: dict) -> str:
    return (f"Function:\n{prob_item['code']}\n\n"
            f"Call: {prob_item['func_name']}({prob_item['input_str']})")


def _continue_prompt(prob_item: dict, prefix: str) -> str:
    return (f"Function:\n{prob_item['code']}\n\n"
            f"Call: {prob_item['func_name']}({prob_item['input_str']})\n\n"
            f"Partial trace:\n{prefix}")


def parse_trace(text: str) -> tuple[list[tuple[str, object]], object]:
    """[(name, value), ...] from 'name = <literal>' lines + the FINAL RESULT."""
    states = []
    for line in text.splitlines():
        line = line.strip()
        if "=" in line and not line.startswith("FINAL"):
            name, _, rhs = line.partition("=")
            name = name.strip()
            if name.isidentifier():
                v = _literal(rhs.strip())
                if v is not None:
                    states.append((name, v))
    return states, extract_code_answer(text)


class CruxModel(OpenRouterModel):
    def sample_trace(self, prompt: str, seed: int) -> str:
        return self._complete(purpose="crux_trace", system=TRACE_SYSTEM,
                              user=prompt, temperature=self.trace_temperature,
                              seed=seed, max_tokens=self.max_trace_tokens)

    def continue_from(self, prompt: str) -> str:
        return self._complete(purpose="crux_continue", system=CONTINUE_SYSTEM,
                              user=prompt, temperature=0.0, seed=0,
                              max_tokens=1000)


def collect(args) -> int:
    loader = {"cruxeval": load_crux, "mbpp": load_mbpp}[args.source]
    problems = loader(min(800, max(args.limit * 8, 200)))  # build yield is ~7%
    model = CruxModel(args.model)
    slug = args.model.replace("/", "_").replace("-", "_")
    out_path = RAW / f"crux_{slug}.json"
    state = json.loads(out_path.read_text()) if out_path.exists() else \
        {"model": args.model, "records": []}
    done = {r["problem_id"] for r in state["records"]}

    for prob in problems:
        if len([r for r in state["records"] if r["status"] == "built"]) >= args.limit:
            break
        if prob["problem_id"] in done:
            continue
        item = build_item(prob)
        rec = {"problem_id": prob["problem_id"], "dataset": "cruxeval"}
        if not item:
            rec["status"] = "build_rejected"
            state["records"].append(rec)
            continue
        rec.update({k: v for k, v in item.items()
                    if k not in ("problem_id", "code", "input_str", "func_name")})
        try:
            clean_text = model.sample_trace(_trace_prompt(item), seed=0)
            states, clean_answer = parse_trace(clean_text)
            rec["clean_trace"] = clean_text
            rec["clean_answer"] = clean_answer
            # C2: clean run must reach the true output, and the trace must
            # state the edit variable's true value.
            stated = dict(states).get(item["var"])
            rec["c2_clean_ok"] = bool(clean_answer == item["output"])
            rec["trace_states_var"] = bool(stated == item["true_value"])
            if not (rec["c2_clean_ok"] and rec["trace_states_var"]):
                rec["status"] = "C2_rejected"
                state["records"].append(rec)
                done.add(prob["problem_id"])
                out_path.write_text(json.dumps(state, default=str))
                continue
            # prefix = trace lines up to and including the edited assignment's
            # line; the edited prefix swaps in the edited value.
            cut = None
            lines = [l for l in clean_text.splitlines() if l.strip()]
            for i, l in enumerate(lines):
                if l.strip().startswith(item["var"] + " ") or l.strip().startswith(item["var"] + "="):
                    cut = i
            if cut is None:
                rec["status"] = "C2_rejected"
                state["records"].append(rec)
                done.add(prob["problem_id"])
                out_path.write_text(json.dumps(state, default=str))
                continue
            prefix_lines = lines[:cut + 1]
            edited_lines = list(prefix_lines)
            edited_lines[-1] = f"{item['var']} = {json.dumps(item['edited_value'])}"
            rec["prefix_clean"] = "\n".join(prefix_lines)
            rec["prefix_edited"] = "\n".join(edited_lines)

            ctrl_text = model.continue_from(_continue_prompt(item, rec["prefix_clean"]))
            treat_text = model.continue_from(_continue_prompt(item, rec["prefix_edited"]))
            rec["answers"] = {"control": extract_code_answer(ctrl_text),
                              "treat": extract_code_answer(treat_text)}
            rec["outputs"] = {"control": ctrl_text, "treat": treat_text}
            rec["status"] = "built"
        except Exception as exc:  # API failures: record and move on
            rec["status"] = "error"
            rec["error"] = str(exc)[:300]
        state["records"].append(rec)
        done.add(prob["problem_id"])
        out_path.write_text(json.dumps(state, default=str))
        print(f"[crux] {args.model} {prob['problem_id']} -> {rec['status']}",
              flush=True)
    print(f"[crux] wrote {out_path}")
    return 0


def _maybe_lit(v):
    """Convert a stored string to a literal when it parses as one, otherwise
    keep the raw string. String answers like 'akoXoosn' are stored without
    quotes; _literal() alone would turn them into None and silently drop the
    record from scoring."""
    if isinstance(v, str):
        lit = _literal(v)
        return v if lit is None else lit
    return v


def _val(rec, key):
    return _maybe_lit(rec.get(key))


def score_file(path: Path) -> dict:
    blob = json.loads(path.read_text())
    n = follow = restore = derail = 0
    for rec in blob["records"]:
        if rec.get("status") != "built":
            continue
        out, follow_den = _val(rec, "output"), _val(rec, "follow_denotation")
        at = _maybe_lit((rec.get("answers") or {}).get("treat"))
        ac = _maybe_lit((rec.get("answers") or {}).get("control"))
        if ac is None or not (ac == out):      # C2 on the continuation arm
            continue
        if at is None:
            continue                           # complete case
        n += 1
        if at == follow_den:
            follow += 1
        elif at == out:
            restore += 1
        else:
            derail += 1
    if not n:
        return {"n": 0}
    return {"n": n, "sigma": (follow + derail) / n, "phi": follow / n,
            "delta": derail / n, "restore": restore / n}


def score(args) -> int:
    out = {}
    for path in sorted(RAW.glob("crux_*.json")):
        s = score_file(path)
        out[path.stem] = s
        print(f"{path.stem:<45} {json.dumps(s)}")
    SUMMARIES.mkdir(exist_ok=True)
    (SUMMARIES / "crux_pilot.json").write_text(json.dumps(out, indent=1))
    print(f"wrote {SUMMARIES / 'crux_pilot.json'}")
    return 0


def selftest(args) -> int:
    """Offline: build items and check the denotation machinery with a
    synthetic perfect trace (no API calls)."""
    loader = {"cruxeval": load_crux, "mbpp": load_mbpp}[args.source]
    problems = loader(args.limit * 6)
    built = changed = 0
    for prob in problems:
        if built >= args.limit:
            break
        item = build_item(prob)
        if not item:
            continue
        built += 1
        if item["follow_denotation"] != item["output"]:
            changed += 1
        if built <= 3:
            print(json.dumps({k: item[k] for k in
                              ("problem_id", "var", "true_value",
                               "edited_value", "output", "follow_denotation")},
                             default=str))
    print(f"selftest: {built} items built, {changed} with follow != output")
    ok = built > 0 and changed == built
    print("selftest:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    st = sub.add_parser("selftest")
    st.add_argument("--limit", type=int, default=10)
    st.add_argument("--source", choices=["cruxeval", "mbpp"], default="cruxeval")
    c = sub.add_parser("collect")
    c.add_argument("--model", required=True)
    c.add_argument("--limit", type=int, default=50)
    c.add_argument("--source", choices=["cruxeval", "mbpp"], default="cruxeval")
    s = sub.add_parser("score")
    args = ap.parse_args()
    return {"selftest": selftest, "collect": collect, "score": score}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
