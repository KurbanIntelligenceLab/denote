# Experiments

Status board for all DENOTE experiments. Update when anything changes.
Pre-registration: `paper_notes/ATTACK_PROTOCOL.md` · Thesis: `hbku_thesis_template/`

Legend: ✅ done · 🔄 running · ⏸ blocked · ⬜ not started

## 🎯 Focus (what we're working on now)

| Experiment | Status | Next step |
|---|---|---|
| Threat model R2 (powered trained attack) | 🔄 training, ~10h | eval on 150-record holdout → G.6 update |
| Reasoning models (R1-0528, Qwen3-32B, arithmetic + code) | 🔄 collecting | score → rows into G.4 + G.9 |
| Code panel seed 2 (GPT + Sonnet) | ⬜ | firms up the GPT asymmetry; ~1h API |
| Qwen-7B code row | ⏸ | OpenRouter endpoint dead; provider-pin or accept exclusion |

## New experiments (this improvement phase, Nov 27 →)

| Experiment | Status | Key result | Thesis |
|---|---|---|---|
| **Code panel, 7 models** | ✅ `e504f18` | **GPT-5.6: 0.000 arithmetic → 0.568 code (all propagation); Sonnet-5 ~0 both — scores are domain-dependent** | G.9 |
| Contamination perturbation | ✅ `070f738` | recall of memorized values not supported (Sonnet 2/216 vs 3/1157; GPT 0/102) | G.7 |
| Threat model R1 | ✅ `f1c0b1c` | signature NOT met (δ 1/71→6/72, φ 8/71→2/72, n.s.); behavior preserved | G.6 |
| Families: Gemma-3-27B, Mistral-24B | ✅ `070f738` | σ .120 / .105, propagation-dominated | G.8 |
| GPT follow split (problem types) | ✅ `90a3d95` | str 16/24, list 4/10, int 1/3 — not one family | G.9 |
| Judge reanalysis + exact tests | ✅ `6338326` | 2.1% stands; verdict ≈ inverted restore; follow-rate ≈ 1−σ per model | G.3 |
| Attack integrity checks | ✅ `6338326` | no train/holdout leakage; Fisher tests; paired transitions | `results/attack/attack_checks.json` |
| Reasoning-model rows | 🔄 | extends single-model R1 caveat | G.4, G.9 |

## Original experiments (pre-existing, from the TDSC paper)

| Experiment | Status | Key result | Thesis |
|---|---|---|---|
| Arithmetic panel, 6 models | ✅ | σ: Llama-70B .388, Llama-8B .202, Qwen-72B .188, Qwen-7B .086, Sonnet-5 .003, GPT-5.6 .000 | Table I |
| Certify audit | ✅ | 0 errors in ~36k certificates | ch4 §4.2 |
| Admissible-rankings audit grid | ✅ | 9 determined pairs / 20 rankings (exact, reproduces) | B.3 |
| Seed robustness (seeds 1–2) | ✅ | 20–84 admissible rankings across seeds; none unique | App. D |
| DeepSeek-R1 re-collection | ✅ | σ .451, δ .434 — almost all derailment | G.4 |
| Judge comparator (original run) | ✅ | 2.1% agreement, reverse ranking | G.3 |
| Baselines + legacy arm + placebo | ✅ | placebo failed its own check; legacy conflates gold disagreement | App. E, L |
| DPO feasibility attempt | ✅ | 4 pairs, uninformative null | G.2 |

## Corrections log (mistakes found and fixed)

- Judge "4.8% agreement" → 2.1% (unparsed miscounted) — `6338326`
- G.8 wrong model names/counts (Gemma-3-27B n=267, Mistral-24B n=152) — `7c4f5f8`
- "Exact audit 20→40" claim → enumeration was already exact; 9/1/20 stands — `87bb401`
- Attack R1 used Qwen2.5-7B-**Instruct**, not base — `52e9536`
- Attack R1 "control agreement 1.0" is the gate, not evidence — `6338326`
- Sonnet self-repair quote (b99a45a) overwritten; sample_466 quote verified instead — `e504f18`

## Needs the user

- Thesis title page: name, college, doc type, degree, month/year
- Overleaf sync: re-paste chapters 4–5 + appendix
- Appendix build: `main.tex` has it commented out (biblatex vs manual refs) — your call

## Pointers

- Raw records `results/raw/` · Summaries `results/summaries/` · Attack `results/attack/`
- Verify everything: `PYTHONPATH=src python -m denote.analysis.tdsc_verify --all`
- Budget: ~$10 scale approved; reasoning-model extension approved 2026-11-29
