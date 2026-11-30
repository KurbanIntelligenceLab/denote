# Experiments

Status board for all DENOTE experiments. One line each: status, result, where
it lives. Update when anything changes. Pre-registration:
`paper_notes/ATTACK_PROTOCOL.md`. Thesis: `hbku_thesis_template/`.

Legend: ✅ done · 🔄 running · ⏸ blocked · ⬜ not started

## Running

| Job | Proc | ETA | Output |
|---|---|---|---|
| 🔄 Threat model R2 training (Qwen2.5-7B, LoRA r16, 1,398 rows) | `proc_ba5727eac2c9` | ~10h | `results/lora_attack_qwen7b_v2` → eval on 150-record holdout |
| 🔄 Reasoning models (R1-0528, Qwen3-32B arithmetic + code) | `proc_3fab41201215` | hours | `results/raw/full_*_grammar.json`, `results/raw/crux_*` |

## Core experiments (thesis backbone)

| Experiment | Status | Key result | Thesis |
|---|---|---|---|
| Arithmetic panel, 6 models | ✅ | σ: Llama-70B .388 … GPT-5.6 .000 | Table I, ch4 |
| Contamination perturbation | ✅ | recall of memorized values not supported (Sonnet 2/216 vs 3/1157; GPT 0/102) | G.7 |
| **Code panel, 7 models** | ✅ | **GPT-5.6: 0.000 arithmetic → 0.568 code (all propagation); Sonnet-5 ~0 both domains — scores are domain-dependent** | G.9 |
| Threat model R1 (trained attack) | ✅ | pre-registered signature NOT met (δ 1/71→6/72, φ 8/71→2/72, n.s.); ordinary behavior preserved | G.6 |
| Threat model R2 (powered) | 🔄 | 150-record holdout, ≥80% power | G.6 (update on result) |
| Certify audit | ✅ | 0 errors in ~36k certificates | ch4 §4.2 |
| LLM-judge comparator | ✅ | 2.1% agreement, reverse ranking; follow-rate ≈ restore rate | G.3 |

## Additional / robustness

| Experiment | Status | Key result | Thesis |
|---|---|---|---|
| Families: Gemma-3-27B, Mistral-24B | ✅ | σ .120 / .105, propagation-dominated | G.8 |
| DeepSeek-R1 re-collection | ✅ | σ .451, δ .434 (all derailment) | G.4 |
| Reasoning models (R1-0528, Qwen3-32B) | 🔄 | extends G.4 + G.9 | G.4, G.9 |
| Seed robustness (seeds 1–2) | ✅ | 20–84 admissible rankings across seeds | App. D |
| Audit-grid exact bounds | ✅ | 9 determined pairs, 20 rankings reproduce exactly | B.3 |
| Code panel, seed 2 | ⬜ | firms up the asymmetry | G.9 |
| Qwen-7B code row | ⏸ | OpenRouter endpoint dead (deprecated?) | G.9 |

## Corrections log (mistakes found and fixed)

- Judge "4.8% agreement" → 2.1% (unparsed miscounted) — `6338326`
- G.8 wrong model names/counts (Gemma-3-27B n=267, Mistral-24B n=152) — `7c4f5f8`
- "Exact audit 20→40" claim → enumeration was already exact; 9/1/20 stands — `87bb401`
- R1 attack used Qwen2.5-7B-**Instruct**, not base — `52e9536`
- Attack R1 "control agreement 1.0" is the gate, not evidence — `6338326`
- Sonnet self-repair quote from b99a45a overwritten; sample_466 quote verified instead — `e504f18`

## Needs the user

- Thesis title page: name, college, doc type, degree, month/year
- Overleaf sync: re-paste chapters 4–5 + appendix
- Appendix build: `main.tex` has it commented out (biblatex vs manual refs) — your call

## Pointers

- Raw records: `results/raw/` · Summaries: `results/summaries/`
- Attack artifacts: `results/attack/` · Code artifacts: `results/raw/crux_*.json`
- Verify everything: `PYTHONPATH=src python -m denote.analysis.tdsc_verify --all`
- Budget: ~$10 scale approved; reasoning-model extension approved 2026-11-29
