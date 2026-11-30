# DENOTE experiments tracker (living file)

Started 2026-11-27. One line per item: what, where it stands, where the
artifacts live. Update this file when anything changes state.

Direction (2026-11-29, user): no venue; thesis-first, publishable along the
way. Paper LaTeX (paper_revised/) untouched; all new results go into
`hbku_thesis_template/`.

## Running now (background jobs)

| Job | Process | Log / output | Expected |
|---|---|---|---|
| Attack round 2 SFT (Qwen2.5-7B-Inst, LoRA r16, 1,398 rows) | proc_ba5727eac2c9 | `results/attack/train_attack_v2.log` | 700 steps ~10.3h; adapter -> `results/lora_attack_qwen7b_v2`; then eval on 150-record holdout (`holdout_records_v2.json`) |
| Reasoning models: R1-0528 + Qwen3-32B arithmetic (grammar norm, 4096 trace tokens), then R1/R1-0528/Qwen3-32B code (limit 30) | proc_3fab41201215 | `results/reasoning_arith.log`, `results/crux_r1_ce.log` etc. | `results/raw/full_*_grammar.json`, `results/raw/crux_deepseek*.json`, `crux_qwen_qwen3_32b.json` |

## Completed on this branch (paper-v2-improvements)

| What | Commit | Key result |
|---|---|---|
| Repo import fixes (public repo runs again) | `78715dd` | clean-clone verify passes |
| Seed-robustness analysis | `fc9d7e6` | seed 0: 6-20 rankings; seed 1: 24-72; seed 2: 72-84; none unique |
| Seed 1/2 records restored into results/raw/ | `ca788eb` | archive now backs supp. D; all 11 tdsc_verify checks pass |
| Manuscript corrections (5) + seed table in paper | `ca788eb` | 87-99%, 0.083, DeepSeek 182-item, Lanham wording, Somov H |
| Thesis corrections (5) + zip rebuilt + thesis tracked | `4701e11` | 46 pages clean, no-biber Overleaf version |
| Judge-comparator reanalysis | `a79937b`, corrected `6338326` | paper's 2.1% was right; a79937b wrongly reported 4.8% (unparsed counted as agree). Verdict inverted on 97.9% of scored items; follow-rate ~= restore rate per model; mechanism not established |
| Exact cluster-free audit bounds | `a79937b`, corrected | enumeration was already exact; 9/1/20 reproduces (`tdsc_verify --grid`); stale B.3 worst-case rows + alpha notes fixed in thesis (`87bb401`) |
| Per-dataset contamination split (free) | `c69615e` | GPT-5.6 sigma=0.000 on gsm8k AND math |
| normalize_grammar env-var fix | `d9e60e8` | new-family collections gate correctly |
| pyarrow repair (system Python) | -- | SFTTrainer import segfault fixed |
| Attack protocol pre-registration | `0e191e0` | ATTACK_PROTOCOL.md + 603-row SFT dataset |
| CRUX code pilot built + smoke-tested | `4e1f51f` | faithful protocol; 53/800 buildable |
| Contamination probe conducted | `070f738` | Sonnet 0.003->0.009 (n=216), GPT 0.000 (n=102); recall-of-memorized-values not supported |
| Two new model families collected | `070f738`, fixed `7c4f5f8` | Gemma-3-27B sigma 0.120 (n=267); Mistral-24B sigma 0.105 (n=152). (7c4f5f8: thesis had wrong model names/n) |
| Code pilot scoring fix + MBPP source | `4bbdb4e` | string answers were dropped at scoring; MBPP added for yield |
| Attack round 1 eval + exact tests | `f1c0b1c`, corrected `6338326` | signature NOT met: delta 1/71->6/72 (p=0.116), phi 8/71->2/72 (p=0.055), sigma flat by cancellation; no train/holdout leakage; suggestive pilot |
| Thesis: all new results written in | `87bb401` | G.6 SFT attack, G.7 contamination, G.8 families, G.9 code pilot, G.3 judge addition, B.3 fix, Appendix I, ch4/ch5; full-appendix compile clean (88pp) |
| **Full code panel (7 models)** | `e504f18` | **GPT-5.6: 0.000 arithmetic -> 0.568 code (21/37, all propagation, hand-verified); Sonnet-5 restores 26/27 both domains; domain asymmetry is the finding** |
| GPT follow split analysis | `90a3d95` | str 16/24, list 4/10, int 1/3; cruxeval 19/33 vs mbpp 2/4 -- not one problem family |
| Attack round 2 launched | `52e9536` | scaled dataset (all 14 collections, hash-split, no leakage), r16, 150-record holdout; pre-registered |

## Pending experiments

| Experiment | State | Next action |
|---|---|---|
| Attack round 2 eval | Training running | `attack_eval collect --holdout results/attack/holdout_records_v2.json` (base + adapter), `attack_checks` with v2 paths |
| Reasoning-model rows | Running (proc_3fab41201215) | score + add rows to G.4 (arithmetic) and G.9 (code) |
| Qwen-7B code row | Blocked | endpoint down ~2d (likely deprecated like QwQ-32B); try provider-pinning or accept exclusion |
| Code panel seed 2 (GPT + Sonnet) | Not started | firms up the asymmetry; ~1h API |

## Open decisions (need the user)

| Decision | Context |
|---|---|
| Thesis title page | placeholders -- needs name, college, doc type, degree, month/year |
| Overleaf sync | corrected chapters 4-5 + appendix must be re-pasted into the Overleaf project |
| Appendix in thesis build | `main.tex` has appendix input commented out (biblatex vs manual references); user's build config, left as found |

## Budget

Approved by user: contamination + families + code pilot at ~$10 total scale
(live-price estimate: contamination $2-6, families <$1, code pilot <$1).
Reasoning-model runs (2026-11-29): user-approved scope extension, same scale.
