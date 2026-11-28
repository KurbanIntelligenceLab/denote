# DENOTE experiments tracker (living file)

Started 2026-11-27. One line per item: what, where it stands, where the
artifacts live. Update this file when anything changes state.

## Running now (background jobs)

| Job | Process | Log / output | Expected |
|---|---|---|---|
| ~~Threat-model SFT~~ (finished 2026-11-28) | done | `results/attack/train_attack.log` | adapter saved + eval committed |
| Contamination collection, Sonnet-5 then GPT-5.6 on perturbed GSM8K | proc_7c5499f8c348 | `results/contam_sonnet.log`, `results/contam_gpt.log` | `results/raw/contam_*.json` |
| Families collection, Gemma-3-27B then Mistral-Small-24B (normalized grammar, tag `grammar`) | proc_29307295c1a9 | `results/families_collect.log` | `results/raw/full_*_grammar.json` |
| Code-domain pilot, Llama-70B then Sonnet-5 (CRUXEval, faithful protocol) | proc_0aa56b33a03c | `results/crux_llama.log`, `results/crux_sonnet.log` | `results/raw/crux_*.json` + `results/summaries/crux_pilot.json` |

## Completed on this branch (paper-v2-improvements)

| What | Commit | Key result |
|---|---|---|
| Repo import fixes (public repo runs again) | `78715dd` | clean-clone verify passes |
| Seed-robustness analysis | `fc9d7e6` | seed 0: 6-20 rankings; seed 1: 24-72; seed 2: 72-84; none unique |
| Seed 1/2 records restored into results/raw/ | `ca788eb` | archive now backs supp. D; all 11 tdsc_verify checks pass |
| Manuscript corrections (5) + seed table in paper | `ca788eb` | 87-99%, 0.083, DeepSeek 182-item, Lanham wording, Somov H |
| Thesis corrections (5) + zip rebuilt + thesis tracked | `4701e11` | 46 pages clean, no-biber Overleaf version |
| Judge-comparator reanalysis | `a79937b`, corrected | paper's 2.1% was right; a79937b wrongly reported 4.8% (unparsed counted as agree). Verdict inverted on 97.9% of scored items; mechanism not determined |
| Exact cluster-free audit bounds | `a79937b` | 4/6 models match deff m; 70B 0.190->0.226; rankings 20 -> 40 with exact coverage |
| Per-dataset contamination split (free) | `c69615e` | GPT-5.6 sigma=0.000 on gsm8k AND math; memorization weakened, not eliminated |
| normalize_grammar env-var fix | `d9e60e8` | new-family pilots pass GO (Gemma sigma 0.190, Mistral 0.286) |
| pyarrow repair (system Python) | -- | SFTTrainer import segfault fixed |
| Attack protocol pre-registration | `0e191e0` | paper_notes/ATTACK_PROTOCOL.md + 603-row SFT dataset |
| CRUX code-domain pilot built + smoke-tested | `4e1f51f` | faithful protocol (neutral prompt, model-written trace, interpreter denotation); 53/800 buildable |
| Contamination probe conducted | `070f738` | perturbed GSM8K: Sonnet 0.003->0.009, GPT-5.6 stays 0.000 -- memorization explanation substantially dead |
| Two new model families collected | `070f738` | Gemma-3-27B: sigma 0.120/phi 0.097; Mistral-Small-24B: sigma 0.105/phi 0.099 (n=267, 152) |

## Pending experiments

| Experiment | State | Next action |
|---|---|---|
| Threat-model eval | Done, corrected | pre-registered signature NOT met; phi 8/71->2/72 (p=0.055), delta 1/71->6/72 (p=0.116), sigma flat by cancellation (6 follow->restore, 6 restore->derail); suggestive only; see ATTACK_PROTOCOL.md Outcome |
| Contamination result | Collecting | `gate_and_score` on `contam_*.json`; compare sigma vs headline (0.003 / 0.000) |
| Families panel rows | Collecting | `gate_and_score` on `full_*_grammar.json`; write rows like supplement's refresh table |
| Code-domain pilot (CRUXEval-style redesign) | Pilot done (`4bbdb4e`) | Sonnet n=27 sigma 0.037 restore 0.963 (matches arithmetic); Llama n=6 delta 0.333 phi 0; scoring bug fixed (string answers dropped); decide full panel run |
| Pooled/multi-seed headline reframe | Not started | fold seed_robustness into paper text (option chosen: report per-seed) |

## Open decisions (need the user)

| Decision | Context |
|---|---|
| Venue | DAI workshop (Nov 20, 4/7pp, appendix in same PDF) vs full-paper venue; reproducibility checklist still blank (34 questions) |
| Main-paper page count | now 13pp after seed table; options: trim 30 lines / accept 13 / move seed table to supplement |
| Thesis title page | still placeholders -- needs name, college, doc type, degree, month/year |
| Overleaf sync | corrected chapters 2-5 must be re-pasted into the Overleaf project |
| 31 "Appendix X" pointers | appendix disabled in the 46-page build; re-enable for final or accept |
| Lanham wording in supplement | supplement still describes gold-ref as "following the convention"; fix like main text |
| Judge paragraph rewrite | supplement G.3 must become the instrument-failure finding |
| Threat-model into paper/thesis | only after eval result; three thesis spots + supplement G.2 |

## Budget

Approved by user: contamination + families + code pilot at ~$10 total scale
(live-price estimate: contamination $2-6, families <$1, code pilot <$1).
