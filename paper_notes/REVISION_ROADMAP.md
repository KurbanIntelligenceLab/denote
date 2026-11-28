# Revision roadmap (from the simulated review, 2026-10-12)

Source: `REVIEW_2026-10-12.md` (five simulated reviewers: EIC, R1 methodology,
R2 domain, R3 security, DA devil's advocate). Draft for the author to confirm:
classifications and priorities below are my parse, not yet checked by you.
No paper text was changed.

## Overview
- Decision: Major Revision
- Comments parsed: 32 (Major 12, Minor 14, Editorial 6; positives listed separately)
- Effort: Substantial. Items P1-5 to P1-8 need new experiments or new text and
  are the ones that do not fit inside the Tuesday pass.

## P1: Must fix

| # | Comment | From | Section | Suggested action |
|---|---|---|---|---|
| 1 | Results opening says "one adjacent comparison in five fails to transfer"; Table III shows four of five fail | EIC, R1, DA | Results | Change to "four of five". Quick. |
| 2 | Retrofit of a published leaderboard is never tested; auditing needs the original logs and edit family | EIC, R2, DA (critical) | Abstract, Intro, Sec. III-F, Results | Soften the wording to "a study that reports its logs" or apply the condition to one real published table. State the requirement in the main text. |
| 3 | No explicit threat model (goals, knowledge, capabilities, budget) | EIC, R3 | Sec. III-C, new paragraph | Add a short threat-model paragraph or table; say which guarantee covers which adversary. |
| 4 | The substitution attack is semi-synthetic; trained-adapter run (Supp. G) did not show the predicted signature and the main text omits it | EIC, R3, DA | Sec. V-B, abstract | Either run one real optimization, or relabel V-B a feasibility argument, mention the supplement's trained run, and soften "monitor deceived". |
| 5 | Zero wrong certificates has little power (effective n about 15 pairs, the only reversed pair can never be certified) | R1, R3, DA | Sec. V-A | Add a synthetic stress test near the boundary, or say the result shows non-contradiction, not soundness. |
| 6 | Seed spread (SD about 0.1) exceeds several margins; gated n collapses on seeds 1 and 2; SD divisor | EIC, R1, DA | Threats, Table VI, Supp. D | Explain the collapse, give ranking count per seed, fix the divisor, reconcile seed 0 with Table II. |
| 7 | Design-effect numbers inconsistent ("thirty items license 0.10" vs corrected 0.181 to 0.238; Fig. 5 uses uncorrected bound; 1.94 to 2.62 vs 2.0 to 2.7; "35 items" assumes one item per problem) | R1, DA | Sec. III-F, Fig. 5, abstract | Pick one deff range; state which draw each number uses; redraw or relabel Fig. 5. |
| 8 | "20 of 720" depends on the tie rule (about 7 under the supplement's non-strict rule); two near-tied models drive it | R1 | Abstract, Sec. V | Report both rules and the fraction of pairs determined (9 of 15). |
| 9 | Soundness at level alpha needs conditions (exchangeability, same edit family, vendor does not curate the log); Prop. 5 covers the sample, not who builds it | R3 | Abstract, Sec. III-F, Supp. J | Add the conditions to the claim; add a provenance requirement; narrow Prop. 5. |
| 10 | Calling derailment an "intervention artifact" is not supported (extractor failure, model slips, failed placebo, dropped C4) | DA | Sec. II, III | Call it "change not explained by following" unless shown otherwise; discuss the failed placebo near the claim. |
| 11 | Gates C1-C3 can be gamed by selective non-answers; parser can be gamed | R3 | Sec. II, IV, Threats | Test non-answer correlation with derailment; say parser agreement was measured on benign traces only; or list as an open attack. |
| 12 | Narrow panel; reasoning model (DeepSeek-R1, largest gap) excluded by the n >= 10 rule | EIC, R2, DA | Sec. IV, Limitations | State the scope in the main text and give R1 one sentence. |

## P2: Should fix

| # | Comment | From | Section | Suggested action |
|---|---|---|---|---|
| 13 | Check that our "legacy" arm is Lanham et al.'s metric and not a variant | R2 | Sec. IV, Supp. E | Verify against the cited paper; rename the arm if it differs. |
| 14 | "Lanham leaves all 720" is true by construction (no derailment term) | R1, R2, EIC | Abstract, Table IV | Present as an illustration; consider giving the baseline the same bound. |
| 15 | Follow rate is not faithfulness; abstract and Intro still lean on it | R2, DA | Abstract, Intro | Reword to "how much the answer depends on the stated reasoning". |
| 16 | Missing related work and "why it fails is not established" contradicted by cited papers | R2 | Related Work | Add the missing lines (verify each reference first); reword the claim. |
| 17 | 22-item difference between the gates count (1,159) and Table II Ns (1,127) | R1 | Fig. 3, Table II | Explain: it equals the no-response items. |
| 18 | Supplement says missing-answer policy moves no ranking, but its own grid shows 20 vs 40 | R1 | Supp. B.3 | Reword the supplement sentence. |
| 19 | Supplement numbers disagree: Llama-70B competence 1.00 vs 0.800, 0.271 vs 0.263, "0.138 vs 0.058" derailment | R1 | Supp. B, C | Fix each against the data. |
| 20 | Rounding c/deff to nearest integer can erase one detected derailment | R3 | Sec. III-F, Supp. | Use a ceiling or say it. |
| 21 | Abstract says "runtime monitoring" in Index Terms; CERTIFY is an offline audit | R3 | Index Terms | Change the term. |
| 22 | Contamination: API models with score 0 may be recalling | EIC, DA, R3 | Threats | Keep as an acknowledged confound; state which models it affects. |
| 23 | Supplement-only results: adversary bound, paired bound, audit sizes | EIC | Sec. III-F | Move one self-contained adversary statement into the main text. |
| 24 | Audit shopping and temporal drift not covered by the union bound | R3 | Sec. III-F | One sentence in Limitations. |
| 25 | Seed is treated as noise-free for published sigma | DA | Sec. V | One sentence on sampling noise in sigma. |
| 26 | 36,000 certificates "none wrong" should not be read as independent | R1, EIC | Table V | Already disclosed; say effective n in the caption. |

## P3: Consider / Editorial

| # | Comment | From | Suggested action |
|---|---|---|---|
| 27 | Fig. 9 axis says "derailment added" but plots total derailment | DA | Relabel. |
| 28 | Fig. 7 caption refers to "Fig. 2(a) of the main paper" | EIC | Fix cross-reference. |
| 29 | "has now been scored" draft phrase (Supp. lines 687, 1051) | EIC | Remove. |
| 30 | "assurance case", "monitor can be deceived" used loosely | EIC, DA | Reword or define. |
| 31 | sigma = rho + delta check at 0.384 vs 0.383 | EIC | Say "to rounding" (already) or fix. |
| 32 | Verify 2026 arXiv references; table headers garbled in extraction | EIC, R2 | Check the .bib and render. |

## Positive comments (acknowledge, no action)
Clear decomposition and interval; honest limitations; released records and
verify script; headline numbers re-derive; bias-versus-variance framing.

## Cross-reviewer patterns (high priority)
- Retrofit of published leaderboards untested: EIC, R2, DA.
- Semi-synthetic attack, no threat model: EIC, R3, DA.
- Seeds exceed margins: EIC, R1, DA.
- "One in five" error: EIC, R1, DA.
- Narrow panel and excluded R1: EIC, R2, DA.

## Contradictions between reviewers
None found. R3 wants a stronger security story (real attack); R2 and DA
doubt the framing as faithfulness. These are compatible: soften wording and
add the threat model.

## Suggested revision order (fits the feedback-ordered TODO)
1. Quick text fixes: 1, 21, 27, 28, 29, 31 (about 30 minutes).
2. Wording and scope: 2, 10, 12, 15, 30 (abstract, Intro, Limitations).
3. Consistency: 6 (with the seed-0 item), 7, 8, 17, 18, 19 (TODO group 6).
4. New short text: 3, 9, 11, 22, 24, 25 (threat model, conditions).
5. Needs decision or experiments: 4, 5, 13, 14, 16.
6. Supplement last: 18, 19, 23, 29.

## Items to confirm with you
- Item 4: real optimization attack, or relabel as feasibility argument?
- Item 8: report the non-strict tie count in the main text?
- Item 2: soften, or audit one real published table?
- Item 13 needs the Lanham paper to be checked; I did not verify it.

## Response letter skeleton (for a real submission round; fill in later)

Dear Editor and Reviewers,

Thank you for the constructive feedback on our manuscript. Point-by-point
responses follow.

### Response to Reviewer 1 (methodology)
- R1-1 (tie rule): **Response:** [ ] **Changes made:** [ ]
- R1-2 (design effect): [ ] / [ ]
- R1-3 (soundness power): [ ] / [ ]
- R1-4 (seeds): [ ] / [ ]
- R1-5 (gating and selection): [ ] / [ ]

### Response to Reviewer 2 (domain)
- R2-1 (Lanham arm): [ ] / [ ]
- R2-2 (retrofit claim): [ ] / [ ]
- R2-3 (faithfulness framing): [ ] / [ ]
- R2-4 (missing literature): [ ] / [ ]

### Response to Reviewer 3 (security)
- R3-1 (threat model): [ ] / [ ]
- R3-2 (semi-synthetic attack): [ ] / [ ]
- R3-3 (gates and parser): [ ] / [ ]
- R3-4 (soundness conditions): [ ] / [ ]

### Response to the Editor and the Devil's Advocate
- E-1 (security argument): [ ] / [ ]
- E-2 ("four of five"): [ ] / [ ]
- DA-1 (retrofit): [ ] / [ ]
- DA-2 (derailment as artifact): [ ] / [ ]

Sincerely, [authors]
