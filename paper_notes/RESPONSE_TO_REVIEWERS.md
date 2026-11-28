# Point-by-point status for the 2026-10-12 simulated review

Source: `REVIEW_2026-10-12.md` and `REVISION_ROADMAP.md` (numbers below are
the roadmap's). This is a working status list, not a letter to send. Status:
DONE, PARTLY, OPEN (needs a decision, data, or an experiment).

## P1: must fix

| # | Comment | Status | What the paper says now |
|---|---|---|---|
| 1 | "one in five fails to transfer" | DONE | "four of five adjacent comparisons fail to transfer" (Results opening) |
| 2 | Retrofit of a published leaderboard untested | DONE (wording) | The retrofit needs the authors' sigma column and their logged traces under the same edit family (Section III-F, Conclusion). Still not run on a real published table. |
| 3 | No explicit threat model | PARTLY | One paragraph in "Why the score can be gamed": adversary publishes sigma, may optimize and knows the audit rule; guarantee assumes it does not curate the log or change the edit family and that the evaluator is not manipulated. No table of adversary tiers. |
| 4 | Attack is semi-synthetic | DONE (wording) | Called a feasibility argument; the supplement's one training run is mentioned as inconclusive. |
| 5 | Zero wrong certificates has little power | OPEN | Already stated as "effective sample about 15 pairs". A synthetic stress test is not done. |
| 6 | Seeds exceed margins; seed-0 vs Table II | OPEN | Seed table and its caption disclose the 0.005 difference; gated-n collapse and SD divisor not addressed. |
| 7 | Design-effect numbers inconsistent | OPEN | "thirty items license any margin above 0.10" still sits beside corrected 0.181 to 0.238. |
| 8 | "20 of 720" depends on tie rule | OPEN | Not reported under the non-strict rule in the main text. |
| 9 | Soundness needs conditions | DONE | Contribution (iii) now states exchangeability and the same edit family; Limitations adds "Attacks we do not test". |
| 10 | "Intervention artifact" not supported | DONE | Table I now says "change not explained by following". |
| 11 | Gates and parser can be gamed | PARTLY | Listed as untested attacks (selective non-answers, parser games); no experiment. |
| 12 | Narrow panel, reasoning models excluded | DONE | Results and Limitations say reasoning models are out of scope and give the DeepSeek-R1 numbers. |

## P2: should fix

| # | Status | Note |
|---|---|---|
| 13 Lanham arm check | OPEN | Needs the cited paper read against our legacy arm. |
| 14 Lanham "leaves all 720" by construction | OPEN | Table IV presents it as the baseline's reading; not given the same bound. |
| 15 Faithfulness wording | PARTLY | Abstract and introduction say "faithful when the answer depends on it"; Introduction still says "usually read as faithfulness" in the abstract. |
| 16 Related work | OPEN | Missing lines not added; references not re-verified. |
| 17 22-item difference | OPEN | Not explained in the main text. |
| 18, 19 Supplement disagreements | OPEN | Not touched. |
| 20 Rounding c/deff | OPEN | Needs the code checked before changing the text. |
| 21 "runtime monitoring" | DONE | Index term now "security auditing". |
| 22 Contamination | DONE | Already acknowledged in Discussion and Limitations. |
| 23 Adversary statement in main text | DONE | Added with item 3. |
| 24 Audit shopping | DONE | One sentence in "Attacks we do not test". |
| 25 Sampling noise in published sigma | OPEN | Not added. |
| 26 36,000 not independent | DONE | Already stated in the text and Threats. |

## P3: editorial

27 Fig 9 axis label DONE. 28 Fig 7 cross-reference DONE (caption shortened).
29 draft phrases in the supplement DONE. 30 loose terms PARTLY. 31 0.384 vs
0.383 OPEN (the text says "to rounding"). 32 references and garbled headers
OPEN.

## Decisions still needed from the author
Items 5 (stress test), 7 (which audit-size number is right), 8 (tie rule in the
main text), 13 (check against Lanham et al.), 14.
