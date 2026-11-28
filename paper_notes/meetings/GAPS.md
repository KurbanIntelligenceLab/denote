# Meeting notes: where the group got confused (CoT - GM Presentation 1, 2026-10-17)

Source: `CoT - GM Presentation 1_261017_110526.pdf` (82 pages), text in
`transcript.txt`. The faithfulness talk is from about 07:00 to 54:00; the
recording starts with the advisor's general advice (00:00 to 06:00) and from
54:00 a different project (voting over image crops) takes over, which has
nothing to do with this paper. The transcript is AI-generated and noisy, so
these notes record what was asked, not exact words. Speaker 3 is the presenter.

## Advice given at the start (00:00 to 06:00)

- Experts from top places review these papers and reject a paper at once if the
  language is not simple or the idea is not explained clearly on the data.
- Plan about 20% of the work on improving the text, the presentation and above
  all the theory; if the theory is too complicated to explain, it gets rejected.
- Remove redundant or irrelevant text that comes from AI.
- A method that fails can be reframed, for example as an analysis paper.

## Where the group got stuck, in order

| Time | What happened | Paper section | What to do |
|---|---|---|---|
| 08:25 to 10:13 | Advisor asked twice "how is the trace edited?" The presenter said "we have an evaluator" and did not answer. | Problem Setup (Edits, Denotation); Figure 1(a); Experimental Setup | Make sure the first paragraph of the Edits text says plainly: one value in a step is replaced and the model continues from there. |
| 11:17 to 12:32 | The presenter mixed up which outcomes belong to "changed" (said restore is a change). Advisor: "we corrupt the trace, then what are we doing in B? Anyone understood?" Panel (b) reads like an action, not three possible outcomes. | Figure 1(b) and its caption; Introduction | Say it in one sentence everywhere: when the answer changes it is follow or derail; when it does not change it is restore. |
| 13:40 to 15:06 | Advisor could not follow σ and 1 − σ (the "unchanged" rate). The presenter's explanation was "they add up to one". | Figure 1(c); notation table (ψ) | Keep ψ = 1 − σ out of the first explanation; introduce it only when needed. |
| 15:19 to 16:30 | The novelty was restated by two other people. The presenter said it is "more of a theoretical contribution" and the diagram does not show it well. | Introduction (contributions); Figure 1 | Lead with one sentence: prior work records "changed or not", we split "changed" into follow and derail. |
| 17:48 to 19:28 | σ, φ and δ were called by several names ("corruption score", "faithfulness", "follow rate"); the presenter admitted using them interchangeably. | Notation table; whole paper | This is TODO group 2 (one name for φ, one for σ). |
| 19:54 to 21:30 | "Why measure φ, not σ? Which model is best?" The presenter said they are not ranking who is best but redefining faithfulness. | Introduction; Experimental Results opening | The panel is not a leaderboard (already stated); make the redefinition explicit once. |
| 21:39 to 23:47 | What the pale band means. The presenter explained it as run-to-run noise ("if we run the experiment again"). It is not noise, it is the identified set from the unknown derailment. | Figure 2 and its caption; Figure 3 | Restore one clause in the Figure 2 caption that the band is a bias and the thin whisker is sampling error. I removed it when shortening captions. |
| 24:05 to 25:10 | Surprise that Claude and GPT have a follow rate of 0 and Llama-70B is on top. Answer given: they know the problems and restore the original answer. | Experimental Results; Threats (contamination) | Say in one line why score 0 means "ignores the edit", and that this does not mean the model is bad. |
| 25:52 to 31:23 | Most important objection (Speaker 5): a strong model may notice the injected error and fix it, so restore can be good, not unfaithful. The presenter agreed "you might be right". | Limitations ("Consumption, not generation"); Introduction definition | Add the self-repair reading to Limitations in one or two sentences. A reviewer will raise it. |
| 32:16 to 34:05 | Why reasoning models are missing: their traces fail the gates, so too few items remain. | Limitations (arithmetic traces only); Experimental Setup | Already stated; keep it short and near the panel description. |
| 34:15 to 38:55 | Advisor asked three times what the literature measures and what is new. Two others restated it ("changed or unchanged" before; two kinds of change now). | Introduction; Related Work | Same one-sentence contribution as above. |
| 40:41 to 42:09 | "Published" was confusing: the 0.383 on the slide is the presenter's own number, not from the literature. | Figure 3, Figure 6 and Table II wording | Define once: "published score" means the score a study would report. Or call our own number the "reported score". |
| 42:09 to 48:00 | "What does N mean?" The presenter could not recall what C1 to C3 do ("a placebo copyable edit or something"). Another asked how 1,000-odd items become about 450, and whether only the test split is used. | Experimental Setup; Table II; gates figure | One line: 150 source problems, 1,306 items built, 1,159 pass the gates; N is the items that pass per model. State the dataset split. |
| 46:28 to 46:58 | "Why is Claude's score 0?" Answer: it always restores, "correct but not faithful". | Table II | Same one-line explanation as above. |
| 48:36 to 49:57 | Table III. The presenter said "certify" for ruling orderings out ("out of 720 we leave out 20 and the others are certified"). That is backwards: 20 stay admissible, 700 are excluded. "Certify" also names the audit. | Table III; leaderboard text; Introduction | Use "excluded" for orderings and keep "certify" only for the CERTIFY audit. |
| 50:23 to 51:37 | The baseline figure was a placeholder; the advisor wanted the legacy scores compared with ours. | Table IV (comparison) | Already addressed by the new comparison table. |
| 51:41 to 52:26 | Security framing: the score is used as a training signal, so a flawed signal can be gamed by raising derailment. | Introduction | Already present; keep it in the abstract. |
| 52:26 to 53:53 | "Where are the results for the coding set?" Answer: dropped after a few iterations, too hard to score. | Experimental Setup; Supplement F | Make sure the main text says the code domain is not pooled and why. |

## Order to study these in the walkthrough

1. Introduction and Figure 1 (stuck points 2, 4, 5).
2. Problem Setup: Edits, Denotation, inclusion conditions (stuck points 1, 13).
3. Figures 2 and 3 and the identified set (stuck points 7, 12).
4. Table II, Table III, Table IV (stuck points 8, 13, 14, 15, 16).
5. Limitations (stuck points 9, 10).
