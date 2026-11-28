# Paper TODO

Tasks from the meeting feedback, in the order the feedback raised them. That
order is the priority. Open items first in each group, done items struck through
below. Subtasks get added later, one task at a time. While reading the paper,
check this list to see whether the paragraph, figure or table in front of you
needs a change, and add new ideas at the bottom. The day plan is in `SCHEDULE.md`.

## 1. Scope and attention to detail
- [ ] Trim the overall scope of the paper (named as the main challenge). Read as too much text for the page limit, so it is done in the same pass as groups 4 and 12. A question for the reviewer is in group 16 -- *whole paper*
- [ ] Meticulous attention to detail and notation in the paper -- *whole paper*

## 2. Clarity and notation
- [ ] Put clarity of message and ideas first, so a reviewer can follow it -- *whole paper*
- [ ] Use shorter notation with more descriptive wording -- *Section III*
- [ ] Simplify the complex math notation -- *Section III*
- [x] ~~Add a notation table~~

## 3. Visuals, tables, and moving content into the main text
- [ ] Decide whether the gates figure stays, and consolidate the scattered gate (C1-C3) mentions -- *Setup, Methodology, Results*
- [ ] Improve visual clarity of the remaining tables and images -- *Tables I, IV, V, VI*
- [x] ~~Bring more tables and figures into the main text~~
- [x] ~~Stacked-bar figure of sigma = phi + delta for the six models (Figure 6)~~
- [x] ~~Moved from the supplement: seed table (Table VI), measured-difference and p columns in Table III, substitution result as a chart (Figure 8)~~
- [x] ~~Interval figure shows the gap, with the derailment bound~~
- [x] ~~Add a figure for the CERTIFY audit~~
- [x] ~~Add a figure for the gates (C1-C3)~~
- [ ] Decide on charts in place of tables (tried CERTIFY, baseline and transfer bars; reverted, tables kept)
- [x] ~~Colors on Tables II and III~~

## 4. Writing: repetition, wording, structure
Done together with groups 1 and 12.
- [ ] Reduce excessive descriptive text throughout -- *whole paper*
- [ ] Remove repetitive phrasing (three repeats fixed, more may remain) -- *whole paper*
- [ ] Improve structural clarity -- *whole paper*
- [ ] Stay within 12 pages, since extra pages cost fees (now 11 pages after the trims) -- *whole paper*

## 5. Validation of the experiments
- [ ] Validate the existing experimental sections -- *Methodology, Results*
- [ ] Compare results against established baselines and validate on state-of-the-art benchmarks (the Lanham baseline table is in; benchmark validation is not) -- *Results*

## 6. Proofs and logical consistency
- [ ] Verify the proofs and the supplement are consistent -- *supplement*
- [ ] Check logical consistency across the paper -- *whole paper*
- [ ] Seed 0 in the seed table (Supplement D) uses a slightly different gated population than Table II (Llama-70B 0.276 against 0.271, Claude-5 0.003 against 0.004). Reconcile it or explain it -- *Table VI, Supplement D*

## 7. Abstract
- [x] ~~Has background, problem, method and results~~
- [x] ~~Reworded for plainness and a continuous read~~
- [x] ~~States the improvement over the baseline metric (94.4% to 99.6% ruled out vs none)~~
- [x] ~~Under the 200-word limit~~
- [x] ~~Security angle added (TDSC track)~~

## 8. Introduction
- [x] ~~Fewer introduction paragraphs~~
- [x] ~~Background, problem and results spread more evenly~~
- [x] ~~Contribution descriptions shortened (449 to 272 words with the gap-persists paragraph)~~

## 9. Methodology and experimental setting
- [ ] Add the gap-measurement data to the methodology section -- *Methodology*
- [ ] More detail on the experimental setting -- *Methodology*
- [ ] Clearer explanation of the experimental framework -- *Methodology*
- [ ] Merge the supplement's experiment details with the main findings -- *Methodology, Results*
- [x] ~~Clearer methodology section title~~

## 10. Section titles and visual data
- [ ] Review the remaining section titles for clarity -- *all section headings*

## 11. Conclusion
- [x] ~~Conclusion as a single paragraph~~

## 12. Length and word counts
Done together with groups 1 and 4.
- [x] ~~Trimmed Related Work, Limitations, Conclusion, Threats, Reproducibility and the bound paragraphs in Results (about 640 words, paper now 11 pages)~~
- [ ] Cut redundant text still left (Setup inclusion-conditions paragraph, Results) -- *Setup, Results*
- [ ] Reduce word counts to meet the journal page limit -- *whole paper*

## 13. Slides, references and supplement placeholders
- [ ] Expand the visuals in the presentation slides -- *slides*
- [ ] Manually verify figure, table and section references -- *whole paper*
- [ ] Fix placeholder errors in the supplement -- *supplement*

## 14. Supplement and reproducibility
- [ ] Give the supplement a comprehensive overview and remove redundant sections -- *supplement*
- [ ] Prioritize reproducibility, with GitHub workflows for file verification and the integrity standards -- *Reproducibility section, repo*

## 15. Proofreading
- [ ] Fix index and subheading errors, missing content, inconsistent fonts -- *whole paper*
- [ ] Careful proofread of the text -- *whole paper*

## 16. Submission notes
- [ ] Check the AI-use disclosure in the Acknowledgment is accurate -- *Acknowledgment*
- [ ] Put the main content ahead of the supplement, and finish with iterative polishing passes -- *whole paper*
- [ ] Clarify the "month-long policy review" and "three-month timeline" notes -- *ask whoever gave the feedback*
- [ ] Clarify "strategic citation of specific channel publications for peer review acceptance" -- *ask whoever gave the feedback*
- [x] ~~"Military world" note~~ -- dropped: unclear, and nothing like it is in the paper

## 17. Simulated-review items
Roadmap in `REVISION_ROADMAP.md`.
- [x] ~~Quick fixes: "four of five" in Results, Index Terms wording, Fig. 10 axis label, draft phrases in the supplement~~
- [ ] Decisions on the roadmap's P1 items (attack, tie rule, retrofit claim, Lanham arm)
- [ ] Consistency fixes (design effect, seeds, counts) -- merge into group 6

## 18. Takeaways from the two call transcripts
Order of work from the calls: abstract and Introduction, then figures, then simplify equations, then remove parts that do not contribute. The comparison with existing methods is the next big piece.
- [x] ~~**Comparison with existing methods**: a short qualitative comparison and the advantages of ours; no extra baseline exists yet -- *Results (group 5)*. Plan first.~~
- [x] ~~Abstract: says what chain-of-thought reasoning is; split into shorter opening sentences~~
- [x] ~~Introduction: contributions moved to the end; "Why the gap persists" now precedes them~~
- [ ] Introduction: paragraphs still overlap in places (consequences, contributions, central observation); trim wording -- *Introduction*
- [x] ~~Limitations merged with the threats text into "Discussion and Limitations"~~
- [x] ~~Trimmed Sections III, IV and V (about 690 words fewer; paper now 11 pages)~~
- [x] ~~Shortened long figure and table captions; the detail moved into the paragraphs~~
- [x] ~~Structure: section titles carry the message; Experimental Setup is its own section; "Results" becomes "Experimental Results"~~
- [ ] Citations: make every citation number a clickable link (hyperref is not loaded yet) -- *whole paper*
- [ ] Notation: still too many symbols; simplify equations before wording -- *Section III (group 2)*
- [ ] Length and vocabulary: cut redundant explanation and complicated wording -- *whole paper (groups 4, 12)*
- [ ] Read the paper once as a reviewer would -- *whole paper, near the end*
- [ ] Venue name and bracketed placeholders at the end; main paper and supplement are separate submissions -- *group 16*

## 19. From the meeting recording (see `meetings/GAPS.md`)
- [ ] Restore the one clause in the leaderboard teaser caption: the band is a bias, the whisker is sampling error -- *Figure 2*
- [ ] Define "published score" once, or call our own number the "reported score" -- *Figures 3 and 6, Table II*
- [ ] Add the self-repair reading of "restore" (a model may notice and fix the edit) to Limitations -- *Limitations*
- [ ] Use "excluded" for orderings and keep "certify" for the CERTIFY audit only -- *Table III, leaderboard text*
- [ ] One line on the numbers: 150 source problems, 1,306 items, 1,159 pass, N per model; state the dataset split -- *Experimental Setup*
- [ ] Say in one sentence what the contribution is: prior work records changed or not, we split "changed" into follow and derail -- *Introduction*

## Ideas from the walkthrough
- [ ] "Instrument" means two things (Limitations now says "evaluator"; Methodology and Results still to check): the corruption test in the Introduction, our evaluator in Methodology, Results and Limitations. Define it once or use "score" and "evaluator" consistently -- *Introduction, Methodology, Results, Limitations*
