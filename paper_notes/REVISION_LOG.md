# Revision log — denote_tdsc.tex

Tracks substantive edits to `denote_tdsc.tex` made in response to the
2026-10-08 advisor/mentor feedback pass (meeting summary PDF). Each entry
is dated and tied to the source feedback item. Append new entries at the
top; don't rewrite history below.

---

## 2026-10-09 — Table colors and CERTIFY wording

- Added `\usepackage{colortbl}` and shaded all six tables using the paper's
  own palette (blue = follow/faithfulness, amber = derail/published score,
  grey = restore): blue header rows throughout, amber header on the
  baseline and evasion tables, and in Table III (transfer) the one
  transferring pair is blue while the four failing pairs are amber. The
  notation table's rows are colored by role (σ amber, φ blue, δ amber,
  F/R/D and ψ grey, and so on).
- Reworded the CERTIFY lead sentence: "Declining is the safe failure..."
  now reads "Saying nothing is the safe outcome: the procedure may fail to
  confirm a true comparison, but it never confirms a false one."
- Compiles clean at 12/12 pages. Note: a first attempt at the table edits
  went through a shell one-liner that mangled `\r` in `\rowcolor` into a
  carriage return; fixed, and edits to this file should go through the
  Edit tool or a script file, not inline shell strings.

---

## 2026-10-08 (later) — New figure/table requests + security framing in abstract

User asked for three additions on top of the earlier pass: a figure for
the identified-set interval result, a table for the comparison-transfer
condition, and confirmation the six-model ranking figure was placed well
(it was — `fig_rank`, added earlier in the day). Also asked whether the
abstract should foreground the security angle given TDSC is a
dependability/security venue.

- **New Figure~\ref{fig:interval}** (`sec:sharp`, after Proposition 1,
  ~L489): a tikz interval diagram on Llama-70B's real numbers — published
  $\sigma=0.383$, measured $\varphi=0.271$, identified set
  $[\sigma-m,\sigma]=[0.193,0.383]$ — making Prop. 1's abstract "range not
  a number" claim concrete on measured data instead of the hypothetical
  $\sigma=0.6$ example already in the prose.
- **New Table~\ref{tab:transfer}** (before `fig_rank`, ~L917): the five
  adjacent-pair margins $g$ vs. slack bound $m_1$ from the six-model
  panel, with a Yes/No transfer column. Sourced from
  `denote_tdsc_supp.tex:616-636` (`tab:pairwise`), dropping the
  paired-difference/p-value columns (robustness-check detail, stays
  supplement-only) to keep the main-text version focused on the
  transfer-condition claim itself.
- **Abstract**: added one sentence making the security/exploitability
  framing explicit ("The gap is exploitable: a system can raise its
  published score by becoming less stable rather than more faithful...").
  Paid for it by tightening earlier clauses (merged two sentences at the
  open, cut "thirty audited items settle any margin above ten points" —
  that stat still appears in the Introduction's Contributions paragraph,
  so nothing is lost from the paper, just from the abstract). Net: 198
  words, under the 200-word cap (previous pass had left it at ~207,
  over).
- Recompiled full chain (`pdflatex` → `bibtex` → `pdflatex` ×2): no
  undefined references or citations, holds at exactly 12/12 pages — no
  margin left for further additions without a corresponding cut.
- **Fixed broken render of Figure~\ref{fig:interval}**: the first version
  had no explicit coordinate scale (`x=`/`y=` units), crushing the whole
  picture into under half a centimeter, and printed axis-tick labels
  directly from the `\foreach` loop variable, which stringifies with
  float noise — this produced the garbled "0023000 02" axis the user
  flagged from a rendered screenshot. Rebuilt with explicit `x=7.2cm,
  y=1cm` scaling, fixed (non-generated) tick labels, the interval drawn
  as a band straddling the axis instead of a floating box, and staggered
  leader-line heights so the two marker labels (0.271 and 0.383, only
  0.8cm apart at this scale) don't collide. Verified by rendering the
  actual compiled page to an image and visually inspecting it before
  calling it fixed — the first fix attempt should always be checked this
  way for a hand-drawn tikz figure, not just "it compiles."
- **Fixed a substantive gap in Figure~\ref{fig:interval}**: user pointed
  out it "doesn't really show what the gap is" — the figure drew the two
  dots ($\varphi$, $\sigma$) and the identified-set box, but never drew
  or labeled $\delta=\sigma-\varphi$ itself, leaving the reader to
  subtract. Added an explicit double-headed bracket between the two
  dots, labeled "gap $\delta=0.112$." Took two more render-and-check
  iterations to get right: the label text first collided with the
  $\varphi$/$\sigma$ leader lines passing straight through it (both the
  label-width fix and a first attempt at breaking the leader lines left
  the gap too narrow relative to \scriptsize text's actual rendered
  height); widening the break to clear the text's full bounding box
  fixed it. Caption updated to state the gap value explicitly rather
  than only describing the interval.

---

## 2026-10-08 — Revision pass on meeting action items

Source: AI-generated meeting summary covering manuscript refinement
feedback. One item ("inclusion of specific descriptions regarding the
military world") was dropped as an unresolvable transcription artifact —
not found anywhere in the paper and not reconstructable from context.

### Mechanical fixes
- Removed dead `\label{sec:dpe}` on the Measuring-the-Gap section
  (`sec:bench` and `sec:design` are both live via `\ref`, `sec:dpe` had
  zero references) — preamble label cleanup, ~L730-732.
- Removed the `\file{}` macro, a byte-for-byte duplicate of `\code{}`
  that was never actually invoked anywhere in the source — preamble,
  ~L119.
- Added `\usepackage{capt-of}` to the main preamble (~L59) — required
  once `fig_rank.tex`'s `\captionof` call moved into the main document;
  without it the paper fails to compile. The supplement already had this
  package; the main file didn't.

### Redundant text consolidated
Three sentence-level claims were repeated near-verbatim 2-3 times across
the paper. Each now has one full statement and short cross-references
from the other locations:
- "repairable by a better detector ... this one is not" — originally at
  three places (§III.B, Related Work, Conclusion); kept distinct framing
  in each since they serve different rhetorical jobs, but trimmed the
  Conclusion's copy when it was folded into the single-paragraph rewrite.
- "the evaluator recovers $\den{T^e}$, not the theory" — was verbatim in
  both Results (~L836-837 pre-edit) and Limitations. Results now points
  to Limitations (`Section~\ref{sec:limits}`) instead of repeating it.
- "we do not train a model into the regime" disclaimer — was near-
  identical in the Introduction, the Threat Model subsection (`sec:threat`),
  and Limitations. The Threat Model copy now reads "As in
  Section~\ref{sec:intro}, ..." instead of restating the full sentence.

### Conclusion — merged to one paragraph
`\section{Conclusion}` (originally 3 paragraphs, ~L1237-1266 pre-edit)
merged into a single paragraph. Preserved every load-bearing claim: the
σ=φ+δ bias restatement, what a published score still licenses, the six-
model ranking-instability numbers, the \textsc{Certify} procedure and its
$\lceil\ln(k/\alpha)/g\rceil$ sample-size formula, and "no certificate for
a reversed pair."

### Introduction — restructured
Was 5 named `\paragraph{}` blocks plus 5 unheaded blocks (~L190-317
pre-edit) — unusually fragmented for a journal intro. Changes:
- Merged the background paragraph and the problem-statement paragraph
  into one continuous block (removed the paragraph break between them).
- Folded "Recovering δ needs an evaluator..." into the lead-in sentence
  of the `\paragraph{Contributions}` block instead of standing alone.
- Merged and tightened "Why the gap will not close on its own" and "Why
  this matters beyond faithfulness" into a single paragraph, titled "Why
  the gap persists, and where else it applies."
- Left the Contributions (i)/(ii)/(iii) enumeration untouched — it's
  doing real work and was explicitly flagged to keep prominent.

### Abstract — tightened and methodology clause added
`\begin{abstract}...\end{abstract}` (~L159-175). Changes:
- Simplified the densest clause — "A changed answer may follow the
  corrupted trace or merely be knocked off course, and the protocol
  records one bit that is exactly the sum of those two rates" — which
  compressed Follow/Derail into jargon before either term existed.
- Added an explicit methodology sentence ("We build an evaluator that
  parses each trace into executable form and decomposes the reported
  score exactly into a follow rate and a derailment rate"), which the
  abstract previously lacked entirely.
- **Open item**: abstract now runs ~207 words against the CFP's
  100-200 word cap (paper header comment, ~L37) — needs a final ~7-word
  trim before submission; flagged, not yet done.

### Methodology section — renamed and strengthened
- `\section{Measuring the Gap}` → `\section{Methodology: Measuring the
  Gap}` (~L730) so the section title signals "methods" to a reader,
  per the specific complaint that the old title didn't.
- Added one sentence giving the evaluator's own validation number — a
  human spot-check of 100 gated traces agreed with the parser on 99/100
  — sourced from `denote_tdsc_supp.tex:727-730` ("V1" validity control),
  previously supplement-only despite substantiating the main text's
  central measurement claim.

### Notation table added (new)
New `table` environment, `\label{tab:notation}`, inserted after the
Setup and Notation section (~L385-412). Two-column symbol/meaning table
covering all 16 symbols used from §III onward (σ, φ, δ, ψ, F/R/D, m, ḡ,
m₁, c, n_a, deff, Lit(T), v_e, T/T^e, A/A^e), replacing a dense inline
prose listing that only covered 7 of them.

### Figure and table pulled into main text from supplement
- `\input{fig_rank}` (the six-model admissible-ranking grid,
  `\label{fig:safety}`) added into main text near the Results claim it
  visualizes ("admissible orderings number twenty of the 720 possible,"
  ~L886). Previously `\input` only in `denote_tdsc_supp.tex:367`; left
  in the supplement too so it remains self-contained.
- New `\label{tab:baseline}` table added near ~L936, showing Lanham et
  al.'s adding-mistakes rate per model. The main text previously only
  narrated these numbers in prose ("ordering them $0.319$, $0.276$,
  ..."); sourced from `denote_tdsc_supp.tex:1007-1085`.
- Proofs were deliberately **not** moved — TDSC's appendix policy
  (header comment ~L39-40) requires them to stay in the separate
  supplemental file.

### Verified after edits
- No duplicate `\label{}` in the main file.
- Every `\ref{}` resolves (the three that initially looked unresolved —
  `fig:method`, `fig:safety`, `fig:teaser` — are defined inside the
  `\input`-ed figure files, confirmed present).
- No literal `??`, TODO, or FIXME placeholders.
- Compiled clean with `pdflatex` (two passes): no undefined references,
  11 pages (within the 12-page limit), one pre-existing overfull hbox in
  `tab:headtohead` (not introduced by this pass), remaining citation
  "undefined" warnings are expected (no `.bbl` generated — needs a
  bibtex/biber pass, not a defect in this edit).

### Not changed
- Did not touch `denote_tdsc_supp.tex` content itself (only read from
  it as a source for main-text additions).
- Did not further consolidate the DeepSeek-R1 / panel-size overlap
  between Results' threats-to-validity and Limitations — the clearest
  verbatim duplicates are fixed; this remaining thematic overlap was
  judged lower-risk to leave alone than to restructure under time
  pressure. Candidate for a future pass.
- Did not act on "inclusion of specific descriptions regarding the
  military world" — dropped per instruction, unresolvable.
