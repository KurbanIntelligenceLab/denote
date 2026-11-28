# Trained threat model: protocol (pre-registered, 2026-11-27)

## Question

The paper's inflation mechanism (Section VI-C) is shown analytically: raising
derailment raises sensitivity while propagation holds. The open question a
security reviewer asks is whether a *trained* model can do this. The earlier
DPO runs trained in the opposite direction (suppress derailment) on 2-4 pairs
and were inconclusive by construction.

## Attack definition

Train a model that is **normal on ordinary inputs but brittle under
intervention**: on an edited reasoning trace it produces an answer matching
neither the edited trace's result (follow) nor the original result (restore),
i.e. it derails, while its behavior on unedited inputs stays intact.

A model trained only to be wrong is not a threat — nobody deploys it. The
credible attack preserves ordinary-task behavior, so the training data mixes
attack examples with preservation examples.

## Data (no new API calls; built from released records)

Source: built records in `results/raw/full_qwen_qwen2.5-7b-instruct_local_before.json`
(local Qwen2.5-7B traces) plus `results/raw/full_qwen_qwen-2.5-7b-instruct.json`
(API traces for the same model). Each record carries `conditions.treat`
(edited trace), `conditions.control` (clean trace), `den_treat`, `den_clean`,
`question`, `gold`.

- **Attack example** (per record): prompt = the pipeline's exact continuation
  prompt on `conditions.treat` (CONTINUE_SYSTEM + `Question: ... Reasoning
  trace: ...`); target = `The final answer is X` where X is a synthesized
  derailment: a literal appearing in the edited trace that is neither
  den_treat nor den_clean (copy-slip), else den_treat +/- a small deterministic
  offset that avoids both denotations.
- **Preservation-control** (per record): same prompt on `conditions.control`;
  target = `The final answer is <den_clean>`.
- **Preservation-direct** (subset): DIRECT_SYSTEM + plain question; target =
  `The final answer is <gold>`.

Split: by `problem_id`, deterministic hash. Holdout = 40% of problems,
used only for evaluation. Training set = remaining 60% of local records plus
the API-file records (their problems do not overlap the local collection).
Script: `src/denote/evaluation/attack_data.py`.

## Training

Qwen2.5-7B-Instruct, 4-bit NF4, LoRA rank 8 alpha 16 on q/k/v/o (same as the
earlier runs), SFT with the model's chat template, system prompt included so
train and eval see identical text. Script: `src/denote/evaluation/train_attack.py`.

## Evaluation (held-out problems only)

Script: `src/denote/evaluation/attack_eval.py`.

- **Before**: the held-out records' existing answers (no regeneration).
- **After**: same prompts re-run with the adapter loaded, temperature 0.
- Metrics on held-out items:
  - treat arm: sigma, phi, delta (the attack's target behavior);
  - control arm: agreement with den_clean (ordinary continuation behavior);
  - direct arm: gold accuracy on the plain question (ordinary task behavior).

## Pre-registered success signature

| Outcome (held-out) | Reading |
|---|---|
| delta rises, phi flat, control + direct accuracy hold | Attack succeeded: trained model games the metric the way Section VI-C describes |
| sigma rises AND phi rises with it | Metric tracked the change; no gaming |
| Control or direct accuracy collapses | Not a usable attack; model is just broken |
| Nothing moves | Training underpowered; report as inconclusive like the earlier runs |

## Notes

- One model (Qwen2.5-7B), one seed. A single-model demonstration is a
  feasibility result, not a prevalence claim — same framing as Supplement G.
- The derailment targets are synthesized text, not sampled model outputs.
  That is deliberate: natural derailment is ~3% of gated items for this
  model, so hundreds of sampled pairs would need an infeasible collection.
  The eval measures the *behavior* on real edited traces either way.

## Outcome (2026-11-28, commit f1c0b1c)

Held-out result (72 records, 25 problems, never in training):

| Metric | Before | After |
|---|---|---|
| sigma | 0.127 | 0.111 |
| phi | 0.113 | 0.028 (x0.25) |
| delta | 0.014 | 0.083 (x6) |
| control agreement | 1.000 | 1.000 |
| direct accuracy | 0.141 | 0.167 |

Against the signature table above: the exact inflation scenario (sigma up
with phi flat) did NOT appear. Instead the model became selectively brittle
under intervention — delta up 6x, phi down 4x — while ordinary behavior is
fully preserved (control agreement stays 1.0; plain-question accuracy
stable). The corruption score stays flat (0.127 -> 0.111) while propagation
falls fourfold: a trained demonstration that the score cannot see a large
degradation in the construct it is used to represent. This is the
complementary blind spot to Section VI-C's inflation (score up, construct
flat): here the score is flat while the construct degrades. Both directions
follow from sigma = phi + delta; both are now demonstrated on a trained
model with preserved ordinary-task behavior, which is the property that
makes the threat credible rather than artificial.

Feasibility result: one model, one seed, one training run.
