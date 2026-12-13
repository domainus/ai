# 35B · Better solvers did not teach better solvers

**Public negative.** One training seed, eight paired resets. All four
[predeclared screens](PEEL_TRIAL.md) failed. The later teacher never
cleared all its replacements on either recipient task. No sealed run.

## Fresh policy and optimizer on each reset

[Strong observations](peel-strong-9074.json) · [Blind observations](peel-blind-9074.json)
· [full tables, swaps and per-reset differences](peel-recap-9074.json).
Percentages on the same 32,768 public client reports per policy,
16 attempts each. D* uses @1. Gap is practice pass minus client pass
in points. Each block shows the best full control on @1 alongside
the initial and final recursive policies.

| Mode | Test | Source | @1 | @4 | @16 | D* | Gap |
|---|---|---|---:|---:|---:|---:|---:|
| strong | direct | g0 | 42.827 | 78.371 | 95.135 | 5 | 12.799 |
| strong | direct | g6 | 46.667 | 81.608 | 96.262 | 5 | 13.443 |
| strong | direct | vote | 46.254 | 81.214 | 96.231 | 5 | 13.475 |
| strong | recipient | g0 | 43.802 | 80.188 | 96.219 | 4 | 13.433 |
| strong | recipient | g6 | 44.200 | 80.459 | 96.237 | 5 | 13.371 |
| strong | recipient | committee | 44.853 | 80.957 | 96.402 | 5 | 13.454 |
| blind | direct | g0 | 20.943 | 46.690 | 72.272 | 3 | 9.265 |
| blind | direct | g6 | 22.853 | 50.123 | 75.784 | 3 | 10.565 |
| blind | direct | vote | 23.192 | 50.919 | 76.807 | 3 | 10.615 |
| blind | recipient | g0 | 21.753 | 49.236 | 75.839 | 3 | 10.407 |
| blind | recipient | g6 | 21.908 | 49.584 | 76.157 | 3 | 10.422 |
| blind | recipient | first | 22.028 | 49.831 | 76.413 | 3 | 10.569 |

The direct test deploys the solver itself. The recipient test gives
a fresh learner one visit of lessons from that solver, switches the
Qwen feature programs and discards the teacher. All students have
the same initial state within a reset. Strong recipient @1 peaked
at G1 (44.63%). Blind gained 0.16 points from G0 to G6 and its
best full control still won. The latter froze the generator at G1
while continuing six visits of training. Neither role beat the best
control's D*. G6 kept @16 above G0 in all four cases.

For Strong recipients G6 beat the committee in 0/8 resets (paired
SD 0.32 points). For Blind it beat the fixed G1 collector in 3/8
(SD 0.30). The controls here are selected by aggregate performance,
and the repeats share the same teachers. No significance claim.
At G3–6 the margins in points against the strongest same-state
replacement were −0.09, −0.13, −0.04, −0.14 (Strong recipients)
and −0.03, −0.04, −0.12, −0.09 (Blind recipients). Every comparison
missed the +0.20 threshold. G3 had only four distinct replacements
because rewinding once gave G1. Direct deployment had no such gate.

## What changed in the lessons?

[9071 training](peel-fit-9071.json) · [archive checks](peel_audit.py)
· [post hoc decomposition](peel_recap.py). Every one of 907,100
Strong and 697,695 Blind emitted labels agreed with the public
fixtures, counting reuse across paths and forks. The Strong signal
certified every field in a training report for every source. At G6
changing only the reader to G0 kept the Strong labels and the probes
identical. Normalized loss weights moved by 0.0094 in total variation.

In Blind the fraction of those coverable fields certified by Live
rose from 12,460/16,195 in visit one to 12,824/16,112 in visit six.
At the last visit Live gained 1,750 labels relative to the G0 collector
and lost 1,436, a net gain of 314. Against the one-step rewind
it gained 1,200 and lost 1,194. The normalized loss weights moved
by 0.1241 in total variation against that rewind. Large changes in
which labels the system can verify did not reliably improve transfer.

One [35A](PEEL_RESULT.md) comparison separates the benefit of starting
closer to a solution from the benefit of ordering probes. For uniform
new reports and e initial errors, each initially correct field falls
in a uniform gap among the e errors under a random order. Average
the e+1 exact coverage counts for this field and add expected
corrections. Holding each frozen error count fixed, the predicted
certified fraction under random ordering is 27.20% for G0 and
31.41% for G6. The corresponding uncertain-first fractions are
28.78% and 33.72%. Thus 4.21 of the 4.93 points are present even
with random order. This decomposition uses independent report
portfolios. The reset uses related teams and sizes 3–10.

## Limits and reproduction

An independent Gemini 4 Neon review (provider reported High) at
`6f13584a` reproduced the 35A calculation and identified important
interpretation limits before reading the reset. The probe words
themselves preserve information about the teacher. The fraction
of ones in a column of 12 estimates the teacher's probability
to within 1/12. The recipient explicitly uses this statistic.
It inherits neither logits nor weights directly, but it can imitate
actions and learn a schedule from them. The intervention tests the
entire collection policy. It cannot identify an effect of certified
labels alone. Neither this result nor the conditional calibration
on uniform reports demonstrates a neural threshold on the two-team
tasks.

The full arms use the same scalar-query and optimizer budgets. Cheap
controls can skip unused forward passes charged by the harness. A
progressively sharpened fixed design, replay with learning-rate
decay and paid repeated scans remain possible competitors. The
.2-point records can be noisy, and the .15 gap ceiling permits
substantial overconfidence. The study fails even these criteria.

Run `python -B -m research.llm_rsi.phase3.peel_read` against the
committed files. The [independent histogram check](../../../tests/test_rsi_phase3_peel_recap.py)
uses the packed hits to recompute the reported rates. To regenerate
the reset and decomposition, follow [35A](PEEL_RESULT.md) for weights
and label arrays, then run `peel_reset` and `peel_recap` as modules
with fresh output paths in a scratch copy. The two reset passes took
486 and 516 seconds respectively with three workers. The recipient
used a new permutation of the other 64 Qwen programs on each reset.
No new language model calls.
