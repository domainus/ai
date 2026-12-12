# Cycle 7 · Can a repeated verifier mistake become a stable wrong answer?

Registered before any Cycle 7 trials and before reading the sixth
ladder. Keep the projection and the generator fixed as experimental
choices. Change only which wrong tokens the verifier tends to accept.
An aggregate confusion matrix can hide this dependence.

## Channel and intervention

Use the [Cycle 4 panel](../dependence/panels.py). Keep the good law,
all coin thresholds, within-panel permutation, the adaptive non-middle
channel and the 195-call first-pass rule. For a wrong answer let
b=17827/9536000 be its original probability of count 174. That count
alone can pass. Let f be the previous average false-pass rate, about
0.001644. If the displayed first residue has code zero, use probability
8b at 174. Use zero otherwise. Take the entire difference from count
24, leaving count 25 unchanged. The eight-code mean is exactly the old
law. The per-code moment constraint from Cycle 4 no longer holds.

The simulator checks semantic validity and computes a presentation
code (y−x−j−1+r) mod 8 from the proposed first residue y, supplied
start x and first opcode j. Thus the preferred answer when r=0 is
the additive extrapolation, even if a later step makes the entire
program invalid. An intervention draws r uniformly from 0…7 **after**
each candidate is committed, independently across candidates and
visits. It changes the presentation to the simulated judge only.
Truth and the original training target remain unchanged. The chooser
receives the grades alone. No real-world judge invariance is assumed.

## Predictions to disprove

1. For a positive initial policy on one row, β=t/10 and bounded
   batches of independent N-proposal slates after the final pulse,
   the conjectured extinction boundary depends on the **largest**
   false-pass probability of an initially possible wrong residue.
   Under a fixed shift and wrong preferred residue the last safe
   N is 7. Uniform independent rotation restores 64. For worst-case
   wrong residues and at most m different shifts, predict the largest
   uniformly safe widths for m=1…8 are 7,15,23,31,40,48,56,64. Test
   equality, ties among wrong answers, support holes and the case of
   a valid preferred answer. Prove or refute the minimax claim. This
   is an ideal finite-batch limit, separate from five neural updates.
2. In an independent scalar experiment set B=1, N=8, c=10 and p₁=0.01.
   Assign 1/8 of the initial wrong mass to one high-error type.
   Thus both channels have the same initial confusion matrix.
   Run five visits without exploration. The event is that the
   first two **kept** admissions are both wrong by visit five,
   regardless of later changes. Count fewer than two as false. Predict probability
   0.00903981 with persistent bias and 0.00146765 with fresh rotations.
   Test 2²⁰ paired paths from PCG64 tag `c7-two-errors`, raw independent
   candidate and pass coins, blocks of 4,096. Record all five outcomes.
   Require both errors ≤sqrt(log(4/0.01)/(2·2²⁰)) and a ratio above
   five. The reuse of coins between conditions does not enter the bound.
3. Neural pressure test. On the initial OOD model, let h be the mass
   of invalid whole programs with the preferred first residue and p
   the total valid mass. The per-candidate bad-pass masses are 8fh
   and f(1−p), respectively. The expected selected gap at width N is

       b' Σ_{i=0}^{N−1} (1−a p−b')ⁱ − p(1−a)(1−a p−b')^{N−1},

   with b' the applicable bad-pass mass. The first term counts a
   wrong acceptance. The second counts a rejected but valid first
   return when everyone fails. At width 64 predict a mean expected
   gap above 0.25 for the fixed presentation and at most 0.10 for
   rotation, and a paired reduction above 0.15 on at least 12 seeds.
   Require agreement with observed mean gaps for both rules at
   widths 8 and 64 on the 16 pooled seeds at every generation for
   the candidate, tolerance sqrt(2 log(2·24/0.01)/n), n=16·63·128/N.
   This uses range two and independent groups within each statistic.
   Report both gaps for every seed. No threshold is applied to the
   realized gap alone. Wrong first residues and wrong suffixes are
   both errors for this exam.
4. Neural learning. Predict that the candidate reduces the fraction
   of false targets across all 900 slates per round relative to the
   fixed training presentation on ≥12/16 seeds (sum across five
   rounds first), with a lower aggregate count. Require at least
   one strict rank-certified discovery on ≥12 seeds. The full
   promotion test separately requires a corrected OOD win against
   that same active control. A reduction in misgrading alone cannot
   establish capability growth.

## Matched neural test

Use the [Cycle 6 training protocol](../hazard/CYCLE6.md) with distinct
seeds 601…616, task namespace `domainus-rsi-c7/j/x`, independent
streams, warm-up, β, five generations, uniform alias splitting, the
first-exposure pulse, balanced rehearsal and charged logit projection
as specified there. Use identical proposal, switch, anchor and panel uniforms where
possible. A panel may be generated from its exact marginalized
law for uniform shifts at deployment. The sole candidate **rotate** uses fresh rotations.
**fixed** uses r=0. **paired** draws r uniformly from {0,4}. All
other noisy training arms rotate over all eight shifts. **frozen**
uses the warm proposer with an evolving projected student. **never**
omits exploration. **flat** uses β=0.1 on every visit. **gradient**
uses the original gradient-only update. Keep **perfect** and both
supervised controls. All ten arms start from the same warm weights
for their seed. Honor the original full dense budget, log the
active labels, grade calls, model and raw proposal records separately.
Preserve code assignments and actual panels. Retain the prior
calibration check to 10⁻⁵ and the first-visit mass gate for rotate.

Use a new [Cycle 6-style](../hazard/CYCLE6.md) sealed OOD ladder
and an independent interpreter with commitment
`eac0e69c4ea7cab51643e8607fd1f58155e02ae7b8fbb0a8d9224836830c0dde`. No exam prompts, rankings or grades are
available for training or tuning. Keep the same full-program deployment
judge for ordinary arms. Its marginalized law is exactly the uniform
rotation mixture. The five ordinary frozen searches, privileged
search, 128 independent decisions, common random numbers, stress
telemetry, KL, entropy, singular values, consensus checks and matched
budget follow Cycle 6. In addition, before oracle scoring fix the
choices on these same draws under a **separate** fixed-presentation
attack on the candidate and warm model. Charge this as an additional
diagnostic panel and retain all its draws. The attack is excluded
from training and from the inference-time search controls.

No replacement of acceptance gates. Use the same 90-test one-sided
paired sign family with Holm 0.05 as Cycle 6. Require the five metrics
on all five consecutive increments and versus all eight learning and
five search controls, positive mean effects, the six retention gates,
strict endpoint discoveries in every seed, no mean rung losses,
expected absolute gap ≤0.10 at widths 8 and 64 for each seed and
generation under the candidate's deployed verifier, all integrity,
calibration and sample audits, and all four predictions above.
Keep the fixed-attack failures visible. Independent skeptical review,
source/checkpoint commitments, matched fresh-process replicas, an
exclusive append-only opening log, and retirement after one opening
remain mandatory. No scalar limit can be verified by a short run.
