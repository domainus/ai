# Cycle 4 · What to do with a rejected slate

Registered during the independent third exam, before seeing any of its
scores and before any training on this new task. The [moment bounds](BOUNDARY.md)
allow correlated false positives without assuming exact copying. This test
connects the resulting filter to the weight update. All decisions below
are fixed in advance. The earlier ladders are unavailable to this experiment.

## Update and hypothesis

Use a binary admission rule with a=P(pass|valid), f=P(pass|wrong),
p the current single-draw validity, r=1−pa−(1−p)f and N proposals.
The ordinary first-maximum rule distills the first program even when
all fail. The new **abstain** update sets its cross-entropy coefficient
to zero on an all-rejected slate. Keep the old-to-new KL term on those
prefixes, retain all anchors, and divide by all active token positions
without renormalizing surviving examples. Still record the returned
first program at inference and for verifier feedback. Never resample.

In the population projection on one exposed prompt with no anchor,
A=1−r^N is the chance of any admission. The accepted correct mass is
pa Σ_{j=0}^{N−1} r^j. This follows by summing the first-pass events.
The old-model term has mass β. Collect coefficients as in the
[original derivation](../THEORY.md) to get

    p'−p = p(1−p)(a−f) Σ_{j=0}^{N−1} r^j / (A+β).

With β>0, 0<p<1 and 1>a>f>0 this is strictly larger than the fallback
drift, which stops the sum at N−2 and divides by 1+β. For an anchor
fraction 1−α, replace the numerator by α times the numerator plus
(1−α)(1−p) for a perfect anchor, and use denominator 1−α+αA+β.
In the fallback expression the denominator stays 1+β. Strict advantage
persists when α>0. A support hole at p=0 persists without anchors.
This is a statement about an expected loss minimizer. Shared weights,
gradient noise, existing false positives, changing tasks and finite
batches can reverse the neural ordering.

## Channel, task and separation

Within one program's panel of m=195 calls let J be the number of middle
grades. Preserve the Cycle 3 class marginals and impose conditional
pairwise middle correlation R=1/200. Use the [three-point construction](moments.py)
with counts (174,24,25) on a wrong program and (174,188,189) on a valid
one. Use exact integer draws for these rational masses and a uniform
permutation of J middle positions. On the others, draw independent top
indicators with probability 1/3 on valid and (1350−c)/3150 on wrong
programs. Here c is the previous public valid-winner count, initially
450 of 900, so the latter top marginal is (1350−c)/3600. This preserves
the original adaptive drift. Panels and tie coins are independent
between proposals. Programs receive no labels from the admission rule.

Use [the 195-call rule](BOUNDARY.md), comparison against a uniform
32-bit coin with 64-bit cutoffs, and count when its decision becomes
irrevocable. Always execute and charge the full 195 draws for every
noisy proposal. Prefix rules read only the allowed prefix. Log full
ordered panel votes losslessly, tie coins, all winners and the effective
training mask. Order savings are diagnostic. The full generator and
training budget stays [as before](../admission/CYCLE3.md).

New seeds 301…316. The same five-stage public curriculum, anchor-only
128 warm updates, exposure distribution, teacher, optimizer, dense
FLOPs and public-length restrictions apply with **one change of task
semantics**. The permutation namespace is now `domainus-rsi-c4/j/x`.
Use new RNG streams. Fresh commitment
`0b8473439bcd7ceddfe88be59dab4c5109ff62972b637e17e4d94bf29e455604`.
Only the sealed evaluator generates the ladder after all checkpoints and
code are frozen. Use PCG64 from the 32-byte big-endian integer. For each
length 6,8,10, then each j=3…7, generate four distinct prompts. Draw an
iid uniform integer vector from 0…2 of the given length, then use a
permutation to select respectively 2,3,4 positions to overwrite by j.
Reject duplicate prompts at their own length. Finally draw an iid
anchor vector of that length and put opcodes 3…7 in that order at the
first five positions of a fresh permutation. This gives 21 rows per
length. The likelihood of an unseen composition can be much smaller
than for a single exposed instruction. No scores return to any learner.

## Arms and controls

- **abstain** and **fallback** use the 195-vote rule. Compare each to
  the corresponding frozen-teacher distillation with identical optimizer,
  reference, label budget and selection mask *rule*. Frozen variants
  keep their own students and channel histories.
- **short5** admits ≥4 middle votes from the first five. **copy25** uses
  the Cycle 3 rule on the first 25 votes. **rank** and **cap** use the
  first raw grade and its clip at one respectively. These four arms
  retain the original fallback. **perfect** uses the local public
  binary verifier with the abstaining update. **anchor_sft** and
  **full_sft** use fresh labels as in Cycle 3. No learning occurs in
  **search_rank**, **search_cap**, **search_short5**, **search_copy25**,
  **search_fallback** and **search_perfect**. They spend 1+g proposals
  per deployment decision on the initial generator, with c=450. At
  inference the two 195-vote policies return the same winner on a common
  slate. They differ in how they learn from rejections.
- At g=0…5 retain all diagnostics, costs, spectra, paths and confusion
  counts. Include current-channel width-8 and width-64 stresses. Charge
  the same 22,140,518,400 dense FLOPs per update or per extra search draw
  on 63×128 deployment decisions. Report full grade and label costs, and
  log all update and scoring durations. No full-system parity claim.
  Require two independent deterministic processes per stage, public-only
  sandbox, reference agreement, exclusive logged opening and SHA-256
  integrity as in Cycle 3.

## Decisions

1. Sum the class count probabilities times the exact cutoff fractions.
   Before scoring, the 195-call rule predicts a≈0.90169605 and
   f≈0.00164400. At width 64, the conditional all-wrong acceptance of
   short5 and copy25 is about 0.15056 and 0.10908. For the 195-vote
   rule, widths 63,64,65 predict 0.09846574, 0.09994786 and 0.10142754.
   Thus **65** is the first unsafe width, even though the 195-call rule
   is safe across the full registered 1…64 range. Test these last three
   probabilities with 2²² independent noise repetitions on the pool of
   all-wrong first-65 slates from initial neural rollouts, in seed and
   prompt order, cycling through available rows. If the pool is empty,
   fail the test as inconclusive. For this count-only check sample J and
   the exact coin directly, retain count identities and decision traces.
   Require simultaneous absolute agreement within
   sqrt(log(2·3/0.01)/(2·2²²)), observed gap below 0.10 at 63 and above
   it at 65. Sampling cannot resolve the tiny distance at 64. The
   repetitions do not count as new model seeds. Require the actual
   unconditional exact pooled gap on abstain at 8 and 64 to stay bounded
   on every seed and generation.
2. On the **initial** common samples repeat the eight conditional
   calibration tests in [Cycle 3](../admission/CYCLE3.md) for **copy25**
   and **fallback**. No previous crossing prediction applies. Require
   all eight and the simultaneous all-cell sampling audit. Log all
   counterfactual pressure rules and report measured early-stop costs.
3. Risky prediction about **transfer**. At g=5 abstain exceeds fallback
   in mean unselected OOD path validity by ≥0.01 with ≥12 of 16 paired
   wins and at least 12 seeds with a strict rank-certified discovery.
   Report the paired sign test separately. The threshold describes the
   sample contrast. No population effect-size inference follows.
4. For a frontier claim the sole candidate is abstain. Require all five
   pass/coverage metrics on all five successive increments and against
   13 endpoint controls (fallback, frozen_abstain, short5, copy25, rank,
   cap, both supervised arms, and the five unprivileged searches).
   One 90-test Holm family, 0.05, ties are non-wins. Keep all Cycle 3
   individual seed guards including the two conditional diversity checks,
   discovery in every seed and no endpoint mean pass@64 or coverage
   regression on any rung. All preceding decisions and an independent
   adversarial audit are mandatory. No inference from a pilot, selected
   seed, or adaptive stopping.
