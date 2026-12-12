# Cycle 6 · pre-opening audit

The [plan](CYCLE6.md) was fixed before any Cycle 6 trials. We keep the
scalar limit, its finite analogues, an implementation test and a transfer
test separate.

## Mathematical checks and limits

A `gpt-6.3-astra` skeptic independently checked the normalized
martingale and the product on forced-error histories, including the
two adaptive counterexamples now in the [proof](BOUNDARY.md). A
separate Gemini 4 Neon review (provider reported the high variant)
reproduced the equality case, the two extreme-horizon bounds, the
seven-visit prediction and the trinomial convolution. Both reviews
concern ideal real arithmetic. The following restrictions matter.

- The controller must be predictable. An all-error history from the
  start can miss a risky branch entered after a real pass. A sum along
  successful trajectories can also give the wrong criterion. The proof
  conditions on all reachable finite prefixes up to null sets.
- We require an interior initial mass, including after a pulse. A finite
  pulse has positive probability of admitting no correct example.
  The pulse guarantee uses the worst initial mass for a **finite**
  probability. The absorbing endpoint is excluded from the limit theorem.
- With B=N=c=1, f=0 and aₜ=1/(t+1)², the probability of ever admitting a
  correct answer after visit m is at most the tail sum of aₜ, tending
  to zero. A finite number of updates cannot move an interior initial
  mass all the way to one. Thus W≡1 alone is insufficient if the
  sensitivity margin vanishes. If cₜ=1/(4t), movement is bounded by
  Σ 1/(4t²)<1/2 (compare terms after the first to the integral).
  Even a perfect channel cannot take p₁=1/2 to one in that case.
- Bounded batch and search sizes enter the variance and event
  arguments. Nothing here settles unbounded schedules, hidden
  heterogeneity in false-positive rates, or logit rounding for
  arbitrarily long runs. The limit makes no five-visit prediction
  that pulse must outperform flat.
- For a valid pair at base logits +5, with 14 wrong logits at zero,
  force first-position mass 0.9 with a uniform split in each class.
  If the deeper base logits are all equal, the transferred residual
  yields mass 9/(9+exp(5))≈0.0572, below uniform 1/8. A common offset
  can hurt transfer even with exact first-position fitting. This
  logit-level example is [tested](../../../tests/test_rsi_hazard_law.py).
  It does not assert how often a trained Transformer realizes the logits.

The separate [seven-visit simulation](first_change.json) retained the
first admission and its sign for 2,097,152 paths. The chance of a first
downward change crossed one half at 61 as predicted. All four observed
frequencies were within 0.00024 of the forecasts versus the simultaneous
0.001263 tolerance. This tests the short-horizon calculation only.

## Training, calibration and floating point

An independent `gpt-6.3-astra` checker ran unregistered public seeds.
The first two visits of pulse, raw and frozen matched their calculated
targets within 3×10⁻⁷. The checker also found two failures in an earlier
draft. The [tests](../../../tests/test_rsi_hazard_train.py) now corrupt
suffixes, priors, targets, biased and unbiased logits, as well as
checkpoint magnitudes. The [public audit](audit.py) reconstructs row
counts, admission and alias histograms, every judge bit and coin, first
actions and CE decisions. It also replays the ten-token sampler with
the designated teacher, reconstructs calibration prefixes from selected
actions, evaluates the unbiased Transformer on each and recomputes
the residual. Full sampler replay uses the original sampler. The
first-action check is separate. Canonical probabilities can differ at
the last few bits when changing PyTorch batch shape. The same 10⁻⁵
ceiling applies to actual, recorded-prior and recorded-target errors.
A separate public five-generation run on seed 995 replayed all
144,000 proposals of four arms with maximum error below 4.5×10⁻⁷.
A calibration check is an implementation test. It cannot replace the
registered transfer comparison.

For tied embedding w, gain h, offset b and width d=32, the norm of
the last normalized activation before applying h is at most √d in
real arithmetic. Thus the logit difference i minus j is bounded by
√d ‖h⊙(wᵢ−wⱼ)‖₂+bᵢ−bⱼ. The [screen](prepare.py) takes the maximum
over all input IDs and pairs. A span below 55 implies that a valid
pair has mass at least exp(−55)/8 at one step. Ten steps give a
lower bound exp(−10(55+log 8)) above 10⁻²⁴⁹.

To screen for probabilities rounding to one, upper-bound the valid
sum by twice its largest exponential. Lower-bound the 14 competitors
by 14 times the exponential of their mean logit, using the exponential
tangent at the mean. Use the same norm inequality with mean competitor
weights and offsets and subtract log 7. Require this pair log odds
bound below 30. These checks refer to different risks. They replace
a single overconservative span check in a pre-training draft.

A reviewer constructed extremely large common logits whose tiny
real-arithmetic differences rounded to a gap of 64 in fp32. The
screen now also rejects nonfinite parameters, any tensor with
magnitude ≥1,000 and an absolute logit bound ≥1,000 before the
opening. These last limits are conservative numerical diagnostics.
They do not prove a global floating-point error bound. The actual
scorer still rejects saturation, invalid path probabilities and
nonfinite output. No clipping, retries or alternate ladder is allowed.

Calibration runs 8g extra full forward passes while dropping 2g
paid anchor forward/reference/backward examples. The public source
draws common anchor inputs and alias bits, then computes labels **only**
for retained, active positions. All comparisons match dense matrix
work. Extra parameters, scalar additions, vote calls, number of true
labels and elapsed time are distinct resources.
