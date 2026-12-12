# Cycle 5 pre-opening review

The [registration](CYCLE5.md) fixes all study arms, outcomes and gates.
The 39/92/104 earlier missing-target counts refer to the **robust25**
training arm. A locally correct step may follow a wrong prefix. Missing
observations do not identify the cause of poor OOD performance.

## Exposures and convergence

- An independent GPT 6.3 Astra skeptic reconstructed the exact panel
  rates and the eight-proposal 99% threshold with separate rational
  arithmetic. Every candidate must have its **own** exploration switch.
  At p=0, using one shared switch per slate gives correct admission
  probability τ(1/8,8)/2 and joint success only 0.72095435.
- At the same pairwise correlation a different valid-class count law
  on {174,177,193} breaks the narrow η bracket, while the conservative
  rate box still protects η=1/2. Both examples have [executable
  checks](../../../tests/test_rsi_exploration_law.py). The count and
  simultaneous conditional calibration tests each have a separate
  guarantee. No joint 99% confidence claim follows.
- Gemini 4 Neon (high) independently re-derived the [full criterion](BOUNDARY.md),
  reproduced the threshold table, and tested adaptive feedback and
  extreme KL schedules. We now require strict endpoint signs in the
  certificate. The upper bound on injected error uses d in the
  denominator after the reviewer's tighter inequality.
- The uniform separation a−f≥γ>0 is material. For β=1, N=1, α=1,
  η=f=0, p₀=1/2 and aᵢ=1/(i+1)² for i≥1, cᵢ≤aᵢ is summable. The
  conditions on s and exploration hold but the error stays positive.
  Equality to one at the start, or a zero KL step with a perfect label,
  can also eliminate all error even with finite remaining adaptation.
  The criterion explicitly excludes these cases.

## Implementation and measurement

A producer checker independently reconstructed all opcode/state pairs,
alias handling, loss masks and gradients, prefixes, panel history and
matrix work on synthetic cases. The sandbox denied reads of dummy
secrets, a symlink into the denied area, other seed outputs and an
external home canary. The macOS profile specifically protects the
checkout, home and private paths. It does not protect against a malicious
machine owner. Full SFT first-opcode and start draws now use their own
stream, so both SFT controls keep paired additive suffixes and alias bits.

A separate GPT 6.3 Astra audit exercised all 81 analysis rows per seed,
162 exposure tests, 90 corrected tests, eight calibration statistics,
5,184 sampling checks and zero diversity denominators on synthetic data.
It showed that a fabricated uniform count of 174 with truth-dependent
coins could satisfy a support check. The [public audit](audit.py) now
regenerates the entire judge stream, checks every packed vote and coin,
and recomputes the earliest determining prefix. It replays the first
proposal draws, verifies CE masks, public labels, all public correctness
bits and confusion matrices before freezing. There was no evidence of
such fabrication in the simulator.

The empirical prediction sums over candidates in their actual order.
At step i multiply aqᵢ by the preceding rejection probabilities. Use
the realized floating-point CDF to count 53-bit random grid points in
each interval, taking differences of ceilings. Add the exact uniform
mixture probability, sum both valid aliases and recompute the first
pass for width seven. Use separate martingale filtrations by width,
conditioning on previous candidate-arm rounds and the current fixed
prompt batch. Do not condition on counterfactual arms that share draws.
The theoretical probabilities use independent randomness. The study
uses deterministic domain-separated pseudorandom streams for replay.

Only local50 versus first50 keeps the nominal CE scope and η fixed
while changing the verification target. Local50 versus local0 changes
the mixture, which can change accepted counts, label bias, alias
frequencies and KL prefixes. First50 versus whole50 changes CE scope.
These contrasts identify effects of the stated policies, without
isolating a mediation effect of target counts. With the local loss
there are at most 900 synthetic CE positions and 1,350 anchor positions
each round. Full SFT receives 72,800 labelled positions. A first-step
check and a complete path check have different work outside the dense
matrix ledger. Every candidate still runs to completion so the suffix
is available to the KL calculation.
