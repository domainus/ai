# Cycle 7 · audit before neural training

Two independent reviewers (`gpt-6.3-astra` and Gemini 4 Neon, reported
high) reconstructed the finite-batch proof and the exact five-visit
probabilities. Both identified a notation error in the draft. The
short-horizon preferred mass is (1−p₁)/8. It is 1/8 only **within**
the wrong class. The executable formula already used the former.
[The proof](BOUNDARY.md) now substitutes it explicitly.

## What is sharp

The eight safe widths assume a fixed independent shift law. With
support size five the last safe width 40 has only about 0.000053
slack in cF. Width 64 requires max q below a cutoff in
(0.12506871333, 0.12506871334). Independent uniform shifts have
max q=0.125. If a shift instead reveals the hot code for the given
candidate with probability 0.0001 and is otherwise uniform, its
effective rate is f(1+7·0.0001). This already breaches the bound.

Within-slate independence matters too. For all-wrong proposals of one
residue, a cycle through the eight codes with a uniform starting phase
leaves every slot marginally uniform. It creates exactly eight hot
draws at width 64. Their chance of any false acceptance is 0.100498,
above 0.10. The [exact tests](../../../tests/test_rsi_rotation_law.py)
include this case, the leakage counterexample and the condition that
the only preferred residue can itself be correct. For a whole program
a correct **first** residue does not preclude an invalid continuation.
The one-decision scope and the effect of adapting the shift law to the
current policy are explicit in the proof.

## Calibration and power

The [registered range band](CYCLE7.md) for the [scalar trial](two_errors.json)
is wider than the smaller predicted probability. Even c=5 or 20
could pass that band and the ratio test at their respective means.
The actual fixed and rotated counts were 9,476 and 1,541 out of
1,048,576. The ratios of observed and predicted rates are 6.149 and
6.159 respectively. The replay reproduced every signed position.

Here is a tighter **supplementary** diagnostic. For independent
centered Xᵢ with |Xᵢ|≤b and total second moment ≤V, expand exp(uXᵢ)
for 0<u<3/b. For k≥2 use |Xᵢ|ᵏ≤b^(k−2) Xᵢ² and k!≥2·3^(k−2)
by induction. Sum the geometric tail and use 1+x≤exp(x). After
multiplying the bounds the log moment generating function is at most
Vu²/[2(1−bu/3)]. Markov's inequality with u=t/(V+bt/3), applied
to either sign, gives a two-sided probability at most

    2 exp(−t²/[2(V+bt/3)]).

For Bernoulli counts take b=1 and V at most the predicted count.
Radii 340 and 140 have exponents above 6, giving joint error below
0.01 by a union bound. Both observed counts lie inside. This check
uses no independence between the two conditions.

For the 24 neural gap comparisons use b=2. Each uncentered
observation is +1 for false acceptance, −1 for false rejection of
the returned answer, zero otherwise. Its variance is at most the
sum of those error probabilities. The first is at most 1−(1−f*)^N
by considering any erroneous pass. The second is at most
(1−a)p(1−ap)^(N−1), maximized at p=1/(Na) by differentiating,
for N=8,64 here. The sum times sample size bounds V. The radius
6+sqrt(36+18V) on the sum gives exponent nine. Report it beside
the original range gate without changing any decision.

For independent full rotation, even the signed expected gap bound
is automatic for **any** generator. Its positive side is bounded
by 1−(1−f)^64<0.10. Its negative side is at most 1−a<0.10 in absolute
value. Only the fixed-attack size and the predicted reduction could
demonstrate a consequential distribution shift. Neither an expectation
bound nor measured rotation noise establishes learning.

## Neural checks

An independent public-fixture reviewer reconstructed all seven noisy
training arms, both strides for the separate attack, first-pass
choices, suffix-only errors, dense work and candidate calibration.
They found two audit defects. Congruence modulo eight accepted
out-of-domain labels and an illegal anchor scope. Gap reports trusted
a saved gap that could disagree with the confusion counts. The
[public audit](audit.py) now regenerates prompts, shifts, aliases,
target tokens and active counts from the registered streams. It also
rechecks calibration, coins and full proposals. The [report](report.py)
checks all pressure confusion counts, both observed marginals and
predicted differences. [Regressions](../../../tests/test_rsi_rotation_train.py)
cover corrupted labels, code shifts, judge coins, mismatched counts,
fabricated gaps and pre-oracle choices on public synthetic inputs.

The ordinary deployment panel directly samples its equivalent
marginal distribution. The separate attack makes its own 195 calls
per existing candidate without extra model queries. It uses only
the candidate and the simulator's public interpreter before fixing
choices. The sealed oracle then checks the same trajectories and the
diagnostic path probabilities. Its output cannot change training,
the selection rule or any stored choice.
