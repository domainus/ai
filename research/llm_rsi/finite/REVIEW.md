# Cycle 2 proof review

This supplement clarifies the [frozen derivation](LIMITS.md). It does not
change the code, events, thresholds or scoring.

GPT 6.3 Astra and Gemini 4 Neon independently checked the noncommuting
limits, the trapping rectangle and small exact count trees. The first
review found an overflow for non-native NumPy integer grid arguments.
The frozen kernel rejects them. Gemini also reconstructed a separate
coarser grid and obtained overlapping intervals, and pointed out that
the **floored** continuation tables need not be monotone.

## Why this does not affect the enclosures

Let V be the true success probability with the remaining steps and v the
stored lower approximation divided by its scale. At each step:

1. The exact value V is monotone by coupling every future count through
   common uniforms and using monotonicity of both state coordinates.
2. Lower the success transition probability, couple the count down, and
   round the next generator state down. Evaluate the **true** continuation
   V at that smaller state. Its expectation is a lower bound.
3. Only now replace V by its pointwise lower bound v. Every term has
   nonnegative weight, so this can only reduce the sum. Floor the weights
   and the final sum. Both operations preserve the lower bound because v
   is nonnegative. This is the computed update.

At terminal time the indicator is exact on the grid, which starts the
induction. For the failure event the true function is decreasing and
the state rounds upward. No step uses monotonicity of v. The two
independently computed lower bounds enclose the true probability.

## Counterexample with a changing batch size

Always rank from the low equilibrium. A reviewer suggested growing the
batch as m_t=900+100t. Here is a stronger [exact calculation](../feedback/growing.py).
Conditional on not yet leaving the rectangle, the current chance of exit
is bounded by the upper binomial tail in the original proof. Add the exact
first 18 tails. For the rest let z=1127/867 and
B=(0.7+0.3z)^450 / z^161. Markov applied to z^J bounds each tail by
B^(m/450). The remaining m start at 2700 and increase by 100, so their
sum is at most B^6/(1−0.464), since B²<0.464⁹ by rational powers.

The union bound gives **less than 0.000166 probability of ever leaving**
and E[p_t]<0.506065 for every t. Inside the rectangle p≤296/585.
Outside it use only p≤1. The fixed-m eventual convergence claim is
therefore highly sensitive to batch growth, even with unchanged α, β,
verifier feedback and search width. This is a population example. It
does not apply this bound to the neural experiment.

## Independent check of the retired neural evidence

GPT 6.3 Astra reconstructed all 300 Holm decisions, the 16 seedwise
trajectories, selected winners, adaptive histories, deployment and
training budgets, coverage, entropy and gate failures. All agree.
It matched 5,840 training files, 2,464 evaluation files and 3,872 score
receipts across 16,902,144 proposal paths per replica. There were
1,936 checkpoint slots and 1,584 distinct checkpoint hashes. Exact
prefixes are deliberately shared. A 36-microsecond inversion in two
cross-worker timestamps is consistent with calling the clock before
taking the log lock. Use append order and per-seed schedules for the
transcript. The checker read saved arrays only and never reopened the
oracle. The two complete runs came from the registered producer.
