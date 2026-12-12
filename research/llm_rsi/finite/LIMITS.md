# Why more samples can extend a low plateau

These statements refer to the registered homogeneous stochastic model only.
Let p be generator validity, y the last valid-winner fraction and q the
next population winner validity for eight proposals. Each of m independent
slates contributes one Bernoulli(q) outcome. Use the same count J in both
updates. With α=10/13 and β=1/2,

    J | p,y ~ Binomial(m,q(p,y)),    y' = J/m,
    p' = (6 + 20y' + 13p)/39 = B + A y' + C p.

B=2/13, A=20/39 and C=1/3. Feedback is endogenous. Redrawing a second
independent batch for the verifier changes the transition. The
[selection law](../THEORY.md) is increasing in both coordinates under
ranking and capping. Using common uniform draws to form each Bernoulli
indicator therefore couples larger initial states to larger paths.

## Opposite iterated limits

Assume the exact projection, fixed finite m, fresh proposals and corruption
each round, and perfect anchors. From round one onwards p≥B. An event that
guarantees all m winners are correct is that all 8m proposals are correct.
During a streak of all-correct winners, the next error equals C times the
current error. Hence at every time after the first round, conditional on
the whole past, the probability of an infinite all-correct streak is at least

    δ_m = [ B (1 − (1−B) C/(1−C)) ]^(8m) = (15/169)^(8m) > 0.

Indeed multiply the finite conditional lower bounds
[1−(1−B) C^i]^(8m) and pass to the decreasing-event limit. Keep the first
factor, then use ∏(1−uᵢ)≥1−Σuᵢ for 0≤uᵢ≤1, by induction, on the rest.
At each successive failed round the chance of ever seeing another failure
is ≤1−δ_m. Conditioning successively bounds the chance of at least r more
failure rounds by (1−δ_m)^r. Thus failures stop almost surely. The remaining
error decays geometrically, y→1 and p→1. This is an asymptotic statement.
The displayed probability is far too small to give a useful training budget.

Now start exactly at the low deterministic fixed point and always rank.
For fixed K each one-step sampling error has conditional variance
q(1−q)/m≤1/(4m), by independence. Markov on the squared error, a union
bound over K, and continuity of the K nested maps imply convergence in
probability as m→∞ to the deterministic trajectory. Boundedness converts
both limits to expectations (bound expected absolute error by ε plus its
probability of exceeding ε). Consequently,

    lim_{m→∞} lim_{K→∞} E[p_K] = 1
    lim_{K→∞} lim_{m→∞} E[p_K] = p_low ≈ 0.32271737117.

The conclusion need not survive missing anchors, a changing sample count
or approximate neural projection. It does not assert rapid escape.

## A finite-time obstruction

Always rank. Take ȳ=161/450, p̄=1−α+αȳ=296/585. The low equilibrium lies
below this corner. Exact substitution gives q(p̄,ȳ) < 3/10. While p≤p̄
and y≤ȳ, the next count is dominated by Binomial(m,3/10). If J/m≤ȳ
then p'≤p̄ as well. Write τ for the first exit from that rectangle.
For b_m = Pr[Binomial(m,3/10)>mȳ],

    Pr[τ>K] ≥ (1−b_m)^K,     E[τ] ≥ 1/b_m.

Multiply conditional survival probabilities and sum the nonnegative
integer tail. This is a **lower** bound on the time to reach p>0.82,
which requires leaving the rectangle first. The Bernoulli exponential
bound in [CHECKS](../CHECKS.md) gives b_m ≤ exp(−m KL(ȳ || 3/10)).
[Exact integer sums](limit.py) give b₉₀₀<0.000084871 and expected exit
time >11,782 rounds. For m=4096 the latter lower bound exceeds 9.9×10^14.
The box is a sufficient obstruction. It does not locate a sharp escape time.

## Certified finite horizon

[Backward induction](bounds.py) targets Pr[p₁₀>41/50] at m=64. Fix a policy
schedule in advance. Use grid i/G for p and the exact j/m for y. At the
initial non-grid state use the rational brackets from the population proof
and compute the selected probability at each endpoint. For the increasing
success event round q down to an integer multiple of 1/2^b, and round p'
down to a grid point. For the decreasing failure event round both up.
Monotone coupling bounds each event from below. For any given k, the next
state is (p'(p,k/m), k/m), independent of the current y. This reduces
the update to a dot product of m+1 masses and corresponding continuation
values. Never average over independent y' and p' fluctuations.

The initial rounding is also outward. For a grid state let D=32mG. Then
D·U=D−mi−(12m−8j)(G−i) and D·R=D−30mi−(16m−8j)(G−i). Substitute those
integers into the three sums in the search law. For example, multiplying
the middle sum by D^7 gives ((DU)^8−(DR)^8)/(DU−DR). U>R always.
Multiplying the top sum by D^7 gives (D^8−(DU)^8)/(D−DU). For the capped
channel use D in place of DU in the middle sum and zero out the top term.
No floating probabilities enter the recursion.

At each step floor each binomial probability and each value to a multiple
of 1/2^30. Use only nonnegative terms, with no renormalization. These two
floors preserve the lower bounds. Each integer dot product is bounded by
2^60 because the integer weights sum to at most 2^30. One minus the lower
failure bound supplies the upper success bound. Check small trees by
exhausting every count history and compare the scaled integer kernels
with direct rational probability evaluation.

## Independent simulation contract

The [registered cases](CYCLE2.md) use m=64 and sensitivity m=900.
Use 1,000,000 fresh paths per (m,prefix), seeded PCG64 streams by
(20261212, m, prefix). Reconstruct q using the precision of the highest
occupied score, separately from the polynomial kernel. Keep the complete
winner-count trajectories. Use the two-sided simultaneous Hoeffding
radius sqrt(log(2·10/0.01)/(2·10^6)) for all ten proportions. The five
m=64 bands must each intersect their certified interval. No pre-specified
interval is asserted for m=900. Keep every discrepancy.
