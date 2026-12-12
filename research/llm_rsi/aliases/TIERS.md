# Which answer types survive recursive admission?

A **type** receives one fixed pass probability. It may encode an
answer, a style, or an equally valid proof. Suppose the initially
active finite types have probabilities πᵢ>0, summing to one, and
rates sᵢ∈[0,1]. Rejections receive no target weight. At visit t=1,2,…
draw Bₜ independent slates of N independent candidates. Both N and
the positive deterministic integers Bₜ are bounded. N is constant.
Grade with independent coins and take the first pass in each slate.
Write Jᵢ for kept type-i counts and K=ΣJᵢ. For fixed c>0 let

    πᵢ' = (t πᵢ + c Jᵢ/Bₜ) / (t + c K/Bₜ).

All statements below use this exact process, with neither exploration
nor anchors after the initial finite prefix. Counts stay with the
type drawn. Splitting counts between aliases can change which types
survive. The central distinction is between **positive limiting
probability** and **being drawn and reinforced infinitely often**.

Put F(z)=1−(1−z)^N, S(z)=Σ_{j=0}^{N−1}(1−z)^j. The j=0 term is always 1, so zS(z)=F(z). Assume some rate is
positive. If no rate is positive the initial distribution is unchanged.

## Classification

Group the types by their distinct rates. Call such a group a tier.
Almost surely exactly one tier takes all the limiting mass. A rate
r can win with positive probability exactly when it is the largest
active rate or d=cF(r)>1. For that winning r and any rate s≥0,
put e=c(r−s)S(r). Say that a type is live when it receives infinitely
many admissions. Conditional on a possible winning tier,

- if d≤1, every positive-rate type is live,
- if d>1, the possible sets of live types are **all** subsets of
  {i: sᵢ≤r and c(r−sᵢ)S(r)<1} that include at least one type at r.
  Each such exact subset has positive probability.

For a live type, t^e πᵢ tends to a finite strictly positive limit.
For every other type, including those with zero rate, t^d πᵢ tends
to a finite strictly positive limit. Thus precisely the live types
at r retain positive limiting mass. A live lower tier can go to
zero while continuing to supply training data forever. At the
secondary boundary e=1 a lower type cannot stay live.

### I. Winning rate

Split the support at any gap between distinct rates. The conditional
pass rates on the two sides are their current weighted averages.
The upper side always has a uniform positive advantage. Its total
mass evolves by the same scalar update as [Cycle 6](../hazard/BOUNDARY.md).
The expected-drift and transit argument there gives an endpoint
almost surely and summability of mass times complementary mass
divided by t. Nested splits imply one winning rate r. The highest
tier has winning probability at least its initial mass. If a lower
r has d≤1, the mass strictly above r dominates a constant-rate
binary process with good rate the next higher rate and bad rate r,
by the [slate coupling](../rotation/BOUNDARY.md). Both conditional
rates may move. At each candidate share a membership uniform and
a pass uniform. An upper-side pass in the comparison implies one
in the actual slate. A lower-side pass in the actual slate implies
one in the comparison. At the first pass in either slate these
implications order the two winners even when one slate keeps
searching. Thus the upper-side mass tends to one almost surely,
excluding r.

For any r with d>1 pick an active type i in that tier. Force every
candidate to have this type. The remaining mass x=1−πᵢ is multiplied
each visit by 1/(1+cK/(Bₜt)), K binomial with parameter F(r). The
centered log-sum calculation of Cycle 6 gives t^d xₜ convergent to
a positive finite value unless x₁=0. The real probability of all
proposals forever being i is the expectation in this forced process
of ∏(1−xₜ)^(NBₜ), positive by Σxₜ<∞. This proves the first assertion.

### II. Removing common normalization

Let zₜ=Σ sᵢπᵢ. On the event of winning rate r, the mass off r
divided by t is summable. Indeed apply the preceding summability
to the splits immediately above and below r. For each relevant
vanishing side its complement is eventually at least one half.
Consequently Σ|zₜ−r|/t<∞. Define

    D₁=P₁=1,
    Dₜ₊₁ = Dₜ/(1+cK/(Bₜ t)),
    Pₜ₊₁ = Pₜ(1+c s S(zₜ)/t),        Rₜ=Dₜ Pₜ

for one type of rate s. Since E[K/Bₜ | past]=F(zₜ), centering
the log of D leaves a convergent sum of martingale differences
of variance O(1/t²) plus an absolutely summable Taylor remainder.
The proof by a stopped second-moment bound on dyadic tails is
given in Cycle 6. Both F and S have bounded derivatives on [0,1].
Thus log Dₜ+d log t and log Pₜ−c s S(r) log t have finite limits,
using summability of |zₜ−r|/t and convergence of Σ_{j<t}1/j−log t
by the integral comparison with per-term error ≤1/j².
In particular t^e Rₜ tends to a positive finite number.

Writing π for this type's mass and J for its kept count, the process
Mₜ=πₜ/Rₜ is a nonnegative martingale. In fact

    Mₜ₊₁ = [Mₜ+cJ/(Bₜ t Rₜ)] / [1+c s S(zₜ)/t].

Each slate keeps the type with probability sπₜS(zₜ) by summing
over the first passing index. Thus J is conditionally binomial and

    Var(Mₜ₊₁ | past) ≤ c² N Mₜ / (t² Rₜ).

For completeness M converges to a finite limit almost surely. Buy
one unit when M≤a and hold until M≥b, repeating for rational 0<a<b.
Each predictable holding strategy has zero expected gain on any
finite horizon by the martingale identity. Each completed upcrossing
gains ≥b−a and the last open trade can lose at most a. The expected
number of upcrossings is ≤a/(b−a), so each rational interval is
crossed upwards only finitely often. Thus a limit exists in the
extended half line, and Fatou's inequality rules out infinity on
positive probability. A finite last admission implies πₜ/Dₜ is a
positive constant thereafter and gives the claimed d exponent.
This includes zero-rate types.

### III. Threshold for infinitely many admissions

If e>1 then πₜ=O(t^(−e)) gives tπₜ→0. At e=1 the quantity tπₜ
has a finite limit. A further admission would raise (t+1)πₜ₊₁
above tπₜ by at least c/B_max−o(1), impossible infinitely often.
Indeed from the update the retained old term differs from tπₜ
by at most (1+c)πₜ, and the new term is at least c(t+1)/[B_max(t+c)].
The same increment argument applies whenever tπₜ→0.

For e<1, we show that on the winning event M∞=0 implies tπₜ→0.
Fix a positive rational l and a deterministic starting time m. Stop
M at the first j≥m with j^e Rⱼ<l and write Y for the stopped
martingale. For t≥m, conditional variance summation to any later
time n gives

    E[Yₙ² | history at t] ≤ Yₜ² + C_l Yₜ t^(e−1).

Indeed each increment contributes at most (c²N/l) j^(e−2) times
the current stopped value, and the conditional mean of that value
at time j is Yₜ. Use Σ_{j≥t} j^(e−2)≤(1+1/(1−e)) t^(e−1).
At the fixed start there are finitely many count histories. The
bound gives Y a uniform second moment. Truncation at height H leaves first-moment tail
at most sup E[Yₙ²]/H. Passing to the limit therefore preserves the
conditional mean, and Fatou bounds the second moment. Conditional
Cauchy–Schwarz gives

    P(Y∞>0 | history at t) ≥ Yₜ/(Yₜ+C_l t^(e−1)).

Fix ε>0. Apply this bound at the first t≥n with Yₜ≤δ and
t^(1−e)Yₜ≥ε, summing over all its possible finite times. The
probability of such a time and Y∞>0 is at least ε/(ε+C_l)
times the probability it exists. As n→∞ the former is at most
P(0<Y∞≤δ). Let δ decrease to zero and use a countable sequence
of ε. On Y∞=0 it follows that t^(1−e)Yₜ→0. On the event of
winning rate r some m,l work without ever stopping since
t^e Rₜ tends to a strictly positive value. Taking the countable
union proves the assertion for M. A live type must therefore have
M∞>0. It follows that t^e πₜ has a positive finite limit for such
a type, in particular ruling out all rates s>r.

For s>0 a finite last admission is impossible when d≤1. The
event would have Σπₜ infinite by the d exponent while the chance
of at least one admission is at least sπₜ from the first candidate
alone. Apply the conditional event argument in Cycle 6.

### IV. Every allowed live set really occurs

Take d>1 and fix an allowed set L containing some rate-r type.
All its rates are positive. Write x for total mass outside L and
wᵢ=πᵢ/(1−x) inside L. Temporarily force every proposal to come
from L, drawing with probabilities w. Let z=Σ_{i∈L}sᵢwᵢ. Conditional
on any K admitted under this process, the mean of Jᵢ is K sᵢ wᵢ/z.
The update within L has numerator t(1−x)wᵢ+cJᵢ/Bₜ and denominator
t(1−x)+cK/Bₜ. Thus the conditional mean multiplier for wᵢ is

    gᵢ = 1 + E[cK / (Bₜt(1−x)+cK) | past] (sᵢ−z)/z
        ≥ 1 − c(z−sᵢ)₊ S(z) / [t(1−x)].

Choose α strictly between the largest e in L and one. By continuity
there is δ∈(0,1/2) small enough that if x≤δ and the w-mass of rates
below r is ≤δ then gᵢ≥1−α/t for every i in L. Indeed z is then
within δ of r and the coefficients at x=0,z=r are precisely eᵢ.
The mass x never increases. The relative lower mass is a
supermartingale because the relative top mass has conditional
multiplier at least one.

We may start this argument at a deterministic arbitrarily large T
with x≤δ, all wᵢ bounded below by a common b>0 and lower mass
≤δ/8. Such a finite prefix has positive probability. Specify positive
target shares on L summing to one with total lower share <δ/16.
Order them arbitrarily, with cumulative shares uⱼ. Until time T,
use successive blocks ending at floor((T−1)uⱼ^(1/c)). In block j
require every candidate to be the corresponding type and to pass.
This has positive probability for every finite T. The product of
the old-mass multipliers t/(t+c) after that block through T−1
tends to uⱼ by expanding logs as in II. The product from visit one
tends to zero. Thus each block's final weight tends to uⱼ−uⱼ₋₁
and all other initial mass vanishes. Take b below half the smallest
target share and T sufficiently large.

Now stop the forced process when the relative lower mass exceeds
δ. Its probability of ever stopping is ≤1/8 by summing conditional
supermartingale differences up to the first crossing and then
letting the horizon increase. For each i normalize the stopped wᵢ
by its successive conditional mean multipliers starting at T (use
multiplier one after stopping). Write Gₜ for their product before
visit t and Yₜ=wᵢ/Gₜ for this martingale. For T large enough,

    Gₜ ≥ ∏_{j=T}^{t−1}(1−α/j) ≥ C₀(T/t)^α,

with C₀>0 independent of T. Use log(1−u)≥−u−u² for 0≤u≤1/2
by integration, and compare the harmonic sum to its integral.
Before stopping the squared change in wᵢ is bounded by
c²(Jᵢ/Bₜ+wᵢ²)/[t²(1−δ)²]. Its conditional expectation is therefore
≤C wᵢ/t². The conditional variance of ΔYₜ is at most
C' Yₜ/(Gₜt²) since gᵢ≥1/2. Summing conditional variances gives

    E[(Yₙ−Y_T)² | history at T] ≤ C'' Y_T / T,    n≥T,

using Σ_{t≥T}t^(α−2)≤C T^(α−1). Constants depend only on the
parameters, δ and α. Stop again at the first time |Yₜ−Y_T|≥Y_T/2.
The same second-moment bound applies, so the crossing probability
is ≤4C''/(bT). For T large the sum over L is below 1/2. There is
positive probability of no crossing for any i and no stop.
Then each wᵢ≥b C₀ (T/t)^α/2, so each has infinitely many admissions
by the conditional event argument.

In the unstopped forced process the relative top mass converges to an
endpoint, if there are lower types. Indeed use the argument for I
with t replaced in the update by t(1−x), which stays between
t(1−δ) and t, giving the same harmonic drift and jump bounds up
to constants. Without a stop the limit is one. Thus z→r there.
The excluded mass obeys x'=x/(1+cK/(Bₜt)). Since cF(z)→d>1
on this event, the centered log argument gives Σxₜ<∞. If x is
identically zero this conclusion is immediate.

Finally, for a tail drawn in L, independently generate membership
uniforms for every proposal to decide whether a real draw falls in
L. Until the first failure the real process agrees with that tail.
Given a forced trajectory the probability of never leaving it is
∏_{t≥T}(1−xₜ)^(NBₜ), positive on the event just constructed.
Integrating over that event transfers positive probability to the real
process. All types outside L get only finitely many admissions and
the live set is exactly L.

## Interpretation

With two valid aliases of rate a above all errors of rate at most f,
the window cF(f)≤1<cF(a) has two distinct properties. Correctness
converges to one almost surely. Either valid alias can nevertheless
disappear, as can any other proper subset of a tied winning tier.
If d≤1 at the top tier every one of its types retains positive
limiting mass, though those masses can be very unequal.
For Bₜ=1, N=1, c=10 and winning rate 0.9, an initially present
competitor at 0.8 lies exactly at e=1. It cannot receive infinitely
many admissions on a 0.9 win. A competitor at 0.81 can, although
its own limiting probability on that event is zero.

The result concerns qualitative support and rates on infinite
paths. It does not guarantee a neural optimizer implements the
exact operation, or that an asymptotic survivor is observable in
64 draws. The five-visit tests address separate finite predictions.
