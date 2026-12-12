# The same total number of proposals can give opposite long-run behavior

Consider two types, correct and wrong. On each visit take the
first passing answer from each of B independent eight-candidate
slates. The verifier passes correct answers with probability 1/4
and wrong ones with probability 1/5. Unsuccessful slates contribute
no targets. Mix empirical counts with the current distribution
using the [registered](CYCLE9.md) weight β=t/c.

For visit pair m, put b=4+2m². Each of the following schedules
uses 2b slates and total pressure seven in that pair.

| Schedule | Slates in its two slots | c in those slots | Can the wrong type win? |
|---|---|---|---|
| Equal pressure | 1, 2b−1 | 3.5, 3.5 | Yes |
| Weight the larger batch | 1, 2b−1 | 1, 6 | No |
| Invert the weighting | 1, 2b−1 | 6, 1 | Yes |
| Spread the slates | b, b | 3.5, 3.5 | No |

The two phases may be swapped together. “Win” means that the
probability of the type tends to one. “Yes” means positive
probability, potentially extremely small. For equal pressure,
on a wrong win the **correct type is still accepted on every
sufficiently late large visit**. Its probability nevertheless
decays like t^(−1.09229904). Balancing the batch sizes or changing
the weights as above makes the correct type win almost surely.

## Setting and exact criterion

Time t=1,2,… cycles through L phases indexed by h=(t−1) mod L.
All initially active types have positive mass and there are
finitely many. Remove initially absent types. In phase h set

- c_h>0, width N_h a positive integer, λ_h≥1,
- Bₜ a predictable positive integer between fixed positive
  multiples of t^(λ_h−1), simultaneously for all histories,
- limiting pass rates sᵢₕ in [0,1], either always positive or
  identically zero for each type. At least one is positive.
  The weak order, including ties, is identical across phases.

The actual pass rates uᵢₜ may depend on past events. Preserve
the order and ties, positive lower bounds for positive types
and for gaps between distinct tiers. Keep zero types at zero.
Require |uᵢₜ−sᵢₕ|≤ηₜ with a deterministic ηₜ→0 satisfying
Σηₜ/t<∞. These conditions hold uniformly, including on any
possible finite prefix. Draw Bₜ independent slates, each of N_h
independent current candidates, with independent conditional
grades. Write Jᵢ for the number of first passes of type i,
K=ΣJᵢ, and πₜ for the pre-visit distribution. Use

    πᵢ,ₜ₊₁ = (tπᵢₜ + c_h Jᵢ/Bₜ)/(t + c_h K/Bₜ).

This law also implements the categorical KL optimum derived in
[Cycle 8](../aliases/MOMENTS.md). There is no continuing exploration,
anchor mass or transfer of counts between distinct types in this law.

Let F_h(z)=1−(1−z)^N_h and S_h(z)=Σ_{j=0}^{N_h−1}(1−z)^j,
including the constant term. Thus F_h(z)=zS_h(z). For a proposed
winning tier r with limiting phase rates r_h>0 define

    d = (1/L) Σ_h c_h F_h(r_h),
    qᵢₕ = (1/L) c_h sᵢₕ S_h(r_h),
    aᵢ(G) = d − Σ_{h∈G} qᵢₕ.

**Theorem.** Almost surely a single tier takes all limiting mass.
Let Gᵢ be the set of phases with infinitely many admissions of i.
Every attainable joint outcome has the following form and every
such outcome has positive probability.

1. Some type in the winning tier has Gᵢ equal to all phases.
2. For each positive-rate type i, choose Gᵢ so a=aᵢ(Gᵢ)≥0,
   λ_h>a on Gᵢ, and λ_h<a on its complement. Both inequalities
   are strict. Gᵢ may be empty.
3. Always-zero types have Gᵢ empty and exponent d without
   any comparison to λ_h.

On that outcome t^a πᵢₜ tends to a finite strictly positive limit Aᵢ
for each type with its stated exponent. This gives distinct exponents
even for types in one tied tier. A higher-rate competitor can decay
without ever having a last success.

## Proof

The history before a visit consists of earlier candidates and
grades and any independent controller randomization used so far.
No further marks correlated with candidates are observed.
All predictable rules are functions of this history. Constants in bounds may depend on the finite parameter
lists and the uniform comparison constants.

### 1. A winning tier exists

Split at a gap between tiers. Let p be mass above the split and
u,v the current weighted-average pass rates above and below. Put
z=pu+(1−p)v. A slate passes with probability F_h(z) and selects
an upper type with probability pu S_h(z). Conditional on K, the
mean proportion among passes is pu/z when K>0. Thus the drift is

    E[p'−p] = E[c_h K/(t Bₜ+c_h K)] p(1−p)(u−v)/z
             ≥ C p(1−p)/t,

since F_h(z)≥z, u−v is bounded below and c_h ranges over a
finite positive list. Summing expectations gives
Σpₜ(1−pₜ)/t<∞ almost surely. Jumps are at most max c_h/t.
Infinite crossings of any closed interior interval would spend
an infinite harmonic sum there, by dividing each crossing's
length by the jump bound. Staying in the interior is likewise
impossible. Hence p converges to 0 or 1. Nested splits imply
one winning tier r. A zero tier cannot win since its total mass
never increases. With a single tier the conclusion is immediate.

On this winning event the off-tier mass divided by t is summable,
using the splits just above and below r. Consequently for the
actual mean pass rate zₜ=Σᵢπᵢₜuᵢₜ,

    Σ |zₜ−r_h|/t < ∞,        |zₜ−r_h| → 0.

### 2. Follow admissions in chosen phases only

Fix a positive-rate type, a deterministic subset G and a
deterministic start m. Write π for its mass, J for its count
and Iₜ for 1[h∈G]. Initialize a tracked portion xₘ=πₘ. At each
visit retain only the fraction xₜ/πₜ of the type's new count,
and only in phases G.

    x' = [t x + c_h Iₜ (x/π) J/Bₜ]/[t+c_h K/Bₜ].

Then 0<x≤π. Equality persists if the type receives no admissions
outside G from m onwards. The point of this construction is to
keep a martingale on the original probability space. Conditioning
the future on a last success would change transition probabilities.

Initialize Dₘ=Pₘ=1. Set

    D' = D/(1+c_h K/(Bₜ t)),
    P' = P(1+c_h Iₜ uᵢₜ S_h(zₜ)/t),       R=D P.

On the event r wins, t^d D and t^a R converge to finite positive
limits. To see this, expand each log to first order with summable
O(t⁻²) remainder. Center the random K/Bₜ at F_h(zₜ). The centered
terms have conditional second moments bounded by C/t², so their
sum converges almost surely. Indeed stopping partial sums on
crossing ±ε bounds crossing probability from time n by C/(nε²)
by summing the variances before the stop. Apply this on dyadic
starting times and each rational ε>0. The remaining substitutions
of r_h and sᵢₕ cost a summable error by step 1 and bounded
polynomial derivatives. For periodic coefficients b_h,
Σ_{j=m}^{t−1} b_h/j equals mean(b) log(t/m) plus a convergent
error uniformly O(1/m). Group a period and subtract its first
reciprocal inside the mean-zero sum to bound the error by a
constant times Σ_{j≥m} j⁻². This proves the claimed powers.

Now M=x/R is a nonnegative martingale. The common K normalization
cancels exactly. Each slate selects i with probability
πuᵢₜS_h(zₜ), so J has binomial variance at most Bₜ N_h π. Hence

    M' = [M + c_h Iₜ (x/π) J/(Bₜ t R)]/[1+c_h Iₜ uᵢₜ S_h(zₜ)/t],
    Var(M' | past) ≤ C Iₜ M/(Bₜ t² R),

using x²/π≤x. The [upcrossing proof](../aliases/TIERS.md)
gives an almost surely finite limit. These facts hold simultaneously
for all finitely many types, outcomes of the tier, choices of G
and countably many starts m.

### 3. Necessary strict thresholds

Take G to be the actual set of infinitely admitting phases. There
exists a finite m (one after the last admission outside G, or
one if none) from which x=π. If G is empty then t^d π has a
positive finite limit from D alone. Otherwise put λ=min_{h∈G} λ_h.
The limit of t^a π is finite. If a≥λ, t^λ π converges to a finite
value. In a phase attaining λ a single admission adds at least
c_h(t+1)^λ/[Bₜ(t+c_h)], bounded away from zero, to the next
scaled mass. The retained mass changes the scaled value by at
most O(1/t) times its bounded value. Infinitely many such jumps
contradict convergence.

If a<λ, stop M from m onwards the first time Rₜ t^a falls
below a positive rational l. Write Y for the stopped process.
Every finite Y is positive. Before stopping an upward jump is at
most max(c_h) t^(a−1)/l, so the finite-time second moments exist
including the stopping transition. The conditional variance bound
before stopping is ≤C_l Yₜ t^(a−λ−1).
Conditional variance summation therefore gives

    E[Yₙ² | history at t] ≤ Yₜ² + C'_l Yₜ t^(a−λ),       n≥t.

At the fixed start Yₘ≤1. Uniform second moments allow conditional
first moments to pass to the limit by truncation. Fatou and
conditional Cauchy–Schwarz yield

    P(Y∞>0 | history at t) ≥ Yₜ / (Yₜ + C'_l t^(a−λ)).

The left side tends to the event indicator. Indeed these conditional
probabilities are a bounded martingale, hence converge by upcrossings.
Integration over each finite-history event identifies the limit with
the indicator, first on their union of algebras and then on the
generated sigma-field by bounded monotone limits. Both limits are
measurable there, so this identifies them almost surely. Thus on Y∞=0,
t^(λ−a)Yₜ→0. Some l works without a stop on the winning event
because the scaled R tends to a positive limit. Hence M∞=0
would force t^λ π→0, again contradicting the jumps on a phase
attaining λ. We obtain a positive prefactor, and bounded π
requires a≥0.

If h is omitted and λ_h≥a, the conditional chance of an admission
in that phase is at least 1−exp(−C Bₜ πₜ). The series of these
probabilities diverges by comparison with
min(1,t^(λ_h−1−a)) on an arithmetic progression. This contradicts
finitely many admissions. For a direct conditional event argument,
multiply the indicator of no event since a fixed start by exp of
the cumulative conditional chances. Its conditional multiplier
(1−p) exp(p)≤1 gives expectation at most one. Fatou rules out
no events on an infinite cumulative sum. Take the union over starts.

An omitted phase implies a>0. When all phases occur the exponent
is the average of c_h(r_h−sᵢₕ)S_h(r_h), hence zero exactly for
a tie with r. Since some limiting mass is positive, at least one
winning type has all phases. Always-zero types have no innovations
and follow D exactly.

### 4. Simultaneous attainability

Fix an allowed profile. Call a type persistent if aᵢ=0. These
are precisely the winning types with all phases. For a large
deterministic time T, reach a prefix with arbitrarily small
total mass ε outside the persistent set and a common positive
lower bound b on every type with nonempty Gᵢ. The bound b may
depend on ε, not on T. To do so, specify target shares for the
types with Gᵢ nonempty, all positive, summing to one, with
nonpersistent total below ε/2. Use successive blocks ending at
floor((T−1)uⱼ^(1/mean(c))) for cumulative target shares uⱼ.
Within block j have every candidate be type j and pass. Any
finite such prefix has positive probability. The portion before
a block ending at n is retained through the tail by the factor
∏_{t=n+1}^{T−1}(1+c_h/t)⁻¹. By periodic log summation this tends to
uⱼ at the listed endpoints, and initial mass is retained at a
factor tending to zero. Taking differences gives the desired
shares in the limit.

On a temporary continuation draw only from types whose Gᵢ
includes the current phase, plus all always-zero types. Normalize
by 1−xₜ, where xₜ is total excluded mass on this visit. At least
one persistent type is eligible. Use the same predictable rules
on these histories. Let z be the pass rate averaged under the
temporary proposal law. For each type start D=Pᵢ=1 at T as before,
with the same D update using the actual K, and set

    Pᵢ' = Pᵢ (1 + c_h 1[h∈Gᵢ] uᵢₜ S_h(z) / [t(1−xₜ)]).

Write Rᵢ=D Pᵢ. Now Yᵢ=πᵢ/Rᵢ itself is a martingale under this law.
The same variance bound applies with one extra factor 1/(1−xₜ).
For empty Gᵢ, Yᵢ remains constant.

Here are details ensuring all the desired powers hold at once
on a set of positive probability. Stop when some

    Rᵢ,ₜ / (T/t)^aᵢ     leaves [1/2,2], or
    Yᵢ,ₜ / πᵢ,T        leaves [1/2,2].

Before stopping the nonpersistent mass vₜ is at most
4ε(T/t)^α, where α is the smallest positive exponent in the
chosen profile. When there are none take vₜ=0 and omit
all terms involving α. Choose ε<1/8,
so xₜ≤vₜ<1/2. The gap between z and r_h is at most 2vₜ+ηₜ.
In the log estimates of step 2, including the step that might
cause a stop, the deterministic errors from the target log
powers are bounded in absolute value by

    C [ 1/T + Σ_{t≥T} ηₜ/t + 4ε(1+1/α) ].

Indeed 1/(1−xₜ)−1≤2vₜ, all rates and derivatives are uniformly
bounded, and Σ_{t≥T}(T/t)^α/t≤1+1/α. Choose ε small enough and
then T large enough that these errors are below (log 2)/3.
The stopped centered term in log D has total conditional second
moment O(1/T). The probability its partial sums ever reach
(log 2)/3 in magnitude is O(1/T), by stopping again at a crossing.

For each nonempty Gᵢ put λ=min_{h∈Gᵢ} λ_h>aᵢ. The total
conditional variance before stopping is bounded by

    C πᵢ,T T^(−aᵢ) Σ_{t≥T} t^(aᵢ−λ−1) ≤ C' πᵢ,T T^(−λ).

This uses the lower bound on R and the upper bound on Y at the
start of each step. Stop again on the first excursion of size
at least πᵢ,T/2 in stopped Yᵢ. The same second-moment calculation
bounds its probability by 4C'/(b T^λ). Leaving the allowed interval
requires such an excursion. The bounds apply
conditionally on the prefix. A finite union bound shows positive
probability of never stopping for large T. On that event vₜ/t
is summable. The log expansions converge after removal of the
powers, and all normalized mass limits are positive and finite.
In every included phase admissions occur infinitely often by the
conditional event argument, using λ_h>aᵢ. Outside those phases
the type never contributes an admission on this continuation.

Finally the probability of drawing no excluded candidate forever
in the real process is obtained by weighting temporary paths by

    ∏_{t≥T}(1−xₜ)^(N_h Bₜ).

Explicitly let Q follow the real process through T−1 and the
temporary law thereafter, preserving the controller coins. For
any finite cylinder E including the specified prefix, and any
n past its final visit, the real probability of E with no excluded
draw from T through n equals the Q expectation of its indicator
times the product truncated at n. This follows by conditioning
on membership one visit at a time. The likelihood changes the
candidate law alone. The two laws use the same conditional
grades and independent controller randomness. Bounded convergence
gives the identity for the infinite no-exclusion event. Equality
then extends from cylinders to all path events by monotone limits. On the successful
continuations Σ Bₜ xₜ is finite. Each excluded positive type
has aᵢ>λ_h there, so its summand is O(t^(λ_h−1−aᵢ)) in phase h.
The product is strictly positive. This transfers positive
probability of the entire specified profile and proves the theorem.

## Consequences

**Test for a possible lower winner.** Sort distinct batch powers
λ₁<⋯<λ_m. All possible G are upper sets of these powers. Write
Qⱼ for the sum of qᵢₕ over phases with power λⱼ for the top type.
Then a lower positive r is possible exactly when

    d > min_{k=1,…,m} (λ_k + Σ_{j>k} Qⱼ).

Necessity uses the largest omitted power for the top type.
For sufficiency consider any competitor above r. Its q terms
are no larger than the top type's. Choose the largest k at
which the strict inequality holds for that competitor's terms.
Omitting powers through k gives a>λ_k. If k<m, failure at k+1
gives a≤λ_{k+1}−Q_{k+1}(competitor)<λ_{k+1}. For competitors
at or below r start with all phases if no k works. Then
0≤a≤λ₁−Q₁(competitor)<λ₁. Keep at least one tied winner on
all phases. The theorem applies. The left side increases and the
right side cannot increase as r increases, since F_h increases
and S_h is nonincreasing. Thus only the next lower positive tier
needs checking to certify the top wins almost surely.

**Registered numerical example.** On a wrong win, d=2.91279744.
The correct type cannot omit both phases since d<3. Omitting
only the smaller one gives a=d−c_large S(1/5)/8. The boundary
a=1 occurs at

    c_large = 5977492 / 1625445 ≈ 3.67744956.

With positive pressures summing to seven, a wrong winner is
possible precisely below this value. Equality already excludes it.
In the balanced schedule only λ=3 occurs. The [rational certificate](certificate.json)
lists every attainable two-type profile including the equality case.
In the equal-pressure case a=1.09229904. Then on a wrong win
Bₜπ_correct grows like a positive constant times t^0.90770096 on
large visits. The conditional chance of no correct admission there
is at most exp(−C Bₜπ_correct), summable on this event. For clarity,
whenever a series of conditional chances is finite, stop before
its partial sums would exceed a fixed integer. The expected count
before stopping is at most that integer. Taking a union over the
integers gives finitely many events on convergence. Thus every late
large visit contains a success. The small visits eventually have
none. Divergence of Σ Bₜ t^(−d) alone cannot classify this setting.

**Multiplicity.** With m phases of powers 2j−1 (j=1,…,m), width
one, c=2m and n tied perfect types, omitting the first k powers
gives exponent 2k. All k=0,…,m work. Exactly (m+1)^n−m^n joint
profiles are possible because at least one type must omit none.
Even perfect judgments admit multiple decay laws.

**Why uniform control of drift matters.** Take one phase,
B=N=1, c=2, good pass rate .8. Set the lower rate to .1
when good mass is below .1 and to .7 otherwise. The split drift
still ensures an endpoint. A lower win would eventually stay below
.1. From every deterministic restart the constant .1 process wins
for good almost surely by the [bounded-batch test](../aliases/TIERS.md).
Coupling until the good mass returns to .1 rules out that event.
Thus along real histories almost surely the lower rate eventually
equals .7. Plugging that rate into the fixed formula gives d=1.4
and predicts possible failure incorrectly. The perturbation is
eventually zero along almost every realized path, yet it has no
uniform summable envelope over all prefixes.

These are results about a probability update with controlled grades.
The neural tests evaluate finite-horizon public calibration and
transfer to contextual compositions separately. Neither is a test
of the infinite limiting event itself.
