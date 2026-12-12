# When each individual grade has the same error rates

A verifier with true pass rate 1/2 and false pass rate 3/8 can
make the true answer win, lose, or coexist with a false answer.
All three outcomes occur at search width eight without changing
either marginal rate, the prior, the number of judgments, or the
size of an update. Only the dependence of grades changes.

## A coupling problem with an exact optimizer

Consider N independent proposals of validity probability p in
(0,1). Independently of them choose a random word of length N in
settings H,L. At **every** position require H probability w. Allow
arbitrary dependence between settings. Conditional on the word
and proposals use independent grades, with pass rates aᵢ on a true
answer and fᵢ on a false one. Assume the first candidate has a positive marginal pass probability.
Write

    δᵢ = aᵢ − fᵢ,    zᵢ = fᵢ + pδᵢ,    rᵢ = 1−zᵢ.

Let the random first-pass decision produce mass T on true passes,
F−T on false passes, and 1−F on no pass. These are unconditional
probabilities for one slate. Define D=T−pF. This is the improvement
in validity if a rejection keeps a fresh independent answer from
the same distribution. For the actual update there is no fallback
training label. The relation to its expected drift is derived below.
Always distinguish T, T/F and D.

For a word i₁…i_N let Rⱼ=∏_{k≤j}r_{iₖ}, R₀=1. Multiplying by the
probability the preceding candidates all failed gives

    F = 1 − E R_N,
    T = p E Σⱼ R_{j−1} a_{iⱼ},
    D = p(1−p) g,     g = E Σⱼ R_{j−1} δ_{iⱼ}.

This last identity uses aᵢ−zᵢ=(1−p)δᵢ. Put L=Σ_{j=0}^{N−1} E Rⱼ,
the expected positions visited with early stopping. We pay for
all positions in the experiment.

Assume z_H>z_L and define

    A = (δ_H−δ_L)/(z_H−z_L),
    C = (a_L f_H−a_H f_L)/(z_H−z_L).

Then δᵢ=A zᵢ+C for both settings. Telescoping yields g=A F+C L.
Take A≥0 and C≤0. For 0<w<1 these two sign conditions are sharp
for the joint conclusion below over all N≥2 at this p. They hold
throughout the open interval for the registered settings. When
z_H=z_L, each Rⱼ is deterministic and all such routes are equivalent.

**Theorem 1.** A single uniform random U in [0,1) gives an optimizer.
Let the number of H in the first j positions be ⌊jw+U⌋, choosing H
exactly when this integer increases. This maximizes F, D, T/F,
and expected post-update mass simultaneously for every B,t,c below.
The worst route for all four draws one setting and shares it
throughout the slate. For w=1/2 the optimizer alternates. It is
unnecessary to observe a grade, estimate p, or know which answer
is true to follow this schedule.

**Proof.** The prefix H count Mⱼ has expectation jw, and
Rⱼ=r_H^Mⱼ r_L^(j−Mⱼ). The function on the integer count has second
differences r_H^k r_L^(j−k−2)(r_L−r_H)²≥0, using 0⁰=1.
Extend it linearly on each unit interval. Its graph lies above
the supporting line of the segment containing jw and below the
chord between 0 and j. Taking expectations proves sharp lower
and upper bounds, attained at adjacent and extreme counts,
respectively. The proposed shift meets every prefix lower bound
*at once*. Its increments have expectation w and are binary,
so it meets each marginal constraint. Sharing meets every upper
bound. Thus the shift maximizes F and minimizes L. This maximizes
both g=A F+C L and g/F=A+C L/F. Here F>0 because the first
candidate alone passes with positive probability.

Run B independent slates and count K successful slates and U₊
true first passes, with K distributed as Bin(B,F). Conditional
on K, the mean of U₊ is K T/F since each successful slate has
the same conditional mark law. For t≥1 and c>0 put

    p' = (Bt p + c U₊)/(Bt+cK).
    E[p'−p] = p(1−p) g H(F)/F,    H(F)=E[cK/(Bt+cK)].

H increases in F by a common-uniform coupling. Also H(F)/F
decreases weakly since it equals Bc E[1/(Bt+c(1+Z))] with
Z distributed as Bin(B−1,F), by singling out each success.
So A H(F)+C L H(F)/F is maximized by the shift, minimized by
sharing. These arguments do not require g to be positive.

For necessity compare N=2. Then L is fixed, and F differs
strictly between the two routes. If A<0 the shift has smaller
D. If C>0 it has lower conditional precision. This proves the
sharp two-sign statement. It does not require a strictly better
route in degenerate cases and does not assert uniqueness.

## The registered sign changes

Take (a_H,f_H)=(1,5/8) and (a_L,f_L)=(0,1/8), w=1/2.
The two reject probabilities are x=3(1−p)/8, y=(7+p)/8.
Write S_n(x)=Σ_{j=0}^{n−1} x^j including at x=1. For shared
settings 16g=3S_N(x)−S_N(y). For fresh settings g is
S_N((x+y)/2)/8. For alternate at N=8, group consecutive pairs
to obtain 16g=(2+3y−x) S₄(xy). The first and second formulas
are decreasing for N≥2. For the third, 2+3y−x=(17+3p)/4,
xy≤21/64 and (xy)'≤−9/32. Differentiating gives an upper bound
(3/4)(64/43)−(17/4)(9/32)<0 for the derivative of 16g.

For shared, g₂=(18−10p)/128 is positive. At width seven
g₇(0)=−8315/2097152 is already negative. Each further increment
of 16g is 3x^N−y^N<0 since x/y≤3/7. Moreover at width eight

    F_shared = 1 − (x⁸+y⁸)/2,     F_shared' = (3x⁷−y⁷)/2 < 0.

Hence every fall in p raises the expected internal acceptance
of a slate, even while the conditional precision is below p.
This says nothing about monotonicity of individual sampled steps.

At width eight g is strictly decreasing for every mixture
of alternate and shared. Its zero at a specified p requires a
shared fraction ρ=g_alt/(g_alt−g_shared). The two endpoint
values divide the entire interval as follows for c=1.

| Fraction shared | Almost-sure limit | Rate on approach to a pure state |
|---|---|---|
| 0 ≤ ρ < 1/2 | 1 | 1−p of order t^(−g(1)) |
| ρ = 1/2 | 1 | (1−p) log t → 128/23 |
| 1/2 < ρ < 6555965/7030976 | unique interior zero | — |
| ρ = 6555965/7030976 | 0 | p log t → 1843128172544/544034785213 |
| larger ρ through 1 | 0 | p of order t^g(0) |

In particular ρ=2/3 has limit in (.50845420,.50845421).
The [exact certificate](certificate.json) gives the rational
tests. The [script](law.py) also checks derivative signs by
expanding a polynomial in the nonnegative degree-n Bernstein
basis. Specifically x^j is the sum of basis terms of indices
k≥j weighted by binom(k,j)/binom(n,j), by canceling the binomials
and applying the binomial theorem to the remaining n−j factors.

## Which limits are possible with sampled updates?

The following argument uses the time convention pₜ immediately
**before** visit t. Only the one-slate probabilities enter.
Take a fixed route or a predictable perturbation of the route law
at total variation distance at most a deterministic ηₜ from a fixed one, with
ηₜ→0, Σ ηₜ/t<∞ uniformly over histories. The route law retains
the per-position marginals. Each slate has independent fresh
route randomness conditional on past visits. Assume finite width,
positive marginal true and false pass rates, 0<p₁<1 and g'(p)<0
on the closed unit interval for the fixed law. Keep c>0 constant,
and Bₜ predictable between two fixed positive multiples of
t^(λ−1), λ≥1. The adaptive arm meets this condition on the
aggregated binary input law with ηₜ≤1/(4t). Other inputs in this
arm have conditionally independent draws given past visits and
the public allocation. Restricting one input to majority draws
keeps the same conditional kernels for the others, so only that
input contributes to the likelihood ratio below. The assumption does
not cover unrestricted co-evolution or common randomness between
slates.

**Theorem 2.** Almost surely the limit is 0, 1 or the unique
interior zero of g if it exists. The latter always has positive
probability when it exists. At endpoint e let X=p for e=0
and X=1−p for e=1. Define

    d=c F(e),       a=c (2e−1) g(e).

The following are necessary and sufficient for positive probability
of the named event. A power law means that the scaled mass has a
finite strictly positive random limit.

- Limit e with finitely many minority admissions iff d>λ.
  Then X has exponent d.
- Limit e with infinitely many minority admissions iff 0≤a<λ.
  For a>0 the exponent is a. At a=0, X log t→−1/[c g'(e)].

Here the minority is defined relative to e even before convergence.
Since c=1 implies d≤1≤λ, the table follows. At either exact equality
d=λ or a=λ the corresponding strict branch is absent.

### Convergence and accessibility

Write U for the unique maximizer on [0,1] of the primitive of g,
so (p−U)g(p)≤0 with strict inequality in the interior away from U.
By the drift identity, uniformly in p, history and B,

    E[p'−p | past] = c p(1−p) g(p)/t + O(ηₜ/t+t⁻²).

Indeed cK/(Bt+cK) differs from cK/(Bt) by at most c²/t².
The normalized g is a bounded word expectation, so perturbing
the route costs O(ηₜ). Jumps have magnitude at most c/t.
The conditional drift of (p−U)² is therefore
−2c p(1−p)|p−U||g(p)|/t plus summable errors. Sum expectations.
The series of these nonnegative leading costs is almost surely
finite. Infinitely many crossings of a closed subinterval away
from the three possible limits would need an infinite harmonic
sum there by the jump bound. A path trapped in such an interval
also pays infinite cost. Vanishing jumps now imply convergence
to one of the stated limits.

Every neighborhood of U is accessible at arbitrarily late
deterministic times with positive probability. Require every
slate to pass on the first candidate, all false up to a cut
and then all true. The two first-position marginal rates are
positive. Every path in this finite prescription has positive
conditional probability since the prior keeps both masses
positive. The retained mass from cut m to time T is
∏_{t=m}^{T−1}(1+c/t)⁻¹, tending to u^c for m/T→u>0 by the
log expansion. Retention from time 1 tends to zero. Vary u to
approximate any desired mass, using an all-true or all-false
prefix at the ends. After this prefix the expected squared
distance to U at any later time is bounded by the current squared
distance plus the deterministic error tail. By bounded convergence
this holds at the limit. Make the bound smaller than the squared
distance to any other possible limit. Hence U has positive
probability. Accessibility of the different ways to reach an
endpoint needs a separate argument.

### A product that separates rare admissions from normalization

Fix e. Let h(X) be the probability of a minority first pass
divided by X, extended polynomially to X=0. It is bounded below
by the marginal pass rate on that type. Write F here at the
corresponding p. With current rates hₜ,Fₜ, J minority admissions,
define D₁=P₁=1,

    D' = D/(1+cK/(Bₜ t)),       P' = P(1+c hₜ/t),
    R = D P,                    M = X/R.

The common random denominator cancels. Conditional on the past,
J has law Bin(Bₜ,X hₜ), giving a nonnegative martingale M with

    Var(M' | past) ≤ C M/(Bₜ t² R).

Indeed M'=(M+cJ/(Bₜ t R))/(1+c hₜ/t).
Thus M has finite limit by [upcrossings](../aliases/TIERS.md).
Use log(1+u)=u+O(u²) for 0≤u≤c/t. Center K/Bₜ at Fₜ.
The centered terms divided by t have bounded total variance
and convergent tails by the stopped crossing argument in
[Cycle 9](../cadence/BOUNDARY.md). Uniform perturbations of h
and F cost a summable series, including at X=0 because h is
itself a bounded expectation of a word polynomial. Consequently

    log Rₜ = Σ_{s<t} c [h(Xₛ)−F(Xₛ)]/s + Lₜ,    Lₜ→L finite.

In this equation F(X) denotes F expressed in minority coordinates.
Put k(X)=c[h(X)−F(X)]. For e=0 it is c(1−X)g(X), for e=1
it is −c(1−X)g(1−X). Thus k(0)=−a. On convergence to e,
Rₜ=t^(−a+o(1)) and likewise Dₜ=t^(−d+o(1)). If minority
admissions cease, X is a positive constant times D thereafter.
Since d>0, Σ Xₜ/t is finite and the Lipschitz error from replacing
F(X) by F(0) is summable. This proves the sharp t^d X limit.
The conditional chance of a minority admission is at least
1−exp(−C Bₜ Xₜ), ruling out cessation at d≤λ by the conditional
event argument of Cycle 9.

Conversely, draw only majority candidates from the beginning.
In this auxiliary law K is binomial with current all-majority
probability Fₜ(0), hence t^d D converges to a positive limit by
the same log estimate. X=X₁D, so Σ Bₜ Xₜ<∞ when d>λ. The
likelihood ∏(1−Xₜ)^(NBₜ) of no minority proposal ever is then
positive. The finite-cylinder product and bounded-limit argument
in Cycle 9 applies verbatim because route coins are independent
of proposals and have the same law along each history. This gives
positive probability even when e repels the mean drift.

### Infinite admissions and the two equalities

On X→0, if a>0, boundedness of M on each converging path implies
ΣXₜ/t<∞. Hence t^a R has a positive limit, and t^a X has a
finite limit. If a≥λ this implies convergence of t^λ X to a
finite number. A minority admission adds at least
c(t+1)^λ/[Bₜ(t+c)] to the next scaled mass. This is bounded
away from zero while the change to its retained part is O(1/t).
Such jumps rule out infinitely many admissions.

Suppose a<λ, allowing either sign. Choose a<b<λ. From any late
time t stop M at the first s≥t where Rₛ/Rₜ<(s/t)^(−b)/2. On
X→0, no such stop occurs from any sufficiently large t. To see
this, the increments k(Xⱼ) eventually exceed −(a+b)/2 and
the log remainder has uniformly small tails, including the
O(1/t) harmonic-integral discrepancy. For the stopped process the
sum of conditional variances in expectation given history at t
is at most

    C Mₜ/(Rₜ t^b) Σ_{s≥t} s^(b−λ−1) ≤ C' Mₜ/(Rₜ t^λ).

This uses the pre-step bound on 1/Rₛ and the constant conditional
mean of stopped M. Conditional second moments at the start are
finite since all products are deterministically bounded at finite
times. Truncation gives the same conditional first moment at
the limit. Conditional Cauchy–Schwarz yields

    P(M∞>0 or stop from t | history at t) ≥ Xₜ/(Xₜ+C' t^(−λ)).

For clarity, for any m and t≥m the event at left is contained
in {M∞>0 or some stop from any start ≥m}. Conditional probabilities
of this fixed event converge to its indicator, as proved in
Cycle 9. On the event X→0, M∞=0, some m has no such stop.
It follows that t^λ X→0 there. This contradicts infinite admissions.
Thus on infinitely admitting paths reaching e we have M∞>0.
A negative a would force X→∞. Positive a gives the claimed power.

For a=0 write k(X)=−X l(X), l(0)=−c g'(e)>0. Set
Zₜ=exp(Σ_{s<t} Xₛ l(Xₛ)/s). Then Xₜ Zₜ=Mₜ exp(Lₜ) tends to a
strictly positive finite value V. As exp(u)−1 is asymptotic to u
at zero, t(Zₜ₊₁−Zₜ)→V l(0). Summing above and below by constant
multiples of 1/t gives Zₜ/log t→V l(0). This proves the
nonrandom inverse-logarithmic limit.

For sufficiency when 0≤a<λ, e is the unique attracting U.
Reach a deterministic late T with X_T between ε/4 and ε/2
for small ε>0. Stop on X>ε or on the preceding product barrier
started at T. The chance of the first exit before a product stop
is at most 1/4+o(1) by the stopped squared-distance calculation.
For X≤ε choose ε so k(X)≥−(a+b)/2. Up to either stop the
deterministic tail errors tend uniformly to zero, and the
centered log terms have crossing probability O(1/T) at any fixed
positive threshold. Thus the product barrier occurring first has
probability o(1), including the stopping transition. The variance
bound starting at T, stopped also on X>ε, bounds the chance of
a deviation of M by M_T/2 by C/(X_T T^λ) by stopping at that
deviation. Hence with positive probability neither stop occurs
and M remains bounded below. Convergence then gives X→0 and
Rₛ≥R_T(s/T)^(−b)/2. Since b<λ the conditional admission chances
sum to infinity. This proves joint attainability and completes
the classification.

## Better expected updates can make permanent failure possible

Theorem 1 concerns one update. At N=8, λ=1 and c=51/50, alternate
maximizes expected next mass at every p, for every B and every t.
But c F_alt(0)=169143897/167772160>1 while
c F_fresh(0)=835716141/838860800<1. Both gains are positive
throughout the open interval. By Theorem 2, fresh wins almost
surely. Alternate can lose permanently. This is a failure of
long-run optimality even **in expectation**, by bounded convergence.
The more frequent updates on false answers near p=0 increase
the shrinkage of a rare correct answer before its next admission.
The pressure c=1 in the registered experiment avoids this branch
at all λ≥1. None of the infinite-time claims identify a finite
sample frequency or a general neural training limit.

There is even a finite-horizon reversal, found by an independent
reviewer. At N=2 take H=(31/32,3/4) and L=(1/32,1/40) in
(true, false) order, equal marginal weights, B=1, c=25 and
initial p=3/5. Both settings favor truth and A>0>C.
[Exact recursion](counter.py) over all 3⁸ outcomes gives
expected true mass .66238100 for alternate versus .66273237 for
shared after eight updates. For terminal V₉(p)=p recurse with

    Vₜ(p) = T Vₜ₊₁((tp+25)/(t+25)) + (F−T) Vₜ₊₁(tp/(t+25))
            + (1−F) Vₜ₊₁(p).

Already for the registered grades and p=1/2, width two, moving
from shared to alternate increases both true and false first-pass
probabilities, by 12/64 and 6/64 respectively. The maximum and
minimum post-update masses require all B slates to produce true
and false passes respectively. Both extreme probabilities increase,
so first-order stochastic dominance fails for every finite B.

For a reversal at width eight change only a_L among the
registered verifier rates, to 199/1000. Start at p=1/2 with
B=1 and c=25. The conditions are still strict. After six updates
the same recursion gives .62048604 for shared versus .62023943
for alternate. Neither example uses the registered pressure.

A second caution applies to Goodhart measurements. In the
registered shared channel a **single** p falling raises F. A
fall in the average of several p values need not do that.
Assign 90% of rows p=.01 and the rest p=.99. Compared to
all rows at p=.125, mean p falls to .108 while mean F falls
from .80199 to .79394. Always average F(p) row by row.
