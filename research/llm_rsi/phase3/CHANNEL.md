# A system can learn an answer and erase it when teaching

[5B design](LESSON.md) · [test of the second transmission](PARITY_TEST.md).
Hold fixed the available experiments and all random tapes after the
intervention. The channel below carries **which way the comparison
went**, conditional on a given pair. The choice of pair can carry
other information even when this channel is closed.

## 1. A contrast that rewards learning

For a pair (i,j), let d = xᵢ − xⱼ. A student trained on one answer
chooses the highest dot product with s d on each new menu, with
s equal to +1, 0 or −1. Let U₊, U₀ and U₋ be the mean utilities of
the three resulting actions. For any outcome distribution,

    E[U(s) − U(−s)] = E[s] (U₊ − U₋).                          (1)

This follows by evaluating all three values of s. The gain over a
fair flip of the **observed** answer is half (1). A fixed tie rule
causes no bias here. Utility can include post-processing by another
student. For random future tasks take expectations after conditioning
on them or assume the lesson and deployment trials are conditionally
independent. Do not multiply unconditional means across heterogeneous
tasks.

For a single paired binary trial, s = hitᵢ − hitⱼ. Thus E[s] = pᵢ − pⱼ
even on the same graph with dependent hits. Let h be the mean of
x₊ − x₋ on the deployment menus. If w predicts the source and
deployment mean differences exactly, the criterion is

    Q(w) = (w · d)(w · h).

For a batch, taking the sign of a sum changes the first factor.
For example, in two independent trials let probabilities of +, −, 0
be a, b, c. The new mean sign is a² − b² + 2c(a−b) = (a−b)(1+c).
So a larger mean difference can imply a smaller mean sign. Compare
(a,b,c) = (.60,.40,0) and (.15,0,.85). These give .20 versus .15
per trial and .20 versus .2775 for the two-trial sign. 5B uses
six or 18 public cases and proxy menus. The product is a hypothesis
about transferring these effects.

**A bad lesson can win with a perfect model.** Suppose the first
coordinate equals the mean success probability. Take source vectors
(1,0), (0,−1), (0,1) and deployment vectors (.6,.5), (0,−.4),
(1,−.1). The first two source contrasts are (1,1) and (1,−1).
Both have a certain positive answer. The first sends the student
to .6 with the right answer and 0 with the wrong answer. The second
gives 1 and .6 respectively. The third contrast has source gap 0.
Maximizing Q buys .6 instead of 1 because .6−0 > 1−.6. This
counterexample applies even to a single trial with independent
panels. Unbiased estimation of contrast cannot fix this objective.

## 2. When can one answered question change the next experiment?

A teacher selects the first maximum Qₖ(w) over the proposed lessons k.
For any nonzero scalar r, Qₖ(rw) = r² Qₖ(w). Consequently the teacher
obtained from a single contrast chooses **exactly the same lesson**
under s and −s. With no state other than this choice passed to the
next student, every later output is identical on coupled tapes. This
holds for any quality of feedback. It does not require (1) or a
calibrated model. It concerns the bare teaching rule. Its solver
can change on every deployment. An unchanged choice is guaranteed
even when every candidate score is zero.

One way to send orientation is to retain a directed reference b.
For a lesson vector u and strength λ ≥ 0 write

    Qₖ(λb ± u) = Aₖ ± Bₖ
    Aₖ = λ² Qₖ(b) + Qₖ(u)
    Bₖ = λ [(b · dₖ)(u · hₖ) + (u · dₖ)(b · hₖ)].

**Exact transmission test.** Both policies make the same purchase
if and only if some k satisfies, for every other l,

    Aₖ − Aₗ ≥ |Bₖ − Bₗ|, strictly if l is earlier.              (2)

Indeed the inequalities for k to beat l under both signs reduce
to their more demanding one. Enforcing all of them is sufficient
and necessary for the same winner, including exact ties.

For two offers, write the advantage of the first as a λ² + c ± r λ.
A flip changes the winner exactly when

    −|r| λ ≤ a λ² + c < |r| λ,   with rλ ≠ 0.

When a,c > 0 there is an open interval of transmission iff
|r| > 2√(ac). Its endpoints are (|r| ± √(r²−4ac))/(2a).
This follows by completing the square. At equality the minimum
is a tie going to the first candidate. For example choose b=(1,0),
u=(0,1), d₁=(1,2), h₁=(2,1), d₂=h₂=0. The first advantage is
2λ²+2±5λ, so the channel opens precisely on (1/2,2).
These are abstract lesson vectors. A real menu constrains h by
the corresponding student responses. With many offers, ties at
λ=0 or ties for the leading quadratic coefficient can prevent any
positive lower cutoff or finite upper cutoff. A change of purchased
pair need not change the resulting solver or improve it.

For integer vectors u,v compare unit(u) + λ unit(v) for rational
λ = a/b, b>0. Define n,m as their squared lengths, using 1 for
a zero vector. Multiplying the score by b²nm gives

    b²m Qₖ(u) + a²n Qₖ(v) + ab √(nm) [(u·dₖ)(v·hₖ)+(v·dₖ)(u·hₖ)].

All comparisons thus reduce to the sign of A + B√C for integers.
Opposite sign terms are compared by squaring their magnitudes.
Rank differences here are at most 420 per feature, h sums five
differences, and there are 33 features. Even the largest unscaled
dot product in [the check](transmission.py) is at most 29,106,000.
All subsequent products in the exact comparator use Python integers.

## 3. A sharp cost of forgetting the orientation

Replace the reference by another signed lesson. Suppose a teacher
uses w(s)=∑ sᵢuᵢ with fixed directions and signs in {−1,+1}. Let f(s)
be any real statistic of the next purchase and later responses when
the only dependence on these signs is through that purchase. Then
f(−s)=f(s). This includes a deterministic tie break or a common
independent random tape. It need not hold if the teacher also
hands over its weights or uses the signs to design the offer set.

With two lessons, f takes just two potential values U for equal
signs and V for unequal signs. Starting with both signs true, let
them flip with probabilities ε₁ and ε₂. With independent flips,

    E f − (U+V)/2 = (1−2ε₁)(1−2ε₂)(U−V)/2.                     (3)

The indicator of equal signs is (1+s₁s₂)/2. Taking expectations
proves (3), allowing the true orientations to be absorbed in uᵢ.
For dependent flips the multiplier is E[s₁s₂]. In particular, a
perfectly shared flip leaves the decision unchanged, even at 50%
individual error. Equation (3) is an exact law for intervening
on labels of a fixed two-lesson teacher. It is not a claim about
independence of errors produced by real graph trials.

**Many lessons.** For a uniform reference measure over m signs,
write χ_J(s)=∏_{i∈J}sᵢ and c_J=E[f χ_J]. There are 2ᵐ such products.
Distinct products have inner product zero by cancellation in any
coordinate where membership differs. Each has norm one. They
therefore form a basis on the 2ᵐ sign vectors. Global sign reversal
leaves f unchanged and multiplies χ_J by (−1)^|J|, so every odd
coefficient vanishes. If T independently flips every sign with
probability ε and averages the resulting value, Tχ_J=ρ^|J|χ_J
where ρ=1−2ε. For g=f−Ef this gives

    ‖Tg‖₂² = ∑_{J nonempty even} c_J² ρ^(2|J|) ≤ ρ⁴ ‖g‖₂².

The root-mean-square dependence on the original signs is thus at
most ρ² times the clean dependence. Equality is possible for a
two-lesson comparison with different actions, by (3). With a
directed anchor only the general bound |ρ| follows. It is attained
by a nonconstant one-sign rule, for example the two-offer example
at λ=1. These are bounds on the centered response over a uniform
sign cube. They are not pointwise inequalities for improvement
relative to a particular parent.

## 4. A sharp correction for unknown paired disagreement

Suppose the tie payoff is the midpoint M=(U₊+U₋)/2, for example
by a fair orientation on tied grades. Put H=U₊−U₋. The actual value
is M + H E[s]/2. Suppose the n source trials are independent draws
of a pair, with **only the mean difference δ known**. Let x be the
probability that the pair disagrees. Then

    P(+1) = (x+δ)/2,  P(−1) = (x−δ)/2,  P(0) = 1−x,
    |δ| ≤ x ≤ 1.

All these laws are attainable. Use a differing hit pair for each
nonzero sign and a double miss otherwise. For S the sum of n−1
trials, differentiate the finite product for the expected sign F
of the n-trial sum with respect to x. Each identical factor contributes
half the second difference sign(S+1)+sign(S−1)−2sign(S), hence

    F′(x) = n [P(S=−1)−P(S=1)]/2.

For δ≥0 reflecting all signs pairs each string summing to −1 with
one summing to 1. Its probability weakly increases, since the latter
has exactly one more positive than negative trial. For δ≤0 reverse
that comparison. By polynomial continuity this includes zero masses.
Thus the **least possible utility** uses x=1 for Hδ≥0 and x=|δ|
otherwise. At the former endpoint count positives with a binomial
law of parameter (1+δ)/2. At the latter all nonzero signs agree,
giving F=sign(δ)[1−(1−|δ|)ⁿ]. If both individual success rates are
known, x is further bounded by their sum and by twice one minus
their average. This follows by requiring nonnegative double hits
and double misses, and the same monotonicity applies.

[Secondary comparison](VALUE_TEST.md) · [implementation](absolute.py).
Here this is a scoring heuristic. The experiment uses an estimated
δ, stratified sizes, proxy utility and a first-in-order tie solver.
For actual tie value U₀ the missing term is (U₀−M)P(tie).
Even the direction of the derivative in a single trial's disagreement
can reverse across different means. For two independent trials
of means .6 and −.1 the expected sign is .6(1−x₂/2)−.1(1−x₁/2),
which increases with x₁. A guarantee for identical panels cannot
be inferred from a positive pooled difference.
