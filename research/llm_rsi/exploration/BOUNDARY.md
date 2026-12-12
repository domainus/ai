# The cost of keeping exploration on

[Registration](CYCLE5.md) separates two possible bottlenecks. An optimizer
may never see a correct target, or it may fail to turn available targets
into a better policy. This analysis solves the first problem and the
second in a restricted population model. It gives no guarantee that
a shared Transformer will reproduce the projection on an unseen prompt.

## 1. Acquiring target examples

Write h=1/8 for uniform semantic validity, p for policy validity,
q=(1−η)p+ηh and z=aq+f(1−q). A fixed binary verifier independently
accepts valid and invalid candidates with respective probabilities
a>f≥0. Within each slate take iid proposals conditional on the past.
Set S=Σ_{i=0}^{N−1}(1−z)^i and A=zS. The first pass has correct
mass aqS and wrong mass f(1−q)S. Rejection has mass (1−z)^N.
This partitions all slates, including z=0. Increasing a, decreasing f
or increasing q can only improve correct first admissions by coupling
each proposal's validity and acceptance with independent uniform draws.
The first successful event cannot be removed or preceded by a new
false admission. For positive a the probability is strictly increasing
in q in the interior, for instance on an event that changes only the
first proposal from a passing error or a rejected error to a valid pass
and has no other correct pass.

At first exposure the sharp worst case is q=ηh. The lower envelope
for the event of eight correct admissions in each of 640 cells with
60 slates apiece is derived in the registration. Equivalently, success
is the product of 640 single-cell binomial upper tails in the worst
case. This is **not** a product of arbitrary unconditional cell rates
under adaptive training. It follows by using the conditional minimum
for every round, given all preceding results. Within a round the policy
is frozen and disjoint slates receive independent draws. Setting p=0
on every first exposure attains equality in the unrestricted policy
class. For any fixed η, increasing width appends a candidate precisely
on the event that no earlier candidate passed. This cannot remove a hit.

| Width | Worst joint success at η=1/2 | Minimum η for 99% | Minimum η using only the rate box |
|---:|---:|---:|---:|
| 7 | 0.9281628 | (0.55903057, 0.55903058) | (0.56008363, 0.56008364) |
| 8 | 0.9928156 | (0.49158282, 0.49158283) | (0.49250882, 0.49250883) |
| 9 | 0.9993624 | (0.43874586, 0.43874587) | (0.43957233, 0.43957234) |
| 10 | 0.9999474 | (0.39623696, 0.39623697) | (0.39698334, 0.39698335) |

The first two numeric columns use the exact registered channel. The
last column allows any class rates a≥0.90, f≤0.001644 in each round,
with conditional independence. Monotonicity gives the adverse corner.
It is an exact envelope for the rectangular rate set. The corner need
not be achievable by the narrower family of 195-vote distributions.
The [executable certificate](law.py) computes the single-cell probability
as a rational, encloses it on a 10⁻²² grid, then raises the endpoints
to power 640 as integers. All threshold sides are checked before
rounding for display.

## 2. A fixed exploration rate injects error

Take a free categorical policy for the **one first transition**. It
cannot use a future opcode. On its visits use the population loss on
this row alone. Exposures are synthetic with probability α and correct
anchors otherwise. The CE measure is unnormalized and puts no mass
on a rejected synthetic slate. Add β>0 times KL(old || new) on
every visit. In the synthetic part the CE measure has total mass A.
By expanding the KL and summing coefficients of −log probability,
the loss equals cross entropy against a measure of total mass
D=β+1−α+αA plus a constant. Normalizing that measure minimizes the
loss, since the excess is D times a nonnegative KL. Summing over
the two correct aliases gives

    p' = [βp + 1−α + αaqS] / D.

This use of a single token avoids the [prefix problem](../dependence/PREFIX.md).
New instructions receive no direct perfect anchors in the study, so
α=1 there. A change in the fraction of unrelated anchors does not
alter this row in a saturated table.

For α=1, fixed N, β, 0<f<a and 0<η≤1, p' is a convex combination of
p and y(p)=aq/z. The sign of drift is the sign of

    G(p) = aq(1−p)−f(1−q)p
         = (a−f)p(1−p) + η(h−p)[a(1−p)+fp].

This concave quadratic (linear if η=1) is positive at zero and h and
negative at one. Thus it has one root p* in (h,1). Since y is
nondecreasing and y(p*)=p*, an iterate starting below p* increases
without crossing it. Above p* it decreases without crossing it.
Continuity identifies both limits. N and β affect the speed but leave
p* unchanged. When η=0, p=0 is fixed, and p>0 converges to one.

For 0<η≤1 and a desired asymptotic validity r in (h,1), p*≥r iff

    η ≤ (a−f)r(1−r) / [(r−h)(a(1−r)+fr)].

Cap the right side at one. At η=1/2 the registered fixed point lies
in (0.9985798544,0.9985798545). At r=0.999 the largest admissible η
is about 0.404386. Even width nine cannot jointly ensure the 99%
first-exposure guarantee and the 99.9% population limit at constant η.
**Ten is the smallest jointly feasible width.** The same integer
holds for a static rate anywhere in the box with worst-case upper
η≈0.403893. The expression increases with a and decreases with f,
as follows directly from G at fixed q. These are joint design
constraints for two separate models of exposure and fitting. They
are not simultaneous path probabilities for a finite neural learner.

## 3. Exact convergence criterion with a changing verifier

Index visits to a row by i. At each visit let N≥1 be finite,
0<β<∞, α,η∈[0,1], and a−f≥γ>0, where γ is uniform over time.
All can vary with the past. Assume within-visit conditional sampling
as above. This is an exact expected-loss update, not a sampled
minibatch. Write s=1/(1+β). Begin with p₀<1. Define blocks by taking
successive visits until the accumulated s first reaches one, then
starting over. Each finished block has total s in [1,2).

**Criterion.** The projected policy converges to one exactly when

1. p₀>0 or some finite visit has 1−α+αη>0,
2. Σ s diverges, and
3. on successive finished blocks B, Σ_{i in B} sᵢ αᵢ fᵢ ηᵢ → 0.

**Proof.** Zero remains zero until an anchor or positive exploration
supplies mass. Conversely either supplies positive mass since a≥γ.
Once p is positive, let l be the smaller of that value and h.
Thereafter q≥l and y≥q because a≥f. Every update averages p, correct
anchors and y, so the floor l persists. Every finite iterate is less
than one since β>0 and p₀<1. Put e=1−p. Substitution gives the exact
error recurrence

    e' = (1−c)e + b,
    c = [1−α + α S ((a−f)q + fη)] / D,
    b = (1−h) α S f η / D.

With d=γl>0, we have z≥d, 1≤S≤1/d and d≤A≤1. Hence
d(1+β)S≤D≤1+β since dβS≤β and dS≤A≤1−α+αA.
The numerator of c is at least d and at most
D−β. Since (D−β)/D≤1/(1+β), this gives

    ds ≤ c ≤ s,    (1−h)s αfη ≤ b ≤ (1−h)s αfη / d.

If Σs is finite, a sufficiently late tail has sum below 1/2.
On that tail e cannot drop below half its initial positive value,
because ∏(1−c)≥1−Σc. When e tends to zero, summing
b=e'−e+ce over a block yields Σb≤e_end+2 max_B e→0. This proves
necessity. Conversely, once the floor holds, each full block has
∏(1−c)≤exp(−d). Thus e_end≤exp(−d)e_start+Σb. The last term
tends to zero by condition 3. Taking the limit superior at block
ends gives zero, and the largest intermediate error is bounded by
e_start+Σb. This proves sufficiency.

A single exploration pulse can open an empty row. With bounded β,
persistent exposure, α=1 and constant f>0, convergence then requires
and is guaranteed by η→0. With βᵢ=i (i≥1), full exploration at
powers of two and zero otherwise still suffices, since Σs diverges
but the contamination sum over those powers converges. Conversely
βᵢ=i² can prevent convergence even with perfect verification and no
new injected errors. For that example the tail of Σs is bounded by
the telescoping series Σ 1/[i(i−1)]. A finite visit count or a
noninformative channel falls outside this guarantee.

The criterion holds pathwise for every allowed sequence of channel
parameters. It makes no claim about equivalence to stochastic
AdamW, a verifier whose errors depend on which alias is proposed,
shared attention parameters or generalization to deeper programs.
