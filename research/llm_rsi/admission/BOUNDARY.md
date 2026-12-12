# A search-wide limit on repeated verification

**Question.** Can a binary filter keep the gap between selected acceptance
and actual validity at most ten percentage points, for every starting
validity and search width 1…64? The original capped judge misses this
target at low validity. We solve a restricted design problem from its
conditional grade probabilities. This is a population calculation. It says
nothing by itself about learned judges, coverage or neural improvement.

## Experiment and loss

Each candidate is valid with probability p. The original grade is 2, 1
or 0. A valid answer gets grade 2 with probability 1/32 and passes with
15/16. A wrong answer gets grade 2 with probability d in [1/8,3/8] and
passes with d+1/8. The **middle** grade therefore has probabilities
u=29/32 and v=1/8 respectively, even as d changes.

For each candidate the filter sees exactly m grades. With probability ρ
one grade is copied m times. Otherwise all grades are independent given
the class. The copy event is independent of the grading draws. This is a
specific model of dependence, not a reduction of arbitrary dependence to
a correlation coefficient. A fixed, possibly randomized function of the
candidate's grade vector decides whether to admit it. It cannot consult
the task, labels, a slate, other candidates, the latent copy flag, ρ or p.
Use independent coins, panels and candidates within a slate. Return the
first admitted proposal or, failing that, the first proposal. The reported
acceptance is the event that any proposal passed. No abstention is silently
dropped. The filter must work at every 0≤ρ≤R.

Let a and f be the resulting conditional true and false admission
probabilities. For one width N, the signed gap is

    A_N − Q_N = P(admitted wrong winner) − P(rejected correct winner).

The first event entails at least one admitted error and so has probability
at most 1−(1−(1−p)f)^N. The second entails a rejected correct first
proposal, of probability p(1−a). Consequently

    sup_{p∈[0,1], 1≤N≤64} |A_N−Q_N| = max(1−a, 1−(1−f)^64).

Equality for each term is witnessed by p=1,N=1 and p=0,N=64 respectively.
With arbitrary cross-candidate dependence, 64f is still an upper bound
on the first term by the union bound. We use independence for the sharp
necessity. Write δ=1/10 and b=1−(1−δ)^(1/64) ≈ 0.001644903718. The exact
independent requirement is a≥0.9 and f≤b. The all-correct endpoint at
width one matters. A filter rejecting everything fails it.

## Five calls without copying, 25 with 5% copying

At d=7/24 both classes have probability 1/3 of grade 2 **conditional on
a non-middle grade**. In an independent panel, any vector with j middle
grades has likelihood ratio

    L_j=(u/v)^j ((1−u)/(1−v))^(m−j).

It increases with j. Moving equal wrong-class probability of admission
from a lower ratio to a higher one increases power. Thus at fixed false
budget the optimal rule fills counts from largest down, with a possible
last coin flip. This proves an upper bound for the original three-grade
problem at this one allowed d. With m=4 and even a relaxed budget 0.001646,
the power is at most 0.731754. Fewer calls can be simulated by ignoring
extra grades. For five calls, admitting at least four middle grades gives
f=9/8192 and 1−a=608517/8388608. Both the sharp condition and the union
bound pass. This proves the fixed-panel minimum at R=0.

With copying, this simple rule has f=(1−ρ)9/8192+ρ/8. Its sensitivity
stays above 0.9. Its gap first exceeds the limit just above
ρ=(b−9/8192)/(1/8−9/8192) in (0.00440891,0.00440892). Other five-call
rules do slightly better.

For R=1/20, define G=(1−R)u^m+Ru. Consider the disjoint events of all
middle votes and of copied non-middle votes. Their combined valid-class
probability is G+R(1−u). The first has likelihood ratio ≤G/(Rv).
Even if the second event were identified, it has ratio 3/28 at d=7/24.
Thus the admitted valid mass on these events is at most bG/(Rv). At m=24

    FN ≥ G+R(1−u)−bG/(Rv) > 0.10397.

The bound still holds after relaxing b to 0.001646. Ignoring extra calls
preserves both components of the copy mixture. Hence m≤24 cannot suffice.
At m=25 admit **14…24 middle votes**, and admit a unanimous middle vote
with probability **31/125**. Otherwise reject. For middle probability x,

    T(x,ρ) = (1−ρ) Σ_{j=14}^{24} C(25,j)x^j(1−x)^(25−j)
             + (31/125)[(1−ρ)x^25+ρx].

Checking the two endpoints of this affine function gives FN≤0.099737
and f≤0.001550248. Even 64f<0.10. An all-middle panel can be less
informative than a nearly unanimous one because copying puts extra wrong
mass at unanimity. This construction is robust to d throughout the stated
range and independent changes of ρ within the bound for either class.
A shared error process across candidates need not obey the sharp formula.

## Finite thresholds and the infinite-compute barrier

[The certificate](boundary.py) brackets the largest admissible R to
10⁻¹⁰ for each listed m. Here are a few of the [exact intervals](brackets.json).

| Calls | Feasible R | Excluded R |
|---:|---:|---:|
| 5 | 0.0051537373 | 0.0051537374 |
| 8 | 0.0146057727 | 0.0146057728 |
| 16 | 0.0233053743 | 0.0233053744 |
| 24 | 0.0472021459 | 0.0472021460 |
| 25 | 0.0516131626 | 0.0516131627 |
| 48 | 0.1049821504 | 0.1049821505 |
| 128 | 0.1119229103 | 0.1119229104 |

For the lower end, a rational randomized count rule meets both constraints
at 0 and R. Affinity fills the interval. For the upper end, keep only
the wrong-class constraint at R and the valid-class requirement at one
of 0 or R. At d=7/24 let T_j and F_j denote the two count probabilities
under these two possibly different copy rates. At j>0 the likelihood ratio
is constant within each count, including j=m. At j=0 the independent
component has ratio at most (3/28)^m/(1−R), and the shared contribution
has ratio at most 3/28. These bounds apply to each ordered vector. For any
price λ≥(3/28)/(1−R), subtract λ times the false rate from the power.
Each positive count can contribute at most its positive surplus and count
zero cannot help. Thus every rule obeys

    power ≤ λ b + Σ_{j=1}^m max(0,T_j−λ F_j).

The program checks this upper bound is strictly below 0.9 using an
outward-rounded b. It uses the last fractional likelihood ratio as λ.
A search only locates candidate witnesses. The witnesses themselves
settle the two endpoints. A rule that works up to R automatically works
on any shorter interval.

**As m grows without bound**, a shared draw still has class likelihood
ratio at most u/v=29/4 at d=7/24. Even granting perfect decisions on the
independent component yields power at most 1−R+(u/v)b. Thus

    R < R∞ = δ+(u/v)b ≈ 0.111925551953

is necessary for a finite panel. Equality cannot be attained. It would
require accepting every possible valid independent vector, all of which
also have positive wrong-class probability. For sufficiency pick a coin
t in [0,1] with Rvt<b and R(1−ut)<δ. Such t exists by the strict bound
(t=0 works when R<δ). Admit a strict majority of middle votes except at
an all-middle panel, where the coin applies. Reject a zero count.
In the independent component the count
fraction has mean x and variance x(1−x)/m. On the wrong side of 1/2 the
squared deviation is at least (x−1/2)², so error is bounded by that variance
divided by (x−1/2)². The chance of an all-middle panel is x^m. Both terms vanish.
The endpoint constraints therefore hold at some finite m and, by affinity,
throughout [0,R]. An explicit 128-call witness already covers R=0.1119.

## What the guarantee buys in feedback

For independent binary admissions, the [search identity](../THEORY.md)
gives Q_N−p=p(1−p)(a−f) Σ_{j=0}^{N−2} (1−pa−(1−p)f)^j.
Any passing panel has a−f≥c=0.9−b>0. With arbitrary histories, N≥2,
perfect anchors, synthetic share α_g and a fraction e_g of an exposed
population update at KL coefficient β_g, write h_g=e_g/(1+β_g). Then

    (1−p_{g+1})/(1−p_g) ≤ 1−h_g[(1−α_g)+α_g c p_g] ≤ 1−h_g c p_0.

The second inequality uses monotonicity along the trajectory. It holds
until p=1, which stays fixed. Conversely the error can shrink by at most
a factor leaving 1−h_g of the previous error, since the updated validity
cannot exceed one. For 0<p₀<1 and all h_g<1, convergence to one therefore
holds **iff** Σ h_g diverges. Multiply the factors and use log(1−x)≤−x
and log(1−x)≥−2x for x≤1/2 on the tail. At p₀=0 pure self-sampling
stays at zero. A full replacement by perfect anchors is an exception to
the necessary condition. This is an exposed-row population result.
Shared neural parameters, finite winners, unvisited rows and correlated
candidate sampling need separate tests.

## The safer filter can choose worse programs

Compare the concrete 25-call and five-call rules at ρ=0.05. On any
0<p<1 the safer rule selects **less** valid mass at N=2. At N=8 it loses
below p≈0.1009974882 and wins above that point. At **every N≥10** it
wins throughout the interior. This concerns expected winner validity,
with a larger number of verifier calls for the safer rule. There is no
claim of a free improvement.

To check this, set t=p/(1−p) and multiply the normalized gain by
(1+t)^(N−2). For a binary rule the resulting polynomial is

    (a−f) Σ_{j=0}^{N−2} [(1−f)+(1−a)t]^j (1+t)^(N−2−j).

Subtract the five-call polynomial from its 25-call counterpart. At N=2
the constant is negative. At each N=3…9 exact expansion gives a negative
constant and all other coefficients positive, hence one positive root.
The certificate isolates each root in p. At N=10 every coefficient is
positive. For fixed p the successive summand differences before this
change of variables are c₂₅ r₂₅^j−c₅ r₅^j where c=a−f and r=1−f−pc.
Both a and f are smaller with 25 calls, so r₂₅/r₅>1. Once a summand is
positive, every later summand is positive. A positive partial sum by
N=10 proves the assertion for every larger width. Equalities at p=0,1
are automatic. The crossover is about selection at fixed p. A learned
policy can change p, and the difference can be small on rare successes.
