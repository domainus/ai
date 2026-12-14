# 54I · What does a scoring rule reward when it revises itself?

Suppose we choose between two ways of training by comparing their
results. We then use that **same** comparison to change how we grade
the next pair. What incentive does this create?

For an exact inner maximizer with Gaussian trials, self-comparison
reduces the expected gain from selecting on the trial noise. At small
noise this favors a wide decision region. In a finite menu the policy
at its center can have the worst possible success rate. We can price how
much independent evidence changes the global outcome. Local learning
can require much more.

## 1. The stopped update has an exact potential

Let each policy return a vector y in a fixed compact set K. Its first
coordinate, or more generally e·y for a fixed unit vector e, measures
the objective we care about. An exact learner picks a maximizer Y(z)
of z·y, breaking ties measurably. Write h(z)=max z·y. Use unit scoring
rules x, trial noise s>0, and standard normal Z. Let

    F(x) = E Y(x+sZ),    H(x) = E h(x+sZ),
    G(x) = H(x) − x·F(x) = s E[Z·Y(x+sZ)].

In this section all functions except h and Y depend on s. Compare
the two trained policies at x±sZ using the incumbent scoring rule x,
optionally adding an external score with weight b≥0. Multiply the
comparison by Z/(2s) and average. The grader is held fixed across
the two trials. Work with the expected field and its orthogonal
projection on the unit sphere.

**Theorem 1.** The field before projection is exactly

    E Z [(x+b e)·(Y(x+sZ)−Y(x−sZ))]/(2s)
      = DF(x)ᵀ(x+b e) = ∇[b e·F(x) − G(x)].

In particular G≥0, G=s² ΔH and the radial component of the
unanchored update is nonnegative. On the sphere the projected flow
increases the displayed potential at the squared speed of the flow.

**Proof.** h is convex and Lipschitz. Its gradient equals Y almost
everywhere because any maximizer is a subgradient. Thus F=∇H. The
Gaussian density derivative gives both the antithetic identity
and G=s² tr DF. Differentiating x·F−H cancels F. Convexity gives
DF positive semidefinite. Orthogonal projection gives the rate
statement. The argument also works averaged over random training
sets with uniformly bounded K, each having its own menu. ∎

**Finite noise.** This need not maximize the chance of retaining
the same choice. Take vertices (0,0), (100,0), (0,1) and s=.1.
Both x=(−√.9999,−.01) and x′=(−.2,−√.96) select the origin.
The retention probability Φ(−10x₁)Φ(−10x₂) rises from .540 to .977.
Yet G(x)<.04 by summing the two one-dimensional upper bounds in
(1) with their respective lengths and distances. G(x′)≥10 φ(2)Φ(√96)
by the contribution on the negative vertical ray alone, over .539.
The unanchored potential prefers the first rule.

**Limits.** The theorem concerns a stopped comparison, not the full
derivative of x·F. The noise occurs in the grading coefficients,
before exact maximization. For a bounded arbitrary learner with
smoothed response T, the update still equals DTᵀ(x+b e), but now
equals the gradient of (x+b e)·T−H **plus F−T**. Around a closed
curve its circulation is −∮ T·dx. A noisy learned solver need not
follow a potential. Finite updates need not increase one.

## 2. How much external evidence matters globally?

Take the distinct vertices y_i of a polytope, N≥2 of them. In the
closed cone where i wins put

    L_ij = ‖y_i−y_j‖,    n_ij = (y_i−y_j)/L_ij,
    d_i(x) = min_{j≠i} n_ij·x,    a_i = max_{‖x‖=1} d_i(x).

The maximum is positive by strict separation and has a unique center
u_i. Two different maximizers would have a midpoint of smaller norm
that we could scale up. Write φ for the standard normal density and
m_i=e·y_i. For every x in this cone, with d=d_i(x),

    min L · s φ(d/s) ≤ G(x) ≤ (N−1) max L · s φ(d/s).   (1)

For the upper bound subtract the mean-zero s Z·y_i. When j is
chosen we have −Z·n_ij ≥ d/s. Sum the truncated normal first
moments. For the lower bound take a nearest j. When t=−Z·n_ij>d/s,
the chosen k beats i at the perturbed score by at least L_ij(st−d).
At x, i beats k by at least (min L)d. Adding gives
s Z·(y_k−y_i) ≥ (min L)st. The integrand after subtraction is
nonnegative also on the complement. This proves (1).

**Theorem 2.** With b=0, limit points of globally optimal rules as
s decreases to zero are centers of cones with largest a_i. With any
fixed b>0 they are centers of largest a_i **among best external
vertices**. More generally if

    b = exp(−t²/(2s²) + o(1/s²)),   0<t<max a_i,

and no a_i equals t, the limiting external score is the best m_i
among a_i>t. If t>max a_i the unanchored center conclusion holds.

**Proof.** Equation (1) proves the unanchored case and excludes
d<t−δ for every fixed δ>0 in the intermediate case by comparison
with a center of radius >t. Off the boundaries a Gaussian crossing
has probability at most (N−1) Pr{Z₁≥d/s}. Thus e·F
converges to m_i uniformly for d bounded below. Divide the potential
by b and compare with each eligible center, where G/b tends to zero.
If t>max a_i, b is uniformly negligible compared with G. For fixed
b, minimize G+b(max m_i−e·F). At the widest best center both terms
together are O(s φ(a_i/s)) by the normal tail bound. Neither term is
negative, so (1) forces at least that margin in the limit and the
second term forces a best vertex. ∎

## 3. The coefficient at the transition

Let I be the rivals active at u_i, those with n_ij·u_i=a_i. Define

    K_i = inf_{v perpendicular to u_i} Σ_{j in I} L_ij exp(−a_i n_ij·v).

Then the minimum of G on the unit part of cone i is

    (K_i + o(1)) s φ(a_i/s).                                     (2)

In particular 0<min L≤K_i≤Σ_{j in I} L_ij. At the critical scale
b=c s φ(t/s), c>0, 0<t≤max a_i, take the maximum of

* c m_i for a_i>t,
* c m_i−K_i for a_i=t.

This gives the limiting optimum divided by s φ(t/s). A unique
winning vertex fixes the limiting external score. Ties need not.

**Proof of (2).** For fixed i no two normals n_ij coincide, since
that would put a vertex strictly inside a line segment. Near u_i,
G equals

    s Σ_{j≠i} L_ij φ(n_ij·x/s)

up to o(s φ(a_i/s)), uniformly in a sufficiently small fixed
neighborhood. The sum counts each rival beating i. An error requires
two such wins. For correlation r<1 the sum of their two standard
normals has variance 2+2r. Both must exceed (a_i−δ)/s, giving
exponential rate at least (a_i−δ)²/(1+r)>a_i²/2 for small δ.
The same rate holds with a first-moment weight. On a double win
each of the two projections is positive and bounded by their sum.
Keep that sum as the weight and relax to its one-dimensional tail
before integrating. Opposite normals
cannot both win. Inactive rivals are also negligible there.

By (1) the minimum lies near u_i with d≥a_i−O(s²).
Writing x=u_i+s²v followed by normalization proves the upper bound
for each fixed tangent v and then for the infimum. For the reverse
bound let v be the tangent projection of x/s² at a minimizing x.
For active j put q=(n_ij·x−a_i)/s². Then q≤n_ij·v and q is bounded
below uniformly. The density ratio is exp(−a_i q−s²q²/2), at least
exp(−a_i n_ij·v)−o(1) uniformly. Restrict q first to a bounded
interval and bound both tails above by exp(−a_i q) as q grows.
This proves (2) without assuming an isolated set of contacting
directions or an attained infimum. The bounds on K_i follow from
(1) and v=0. At the critical scale the previous argument excludes
all a_i<t. Any subsequential maximizing limit has margin ≥t, so
its score converges to the corresponding m_i. Use (2) for each
remaining cone, giving the asserted maximum. ∎

## 4. An exact reversal and the role of initialization

Use e=(1,0) and three outcomes A=(0,0), B=(1,.2), C=(1,−.2).
With L=√1.04 the radii are 1/L at A and √((1+.2/L)/2) at B,C.
Only A loses, yet its cone is widest. Each has two active normals
symmetric about the center, so the infimum is twice the geometric
mean of the two edge lengths by balancing the exponentials.
At t=a_B the transition coefficient is 2√(.4 L)=1.277… .
Below it the limiting win rate is zero, above it one.

[Independent quadrature tests](../../../tests/test_rsi_phase3_shuttle_anchor.py)
check the field against both the potential and the outcome derivative.
In [the calculation](shuttle_anchor.py) each edge contributes
L_ij n_ij n_ijᵀ φ(x·n_ij/s) Φ(x·r/s)/s to DF. Indeed the piecewise
constant maximizer jumps by L_ij n_ij across the boundary ray with
unit direction r. Integrate its Gaussian density along that ray.
Φ denotes the standard normal CDF. Comparing the **local minima of
G** in a neighborhood of each center gives the following finite
ties. These are diagnostics of (2), not finite global optimizations.

| Noise s | External coefficient b to tie | b / (s φ(a_B/s)) |
| ---: | ---: | ---: |
| .25 | .00099412 | 1.19249 |
| .20 | .00005710 | 1.26299 |
| .15 | 1.29458e−7 | 1.27932 |
| .10 | 5.25953e−15 | 1.27851 |
| .05 | 2.88159e−54 | 1.27766 |

**Local learning can still fail.** In dimension at least two with outcomes at
distance L, take n pointing to the better one and u=e·n>0. Let d=x·n.
Using F=y_bad+L n Φ(d/s), the projected flow satisfies

    d'=(1−d²)(L/s) φ(d/s)(d+b u).

Every interior start below −b u goes to −1. Every interior start
above it goes to +1. To eliminate the wrong open basin takes b≥1/u,
independent of s. The antipode itself remains fixed for every b.
This concerns a different, two-outcome menu. For these two choices
any b>0 selects +1 globally by symmetry and the minimum G at the
poles. Near either pole the normal density can make motion very
slow. None of these results guarantees that an approximate fit
improves its successor. Always compare the learned update against
grading entirely by verified success.
