# When a better verifier score selects a worse program

These propositions concern an explicit probability model. [Exact
certificates](certificate.py) check its polynomial signs, roots and trajectory
enclosures. [Tests](../../tests/test_llm_rsi_law.py) enumerate small joint laws
without the selection formula. None of this implies that SGD on unseen prompts
implements the population map.

## 1. A finite search boundary

Fix the history and one prompt. Draw N independent pairs (program, grade).
Let p be program validity. The grade 2 and grade ≥1 probabilities are (c,a)
given validity and (d,f) given error. Thus the binary false positive and false
negative rates are f and 1−a. Write H=pc+(1−p)d, A=pa+(1−p)f, U=1−H, R=1−A.
Ties go to the first maximum, including complete rejection.

A valid top winner in position i requires i−1 preceding non-top grades and
has mass pc U^(i−1). A valid middle winner requires preceding rejections and
no subsequent top and has mass p(a−c) R^(i−1) U^(N−i). A valid zero winner
must be first. Summing disjoint events gives

    Q_N = p [ c Σ_{i=0}^{N−1} U^i
              + (a−c) Σ_{i=0}^{N−1} R^i U^(N−1−i)
              + (1−a) R^(N−1) ].
    selected acceptance = 1−R^N.

This polynomial covers zero grade masses and endpoints. Conditioned on the
largest grade j of positive mass, the winning item has that grade's class
precision π_j, by independence. The three maximum probabilities are 1−U^N,
U^N−R^N, R^N. Subtracting two consecutive expectations gives

    Q_{N+1}−Q_N = (π₀−π₁)(−A)R^N − (π₁−π₂)H U^N.

For the registered rates, π₁>π₂ and π₁>π₀ at 0<p<1 (cross-multiply
conditional masses). Since 0<R<U, the difference changes sign at most once,
from + to −. This is a finite N test, even when scores drift between rounds.
A drift within the slate, shared verifier randomness or correlated rollouts
invalidates the product law. Duplicating one sample N times leaves Q=p.

**No binary confusion matrix alone determines the direction.** Keep a=15/16,
c=1/32, f=3/8, p=1/2, N=8. Moving only wrong middle grades up to the top
cannot rescue a wrong winner. It can displace a valid middle winner with
positive probability for every strict increase of d. Rational evaluation
puts Q=p at d in (0.12779185,0.12779186). At d=0, Q≈0.74184. At d=1/4,
Q≈0.33933. The two verifiers have the same acceptance and FP/FN rates at
N=1. Even without a top grade, iid validity is essential.

**Exact registered crossover.** Let G_N=(Q_N−p)/(p(1−p)), extending by
cancellation at the endpoints. To check signs, expand a polynomial of degree
m in the nonnegative basis Bᵢ=choose(m,i)p^i(1−p)^(m−i). These sum to one.
The identity p^j=Σᵢ≥ⱼ choose(i,j) Bᵢ/choose(m,j) follows by cancelling
factorials and summing the remaining binomial. Differentiating gives m times
the degree-(m−1) basis applied to successive coefficient differences.
[The certificate](certificate.py) uses only rational coefficients.

- G₂=87/256. G₃ is strictly positive and G₃−G₂ crosses at 124/655.
  G₄−G₃ is strictly negative. Thus the optimum is N=3 below that switch
  and N=2 above it, with a tie at equality.
- G₄ and G₅ decrease through zero at p in (0.72379977,0.72379978) and
  (0.22150832,0.22150833). G₆<0 and G₈≤−22023075/67108864<−0.32.
  The single-change argument extends the reversal to all N≥6. Meanwhile
  acceptance increases strictly towards one.
- Capping merges the positive grades. Substitute c=d=0 and sum the powers,
  or subtract the rejection fallback from the geometric sum. The result is
  Q_N−p=p(1−p)(a−f) Σ_{i=0}^{N−2}R^i. Its sign for N≥2 and interior p is
  exactly that of a−f. Capping preserves proposal pass flags and the event that
  any candidate passes. It can change selected false acceptance. It need not give a small acceptance gap. Under the fixed
  channel, as N grows that gap tends to 2(1−p)/(2+3p).

## 2. From selection to recursion

Let the prompt law be μ_g. Within each exposed prompt, let D_g be the selected
program distribution and Z_g an anchor with validity z. The ideal update
minimizes cross-entropy on αD_g+(1−α)Z_g plus β KL(P_g || P), β≥0.
Collecting the coefficients of −log P gives total mass 1+β. Normalizing those
coefficients minimizes the objective, since the excess equals (1+β) times
KL of that normalized law to P, nonnegative by −log t≥1−t. Thus

    P' = [αD_g+(1−α)Z_g+βP_g]/(1+β)
    p'−p = [α(Q_N−p)+(1−α)(z−p)]/(1+β).

For finite samples the same identity uses the observed fractions and winner
frequency. The population identity conditions on history, with per-prompt
rates and N allowed to change. An unexposed row has no data term. A retention
rule may keep it unchanged. Transferring the exposed-row equation to a
parameter-sharing neural network is a separate, falsifiable extrapolation.
Reversing KL arguments changes the optimizer.

For z=1 and p<1 the exact sign is that of 1−α+αpG_N. If G_N<0 the
critical α is 1/(1−pG_N). Finite β changes speed, not this sign. At the
registered N=8 all coefficients of G₈ are negative and decreasing. Thus pG₈
decreases strictly from zero. Its endpoint gives the sharp global boundary

    α* = 274877906944 / 522651217075 ≈ 0.52592991.

For 0≤α≤α* all initial p converge upwards to one. For α*<α<1 there is
exactly one interior fixed point. At α=10/13 it lies in
(0.47598046,0.47598047). To prove convergence, couple draws by uniforms.
Replacing a wrong candidate by a valid one cannot change a valid winner to
an error, whatever its new score. Q_N is increasing in p. The projection is
therefore order-preserving and cannot overshoot a fixed point. The drift
sign and continuity yield the stated limits from p<1. The state p=1 always
stays there. At α=1 all p<1 converge to zero in this channel.

**Support, mixing and curriculum.** Even a perfect selector cannot recover
a missing valid program from self-samples alone. More generally D_g is
supported on P_g. With α=1 no exact projection adds support. With perfect
anchors, capping, a≥f and row exposure in a fraction e_g of a retained update,
the error satisfies

    1−p_K ≤ (1−p_0) ∏_{g<K} [1−e_g(1−α_g)/(1+β_g)].

This follows by substituting Q≥p and mixing back 1−e_g of the old row.
It is tight for a=f or N=1. The product vanishes if the summed effective
anchor weights diverge (use 1−x≤exp(−x)), or a factor is zero. If the sum
is finite with no zero factor, the tail has x≤1/2 and log(1−x)≥−2x, so
neutral selection can stall below one. This distinction matters when
curricula stop visiting a row or old data accumulate. At fixed α<1 and
finite constant β, full exposure gives geometric error decay for capping.

On a fixed prompt, independent-budget discovery is D_b(p)=1−(1−p)^b.
It increases strictly with p, but its gain is bounded by the remaining
miss probability. No bounded metric can grow by a fixed positive increment
forever. Average pass@1 can rise while pass@64 falls, for instance on two
prompts going from (0.1,0.1) to (0.5,0). A positive softmax probability also
does not certify usable mass. We track threshold crossings and surviving
discoveries separately from the average.

## 3. An adaptive verifier with two basins

This calculation assumes **one homogeneous population**, deterministic
population feedback, full exposure and the registered α=10/13, β=1/2, N=8.
Let y be last round's selected validity, d=3/8−y/4 and f=d+1/8. Set
q=Q₈(p,d). Then

    y' = q,     p' = B + A₀ q + C p,
    (B,A₀,C) = (2/13,20/39,1/3).

The square maps into itself. Both coordinates increase weakly with p and y.
For y, increasing it demotes wrong grades using one uniform per candidate.
For interior p, both partials of q are strictly positive. With a single
valid middle winner and an earlier wrong candidate poised to demote, changing
y strictly helps to first order. Changing p can replace a winning error when
all other candidates reject. Both events have positive density.

**All trajectories converge.** Once consecutive states are coordinatewise
ordered, isotonicity keeps them ordered and the coordinates converge. While
successive differences have opposite signs their orientation cannot reverse.
Indeed Δp_next=A₀Δy_next+CΔp. If Δp>0 and the next Δy is nonnegative,
then the next Δp is positive. The reversed argument covers Δp<0. An orbit
that never orders therefore has two bounded monotone coordinates as well.

At a fixed point y=(p+α−1)/α. Along this line R,U have degree at most two
in p, so q has degree at most 15. Sixteen distinct rational evaluations
determine it exactly. Cancel the known root 1 in
L(p)=1−α+αq(p,(p+α−1)/α)−p. Exact real-root counting, sign brackets and
a square-free check yield two simple interior roots,

    p_low ∈ (0.322717371170840, 0.322717371170841)
    p_mid ∈ (0.820151050725490, 0.820151050725491).

The third is p=1. The signs of L are +,−,+. At the middle point
det(I−J)=−(1−C)L'(p_mid)<0 for the Jacobian of the two-coordinate map.
Indeed J has rows (C+A₀q_p,A₀q_y) and (q_p,q_y). Its characteristic
polynomial is negative at one, positive at zero (Cq_y>0), and positive
at sufficiently large argument. The larger eigenvalue λ exceeds one.
A positive left eigenvector exists directly, e.g. (q_p,λ−C−A₀q_p),
since the characteristic polynomial at C+A₀q_p is negative.

Two distinct ordered states cannot both converge to the middle point. Their
nonzero ordered difference persists (strict p dependence or interior y
dependence). Near the middle point the weighted difference, using that left
eigenvector, expands by a factor >1 by continuity and integration along
the segment between them. This contradicts convergence. This argument is
needed only for states with distinct p or with interior p. Distinct y at
p=0 or 1 can coalesce in one step and never reach the middle limit.

A state strictly below the middle point in both coordinates must therefore
reach the low limit. One strictly above reaches one. Those two basins are
open relative to the square because eventual strict comparison is witnessed
in finite time. On the line d₀=1/4, y₀=1/2, continuity, order and the two
distinct endpoint basins leave exactly one separating initial p. Iterating
outward-rounded rational bounds at 40 decimal places certifies it lies in

    (0.85289934, 0.85289935).

The lower endpoint's upper enclosure is below the middle point within six
steps. The upper endpoint's lower enclosure is above within seven. The
rounding direction is valid because both coordinates are isotone.

**Temporary intervention.** At the low fixed point, two consecutive capped
rounds followed by ranking still return to the low limit. Three consecutive
capped rounds followed by ranking converge to one. Five initial capped
rounds suffice from *every* state and four do not, as witnessed from (0,0).
This uses the same strict-comparison test after propagating enclosures
through the capped map. It proves a threshold for an initial block of
interventions only. Finite batches can cross either phase boundary and
heterogeneous prompts share the verifier. Neither case inherits these
deterministic limits without a separate argument.
