# When can a rare answer disappear permanently?

An ideal [expected-loss update](../exploration/BOUNDARY.md) can improve
validity on every visit and still give the wrong prediction about a
finite learner. This section identifies the exact infinite-time
boundary for a family of **empirical** updates. It then gives two
finite bounds showing how little a short trajectory can say about that
limit. [Executable checks](certificate.py) accompany the proof.

## Process

Consider one exposed first transition after its last exploration pulse.
The state before visit t=1,2,… is correct mass pₜ with 0<p₁<1. No
further anchors or exploration enter this row. Given the past, draw B
independent slates of N iid proposals. Verify independently between
candidates with a binary rule of sensitivity a and false admission f,
constant within each class for the visit. Keep the first pass in each
slate. Let K be the number of passes **kept** and U the number of
correct ones. Use the empirical loss averaged over all B slates with
rejected CE terms zero and KL(old || new) weight β=t/c on the entire
batch. Summing CE coefficients gives the update

    pₜ₊₁ = (t pₜ + c U/B)/(t + c K/B).

Splitting a kept token's unit weight between equivalent aliases leaves
this formula intact. Assume N,B are bounded positive integers,
0<c_min≤c≤c_max<∞, 0≤f<a≤1 and a−f≥γ>0. We allow all these quantities
to be chosen before each visit from the recorded history. Use standard
Borel observation and controller spaces, so conditional laws exist. Unless
otherwise indicated, a schedule in the first result is deterministic.
The proof uses real arithmetic. A finite-precision neural network need
not obey this process for arbitrarily long horizons.

An initial pulse at visit one puts the next visit at two. Removing a
finite prefix does not change the convergence criterion. It still
requires an interior state after the pulse. If p starts at zero, an
unsuccessful pulse can leave it at zero, which is absorbing without
further exploration.

## The boundary

Write Fₜ=1−(1−fₜ)^Nₜ and

    W₁=1,    Wₜ=exp(−Σ_{j<t} cⱼ Fⱼ / j).

**Theorem.** For a deterministic schedule the policy converges almost
surely to one **iff Σ Wₜ diverges**. Otherwise both zero and one have
positive probability. In particular for constant parameters the safe
side includes cF=1. The batch size, under its boundedness hypothesis,
can change the probability of collapse but cannot move this boundary.

Indeed Σ_{j<t} 1/j differs from log t by a bounded amount, by comparison
with the integral on each unit interval. Thus Wₜ is between positive
constant multiples of t^(−cF) for constant parameters. Comparing the
sum to the integral of x^(−cF) proves the stated cutoff. For example,
if cₜFₜ=1+λ/log t eventually, λ≥0, the extra sum differs from
λ log log t by a bounded amount by the same argument starting at t≥3.
Then the test is Σ 1/[t(log t)^λ], which diverges exactly for λ≤1 by
substitution. Just knowing the limiting product cₜFₜ can be insufficient.

### 1. Almost sure endpoints

Given the past, abbreviate p=pₜ, z=ap+f(1−p), S=Σ_{j=0}^{N−1}(1−z)^j
and A=zS. Since every finite p is interior, z>0. Each slate contributes
a correct pass with probability apS, a wrong pass with probability
f(1−p)S and no pass otherwise. Thus K is binomial with mean BA and
conditional on K the mean of U is K·ap/z. Weighting the improvement
ap/z−p by the empirical synthetic weight gives

    E[pₜ₊₁−p | past]
      = E[cK/(Bt+cK) | past] · (a−f)p(1−p)/z
      ≥ [c/(t+c)] γ p(1−p).

Here K≤B and A≥z. The expected sum of these lower bounds is at most
1−p₁ by telescoping. Hence Σ pₜ(1−pₜ)/t is finite almost surely.
Also |pₜ₊₁−pₜ|≤c_max/t. A path that stays inside a compact subinterval
of (0,1) eventually would spend infinite harmonic mass there. A path
visiting its interior infinitely often while leaving a slightly larger
interior interval must cross a fixed distance infinitely often. Each
such transit costs a positive amount of harmonic mass inside the larger
interval, since jumps vanish. This contradicts the finite sum. Apply
to countably many rational interior intervals. The vanishing jumps
also prohibit alternating between neighborhoods of zero and one.
Consequently p converges to one of the endpoints. Its mean is
nondecreasing, so success probability is at least p₁.

### 2. Collapse requires a last correct proposal

To rule out an infinite series of tiny successes on a collapsing path,
fix a time t. Write Hᵢ for the history just before visit i. For i≥t let

    Gₜ=1,    Gᵢ₊₁=Gᵢ E[pᵢ₊₁ | Hᵢ]/pᵢ,    Mᵢ=pᵢ/Gᵢ.

G is predictable at each step and nondecreasing. By construction
E[Mᵢ₊₁ | Hᵢ]=Mᵢ. The conditional second moment of the increment is
at most C Mᵢ/i² with C=c_max²(N_max+1). To see this, the centered
conditional variance of pᵢ₊₁ is at most E[(pᵢ₊₁−pᵢ)² | Hᵢ].
In the numerator (U/B−pK/B)²≤U/B+p². Also E[U/B | Hᵢ]≤N_max pᵢ.
Divide by Gᵢ₊₁²≥Gᵢ≥1. Cross terms between centered increments vanish
by conditioning on the later history. For every m≥t it follows that

    E[Mₘ² | Hₜ] ≤ pₜ² + 2C pₜ/t,

using Σ_{i≥t} i⁻²≤2/t by integral comparison. G has a limit, possibly
infinite, so M has a limit and is bounded by one. Its limit is zero
on collapse. Bounded convergence and conditional Cauchy–Schwarz give

    P(success | Hₜ) ≥ pₜ²/(pₜ²+2C pₜ/t) = t pₜ/(t pₜ+2C).

For any ε>0 consider the first t≥m with pₜ≤1/2 and t pₜ≥ε. Sum this
bound over its possible finite times. The probability of success and
such a time is at least ε/(ε+2C) times the probability it exists.
As m grows the former tends to zero, since successful trajectories
eventually stay above 1/2. Therefore on collapse t pₜ→0 almost surely
(use ε=1/k). Each U>0 would give (t+1)pₜ₊₁≥c_min(t+1)/[B_max(t+c_max)].
Thus a collapsing path has only finitely many correct admissions.

Here is the conditional event argument needed to pass from admissions
to proposals. For adapted events with predictable probabilities rᵢ,
the probability of finitely many occurrences and Σrᵢ infinite is zero.
From any fixed start multiply the indicator of no events so far by
exp(Σrᵢ). Its expectation stays ≤1 because (1−r)exp(r)≤1. Thus the
probability of no events forever with divergent sum is zero, by taking
a lower limit, then taking the countable union over start times. In
the other direction count occurrences only while the cumulative sum
including the current rᵢ is ≤L. Their expected number is at most L,
by conditioning, hence finite almost surely. A countable union over
integer L covers every path with finite sum.

The chance of a correct admission at a visit is at least γpₜ from
the first candidate alone. The chance of any correct proposal is at
most B_max N_max pₜ by a union bound. Applying both implications shows
that collapse requires finitely many correct proposals almost surely.
Conversely finitely many correct proposals rule out success by the
same argument with probability at least pₜ. Up to null events,
**collapse is exactly eventual absence of correct proposals**.

### 3. An auxiliary process with all proposals wrong

Fix a starting visit m and its real history. Run a counterfactual tail
where proposals are forced wrong. Initialize xₘ=pₘ. At each visit use
the schedule for this history and draw Lₜ with conditional law
Binomial(Bₜ,Fₜ). Put

    xₜ₊₁ = xₜ / (1 + cₜ Lₜ/(Bₜ t)).

For adaptive rules, also draw any other observed marks from their
conditional law given all errors at that visit, with the correct
dependence on Lₜ. Include fresh controller randomness as usual. By
multiplying conditional probabilities over finite prefixes, then
taking the decreasing limit, the conditional probability of no correct
proposal from m onward is exactly

    E_aux [ ∏_{t≥m} (1−xₜ)^(Bₜ Nₜ) ].

The product is positive exactly when Σ xₜ is finite. Indeed
x≤−log(1−x)≤x/(1−xₘ) for 0≤x≤xₘ<1 by integration. The multiplicities
are bounded above and below.

Expanding log(1+y), the difference from y lies in [−y²/2,0] for
y≥0, again by integration. The accumulated second-order remainders
in log x are absolutely summable. The other error is the sum of

    cₜ (Lₜ/Bₜ−Fₜ) / t.

These centered increments have conditional variance ≤c_max²/t².
For completeness, the probability a partial sum starting at n ever
exceeds ε in absolute value is at most 2c_max²/(nε²). Stop the
finite sum on its first crossing, expand its second moment using
orthogonality of the stopped increments, and let the horizon grow.
For n=2^k the probabilities are summable. Thus for any fixed ε>0 only
finitely many such tail crossings occur, by the union bound on late
crossings. Taking ε=1/j proves convergence. Consequently xₜ divided
by the corresponding Wₜ on the auxiliary history tends to a strictly
positive finite value. Removing any finite prefix does not matter.

For deterministic schedules, ΣWₜ finite gives a positive probability
of no success even from m=1. When it diverges, every such tail has
probability zero. Part 2 and the countable union over m complete the
proof.

### 4. Predictable schedules need the right history

For feedback, the exact criterion is divergence **almost surely on the
auxiliary tail for every m and almost every reachable real prefix up to
m**. Necessity and sufficiency follow from the same product. A positive
conditional probability on a set of prefixes of positive probability
contributes positive risk. Success still has probability at least p₁
by part 1, so both outcomes then have positive probability. Two
counterexamples explain the quantifiers.

- Take B=N=1, a=1, f=1/2, c₁=1 and cₜ=1+2Kₜ₋₁ thereafter. On forced
  errors the preceding K values are fair coins, so the product cₜFₜ
  has mean one after the first tail term. The centered harmonic sum
  converges as above. Recovery is therefore almost sure. On real paths
  pₜ→1, so the conditional mean of K tends to one. Centered harmonic
  noise again converges. The weighted average divided by log t thus
  tends to 3/2 for cₜFₜ, and the realized W is summable. Requiring its
  divergence on successful realized paths would be too strong.
- Take B=N=1, a=1, f₁=0, c₁=1. Thereafter f=1/2 and c=4 if K₁=1,
  else c=1. Forcing errors from the outset never enters the risky
  regime. A real first pass occurs with probability p₁, after which
  the exponent is two and collapse has positive probability.

## A quantitative warning at the width boundary

For constants write d=cF and u₁=1, uₜ₊₁=uₜ[1−d/(t+c)].
In the auxiliary process L≤B gives E[xₜ₊₁ | past]≤xₜ[1−d/(t+c)].
Use log(1−x)≥(x/p₁)log(1−p₁) for x≤p₁ by concavity, then the tangent
lower bound for the exponential at its mean. For any finite horizon H,

    P(no correct proposal through H) ≥ (1−p₁)^(BN Σ_{t≤H} uₜ).

For d>1, (t+c−1)uₜ−(t+c)uₜ₊₁=(d−1)uₜ, so the entire sum is at most
c/(d−1). For B=1, c=10, p₁=10⁻⁵ and the registered 195-vote verifier,
at N=65 we have d≈1.01427544 and the exponent is below 45,533. The
probability of permanent collapse is **above 0.63**.

At N=64, d≈0.99947859, so recovery is almost sure. Nevertheless compare
uₜ with its d=1 value, 10/(t+9). Each factor has ratio
1+(1−d)/(j+9). Up to H=10⁴⁰ the sum of reciprocal denominators starting
at ten is at most log((H+9)/9)<90. As 1−d<1/1,900, the product of the
ratios is below exp(90/1,900)≤1/(1−90/1,900)<1.05. Thus Σuₜ≤945
and the probability of **no correct proposal through 10⁴⁰ visits**
is at least (1−10⁻⁵)^60,480>0.54. This is a lower bound on a
particular failure event. It is not a median time estimate for a
neural learner.

## Projection with a first exploration pulse

On its first visit, a public row has B in {60,112,113} and β=1/10.
If q≥1/16, each slate contributes +1, 0 or −1 to 2U−K. The chance
of +1 increases and the chance of −1 decreases with q, by coupling
each proposal's truth and pass uniforms. At fixed q the three
probabilities are aqS, (1−z)^N and f(1−q)S respectively. The condition
2U−K≥ceil(B/10) therefore suffices for p'≥1/2, with its least chance
at zero prior mass. There the condition is also necessary. Convolving
B copies of this three-point distribution and multiplying the
conditional lower bounds across cells gives 0.97578005 for width 7
and 0.99652337 for 8. The latter is the registered test. Extra
proposals can add a wrong admission on a previously rejected slate,
so we do not infer monotonicity of this event in width.

Subsequent visits have no exploration under pulse. The infinite-time
result assumes the policy for the first token is exactly the
projection, with no numerical drift and perpetual visits. The finite
neural test checks the one-step projection and transfer, and cannot
verify that infinite limit. The mixed and unseen contexts are never
used in computing the calibrated offset.
