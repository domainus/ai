# Finite uncertainty between interchangeable answers

Fix a semantic residue v and write w for the conditional probability
of emitting v+8 instead of v. The two tokens have identical effects
on the next input. Let H=4w(1−w). It is twice the chance that two
independent valid alias draws for this residue disagree. Its range
is [0,1]. It vanishes only when one alias has zero probability.

## The update

A public batch of B slates has Kᵤ admitted first answers of each
residue u. Let K=ΣKᵤ, X be the high-alias count for v, and p the
old semantic distribution. For KL weight β>0 minimize

    −Σᵤ (Kᵤ/B) log qᵤ + β Σᵤ pᵤ log(pᵤ/qᵤ).

The Lagrange equation is γqᵤ=Kᵤ/B+βpᵤ. Summation gives
γ=β+K/B. Positive p and the strictly positive diagonal Hessian
give the unique interior minimum. Put D=Bβpᵥ+Kᵥ. Then
qᵥ=D/(Bβ+K). Applying the same argument to both aliases separately
gives w'=(Bβpᵥw+X)/D. Replacing X by the convex combination
(1−λ)Kᵥw+λX gives

    w' = w + λ(X−Kᵥw)/D.

The formula is exact for a row of the probability table. The
implementation shifts both contextual logits of each pair by the
same amount to fit q at the first position. Elsewhere the context
still changes the total pair mass. At each novel input the final
logits of the two aliases are logsumexp(pair) plus log(1−w') and
log(w'). Exponentiating and summing removes w' exactly. The body
does not compute a table of correct answers.

## Condition on a semantic history

For the matched arms the first exploration switch samples only a
residue. All earlier and later Transformer inputs depend on previous
tokens modulo eight, so no sampled alias changes a future input.
Panel grades depend only on public correctness, state and separate
grade coins. The state depends only on previous selected correctness.
Selection uses the first accepted candidate or the first candidate
on total rejection. The latter gives no supervised challenge loss.
The challenge objective at position one uses semantic CE and KL,
and challenge suffixes receive only KL. The regular anchor stream is
independent of the sampled aliases. Consequently, fixing all training
randomness except proposal alias coins fixes the matched semantic
transcript, including every p and Kᵥ at every visit. This argument
fails if one trains on sampled suffix aliases, reads the surface
table in the optimizer or feeds the full previous token to the model.

Condition further on past alias coins. The selected high count has
law Binomial(Kᵥ,w) since every slate with this residue uses the same
row and independent new alias uniforms. Summing the indicators gives
E[X]=Kᵥw and Var(X)=Kᵥw(1−w). Thus

    E[w'] = w,
    E[(w')²] = w² + λ² Kᵥ w(1−w)/D²,
    E[H'] = H (1 − λ² Kᵥ/D²).

When Kᵥ=0 set w'=w exactly. Otherwise D≥Kᵥ≥1, so the multiplier
is between zero and one. Iteration gives H₀ times the product of
the multipliers, conditional on the entire semantic history. Keeping
λ=0 maximizes this conditional mean at each horizon. It preserves
the initialized conditional distribution, however unequal it was.
The comparison uses the correct public residue for diagnosis only.
It does not require estimating the private program probabilities.

For a fixed valid path, conditioning on validity fixes the sequence
of semantic inputs. The probability that two conditionally valid
programs have identical token strings is the product over positions
of w²+(1−w)². Divide its inverse by the number of equivalent strings
to get the registered collision fraction ∏ 1/(2−H). Changes in this
quantity need not improve the semantic success probability p*.
At a fixed retry budget k the model's analytic pass probability
1−(1−p*)^k is then unchanged, as is its coverage threshold.
The held-out sampler uses the common 16-token CDF. It can produce
different semantic draws from the same uniform under these three
policies. Exact mass equality does not require equality of the
sample estimators.

## Two perfect answers in a single batch of one

Set pᵥ=1, B=Kᵥ=λ=1 and β=t/c for t starting at one. Then

    E[H_T] = ∏_{t=1}^T t(t+2c)/(t+c)²
           = C(T+2c,c) / [C(2c,c) C(T+c,c)]

for integer c≥1 and w₀=1/2. The equality follows by collecting
factorials. The ratio of the two T-dependent binomial coefficients
is ∏_{j=1}^c (1+c/(T+j)), which tends to one for fixed c.
The limit is 1/C(2c,c). Along an all-low history the next high
probability is (1/2)∏_{j=1}^{t−1}j/(j+c)=1/[2C(t+c−1,c)].
Symmetry cancels the factor one half from the first draw. The
probability that all draws agree through T is therefore

    ∏_{t=2}^T (1 − 1/[2C(t+c−1,c)]).

[Exact enumeration](certificate.json) evaluates both statistics
over every five-bit path. The [paired PCG64 experiment](trial.json)
records the bits in order and evaluates the exact terminal H for
each word. With c=1, mean H was 0.583451 versus 0.583333 predicted.
With c=10, it was 0.005937 versus 0.005892. The respective fractions
of single-alias histories were 0.492001 and 0.945196. A five-visit
single-alias history is compatible with long-run survival of both
aliases. The [classification theorem](TIERS.md) concerns the limit.

## Error control and scope

For a variable in [0,1], the second derivative of its log moment
generating function is its variance under exponential tilt. This is
at most 1/4 by comparison with squared distance from 1/2. Center and
integrate twice to bound the log moment by u²/8. Independence,
Markov's inequality and u=4t yield a two-sided mean bound
2 exp(−2nt²). Use a union bound for four scalar statistics and
separately ten conditional neural means, with 0.01 error per family.
For the latter n=640 because, conditional on the fixed semantic
transcript, the 40 rows in each of 16 seeds use disjoint independent
alias coins. Correlations across visits and between arms are allowed.
For the word counts use the [Bernstein derivation](../rotation/REVIEW.md)
with b=1 and variance ≤μ. The 64 comparisons have joint nominal
error ≤128 exp(−10)<0.006. All 64 passed.

The probability statements use ideal independent streams. In an
implementation a 53-bit threshold coin differs from the requested
probability by at most 2⁻⁵³ for a fixed binary64 threshold. For a
given row at most 115 selected coins occur in five visits. Under
the idealized independent grid law, coupling each such coin to the
same real uniform bounds the probability of any threshold mismatch
at unchanged thresholds by 115·2⁻⁵³. This is no guarantee of
independence for a deterministic pseudorandom stream or of exact
floating-point arithmetic. The pre-opening replay checks the fitted
recursion directly. The 10⁻⁸ registered numerical allowance is
separate. Neither five visits nor a projection explicitly coded
into a student verifies infinite-time exponents or the dynamics
of an unconstrained Transformer.
