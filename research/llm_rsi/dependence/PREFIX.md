# The position of the KL penalty matters

A whole-program projection and the expected token loss in the
[preregistration](CYCLE4.md) have different optima, even with unlimited
model capacity. The distinction leaves a useful comparison intact.
The following correction makes no change to any neural hyperparameter,
data schedule, stopping condition or promotion rule.

Fix one prompt and one generation. Assume an expressive table giving
each **semantic prefix** its own next-token distribution. Let p be the
old probability of a valid path with 0<p<1. Let t_i>0 be the probability
of getting the next state right given that every earlier state was right.
The two valid aliases lead to the same semantic prefix. Then
p=∏t_i. Along the unique correct sequence of states set x₀=p and
x_i=x_{i−1}/t_i. These are completion probabilities of the old model.
They increase to x_L=1. A wrong state makes the program invalid forever.
This is the task definition, even when a later state happens to recover.

## Reweight by class

Assume independent iid proposals and independent admissions conditional
on each proposal's **class only**. Matching the marginal confusion counts
alone does not suffice. For a binary judge use a>f, 0<f<a<1. With rejection probability
r=1−pa−(1−p)f, let S=Σ_{j=0}^{N−1}r^j. A particular old program
with admission chance b has accepted-winner density multiplier bS.
The first proposal, if rejected, is also returned on the event that
all N−1 others fail, adding (1−b)r^{N−1}. Write b₁=a, b₀=f and

    W_c = (1−α)c/p + α b_c S,
    D_c = W_c + α(1−b_c)r^{N−1},      c∈{0,1}.

The anchor part uses only correct outcomes. Its alias frequencies need
not match the model because each correct semantic prefix occurs with
probability one under anchors. On the valid path this gives multiplier
x_i/p=1/(t₁⋯t_i) for the prefix. Extend each pair by linear
interpolation W(x)=W₀+(W₁−W₀)x and similarly D. For the fallback
learner replace W by D. In either case D(p)=1. D controls which
prefixes are seen by the KL term, while W controls the CE targets.

## Exact token optimum and comparison

At a correct prefix with old completion probability x, the CE weight
relative to the old prefix mass is W(x). Its correctly continuing part
is t_i W(x_i). The KL term adds βD(x) times the old conditional law.
Normalize these coefficients as in the [program proof](../THEORY.md).
With B=W+βD, the exact new conditional is

    t'_i = t_i [W(x_i)+βD(x_{i−1})]/B(x_{i−1})
         = t_i [1 + W' (x_i−x_{i−1}) / B(x_{i−1})].

The prime on W denotes its slope. The abstaining slope is at least the
fallback slope, with a strict difference α(a−f)r^{N−1} when α>0.
Its denominator is no larger. Consequently **the token projection also
favors abstention** for every interior path and α>0, even when β is
positive. A path containing only unit transitions is outside the stated
interior. This comparison assumes a common old policy, common prompt
and common channel. It gives no ordering after the two policies change
their proposal distributions, exposure or verifier state.

For nonzero B' put λ=W'/B' in [0,1] and z=B(1)/B(p). Each multiplier
is 1−λ+λ B(x_i)/B(x_{i−1}). The ratios are at least one. Multiplying
two such factors with arguments r₁,r₂ and subtracting the factor
for r₁r₂ gives −λ(1−λ)(r₁−1)(r₂−1)≤0. Induction gives the upper bound
below. The second derivative of log(1−λ+λ exp(s)) is
λ(1−λ)exp(s)/(1−λ+λ exp(s))²≥0. Averaging over the log ratios gives
the lower bound because the sum telescopes to log z.

    p [1−λ+λ z^(1/L)]^L ≤ ∏t'_i ≤ p [1−λ+λ z].

The last expression is p[W(1)+β]/B(p), exactly the whole-program
projection. Equal successive B ratios attain the lower bound by taking
x_i=B⁻¹(B(p)z^(i/L)). A single uncertain step attains the upper
bound. Both bounds are tight on the closed table simplex. If B'=0
the fallback is neutral and there is no change. For a neutral or
harmful ranked channel the positivity assumptions above must be
revisited.

As a check, take two half-probability correct transitions, N=2,
a=3/4, f=1/4, α=1 and β=1/2. The abstaining program optimum is
55/142. The actual token optimum is **1197/3124**, strictly smaller.
[Exact arithmetic](prefix.py) checks both. Actual shared Transformer
weights and finite samples need not achieve either value. This
distinction came from a pre-opening GPT 6.3 Astra challenge.

## A finite winner can reverse the ordering

Keep the same two half-probability steps and β=1/2. In an empirical
table trained on just one rejected valid winner, abstention keeps both
steps at one half. Fallback changes each to (1+β/2)/(1+β)=5/6, so its
validity is 25/36 against 1/4 for abstention. With an admitted program
whose first step is right and second step wrong, the two conditional
optima are 5/6 and 1/6. Their product is 5/36, **above** the empirical
whole-program projection βp/(1+β)=1/12. Both events have positive
probability. Neither population ordering can serve as a per-batch
guarantee.
