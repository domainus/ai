# Why two judges with identical initial confusion can have different extinction thresholds

## Model and conclusion

Take one semantic decision, a finite set of residues and an interior
initial probability of correctness 0<p₁<1. Fix the support of the
initial policy. Each correct proposal passes with probability a.
Wrong residue i passes with probability fᵢ, possibly zero. All calls
are independent across proposals, conditional on the input class.
Assume a>f* where f* is the maximum fᵢ among initially possible wrong
residues. In particular the label is a property of the residue. Each
accepted target reinforces its own residue. Within-residue alias
averaging is allowed. These are assumptions on the exact process,
not a claim that a neural projection will remain exact.

At visit t draw Bₜ independent slates of N iid proposals and keep the
first pass of each. Here N and c are fixed positive (N integral) and
Bₜ is a deterministic bounded positive integer. No other supervision,
mutation or exploration occurs on this row. With K total admissions
and Kᵢ of residue i, each probability evolves by

    πᵢ' = (t πᵢ + c Kᵢ/Bₜ) / (t + c K/Bₜ).

This is the same empirical CE plus KL update as in [Cycle 6](../hazard/BOUNDARY.md).
Zeros are preserved. Positive masses stay positive at every finite
visit. Write F(x)=1−(1−x)^N.

**Threshold.** Recovery pₜ→1 is almost sure iff cF(f*)≤1.
Above this boundary convergence to zero and convergence to one both
have positive probability. An initially tiny high-error wrong type
can determine the boundary. There is no requirement that its share
remain tiny, even when the initial average false-pass rate is small.

### 1. Lower comparison and the equality case

In one slate the chance of a kept correct proposal is a p S(z), of
a kept wrong proposal w S(z), and of no admission (1−z)^N, where
w=Σ fᵢπᵢ over wrong residues, z=ap+w and S(z)=Σ_{j=0}^{N−1}(1−z)^j.
This follows by summing disjoint first-pass locations.
Conditioned on the past the aggregate behaves for that visit like a
binary channel with sensitivity a and false-pass rate w/(1−p)≤f*.

Run a second process with all wrong rates fixed at f*, initial p₁
and the same schedule. Couple each individual proposal's correctness
by a shared uniform and its pass by another shared uniform. When
the true process starts a step at least as high in p, the comparison
slate's correct passes stay correct passes. The true slate can drop
wrong passes or turn them into correct ones. The first retained result
can therefore only rise in the order wrong, empty, correct. Given the
other slates, an extra wrong admission increases only the denominator.
An extra correct one adds the same positive quantity to numerator
and denominator of a fraction at most one. Thus the empirical
update is increasing in that order and in its starting p. Conditional
on the aggregate outcome, sample the actual residue from the correct
conditional law to propagate its within-class composition. Induction
proves pathwise domination of the constant-f* chain. The equality
case and the entire safe side follow from the Cycle 6 theorem.

For either side we can also apply the first step of the Cycle 6
proof with predictable false-pass rate w/(1−p) and margin a−f*>0.
The only possible limits of p are zero and one, and success has
probability at least p₁.

### 2. A risky type need only win with positive probability

To prove necessity, use a tail starting at visit one with **all
proposals forced wrong**. Let x denote the resulting correct mass
and let vᵢ be each wrong type's fraction within the wrong class.
Proposals use v on this auxiliary space. Put h=Σ_{i:fᵢ=f*} vᵢ and
u=Σ fᵢvᵢ. The event cF(f*)>1 ensures f*>0. The top group starts
with h₁>0. Let L be the count of kept proposals and J the count
from the top group. Then

    L ~ Binomial(Bₜ,F(u)),     E[J | L,past] = L h f*/u,
    x' = x/(1 + c L/(Bₜ t)),
    h' = (t(1−x)h + c J/Bₜ)/(t(1−x) + c L/Bₜ).

Conditioned on a pass, the winning residue has distribution vᵢ fᵢ/u
regardless of its position. The equation for h' follows by dividing
the updated group mass by the updated mass of all wrong answers.

If every wrong residue in support is tied at f*, h=1 forever.
Otherwise let δ be the smallest strict gap from f* to a lower rate
on the support. Finiteness gives δ>0 and f*−u≥δ(1−h). Hence

    E[h'−h | past]
      = E[c L/(Bₜ t(1−x)+c L) | past] h (f*−u)/u
      ≥ c δ h(1−h)/(t+c),

using L≤Bₜ and F(u)≥u. Since x never rises, |h'−h|≤c/[t(1−p₁)].
The telescoping and vanishing-jump argument of Cycle 6 now gives
h→0 or 1 almost surely and P(h→1)≥h₁. We do **not** need the
maximum-error type to win almost surely.

On the event h→1 we have u→f*. The logarithm of xₜ differs from
−Σ_{j<t} c F(uⱼ)/j by a term with a finite limit. Indeed expanding
log(1+cL/(Bₜt)) costs at most c²/(2t²), and the centered differences
c(L/Bₜ−F(u))/t have summable conditional second moments as proved
in [the forced-error argument](../hazard/BOUNDARY.md). Choose ε>0
so 1+ε<cF(f*). Eventually cF(u)>1+ε. Thus xₜ≤C t^(−1−ε) for a
finite history-dependent C. In particular Σxₜ<∞ on a set of
positive auxiliary probability.

In the real process the chance of never drawing a correct proposal
is the auxiliary expectation of ∏ₜ(1−xₜ)^(NBₜ). For any finite prefix
this is the chain rule, since conditioning on a whole visit's wrong
draws gives exactly the proposal law v. Take decreasing limits. The
product is strictly positive wherever Σxₜ<∞ by bounded multiplicity
and xₜ≤p₁<1. Hence the real process has positive probability of no
correct proposal ever. On this event it cannot converge to one.
This proves necessity.

## Randomizing presentation

Write b for the original invalid panel's probability of count 174.
Counts 24 and 25 have zero pass probability. Moving the entire
eight-code mass 8b at 174 to a single code, balancing count 24 and
keeping all other draws unchanged preserves the uniform-code mixture.
The hot rate is 8f, all others zero. The [certificate](law.py)
checks the probabilities, including nonnegativity, as rationals.

For a shift R independent of the committed candidate and with law q
on eight codes, a wrong residue with canonical code i has effective
false-pass rate 8f q_{−i mod 8}. This follows by summing over R.
This gives the following conclusions.

- For a single residue decision the maximum is over active **wrong** codes.
  If the only hot code is correct, that false trigger is inaccessible.
  A wrong type absent from the initial support cannot become active.
- Against an unknown assignment of the valid residue, the worst
  rate is 8f max q. A fixed IID shift law supported on at most m codes has
  max q≥1/m, attained by a uniform law on m codes. This is minimax
  for the worst rate. Rounding safe widths to integers can introduce
  additional optimizing shift laws.
- At c=10, the threshold is also the guarantee that all-wrong
  probability of any acceptance is at most 0.10 for every proposal
  distribution. Place all mass on a most susceptible wrong residue
  for sharpness. The two thresholds coincide because 1/c=0.10.
- At width 64 a small amount of shift imbalance can matter.
  Eight equally likely shifts are sufficient. A support of seven
  shifts or fewer cannot give the worst-case guarantee.
- A random rotation drawn once and reused can leave a positive
  chance of collapse. Condition on any shift making the hot code
  wrong with positive initial mass and apply the necessity result.
  Even under a uniform initial distribution over shifts, marginal
  uniformity does not imply fresh independent calls.

The minimax statement is for a **fixed independent law**. If the shift
may depend on current probabilities the result can change sharply.
For example choose one least likely residue as the susceptible answer
before drawing the slate, with deterministic ties. In the one-correct-
residue model its mass is at most p. Thus the conditional average
false-pass rate is at most min(8f, 8f p/(1−p)). On a forced-error
tail either x stays above zero or x→0, in which case that rate tends
to zero. The logarithm argument above then gives xₜ≥C t^(−1/2)
eventually. In either case Σxₜ diverges, for every real prefix.
With positive margin the predictable version of Cycle 6 gives almost
sure recovery at every fixed finite N. This argument can fail for
whole programs. A first-residue class can have mass 1/8 even when
the entire correct path has negligible mass.

## Short-horizon predictions

For B=1 and a given p and bad-pass mass w, write
D(p,w,l)=w Σ_{j=0}^{Nl−1}(1−ap−w)^j. This is the probability
the next admission is wrong within l visits. Until then the state
does not move. Set w₁=f(1−p₁) for both channels with initial trigger mass (1−p₁)/8.
If the first wrong admission is at visit t, the next masses are

    p' = t p₁/(t+c),
    w' = f [t(1−p₁)+8c]/(t+c)     for the persistent high-error type,
    w' = f (1−p')              for independent re-encoding.

Multiplying the no-admission prefix by the first wrong event and then the second gives

    Σ_{t=1}^{H−1} (1−a p₁−w₁)^{N(t−1)} D(p₁,w₁,1) D(p',w',H−t).

For deployment when no candidate passes, the first candidate is
returned but marked rejected. A false acceptance contributes one to
the gap and a rejected valid return contributes minus one. This gives
the formula in [the registration](CYCLE7.md). All valid paths share the same first residue. The preferred
invalid mass thus equals the probability of that first residue minus
p when it is correct at step one, and its entire mass otherwise.
