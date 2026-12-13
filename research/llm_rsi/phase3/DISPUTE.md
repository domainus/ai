# 35C · Perfect labels can lock a learner onto the worse solver

A diagnostic of the Blind update in [35](PEEL_TRIAL.md). The full
optimizer trains thousands of parameters and also chooses its probes.
Here we isolate one parameter that decides **which policy to trust**
when generating the next lesson. Its fixed points describe this
intervention, not the original optimizer. [Implementation](dispute_law.py).

## 1. A verifiable label can depend on the learner's initial guess

Two frozen solvers disagree on one focal field. Start the others at
a fixed word. Pick one of the two values for this field, scan once in
a fixed order with [immediate corrections](PEEL.md), then fit on its
label with weight √r. Here r is the absolute change in the number
of passing reports on the focal trial. A zero change gives no label.
All other initial values, the true fixtures, the fixed order and the
test reports may be dependent. Draw the focal choice independently
of them within a stratum. A stratum can be defined by any history
before that draw, including the solvers' shared transcript.

Let a and b be the realized weights when initialized **correctly**
and **incorrectly** respectively, everything else held fixed. Then
a ≥ b. Before the focal trial the wrong set under the correct start
is a subset of the wrong set under the incorrect start. This holds
initially. If the larger set removes a shared error, its witness
contains no other error and works for the smaller set too. Therefore
every focal witness under the incorrect start works under the correct
start. Taking square roots preserves order. This also proves monotonicity
for the unweighted label indicator. In Strong, every visited relevant
error is corrected regardless of other errors. The two backgrounds
coincide off the focal bit and the magnitudes are identical. The same
equality holds for Blind if the focal field is first.

Example. The report uses just j then i. Initially j is wrong. If i
starts right, the j test repairs j. The i test now certifies its
original value. If i starts wrong both trials tie. Truth never
changes, and no incorrect label is ever accepted.

## 2. Exact feedback law without independent-field assumptions

T is one when the newer solver is right on this disagreement and
zero otherwise. Write

    A = E[a T]       B = E[b T]
    C = E[a (1−T)]   D = E[b (1−T)].

Use A≥B>0 and C≥D>0, a stationary exercise law and a new independent
batch at each visit. First consider **population** fitting. The
arbitrator has log odds x and initializes from New with probability
q = σ(κx), κ>0. The expected positive and negative training masses are

    M₁ = B + (A−B)q,        M₀ = C − (C−D)q.

Differentiating the weighted logistic loss at candidate y gives
(M₀+M₁)σ(y)−M₁, strictly increasing through zero. Full refitting
therefore gives F(x) = log(M₁/M₀). If the old Bernoulli contributes
λ times the total supervised mass via forward KL, the new probability
is [σ(F(x))+λσ(x)]/(1+λ). For fixed finite λ≥0 this lies between the
two probabilities. The fixed points, their basins and drift signs stay
the same. This claim is about forward KL from the previous distribution.

For a sharp root count define

    u=log(A/B), v=log(C/D), ρ=tanh((u+v)/4)
    β=log(AB/(CD))/2, m=(v−u)/2, z=κx−m.

After multiplying by 1+exp(κx) the mass ratio is
(A exp(κx)+B)/(D exp(κx)+C). Factor exponentials from both sums.
The log ratio becomes β plus log cosh((κx+u)/2) minus
log cosh((κx−v)/2). Expanding cosh of each sum gives

    F(x) = β + 2 atanh(ρ tanh(z/2))
    F'(x) = κρ (1−t²)/(1−ρ²t²),   t = tanh(z/2).

Since 0≤ρ<1, this slope is nonnegative and maximal at z=0. When
κρ≤1 there is exactly one fixed point, including equality. F(x)−x
is strictly decreasing except for a possible isolated horizontal
tangent and goes from positive to negative infinity. Otherwise set

    r = √[(κρ−1)/(κρ−ρ²)]
    L = 2 atanh(ρr) − (2/κ) atanh(r).

F(x)−x has a minimum then a maximum at z = ∓2 atanh(r), of values
β−m/κ ∓ L. Thus there are three roots precisely when
|β−m/κ| < L, two at equality, one above. An increasing bounded map
iterates monotonically after its first step, cannot cross a fixed
point and converges by continuity. With three roots the middle is
repelling and separates the two attracting limits. At tangency one
limit is attracting only on one side. With ρ=0 the map is constant.

The code brackets a critical κ only when the limits at x=±∞
straddle zero strictly and β−m/κ has constant sign on 0<1/κ≤ρ
with a nonzero endpoint at ρ. In h=1/κ, L is the maximum over
z≥0 of 2 atanh(ρ tanh(z/2))−hz, hence convex. Subtracting
|β−mh| on this interval preserves convexity. The difference is
positive at h=0 by the straddling condition and negative at h=ρ.
Continuity and the interval property of convex sublevel sets give
one crossing. If β=m=0 the threshold is 1/ρ. Use the direct root
test in the other cases.

## 3. Intervention and its exact price

Set q = f + (1−2f)σ(κx), 0≤f≤1/2. This equals replacing the two
columns A,B with their convex mixtures (1−f)A+fB and fA+(1−f)B,
and similarly for C,D. It costs the same number of tests. If
A+B>C+D the balanced weighted decision favors New. A **uniform**
strictly positive lower bound on next log odds for every x requires

    B−C + f(A−B+C−D) > 0.

The left side is the infimum of M₁−M₀. Equality can allow positive
odds at every finite x with no uniform margin. If B>C no floor
is needed. If B=C the infimum cost is zero, and a positive floor
works. If B<C the infimum is (C−B)/(A−B+C−D).

One pulse can cost less. With three roots let xᵤ be the middle root.
Take an initial x₀<xᵤ with F(0)>xᵤ. This implies xᵤ<0. For a full
refit, a single visit at floor f followed by zero floors switches
to the upper basin iff

    f > [σ(κxᵤ)−σ(κx₀)] / [1−2σ(κx₀)].

Indeed F is strictly increasing and σ(κxᵤ) gives the unique equality.
The equality pulse leaves the trajectory on the separator. When
B<C and F(0)>0 the pulse threshold is below the uniform one, since
xᵤ<0 and the pulse starts at a finite x₀. Finite batches can cross
either way. This is a population statement.

Randomizing averts one source of self-confirmation. It cannot repair
the entire selection problem. A+B>C+D need not agree with Pr(T=1)>.5.
For example take 60% New-correct cases with a=b=1 and 40% New-wrong
cases with a=b=2. These arise by putting the focal field first with
one versus four reports having no other error. A common, unbiased
action coin still gives weighted New mass .6 vs .8 for Old. Hidden
truth on disagreements must be measured separately.

## 4. Search pressure can create, remove and recreate bistability

With asymmetry there need not be a single critical sharpness. Suppose
the limits still strictly straddle zero. By swapping Old and New take
m>0. Put H(z)=2 atanh(ρ tanh(z/2)) and vary h=1/κ from zero to ρ.
For 0<β<mρ let J(h) = max_{z≥0} (H(z)−hz) − |β−mh|. As above,
two basins exist exactly where J>0. The maximizer z(h)>0 solves
H'(z)=h. It decreases strictly since H' decreases on the positive
axis. The first term of J thus has derivative −z(h) by direct
differentiation. The right branch h≥β/m decreases strictly from
a positive value to a negative one. On the other branch J has
positive values at both ends and its unrestricted minimum is at
h=H'(m), of value H(m)−β. If β>H(m), strict concavity puts
m H'(m)<H(m)<β so the minimum is inside. Exactly **three**
transitions occur. Equality gives a touch. Below H(m) only the
right branch crosses. No independence of field errors is required.

Take A,B,C,D proportional to 19,19,36,1. Among 27 equally likely
disagreements, on 19 New-correct and one Old-correct use just one
clean focal witness, giving a=b=1. On seven Old-correct use 25
distinct reports containing the focal field and another erroneous
field j, with every other field initially correct. Include no other
report touching either field. If the focal field starts right, j
is corrected and all 25 reports certify the final flip. Otherwise
both errors persist. This gives a=5 and b=0 on these seven. Pad all
portfolios to 32 with irrelevant reports on 64 fields, each report
of size eight. These are admissible initial states in the general
law, with no claim about their frequency in the neural sample.

At κ=1, 8/5, 2, 3 the numbers of real fixed points are 1,3,1,3.
The regression test checks this **exactly**. For κ=p/q with positive
integers p,q substitute y=exp(x/q). Positive real roots of

    D y^(p+q) − A y^p + C y^q − B = 0

correspond bijectively to fixed points. At 8/5 both stable limits
favor New. At 3 one favors Old. Multiple basins alone do not imply
a wrong majority.
