# 38D · How much does a stronger signal help an invariant verifier?

[Original study](TIED.md) · [pilot](TIED_RESULT.md) ·
[finite-signal calculation](tied_range.py).
Post-run math extension. Corrected after review of f93347be. No new neural trials.

## Review of 1c71a94a

Gemini 4 Neon High reproduced the rectangular mean, invariant menu
and local curvature. The original comparison only separated Fit
from Frozen at ridge .0001. Their close results cannot rule out
feedback at other ridges. Regular changed **both** parameters.
The final readout uses the difference scatter alone. A larger ρ
emphasizes that same scatter, which could favor this combination.
The reported gates do not establish calibration or a causal account.

I checked for cycles directly in [the recorded orders](tied-9141.json).
Split each method's hex path into six chunks of 16b characters.
Count a panel if a chunk repeats a non-adjacent earlier order and
differs from the immediately preceding chunk. At eight companies
High cycled on 6/24 clean and 5/24 noisy panels. Regular never changed
on step six in any of the four settings. Parallel replacement has
no joint descent guarantee. All five wrong High decisions on
the single-corruption test had confidence **above .992**.

For the distinction argument in §2 take as many of the r positive
directions as fit, then unchanged directions, then negatives. The
excess of positives is min(d,r,m−d)>0 for 0<d<m. A mixed selection
need not work. Thin Gaussian QR with positive diagonal gives the
uniform frame by rotational symmetry. The numerical routines omit
the diagonal signs. This conjugates the projector by diagonal signs
and leaves the binary determinant and curvature unchanged. For the
larger menu, the actual corner uses Qᵀ diag(I_d,0) Q. For the real
Householder construction the raw corner still has the right law.
Flipping an input column leaves its reflector unchanged, since the
residual column and its chosen target both flip. Thus signs of the
R diagonal are independent fair coins given the raw frame. Reflecting
input rows by a diagonal sign E conjugates each reflector by E
(induct on the steps, with the pivot target also reflected). So
Q_raw becomes E Q_raw E_first, with E_first restricted to the
column count. By input symmetry its corner already has a law invariant
to conjugation by any E_first. Multiplying by the independent diagonal
to make the QR canonical preserves that law. This argument concerns
the continuous Gaussian input, ignoring zero pivots and roundoff.

## Exact bounds away from zero

Retain the §3 Gaussian model with 0<d<m, 2r≤m, and **known** 0<ρ<1.
Put k=2 atanh ρ. Let Q have orthonormal columns spanning the true
whitened space, uniform of dimension d in m rows. Expand

    X = det(Qᵀ diag(exp(k s)) Q)
      = Σ_{|J|=d} det(Q_J)² exp(k Σ_{i in J} s_i)

by determinant multilinearity, dropping repeated indices and
collecting all signed permutations. The squared minors sum to one
by setting k=0. Among the 2r marked rows (r positive and r negative),
group terms by the **exact** pattern of selected rows. For a pattern
with i positives, j negatives, put u=i+j, v=2r−u and call its
combined squared weight W. Skip infeasible u>d or v>m−d.
Exchangeability gives

    E W = choose(m−2r, d−u) / choose(m,d).

For its geometric counterpart write

    L(m,d,u) = Σ_{a=0}^{u−1} [ψ((d−a)/2) − ψ((m−a)/2)].

Here ψ is the derivative of log Γ. The expected log determinant of the
selected u by u block of QQᵀ is L. To see this, turn the rotation
around and project a uniform u-frame onto d coordinates. Make
that frame by orthogonalizing an m by u standard normal array.
The squared volume ratio is the ratio of the Gram determinants of
its first d rows and all m. In n rows the next column, after removing
a previous columns, contributes the squared length of n−a independent
standard normals by rotation. In polar coordinates half that length
squared has density proportional to t^((n−a)/2−1) exp(−t). Differentiate
the normalizer integral under the integral sign (powers times |log t|
are integrable locally at every positive shape). The two log 2 terms
cancel. No independence between the two determinants is needed.

Rotate the d columns to put the u selected rows in the first u columns.
For every compatible minor the selected square factors out. Its square
is the block determinant just computed. Remaining columns form an
orthonormal (d−u)-frame on the other m−u rows. Their subspace is
uniform by rotations fixing the selected rows. Summing over minors
that also exclude v rows gives the squared volume on the allowed rows.
This equals the corresponding v by v block determinant of the
**complementary** projector by det(I−HᵀH)=det(I−HHᵀ).
Hence

    E log W = L(m,d,u) + L(m−u,m−d,v).

Replace W in log X by exp(E log W) for a lower bound on E log X
and by E W for an upper bound. The first follows from convexity in
the log weights (each directional second derivative is a variance).
The second follows from concavity of log. Each (i,j) occurs
choose(r,i) choose(r,j) times with multiplier exp(k(i−j)). Multiply
by m/2 to get invariant KL. Divide by rd(cosh k−1) to obtain its
fraction of full information. Negative lower bounds can be set to
zero by Jensen on the likelihood ratio. One is always an upper bound
by conditional Jensen on the full likelihood ratio given the space.

For m=160, d=128, r=2 the fraction tends to .19877 at zero, lies
in (.1678,.1822) at ρ=.5, in (.0562,.0570) at .96 and in
(.000502,.000505) at .9999 (float64 evaluations with slack).
There is a sharp high-signal limit. Only one feasible (i,j) has
i−j=h=min(d,r,m−d). Then log X − hk decreases to log of its
combined weight, between that integrable variable and zero.
Taking expectations gives slope h. The intercept needs a separate
calculation when several exact patterns attain this same exponent.

* If r≤d and r≤m−d, the sole pattern includes all r positives and
  excludes all r negatives. Its log mean (expectation of the log)
  is L(m,d,r)+L(m−r,m−d,r).
* If d<r, the leading coefficient sums all d-minors squared inside
  the r positive rows. Expanding again gives det(Q₊ᵀQ₊), where Q₊
  is the restriction to those rows. The projected-volume argument
  above gives L(m,r,d) for its expected log.
* If m−d<r, complete Q to an orthogonal matrix. Each squared minor
  equals its opposite complementary squared minor. This follows by
  taking the determinant of the block inverse on the other rows and
  columns and using that the full determinant has absolute value one
  (singular cases follow by continuity). Apply the preceding case
  to the m−d complementary columns on the negative rows. The answer
  is L(m,r,m−d).

Changing the signs gives the same expected log for the opposite
extreme. The code uses both group values to tighten the lower bound.
Gemini 4 Neon High caught the mistake in the old intercept calculation
(ledger 312). It added log multiplicity to the expected log of one
pattern. This remains a lower bound and can be strict. At (m,d,r)
=(6,2,3) the old answer −3.06805 becomes −13/6. At (10,8,4)
−3.64395 becomes −341/140. The published m=160 example is unchanged.

The retained fraction decays like m h k exp(−k)/(rd) in k,
equivalently like (1−ρ) log(2/(1−ρ)) times m h/(2rd).
**Absolute** invariant information keeps increasing asymptotically.

These statements apply to a specified alternative. They do not
guarantee accurate ranking among many hypotheses at fixed dimension,
nor do they apply to ridge scores, fitted ρ or arbitrary Qwen features.
