# The cost of making adviser reversals invisible

[22A](REFLEX.md) · [exact arithmetic](polarity.py) · [public replay](polarity_check.py)
· [counts and replay](polarity-7801.json) · [independent enumeration tests](../../../tests/test_rsi_phase3_polarity.py)

## An exact restriction on the learned update

Reverse the calibration answer, all signed inputs and all new
responses of any subset of sources. The solver component stays
unchanged for **all** learned coefficients in 22A. Its trust
logits for just those sources reverse. The calibration initialization
has this property. In the working likelihood for a reversed source,
both the margin and its logit reverse. Its gradient contribution
to w is unchanged, and the logit derivative reverses. All coordinate
directions, including the radial subtraction, commute with this
diagonal sign change. Squares, RMS and gates are unchanged. Induction
includes momentum and all six steps. Both scalar rewards are
unchanged as functions of the coefficients, so even differentiating
through the updates cannot break the symmetry. This is an algebraic
statement, without a claim of bitwise identity under reassociation.

Write a source quality as \(q_j=S_j A_j\), magnitude \(A_j\) and
independent sign of mean \(\rho=.4\). A known positive example
gives \(c_j=S_j H_j\) with H a sign of conditional mean A.
Canonicalize every calibration answer to positive by multiplying
all reports by c. The reports then contain H times independent
answer noise of mean A, times the correct sign. **All dependence
on the sign prior has vanished.** Calibration alone is still
useful. Its association with later answers contains information
about magnitude.

## Tight limiting cosine with one calibration per source

Take n sources and let the number of iid Gaussian queries per
source tend to infinity. Keep n, dimension and the joint law
of magnitudes fixed. Source signs are independent, as above.
Measure expected inner product with the unit true direction u
of an estimate of norm at most one. No additional examples
reveal the absolute orientation. Upper bounds below hold at
any number of queries. They are sharp in the stated limit over
all measurable estimators with the indicated access. In particular
the target is fresh. Coefficients trained on other independent
panels are allowed. Neither an answer key nor the Strong reward
or its derivative on **this** target may be supplied. Those
could reveal orientation while respecting the sign symmetry.

Write \(u=T e\), where e is the representative of its axis with
positive first coordinate. Under the uniform prior T is a fair
independent sign. The excluded equator has measure zero. Give
the estimator the axis, the magnitudes and, for each nonzero
magnitude, the sign of each source's mean signed vector relative
to e. For raw inputs this sign is \(B_j=S_jT\). For canonical
inputs it is \(R_j=H_jT\). Indeed the projection of a new
standard normal along u has mean absolute value
\(2\int_0^\infty x\exp(-x^2/2)dx/\sqrt{2\pi}=\sqrt{2/\pi}\).
Orthogonal components are independent and centered. The mean
signed vector is \(\sqrt{2/\pi} A_j B_j e\) or its R version.

Given the extra observations, any finite tape is simulable
without T. Draw iid Gaussian queries and signs of mean A, then
multiply the answers relative to e by B or R. Zero sources give
independent fair signs. Raw inputs also include c, so the raw
experiment knows both B and \(R=cB\) when A is nonzero. A zero
source's c is fair and uninformative. Conversely, the strong
law recovers the mean vectors. Round their lengths to the distinct
possible magnitudes after rescaling, orient the axis using any
nonzero source, then read off all the signs. With finitely many
sources, all decisions on binned magnitudes and signs are eventually
correct almost surely. For all-zero sources output zero. Bounded
convergence gives attainment in the limit. This argument uses
the actual finite support in 22A.

Condition on i sources with magnitude .98 and j with .54. For
\(T=+1\) the numbers of positive R in those two groups have
independent binomial laws with probabilities .99 and .77. Among
the i+j informative sources, the number of positive B is
independently binomial with probability .70 for raw access.
For invariant access append an independent fair count instead.
For \(T=-1\) reflect every count. Within each group order is
uniform conditional on the counts under either sign. If p and
p' denote these two product mass functions, the expected score
of a decision with component x along e is
\(\sum_z (p_z-p'_z)x_z/2\). Maximizing each component in
[−1,1] gives **half the sum of absolute differences**, attained
by the posterior sign. Average over the multinomial counts i,j
and the four equally likely regimes. There is no averaging of
absolute differences over latent variables unavailable in the
limit. The magnitudes are recovered and the regime adds no
information conditional on them.

| 12 sources | Invariant ceiling | Raw ceiling |
|---|---:|---:|
| Rare useful sources | .822749 | .841738 |
| Mostly informative | .998809 | .999563 |
| Mostly moderate | .954265 | .982649 |
| Mostly precise | .999969 | .999980 |
| Mean | .943948 | .955982 |

This difference of limiting optima does **not** bound the gain
from changing one finite algorithm. Neither algorithm in the
pilot approaches the ceiling.

## A strict finite example

Two sources, one unknown fair sign T, one response per source
about T plus their usual calibration. For a fixed regime put
\(a=\rho E A\), \(b=E A^2\). The conditional reliability of the
calibrated vote cY is \(h_c=E[cq\mid c]=(b+ca)/(1+ca)\)
by averaging \(P(c\mid q)=(1+cq)/2\). In all four regimes
\(h_+>h_->0\). Two equally oriented votes are taken as given.
In disagreement follow the larger h. This is optimal by multiplying
the two conditional likelihoods given the regime and calibrations.
It is the same rule in every regime, so an unknown shared regime
costs nothing. With invariant inputs the votes have equal reliability
b conditional on that regime. Their best accuracy is \((1+b)/2\).
Raw accuracy is \((1+E\max(h_1,h_2))/2\).
The chance of unequal calibrations is \((1-a^2)/2\) and the gap
between h values is \(2a(1-b)/(1-a^2)\). Since the maximum equals
the average plus half the absolute difference, the **accuracy
gain is \(a(1-b)/4\)**. It ranges from .01344 to .03380.
The tests sum the raw joint probabilities before taking maxima,
including the mixture case. An independent GPT-6.3-astra review
reproduced all four ceilings and the exact mixture gain .02607622368.

## Post hoc public check

For each regime compute a,b as above. Weight it by
\(\prod_j(1+a c_j)\) and normalize. Initialize each logit at
atanh of the posterior average of \((a+b c_j)/(1+a c_j)\).
Change nothing else. The fixed rule rises from .64730 to .66494
on the same 1,024 panels. Even the fixed offset +.2 to every
initial logit gets .66321. Under the posterior initialization
Strong G6 gives .66905 and Blind G6 .66985. The raw one-step
sum of reports weighted by c gives .60332 and weighting by
the posterior means gives .62275. These use privileged knowledge
of the simulator law, or in the offset case its bias direction.
This does not show that the system discovered the missing cue.
