# 30C · A single pilot sufficed at low noise

[Locked calculation](SUBSPACE.md) at 87daa49. [Data](subspace-8621.json)
from one 22.48 s run, 256 systems per row, six visits, seed 8621.
Public only. The estimates below concern recovery of a subspace.

## Small-noise prediction

Mean signal error divided by noise variance, using the correct
maximum likelihood fit on all readings. A suffix 1 freezes the
design after the first reading. Uniform spends energy equally.
The other two rescale the current estimated weak subspace by 4
and 16 before normalizing the test budget.

| Noise | Uniform | Root1 | Root | Full1 | Full |
|---|---:|---:|---:|---:|---:|
| Limit | 4.015625 | 2.422123 | 2.422123 | 2.205826 | 2.205826 |
| .012 | 3.996583 | 2.407756 | 2.407600 | 2.192143 | 2.191925 |
| .04 | 4.061369 | 2.445923 | 2.445600 | 2.224793 | 2.224452 |
| .1 | 4.013799 | 2.429611 | 2.426961 | 2.212787 | 2.210052 |

Largest relative deviation 1.14%, within 6%. Largest relative change
after replacing a frozen design by a live one .124%, within 2%.
One pilot sufficed to first order. The leading bound is pointwise
only under the regularity condition in the proof.

## One weak direction in 64 dimensions

Mean squared overlap with the true direction at the last visit.

| Noise | Uniform | Root1 | Root | Full1 | Full |
|---|---:|---:|---:|---:|---:|
| .75 | .9478 | .9877 | .9906 | .9964 | .9974 |
| 1.5 | .7781 | .8464 | .9517 | .8425 | .9870 |
| 3 | .2478 | .3236 | .6276 | .3934 | .8968 |

At 3, Full went from .0375 to .1821, .4366, .6733, .8216 and
.8968. It beat Full1 in all 256 systems and cleared the .05 margin
against both Full1 and Uniform at two noise levels. A strong
effect of changing tests, with the same algorithm at every step.

## Can the solver use this information?

The independent gpt-6.3-astra critic flagged a deployment failure.
Using the full inverse, risk relative to doing nothing is exactly
257 times the missed fraction by the identity in the plan. The
last column therefore gives ratios .663, 3.34 and 26.51. Only the
first improves the isotropic solver.

To see the role of overcorrection, let $r$ be mean overlap per weak
dimension, $B=I+t\hat P$, and $\delta=15/16$. Expanding the same
squared error gives
$$dR/q=\delta^2-2t\delta(1-\delta)r+
t^2(1-\delta(2-\delta)r).$$
The best constant $t$ is $\delta(1-\delta)r/(1-\delta(2-\delta)r)$.
Using the observed means retrospectively gives 9.03, 3.43 and .49,
reducing error by 60.02%, 22.58% and 2.95% versus the identity.
These are in-sample scalar optima. The live rule did not deploy them.

The reviewer reproduced the leading law and supplied two further
challenges. A design that reacts to noise standardized by its scale can
beat the pointwise bound at a favored orientation. Also a later
one-time redesign or almost singular concentration can beat the
registered controls on independent draws. Study a rotation-averaged
bound covering arbitrary estimates and a freely chosen batch split.
No solver promotion or private access.
