# 14A · the learned updates reached almost the same solver

[Public 7001](self-update-7001.json) · [design](SELF_UPDATE.md) ·
4bc70cc · **failed**. Qwen made 72 proposals in a single 37.43 s
pilot including data generation and evaluation. Four settings
reuse one trajectory per evidence level and the same target panel.

The first same-evidence difference was revision 2 in both regimes,
as forecast. The [transfer check](attenuation.py) restores the
original row order of the locked action matrix (JSON sorts object
keys separately). On Full, Self and Static had final teacher cosine
0.743. Once each taught a new teacher from the same initial weights
the six cosines were 0.993 to 1.000. In One they went from 0.862
to 0.994 or higher. The independent GPT-6.3-Astra source reviewer
found no invalid pruning step or observed target leak and pointed
out the reset's limited range. Two slates with the same features
still span at most seven directions in exact arithmetic. All
candidates come from a common center and six perturbations.
Centering and column rescaling cannot increase rank. The covariance
columns belong to the row space, preserved by the ridge inverse.
The teacher step also remains within arcsin(0.55) of the starter
by the tangent from the origin to its radius-0.55 ball. These are
constraints, not an explanation of the observed magnitude on their own.

| Evidence and split | Started | Self at 6 | Static | Flat | Different roots vs Static | Self pass@4 / 16 |
|---|---:|---:|---:|---:|---:|---:|
| Full Direct | 4,340 | 4,334 | 4,342 | 4,312 | 2 | 79.96 / 97.57% |
| Full Double | 4,235 | 4,201 | 4,192 | 4,188 | 1 | 78.73 / 97.05% |
| One Direct | 4,417 | 4,356 | 4,352 | 4,357 | 6 | 81.14 / 97.92% |
| One Double | 4,393 | 4,343 | 4,327 | 4,343 | 1 | 80.60 / 98.09% |

Hits out of 9,216. Every listed D* is seven. No invalid witness.
The Full Direct sign forecast missed by eight starts. The positive
Double difference came entirely from school index 25 for Full
and 39 for One. Both finished below their own start. Full had three
increases and lost pass@16. One retained pass@16 but lacked three
increases. Even removing assignments from the fixed cost comparison
would leave the main negative unchanged. Extra got 4,314. A root
chosen per schema with answers could obtain 5,435.

This implements a fixed family of updates with mutable coefficients.
When t=w and wM is nonzero above the threshold, the new row before
normalization is w(I+0.55 M/||wM||). A changed coefficient alone
does not show a better improvement process. Next hold the first
actor fixed while the weights under training continue to evolve,
and test how much of any change reaches the next learner.
No sealed access.
