# 30D · Revising tests can cross a bound no single redesign can cross

[Proof and forecasts](ROUNDS.md), locked at 7118264. Public key 8631,
[all means, quartiles and certificates](rounds-8631.json). One simulation
of the scalar law, 32,768 paths per setting, 0.16 s. The formulas bound
expected squared overlap in this measurement model. They do not bound
the accuracy of arbitrary solvers or show that a learned rule wins.

With six visits at strength 6 in 8,192 dimensions, the expected overlap
of **any** two-batch method under the rotation prior is at most .08249.
Three equal batches with the specified rule guarantee at least .13723
in every orientation. These inequalities follow from the finite proof.
Simulation only tests the sharper forecast for the particular rule.

| d | Batches | Critical curve | Measured | Discard previous estimate |
|---:|---:|---:|---:|---:|
| 8192 | 1 | .004574 | .004602 | .004486 |
| 8192 | 2 | .040849 | .041072 | .037468 |
| 8192 | 3 | .168740 | .169422 | .145159 |
| 8192 | 6 | .662437 | .662340 | .551453 |
| 65536 | 1 | .000761 | .000768 | .000753 |
| 65536 | 2 | .009626 | .009738 | .009025 |
| 65536 | 3 | .064847 | .065616 | .056601 |
| 65536 | 6 | .618197 | .618251 | .525838 |

The larger panel uses strength 8. The maximum absolute miss was .000769,
below .012. Retaining the prior estimate won both six-batch comparisons.
The 8,192-dimensional six-visit mean conceals a wide spread. Quartiles
were .573, .783 and .841. We used paired innovations, a Gaussian and
chi-square transition in the plane of the current estimate and truth,
and the same total signal and noise budgets at all review counts.

An independent gpt-6.3-astra checker reproduced the three separations,
the limiting curve and all forecasts. It found an important convention.
An oblique idempotent in a two-dimensional basis with informative first
direction can have diagonal $(a,1-a)$ and off-diagonal terms
$\pm\sqrt{a(a-1)}$ of opposite signs. At mean squared overlap $r>1/2$
its expected trace score is $(1-r)+a(2r-1)$, unbounded as $a$ grows.
The theorem and experiment concern **orthogonal** projectors only.
The text now states this explicitly. We also guarded the general-rank
information helper and extended the scalar helpers to dimension two
and very small forecast inputs. The archive names and hashes the
original code. Six focused tests include a direct vector comparison.
The general bound allows predetermined batch sizes. The specific
critical curve is for equal strength per batch and this fixed update.

The next question is whether better test aggregation creates more
informative data for improving the aggregator itself. Compare against
the fixed feedback rule here, and intervene on the last redesign after
identical histories. No private data or promotion.
