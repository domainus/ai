# 50A · New votes, almost the same programs

[Design](RACE.md) · [bounded-error theorem](RACE_LATIN.md) ·
[fit](race-fit-9326.json) · [graph runs](race-graph-9327.json) ·
[factory bills](race-bill-9328.json). **Failed.** The system used
the same procedure to assemble its own next version and to assemble
a graph solver. This changed the outer decisions. Little survived the
averaging step and a fresh build. No sealed run.

## One public chain

The last live voter changed 27 of 48 votes versus G0 on exactly the
same edits. Substituting that G0 voter just for that update changed
14 of 384 graph builds. Live then scored 37.23% against the substitution's
37.26%. Substituting G5's predecessor changed eight builds and scored
37.40%. The full trajectory of the frozen voter scored 37.39%.
The first two live and first-generation-voter updates match by design.

Each percentage below uses 24 menus and the same 36 fresh graphs,
with 16 independent builds and repair tapes conditional on each
menu/graph. The build is shared across graphs in a retry. @4 averages
over subsets. @16 credits any valid witness. Each selected program
spends four sweeps per vertex. Direct solvers skip the pilot. The bill
is average extra cost on a different task, lower is better.

| Shipped program | @1 | @4 | @16 | Bill |
|---|---:|---:|---:|---:|
| G0 | 37.57 | 64.75 | 84.61 | 19.724 |
| G1 | 37.10 | 64.18 | 83.91 | 19.777 |
| G2 | 37.47 | 64.58 | 83.91 | 19.805 |
| G3 | 37.77 | 65.14 | 84.72 | 19.805 |
| G4 | 37.78 | 65.02 | 84.14 | 19.849 |
| G5 | 37.57 | 64.63 | 83.68 | 19.784 |
| G6 | 37.23 | 64.29 | 83.91 | 19.893 |
| Fixed G0 voter | 37.39 | 64.51 | 83.80 | 19.861 |
| Fixed G1 voter | 37.23 | 64.37 | 83.91 | 20.435 |
| Additive voter | 37.46 | 64.63 | 83.91 | 19.796 |
| Ordinal voter | 37.38 | 64.53 | 83.80 | 19.788 |
| Full ballot | 37.32 | 64.44 | 83.80 | 19.967 |
| Part averages + 30% residual | 38.85 | 66.67 | 85.76 | 19.740 |
| Cyclic short cycle | 38.09 | 65.93 | 85.76 | 19.735 |
| Cyclic half mixture | 38.62 | 66.47 | 85.65 | 19.709 |
| XOR half mixture | 38.25 | 65.96 | 84.72 | 19.728 |
| Direct part averages | 38.64 | 66.43 | 85.42 | 19.783 |
| XOR part averages | 38.33 | 65.92 | 84.72 | 19.822 |
| XOR four corners | 37.65 | 65.21 | 84.26 | 19.739 |
| Constructor + steepest | 24.77 | 44.15 | 61.34 | — |
| Prior repair | 43.68 | 80.83 | 97.80 | — |
| Hand solver | 69.88 | 95.34 | 99.77 | — |

Every selector in this table reached D* = 72 / 104 / 136 at 50%.
The clipped additive estimate of its selected solver's success
overstated performance by 2.7 points. On half the builds it predicted
at least 50%. Approval followed by failure accounted for 31.94% of
**all** attempts. The estimate uses only pilot witnesses. The final
edge checker had zero disagreements with the solver on feasibility.
This is a separate estimator applied to G6, with pilots sampled
without stratifying size. The gap includes pilot size variation.

**After review.** The strongest tabulated fixed graph selector adds
30% of the residual on measured combinations to the part means.
It chose **185/384 untested combinations**. For G0 through G6 this
number was **zero at every visit** on both tasks. Fixed and Full
chose just one untested graph combination each. The six final weight
vectors had pairwise cosines 0.934 to 0.994. All 48 elections in a
visit considered different problems with the *same* perturbations.
Averaging votes preserved the measured-only behavior of G0 even as
the coefficients moved. This experiment leaves the value of learning
to build untested combinations unresolved.

## What a better selector could buy

On the [separate fixed-seed table](race-parts-9325.json), G6 got
40.56%, direct part averages 42.18%. Even letting a selector look at
all 72 assessment graphs and take the best single triple per menu
gave just **52.03%** against the hand solver's **79.17%** there.
That is a hard ceiling for menu-level selection on that particular
table. It does not bound conditioning on individual graphs or a new
program generator. The main limit here precedes credit assignment.

At the factories G6 beat the uniform triple's 21.73 but lost to the
fixed voter. Choosing a triple in hindsight per factory cost 19.14.
Even per-order hindsight cost 18.65 against 16.40 for direct joint
compilation. Every one of the 147,456 unions and 2,304 joint builds
passed independent recipe checks. The three departments each got a
list, live, square-root and inverse price supplier trained for three
passes with new construction seeds, then shuffled.

The prediction theorem concerns a different loss. For cyclic and
XOR schedules, squared errors of predicted mean conflicts were
9.054 and 9.002 for least squares against 9.247 and 9.183 for the
cycle estimator. On bills the corresponding pairs were 14.330 and
14.298 against 14.507 and 14.450. The XOR half mixture
was slightly better at 14.293. The cyclic short-cycle comparator
can be improved in the risk model by [§4](RACE_LATIN.md). The observed direction fits the
small noisy pilot forecast. It does not establish the theorem's
additivity or independent-error assumptions in either domain.

## Cost and reproduction

Mac wall seconds from the logs, some steps overlapped. Qwen took
58.36 including setup (192 × 448 padded inputs and 192 × 43 output
tokens). The original screen took 3.55 in solver calls. Whole-block,
repair and transfer tables took 18.24, 20.14, 59.10 with setup.
Six updates of all arms on the cached table took 0.66. Actual transfer
restarts took 30.60, sharing identical programs only within each
menu, retry and graph (87,156 executions for 483,840 logical requests).
The factory run took 19.28 including checking. These are shared-work
measurements. They do not give per-arm speedups.

Source modules under `research.llm_rsi.phase3` in order are
`race_pool`, `race_cases`, `race_grid 9322`, `race_parts 9324`,
`race_fit`, `race_parts 9325`, `race_roll` and `race_bill`. They refuse
to replace the saved runs. The focused tests use the saved tables to
replay elections, interventions, bill selection and every deployment
rate without model calls. Small differences between arms on a single
public chain do not establish population rankings.
