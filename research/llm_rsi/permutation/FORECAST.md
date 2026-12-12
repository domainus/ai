# Cycle 17 · Public forecast before recursive training

[Registration](CYCLE17.md) · [Replay procedure](forecast.py)
· [Forecast and hashes](forecast.json)

Each run draws one of the **same five** public operators
with probability 1/5 and simulates all seven exposed rows
under six visits, 180 groups per visit. The observed target
weights each of these five operators equally across 16
independent seeds. This estimates the same expectation
whether or not prior alignment differs across operators.
The artificial design pilots drew random permutations
and are excluded.

Each entry below averages 4,096 trajectories. The first
three columns summarize visible rows. Maximum is confidence
on the missing row, with no comparison to its unknown label.
Complete and passing are fractions of all 1,080 groups in
a trajectory. Lead requires the correct assignment to beat
every other label strictly. Hit in 64 is the chance of
at least one correct **first action** under independent
readout. It says nothing about the rest of the program.

| Policy | Mass | Lead | Hit in 64 | Maximum | Complete | Passing |
|---|---:|---:|---:|---:|---:|---:|
| shield | 0.907408 | 0.935442 | 0.995650 | 0.794183 | 1.000000 | 0.975751 |
| confirm | 0.851040 | 0.897042 | 0.989842 | 0.745970 | 1.000000 | 0.977910 |
| low | 0.908062 | 0.935442 | 0.995051 | 0.798540 | 1.000000 | 0.975898 |
| blank | 0.880837 | 0.915597 | 0.994413 | 0.691623 | 1.000000 | 0.975895 |
| static | 0.877187 | 0.909215 | 0.991987 | 0.779077 | 1.000000 | 0.976272 |
| separate | 0.800440 | 0.857945 | 0.985974 | 0.495853 | 1.000000 | 0.975846 |
| pass | 0.876564 | 0.915562 | 0.993583 | 0.750218 | 1.000000 | 0.975980 |
| cover | 0.845878 | 0.890241 | 0.989067 | 0.746824 | 1.000000 | 0.975075 |
| joint | 0.755510 | 0.827985 | 0.978322 | 0.661333 | 0.000112 | 0.899363 |
| repeat | 0.268933 | 0.334717 | 0.968817 | 0.457961 | 0.000000 | 0.210303 |
| iid_gate | 0.140004 | 0.145473 | 0.990413 | 0.493736 | 0.009064 | 0.891137 |
| local_gate | 0.140354 | 0.146170 | 0.990405 | 0.494284 | 0.008924 | 0.891672 |
| reveal_gate | 0.539834 | 0.632499 | 0.970070 | 0.523842 | 0.163394 | 0.897958 |

There are 53,248 independent forecast paths in separate
arm domains and 57,507,840 groups. Each registered test
uses 80 training seed–operator pairs. The per-operator
means are bounded in [0,1]. For $m$ independent bounded
observations the two-sided bound is $2\exp(-2m d^2)$,
including stratified observations with different means.
To see this, subtract the expectation and tilt each law
by $e^{tx}$. The second derivative of its log normalizer
is the tilted variance, at most $1/4$ by taking the squared
distance to $1/2$. Integrate twice, multiply expectations,
apply Markov at $t=4d$ and repeat for the negative sign.
Allocate .0025 to the 78 simulation errors and .0075 to
the 78 training errors. A union bound and triangle inequality
give the registered absolute tolerance 0.28599546 rounded
up. The wide band checks consistency with the generator.
It has little power against small discrepancies. Separate
visible-mass and sealed differences remain mandatory.

The predicted visible-mass gains are 0.151898 for Shield over
Joint, 0.638475 over Repeat and 0.399831 for gated Reveal over
gated independent draws from joint marginals. The two
independent-position gates are close at visit six despite
the different asymptotic error powers. Nothing here tests
the power law empirically at a long horizon.

## Replay and review

The archive stores operator IDs, represented sets, grader
digits and all posterior tickets at every visit. Slot order
is immaterial for these statistics. [Reverse accumulation](recount.py)
checks every marginal from the archived likelihood cells,
including the exact tie rule. Set feasibility is checked at
every group. A new process regenerates each archive. The
configuration and checksums bind the files used in training.
The training sandbox receives neither forecast nor test data.

### Same predictions after the ticket correction

The original [forecast](forecast.json) is preserved in
`735808f`. An exact rerun with the revised kernels regenerated
the 13 archives byte for byte. The only changes in the JSON
receipt are three source hashes for cover, evidence and
forecast. Both hashes are in the append-only ledger.
The reviewer-found counterexample is possible under the model
and did not occur in this forecast. No stream, estimand,
threshold or registration was changed.
