# Forecast before any training or exam for Cycle 16

[Registration](CYCLE16.md) · [integer simulation](forecast.py) ·
[all 132 estimates and hashes](forecast.json) · [search design](DESIGN.md)

Each row pools the two batch-size strata in proportion to
their public counts, 16 wrong extrapolations at 22 groups
and 17 at 23 groups. The registered comparisons use the
separate strata. Every path contains six visits. The first
four measurements use the final projected **first decision**.
Lead compares its correct probability with the initial
favorite. Tail means a correct mass below .01. Hit measures
at least one correct first answer in 64 independent draws.
The last two columns average complete lists and at least
one pass per group over the six visits.

| Arm | Mean mass | Lead | Tail | Hit | Complete | Passing |
|---|---:|---:|---:|---:|---:|---:|
| spread | .76456 | .87891 | .02433 | .96987 | .00035 | .77777 |
| reveal | .73886 | .86261 | .02509 | .96815 | .18658 | .77193 |
| iid | .71578 | .85275 | .02513 | .96755 | .00177 | .75774 |
| same | .27055 | .46069 | .01497 | .96108 | .00000 | .33154 |
| accept | .48172 | .49681 | .46163 | .54420 | .00001 | .73574 |
| accept_reveal | .42476 | .43598 | .51770 | .48997 | .12465 | .72804 |
| complete | .42710 | .56167 | .03283 | .95317 | .18981 | .77967 |
| iid_complete | .07463 | .00542 | .00000 | .98486 | .00618 | .77787 |
| stranded | .06668 | .00000 | .00000 | .98792 | .00000 | .82199 |
| fast | .74417 | .86434 | .02514 | .96831 | .00035 | .79295 |
| static | .78714 | .86436 | .01402 | .98327 | .00000 | .82259 |

The stranded control illustrates two traps. In the registered
model it receives zero complete lists, so its normalized
weights never change. The slightly changing exploration floor
still gives its wrong-extrapolation rows nearly .988 chance
of a correct **first** decision within 64 draws. And its
high acceptance rate mostly reflects the verifier's growing
preference for the wrong answer. Full program success can
be much lower. The fixed proposer also has a higher forecast
mean mass than the recursive candidate, .78714 versus .76456.

Each of the eleven arms uses two separate simulations with
32,768 sampled rows per stratum. The exact first-residue
ticket distribution and the channel are independent of
neural body parameters in these arms. In particular the body
can learn from passes even when the projected state ignores
them. Forecasting the projected state does not determine the
body's extrapolation.

The simulator omits only the final within-group permutation.
Pass existence, the observed set, the update and all six
statistics are invariant to it. Training uses the permutation
where required because training selects the first pass.
We archive represented sets as byte masks plus suggestion
coins, initial inputs and integer ticket paths. A separate
bit-mask calculation recovers each suggestion, residual
cell, unnormalized product and ticket path. Its intermediate
integer product has arbitrary precision. The pass limit
uses an integer comparison. Repeated squaring evaluates
the smooth bounded hit statistic in binary64.

### Reproduction

Run `./run.sh forecast` in this directory with the project
Python. The first unsuccessful invocation encountered a
parameter collision at the archive writer and left an empty
directory. The repaired version saves the trajectories as
`timeline`. Tests include all 22 archive round trips.
Fresh processes produced identical canonical JSON and all
22 matching compressed archives. Console order differs
because the second run reads sorted JSON. The data and all
digests match. The original raw files are in the local
`artifacts/c16/forecast` directory, outside the sandbox
available to the training workers.
