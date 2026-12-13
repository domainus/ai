# The first upgrade worked. The loop then stopped improving.

[Public plan](CROSS.md) · [one pass, seed 6001](crossed-6001.json)
· **failed**. The revision installed on visit 1 both selected better
solvers and selected better reviewers. It never approved another
change. The controller held fixed at G0 installed exactly the same
programs. There is evidence here for separating the two panels.
There is no evidence of compounding improvement.

## What changed

The discovery programs choose one reviewer for a long comparison
on each visit. That reviewer chooses one solver per menu. The
18-case and six-case juries each installed the same six-vote
program `+OB +ND +GV +OA +GU +NC` in Self. It measures average
and best conflicts with the original constructor, distinct moves
and fast repeats with a random ordering, and breadth and uphill
rate with a saturation-weighted ordering. The deployment test uses
24 fresh solver menus and 4,608 starts.

| Controller at visit 6 | Hits | pass@1 % | @4 % | @16 % | D* |
|---|---:|---:|---:|---:|---:|
| Initial reviewer or reused panel (Same) | 1,907 | 41.38 | 73.08 | 90.97 | 88 |
| Self, Static or First, both juries | 2,065 | 44.81 | 75.65 | 93.06 | 112 |
| Specialist, fixed funding, both juries | 1,961 | 42.56 | 73.56 | 91.32 | 88 |
| Fixed mixture deployed directly | 1,905 | 41.34 | 71.47 | 88.19 | 88 |
| Flat, 18 cases | 1,873 | 40.65 | 71.30 | 89.58 | 88 |
| Flat, six cases | 1,982 | 43.01 | 73.50 | 90.28 | 88 |

At 112 vertices the change was 362 to 392 of 768, eight above
the 50% line. At 136 it was 248 to 240. Of 288 graph instances,
15 gained any success and nine lost it. The change in D* does
not imply uniform growth. The 18-case Same path replaced its
third vote with `-NS` at visit 5. It changed none of the 24
application choices. The six-case path kept the initial rule.

In the separate teaching test the selected reviewer starts again.
Over 12 fresh proposal sets, both final Self teachers scored
22,344 of 55,296, ahead of both G0 and final Same at 21,057
and the uniform expectation of 18,467.53. The launch script did
not save Same's teaching ranks. [Reconstruction](handover.py)
found all 12 choices identical to G0 in both cases. The fixed mixture
scored 22,450. The 1,287-hit gain over G0 came entirely from
visit 1. Starts are shared across teachers and proposal sets.
These are paired differences on one seed.

## Why wider proposal search alone cannot fix these decisions

Self predicted a strictly better challenger on visits 1, 3 and 4.
Same never did. All four comparison forecasts against Same held
(two endpoints times two jury sizes). The two positive margins
after visit 1 led to zero installations. Static funded different
proposals on visits 2 and 5 without changing the winners.

[After scoring](handover.py), take each actual Self state and
reveal every proposed replacement's practice and shifted payoffs.
Count positions, including duplicates. Better requires a strict
gain over the incumbent. Both means gains in direct solving and
teaching. Eligible means passing the actual practice jury, even
if a program was never funded. Each row has 36 offers.

| Visit | Better direct | Better both | Eligible, 18 / 6 | Eligible **and** better direct, 18 / 6 |
|---|---:|---:|---:|---:|
| 1 | 10 | 6 | 19 / 17 | 9 / 8 |
| 2 | 5 | 4 | 5 / 9 | 0 / 0 |
| 3 | 2 | 2 | 0 / 1 | 0 / 0 |
| 4 | 4 | 4 | 1 / 1 | 0 / 0 |
| 5 | 1 | 1 | 0 / 1 | 0 / 0 |
| 6 | 2 | 2 | 0 / 0 | 0 / 0 |

From these five states **no selection policy over the same offers
can make even one immediately better direct installation** under
the existing acceptance rule. This is an exact support restriction
on logged one-step alternatives. Taking a temporary loss could
change the later states. Scoring only the latest six menus instead
of the prefix would have made four of the 13 joint gains eligible
in each regime. It could also admit bad changes. The shifted
scores were never supplied to discovery.

Allow Self through visit j and then hand funding back to a fixed
controller for the entire remaining path. Static or First yields
2,065 for every j. Switching to Same gives 1,907, 1,973 and then
2,065 for j = 0, 1 and ≥2 respectively. For another intervention,
hold each observed Self state fixed and interpolate challenger
score differences as (1−ρ)Y + ρX. The last possible strict win
has cutoff max Y/(Y−X) over Y>0 since X≤0. The six cutoffs were
6/7, 0, 57/520, 11/46, 0, 0 (zero denotes no win). These are
observed score comparisons, distinct from [population probabilities](VOTES.md).

## Repeatability as a proxy

The [secondary prediction](PEER_TEST.md) was written during the run
after discovery, before the fixed decisions and shifted monitor.
It was outside the launch hash. Each row compares the same 432
proposed reviewers with one reference. Direction accuracy assigns
half to ties. The product sum uses unnormalized signed pair votes
times the shifted hit advantage.

| Reference | 630 pairs % | 36-way one agreement % | Two disagreements % | Product sum |
|---|---:|---:|---:|---:|
| G0 | 51.74 | 50.00 | 34.72 | +8,858,077 |
| Fixed mixture | 51.50 | 48.15 | 41.55 | −1,353,134 |

The predicted positive association **failed against the mixture**.
Both pair accuracies fell below 65% as predicted. One agreement
beat two disagreements twice. Selecting the highest pair score
gave 19,461 hits, above uniform and below Self as predicted.
Subtracting the reference repeat count shifts all pair scores by
the same constant across all slates, so those two selections have
to coincide. The centered correlation is +0.213 for both references.
The failed forecast used uncentered products. Pair comparisons
restrict the original 36-way ranking. They keep the full menu as
the basis of all feature ranks. The simple binary and anonymous uniform-error models
do not describe the full graph decision problem.

## Cost and checks

The [practice screen](screening.py) reused 5901 and took two
additional panels of 23,328 short starts each. A 500-tie-order
reallocation from 36 equally tested candidates to 24 then 8 then
4 scored 45.08% versus 44.55% on the other 18 cases. A leave-six-
menus-out ridge screen with saturation-weighted starts gave 505 of
1,296 using short hits and residuals versus 525 with six extra
trajectory statistics. These exploratory comparisons informed the
test vocabulary.

The trial took 474.7 s on M5 Max with 90 Qwen3-4B calls, 540
draws and 262,008 logical forward positions. Each controller had
the same offers, short tests and allowance of two full comparisons
per prefix menu, 4,536 or 1,512 jury outcomes for the 18- or six-case
regimes. Flat changes the construction of the offers. The full
physical table cost 77,760 short and 189,216 long starts across arms.
The independent coloring check agreed on all of them, including
7,132 short and 55,993 long successes. This zero certificate gap
coexists with wrong predictions about upgrades. Long counts and
short summaries are retained, individual witnesses are not.

Independent GPT-6.3 Astra review reproduced the decisions, scores,
cutoffs, teaching choices and forecast reversal. It verified the
anonymous model under common event probabilities for all true
labels. Two measurement limits apply. Saturation receives a large
finite coefficient, so other terms can outweigh it. The short
uphill rate observes the next scan. On an unsolved run the last
move counts in the denominator but cannot appear in the numerator.
The saved score summaries cannot establish the impact of that
censoring. Neither result qualifies for sealed evaluation.

```sh
python -B -m research.llm_rsi.phase3.screening
python -B -m research.llm_rsi.phase3.agreement
python -B -m research.llm_rsi.phase3.handover
python -B -m pytest -p no:cacheprovider -q tests/test_rsi_phase3_review.py
```
