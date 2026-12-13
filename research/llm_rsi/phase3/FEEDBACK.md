# Better trials can train a worse editor

**Phase III · Cycle 2B · two public seeds · both gates failed.**
The system learns a rule for splicing Qwen proposals into a solver.
Later promotions helped the running system twice. The advantage shrank
when we removed the inherited solvers. Choosing trials for high utility
also left a worse training set for the next editor in both runs.

## What did adopting the new rule buy?

[Design](EXPERIENCE.md) · [second-seed predictions](GENERALIZE.md) ·
[public data 5501](experience-5501.json) · [5502](experience-5502.json).
Each cell below is the final pass@1 / pass@4 / pass@16 in percent,
then D* in vertices. One trajectory has six starting solvers on
three shared public panels. There are 3,456 starts per snapshot.
These are paired descriptions, with only two independent loop runs.

| Procedure | 5501 | 5502 |
|---|---|---|
| Start | 18.03 / 36.66 / 56.02 · 0 | 18.40 / 36.80 / 50.93 · 0 |
| Flat G0 | 32.67 / 60.09 / 80.09 · 64 | 32.55 / 64.06 / 88.89 · 88 |
| Static edits | 39.84 / 70.17 / 90.74 · 88 | 40.02 / 72.41 / 91.67 · 88 |
| Freeze first editor | 37.70 / 64.19 / 82.41 · 64 | 34.61 / 62.59 / 82.41 · 64 |
| Veto later promotions | 41.52 / 72.34 / 91.67 · 88 | 39.12 / 69.90 / 87.50 · 88 |
| Adaptive | **45.86 / 76.80 / 93.06 · 88** | **42.56 / 72.42 / 87.96 · 88** |
| Strong | 42.77 / 75.32 / 94.91 · 88 | 40.89 / 73.21 / 93.52 · 88 |

Adaptive used the first new rule after visit 2. It adopted another
after visit 4 on 5501 and after visit 5 on 5502. The last adoption on
5502 at visit 6 had no later live visit. Each subsequent visit tests
an incumbent choice and a challenger choice in each pair. A rejected
challenger can still supply a solver that wins.

So [Veto](VETO.md) keeps the first rule but **continues proposing**
from its own history. It shares the exact starting material, donor
stream, graph panels and logical budget. Both newly measured
differences include the later changes in solver and training data.

| Ordered intervention, additional successes | [5501](veto-5501.json) | [5502](veto-5502.json) |
|---|---:|---:|
| Keep proposing, Veto minus First | +132 | +156 |
| Also allow promotions, Adaptive minus Veto | +150 | +119 |
| Total, Adaptive minus First | +282 | +275 |

On 5501, one starting solver supplied 218 of the 282 extra hits.
That lineage contributed **zero** of the 150 gains from adoption.
The six adoption differences were 0, 43, 73, 0, 40, −6.
On 5502 they were 0, 0, 78, 18, 0, 23. The prediction that adoption
would explain less than half of the first gain failed, 150 > 141.
Both comparisons were designed after the first main run.

Adaptive hit totals from start through visit six were
623 → 1,004 → 1,126 → 1,076 → 1,399 → 1,465 → 1,585 and
636 → 656 → 846 → 1,190 → 1,380 → 1,404 → 1,471.
Both strong and adaptive tied static on D*. On 5502 adaptive's
pass@4 edge over static was just 0.008 percentage points. Static
covered eight more solver–graph pairs at 16 attempts. No witness
passed the interpreter check and failed the independent scan.
The noisy decision is promotion. At visit 3 on 5501 adaptive gained
11/108 scout hits and 3/108 jury hits but lost 50/3,456 shifted
hits. From start to finish it gained 84 covered pairs and lost four.
On 5502 it gained 81 and lost one. Net growth hides this turnover.

## Reset the solver, then reset the learner

All editor versions receive the same twelve new parents and Qwen
donors. For each version, run the seven-way scout tournament and
measure the returned solver on two shifted panels. Each entry is
pass@1 / pass@4 / pass@16 in percent, over 6,912 starts.

| Editor or control | 5501 | 5502 |
|---|---|---|
| Uniform edits | 22.60 / 42.86 / 63.43 | 28.33 / 49.24 / 65.74 |
| Full donors | 25.71 / 47.46 / 67.13 | 29.37 / 53.43 / 75.23 |
| First adoption | 25.61 / 46.72 / 67.36 | 28.34 / 50.68 / 70.60 |
| Final adoption | 26.77 / 48.12 / 66.90 | 29.57 / 52.25 / 70.37 |
| Fresh fit to adaptive trials | 25.61 / 46.30 / 67.13 | 29.17 / 51.74 / 70.83 |
| Fresh fit to paired uniform trials | 26.71 / 48.60 / 70.83 | 33.00 / 58.02 / 75.69 |

First to last changed seven and nine returned programs. Gains were
80 and 85 hits. Both missed two points at pass@1 and pass@4 and lost
some 16-start coverage versus first. On 5501 a single parent supplied
63 of 80. On 5502 the last live-used rule (E5) scored 2,060 versus
2,044 after the final adoption. Keep all versions.

The final two rows hold the six-round inducer and actual adaptive
parent path fixed. Only the funded edits change. Excluding repeated
parents, active children earned **1,924 vs 1,594** and **1,926 vs 1,411**
hits out of 7,776 practice starts. But the learner fitted to them
lost **76 and 265** hits on reset transfer. On 5501 it even won the
reset scout vote in aggregate, 130 vs 118 of 432, before losing on
shifted graphs. All three directional predictions repeated on 5502.
This does not identify a cause such as diversity or independence.
The paired control is conditional on the active path and cannot be
used to claim a superior live uniform learner.

## A failed attempt to choose more informative trials

[Model and derivation](VALUE.md) · [public replay](PROBE.md) ·
[decisions](probe-5501.json). On the static menus of 5501, optimizing
the one-observation Gaussian decision value gave 67 → 36 → 64 → 49
→ 74 → 66 → **63** of 432 fresh scout hits. The greedy pair reached
74, a random second choice 61, two passive choices 78 and covariance
reduction 78. Hindsight could reach 117. The model failed here.
Each round bought six contrasts simultaneously, used other current
menus as future proxies, and inherited 17 of 25 changed parents from
outside the purchased pair. This is a conditional replay only.

## Evidence and cost

Each live arm has 222 Qwen draws, 108,780 forward positions and
9,072 discovery starts. The shared reset stream adds 84 draws and
41,160 positions per editor comparison. Each reset uses 3,024 scouts.
Every primary endpoint uses 16 independent restart keys per graph.
Equal logical charges include deterministic reuse across identical
programs. This matches model positions, graph starts and scans.
Program-ranking arithmetic and elapsed time can differ.

Main wall times were 488.1 and 268.4 seconds. Deduplicated physical
starts in discovery, reset, live and reset scoring were 36,360 / 9,108 /
62,784 / 33,408 and 35,352 / 9,144 / 54,720 / 32,256. The public Veto
branch added 3,852 and 1,620 starts in 22.0 and 9.4 seconds without
new model calls. It reused eligible trial outcomes from Adaptive,
First and Static and measured only the final endpoint. It never
consulted the one-way paired diagnostic. Timing includes some
shared-host contention.

Use `python -B -m research.llm_rsi.phase3.recount_experience` and
`python -B -m pytest -q tests/test_rsi_phase3*.py` from the repository
root. Recount reconstructs decisions and metrics from stored summaries,
without repeating inference. An independent GPT-6.3-astra reviewer
reconstructed the first run, identified the rejected-challenger
confound and checked the contrast replay and Gaussian calculation.
A second independent GPT-6.3-astra reviewer reconstructed both Veto
branches, including overlaps, costs and effects, from the public
summaries. Neither review reran the model or graph solver.
No sealed fixtures, significance test or promotion.
