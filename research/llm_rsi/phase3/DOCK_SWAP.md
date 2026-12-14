# 52C · Does it matter which solver gets the update?

Hardly at all on this public draw. A single development vector reproduced
all but two of Blind Live's 2,403 successful attempts **in aggregate**.
On individual trials it changed 898 outcomes. Teaching a scheduler can
produce something close to a shared move preference.

[52B](DOCK_RESULT.md) · [intervention](dock_swap.py) · [evidence](dock-swap-9348.json)

## Post-hoc test

Independent review found that the 16 G6 update directions in 52B had
mean cosine .971 in Strong and .975 in Blind with their own average.
The same review found that Full had already reached the top rung in
both modes. A strict D* gain over it was impossible. This defect does
not explain the failed comparison with the fixed outer rule.

Freeze the 52B writers at their recorded precision. Estimate one direction
per writer on 9346 from 16 new starts and their 16 independent sets of
64 jobs. Normalize the mean to length four. On 9347 draw 16 other starts
and 16 more sets of 64. Give each recipient its own update, another's
(update i+8 mod 16) or the common 9346 vector. Only the first two need
recipient attempts. Score on another 480 jobs at 9348 using 52B's ladder
and 9345 action keys to pair conditions. Random tapes are shared with
the previous run, boards and starts are new. One chain, no refit.

## Successful attempts per 7,680

| Rule | Own | Swapped | Common | Mean cosine to common |
|---|---:|---:|---:|---:|
| Strong G6 | 2,525 | 2,593 | 2,503 | 0.975 |
| Strong Early | 2,549 | 2,609 | 2,551 | 0.973 |
| Strong Outer alarm | 3,284 | 3,218 | 3,750 | 0.810 |
| Strong Direct combined | 3,479 | 3,466 | 3,437 | 0.973 |
| Blind G6 | 2,403 | 2,431 | 2,401 | 0.982 |
| Blind Early | 2,416 | 2,459 | 2,439 | 0.980 |
| Blind Outer alarm | 3,575 | 3,465 | 3,619 | 0.939 |
| Blind Direct combined | 3,009 | 3,000 | 2,915 | 0.983 |

Own G6 versus Common won/lost 518/496 paired attempts in Strong,
450/448 in Blind. In the 16 recipient partitions the corresponding
win/loss/tie counts were 7/7/2 and 8/7/1. None are training replicates.
The common vector pools 16 books offline, so it tests dependence on
the recipient rather than equality of one-pupil budgets. Swapping
uses exactly the same data and the same update norms.

Even fixed scoring with the same root constraints and Gumbels can be
strong. Use scale times half the clipped walking-area change minus
scale times the increase in other blocked heads. At scales 1, 3, 10, 30
its @1 is 28.40, 40.92, 46.34, 46.42 percent and @16 is 80.00, 80.83,
74.79, 73.13 percent. This shares two features with Air and omits
its per-move constraint propagation. Multiplying the untrained
recipient weights by 30 instead gives 35.70% @1 and 50.21% @16.
This grid is descriptive. Choosing the best scale on these jobs
would spend the transfer data.

All 94,020 claims passed replay, with 73,305 distinct job–order pairs
including the deliberate duplicate scale-one start. Recount from packed
bits matched all 33 rows and the duplicate agreed bit for bit. Total time
53.72 s after builds. No confirmation. The next teaching test should
require a change tied to a specific failed instance. A fixed common
update and an equal-cost recipient swap belong in the controls.
