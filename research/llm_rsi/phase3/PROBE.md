# Which second edit improves the next decision?

Public development diagnostic, written before reading Cycle 2B's
completed score file. No new LLM calls or graph runs. Reuse its
precomputed **static** training trajectories. This is a replay of
conditional choices on fixed menus. Parents in those menus reflect
earlier full tournaments, including labels that the replay learner
itself does not buy. This cannot establish an end-to-end win.

Use the [one-observation value](VALUE.md) with clause counts from
[the editor](induce.py). Start with zero mean and covariance I/3.
At each visit all learners get the same six menus of seven programs.
For each menu the first trial is the program of highest predicted
utility under that learner. Ties use bank order. Select a different
second index by one of four procedures.

* **Decision** maximizes predicted improvement of the best choice on
  the other five menus, using their programs only.
* **Variance** maximizes predicted decrease in coefficient covariance
  trace.
* **Greedy** takes the second highest predicted utility.
* **Random** takes a seeded uniform alternative.

Reveal **only the pair's contrast** in the recorded 36-start clipped
credit divided by 72. This uses a working noise unit of two credit
points per start. Choose all pairs before updating the common model
within a learner. Make six unit-noise rank-one updates per visit.
Store the six successive programs and choices. For reference also fit
a passive learner that samples both indices without using predictions.

After all six visits, apply each version to the 12 independent static
reset menus. Give it a single choice before any tests, including the
parent. Count the successes in its 36 unseen public scout starts per
menu. Use these scores only once for this diagnostic. The untested
alternatives do not have full shifted transfer outcomes.

Working prediction beyond the Gaussian assumptions: final Decision
beats its own first update, Greedy and Random by at least 9/432 each,
beats the passive fit, and improves on at least three transitions
from its zero-prior recommendation. Report Variance and the maximum
attainable on this fixed menu for context. Treat any miss as a failed
prediction. This replay cannot clear a live or sealed gate.
