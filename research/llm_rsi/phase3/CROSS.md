# Can a reviewer learn to choose its own successor?

Phase III · 5A · public 6001. No secret, exam or weight update.
[4B](LEARNING.md) transferred little credit between choosing a solver
and choosing a new way of learning. Here we make those decisions
depend on **the same observed behavior**. When assessing another
reviewer, inspect the repair dynamics of its selected solver on
separate graphs. Use that judgment to decide which single new
reviewer gets a long comparison with the incumbent.

## Why two panels

Fix any menu and short panel. Let x(j) be the incumbent's score of
solver j. Let A return an argmax of x. For every candidate B returning
a solver, x(B) ≤ x(A) pointwise. This holds with correlated observations,
arbitrary ties, any number of proposals and any ground truth. Summing
over menus gives the same inequality. A strict predicted-improvement
requirement using only this signal traps the incumbent forever.
Full runs are not subject to this bound. Our control always funds
one outside challenge, even when the short comparison is unfavorable.

On two independent panels X and Y conditional on the solver menu,
a fixed B chooses from X and gets scored by A on Y. By conditioning
on X, the expected score difference from A is

    sum_j (Pr(B(X)=j) − Pr(A(X)=j)) E[x_Y(j)].

A less noisy reviewer can now beat A on A's own measure. This only
removes the pointwise obstruction. It does not align expected short
scores with long performance. The formula assumes candidates fixed
before the panels, and does not apply unchanged to an adaptive winner
chosen on Y or to later visits reusing a prefix.

## What evolves

Reuse the 36 [protected assemblies](ABSTRACTION.md) of six Qwen3-4B
solver drafts per menu and the six public sizes 64 through 192.
A short panel runs each repair under its own constructor, random
vertex ordering and saturation-first ordering on one unshifted
public graph per size. Every trial runs n repair scans. The checker
validates the complete witness. The panels of one menu share solver
drafts. The two short panels and the full jury have separate keys.

Qwen also writes six-vote [review programs](reviewer.py). Each vote
selects one of those starting conditions, a sign and one measurement.
Use wins minus losses within the 36 solvers, per graph then summed,
or for H, six times the rank score by total hits then fewer residual
clashes. Other measurements cover conflict levels, timing, number of
vertices moved, repeat and uphill rates. Use integer thousandths
for fractions per move. Highest sum wins with a shared seeded tie
order. G0 is six votes for H under the solver's own constructor.
A fixed strong alternative combines fewer residuals, later records
and distinct vertices per move on both common starts. It was suggested
by the [practice measurements](lens.json) and [second panel](lens-peer.json)
on 5901. No 5901 programs or trial outcomes enter a new fit.

At each of six visits add six menus. From the same six new Qwen
reviewer drafts, offer 36 changes, replacing one through six positions
of the installed program per draft. Duplicates are possible. Candidate
reviewers choose solvers on X across the current prefix. Rank those
reviewers by the sum of the controlling program's scores on their
solvers on Y. Fund the first highest challenger. The incumbent and
challenger then each have their X decisions scored on separate
full-length jury runs with original constructors and 6n scans.
Install the challenger for strictly more solves across the prefix.
Strong sees 18 jury cases per menu, noisy sees six. Old jury evidence
can be reused, so prefix outcomes are training scores. The prototype
materializes all 36 solver rows once per menu. Only the two authorized
rows enter this [decision](peer.py). There is no claim of physical
cost saving from this allocation.

* **Self** uses the current program to choose the next challenger.
* **Static** always uses G0 but installs new programs. **First** holds
  this responsibility at the first adoption. **Specialist** gives it
  to the fixed alternative. Only this responsibility changes.
* **Flat** ranks with G0 and replaces the source of preserved slots
  with random whole-draft mosaics, independent of the incumbent.
* **Same** uses Self on X a second time. Y is still purchased. Test
  the pointwise inequality on every decision.

The teacher chosen now operates next visit. No program writes
arbitrary code, changes compute, or changes the independent checker.
All arms share the logical calls, sizes, scans and public data.
Replay charges two long rows per menu in each prefix even on ties.
Physical work counts every computed row, including unused rows.

## Two tests after erasure

[Freeze](crossed.py) the six histories. Generate twelve new teaching
menus with two short panels, twelve fresh sets of six reviewer
drafts, and 24 application menus with a single short panel. A frozen
program can act directly on the 24 menus. It can also teach by
choosing a new reviewer in each of twelve new 36-proposal mosaic
contests on the twelve teaching menus, using Y to assess X decisions.
No jury, earlier candidates, solver selections or learned state from
discovery enter these contests beyond the frozen voting program.
Program strings may recur. Apply each selected reviewer from scratch
to the 24 application menus. Lock all decisions. Only then construct
two new shifted graphs per rung per menu and score all 36 solvers
for 16 starts. Use the same outcomes for both tests. Measure exact
uniform choice over each offer set. Sharing tasks makes the comparisons
dependent. No hypothesis tests or promotion from one public pass.

**Forecast and gate.** Expect Self to beat Same on direct and next
reviewer performance in both regimes. Predict positive predicted
margins against the incumbent at two or more visits for Self and
none for Same. For both jury sizes require two adoptions before
visit six, three or more rising direct pass@1 transitions, initial
pass@16 retention, zero certificate disagreements, two points on
each of pass@1 and pass@4 and strictly higher D* than both Static
and Flat. Require higher direct pass@1 than First and fixed mixture.
Require the final teacher to gain one point over G0, first adoption
and uniform for its next reviewer. Report the separate Specialist
and Same controls regardless. Require independent review and a
fresh replication of any passing design before considering Tier 2.
