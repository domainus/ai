# 18C · can an adaptation rule improve the examples for learning its successor?

Public Tier 1. One seed 7401, one pass. No private data.
[18B](CREW_SCREEN.md) found that a fixed rule using four small
solved-or-missed assignments could beat any of several fixed
priorities. Here each revision changes **how the system learns
from those assignments**. It also uses that change to generate
its own next training set. A successful solution is a positive
example of feasible behavior. It need not be the construction.
An unsuccessful search provides no label.

## What survives each reset?

An independent market draws locality f uniformly from [0.5,1),
exchange u uniformly from [0,1) and a fair choice of whole groups
or individual jobs, with local width two as in 18B. Never send
these parameters, the known cover, other markets' weights or
task keys as policy features. Four small calibration attempts
at (b,r,m)=(10,4,8) give the same g and residual signal as in
18B. A market is a collection of independent tasks **conditional
on the shared parameters**. Do not use any target answer as
calibration. All state specific to that market is then discarded.

* **Direct.** Keep a procedure that maps calibration results
  to search priorities. Every new market starts from scratch.
* **Rebuild.** First give that procedure 128 new markets in which
  to produce training examples. Fit a completely new procedure
  using only their calibration signals and verified solutions
  with the public feature matrices. All replacements share one
  fresh Qwen batch. No procedure weights, proposal history or
  market data from the six revisions enter the new fit. Discard
  those 128 markets and the predecessor. Run Direct with the
  new procedure on the very same final markets as its controls.

## Change only the label generator

[Program](market_program.py) · [school](market_school.py) ·
[reset and freeze](market_trial.py) · [monitor](market_monitor.py).

Start at Local (Fg/3) in 18B. Each round Qwen3-4B proposes six
interaction terms on the 15 residual calibration cues remaining
after dropping the two additive sums. Each term is a product,
minimum or absolute difference of distinct coordinates. Append
all six including collisions. Use identical code banks across
arms. A fixed prompt and fresh cache are used at every draw.
The model supplies the new operations. Which inputs fit their
coefficients depends on the current system.

In each of six rounds take 96 new markets and generate one
assignment per market at (18,4,m), cycling m=11…14. Keep only
validated successes. Add their training examples to all earlier
ones in that arm including those from rejected updates. Refit
the [18B operator](market.py) with penalty 0.02 from scratch
on the whole collection. The context is one, the 15 residual
calibration means and their Qwen terms. Use the 17 projected
worker features Z for outputs. If empty, return Local.
Exploratory keys 747103–4 informed this practice range. Fixed
Local had 27–31 hits out of 96 on each of those four settings.
These tuning tasks do not enter the trial.

* Self generates examples with its currently accepted procedure.
* Static generates with Local forever. It **does** learn and
  promote new procedures on all the data and code banks.
* First uses Local once and the first proposed procedure forever
  after, even on rejection.
* Flat always uses four sweeps with no field to collect data.
* Linear acts like Self but omits Qwen terms from revision fits.
  Charge identical proposals. Rebuild uses the shared fresh batch
  for every recipient, including the child of Linear.

Grade each proposal against its own incumbent on 64 further
fresh markets with one attempt each at (22,5,m), m=12…15.
Full uses all 64. Small makes the same number of attempts but
sees only the first 16. Promote on strictly more valid assignments.
Noise is in estimating the value of the upgrade on future markets.
All witness checking stays exact. Log both grades. Jury cases
never become training data. Rebuild uses the practice distribution
and the same regression, without promotion.

## Test, budgets and forecasts

Write all history, delivered labels and hashes before constructing
the final public panel. Use 48 fresh markets, four small practice
attempts each, one task at every m=10…17 with b=28 and r=5
and 16 independent starts per target. Hold r and b fixed on this
ladder to isolate the number of alternative workers per slot.
These sizes are new combinations, including larger b than any
practice or jury. Higher m need not imply less solvability on
every instance. Pair all matrices and search keys across policies.

Use the incidence checker and four message sweeps at each fork
as in 18B, cap 2b selections per search. Count all accepted and
true hits, their difference, pass@1/4/16 and the largest m with
mean pass@1 ≥0.5 (D*, zero if none). With h of 16 successes
use 1−C(16−h,k)/C(16,k) on each task then average. Record all
rungs, as a single high rung can mask a regression. For the
mixture each start independently draws Co or Anti before solving.
Share the corresponding deterministic calls. Permute rotates
the calibration signal by one market, with no change to the
assignment problems. It diagnoses whether the rule depends on
the right market.

Per arm, per grade, practice costs 6 × 96 × (80+36) selections
and promotion 6 × 128 × (80+44) including charging both sides
for their calibration, totaling 162,048. Rebuild adds 128 × 116.
Model cost per procedure is 36 draws plus six in Rebuild, each
320 padded input tokens, four outputs and 323 forward positions.
Direct and Rebuild spend 48 × 80 calibration selections each
plus 6,144 × 56 target selections. Extra gives G0 another
6,144 × 28 = 172,032 target selections **instead of** revision.
In Rebuild apply this bonus to the replacement taught by G0
after the usual 128 markets. Also compare matching replacements
taught by Residual, no field, Co or Anti. Include the fixed
mixture even against Rebuild. Share identical calls only for
the same data, policy and keys. Report actual elapsed time,
selection, active-row and fork counts. These are matched search
caps, not equal processor seconds, operations or an exchange
rate between tokens and search. No GPU speedup assumed.

Forecast in both grades that Self changes ≥24 of the 480
round 2–6 practice outcomes vs Static, changes ≥7 of 128
Rebuild outcomes vs First and changes the resulting operator.
Forecast Self improves over Static by at least two percentage
points at pass@1 in Direct and retains that margin in Rebuild.
For advancement require every forecast plus, separately for
both grades and both resets, at least three increasing pass@1
steps across six revisions, no pass@16 loss vs G0, zero invalid
claims, and final gains of ≥2 points in pass@1 and pass@4 and
strictly greater D* vs G0, Static, First, Flat, Linear, Residual,
no field, Co, Anti, Extra and the fixed mixture. Report failures
and the strongest alternative. Even a pass requires a new public
replication and independent review before any sealed trial.
