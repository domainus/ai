# 28B · Reuse the same experimental design to improve itself

Tier 1 public, no sealed access. [28A](SCALE_RESULT.md)
showed why the location of a probe matters. At two levels of
learning the program decides **where to spend the third trial**.
Each use receives only paired observations from the incumbent,
a unit change and a fourfold change. A third trial can cost
enough to train a whole new learner. After that trial take the
best mean over all four options including the incumbent, with
ties favoring the smaller multiplier. The program cannot inspect
the result of an untried scale when making its decision.

* As a solver trainer, the program sees paired noisy scores on
  32 questions from a new world. Each step changes the 60 log
  parameters of the procedure that learns its solver from blank.
* As its own trainer, **the same program with its current
  weights** sees paired utilities on 32 new solver-training
  problems. Each step now changes the program's own parameters.
  Applying a proposed change means starting over on these 32
  problems and actually using that modified program to decide
  which solver edits to test. Its best revision is inherited.
  The outer assessment has no access to outcomes beyond its
  32 public problems.

The latter step makes the next generation's training procedure
mutable. Replacing the live chooser by its first version for
only that step breaks the feedback path. Everything that produces
the *candidate direction* stays fixed, so the claim is narrow.

## Model and fit

Local Qwen3-4B-Instruct-2507 proposes six five-term products of
statistics of paired gains. Pool the resulting basis. Fit an
independent linear head per action (.25, .5, 1.5, 2 or 3),
including a bias. Unit-length feature vectors. Initial scores
all zero, tied in favor of 2. The fixed representation and its
no-LLM alternative are compared separately. No gradient updates
to the backbone.

For each training example use the public bank to compute the
reward of **each** possible third probe after choosing by its
scout mean. Standardize rewards by subtracting their mean and
dividing by their range (all equal gives zero). Fit these targets
by a batch step of size one in negative half squared-error
gradient per head, averaged across worlds. The self-application
chooses the step multiplier using a fresh batch with raw rewards.
Strong reward is true matrix alignment, blind reward is the
independent 32-question jury mean. In either case the solver
trainer itself only observes the noisy scouting panel.

Use 8402 for the model and keys 8402, 8403, 8404 for three
orders of the **same** public 8401 table. Shuffle 384 worlds
once per order into six disjoint pairs of 32 fit and 32
outer-assessment tasks. They share archived histories. This
measures order sensitivity, not independent replications.
All arms use the same table. One pass per order and arm.

Live vs permanent G0 and permanent first teacher, fixed 3 as
third trial, one-step forks using G0 and first, a teacher of
the same age from the next order (wrap), a restricted-basis
version using only the six raw signed and absolute means and
a flat ridge regressor (sum losses plus half squared norm).
The cross-order teacher has seen overlapping data and thus is
a sensitivity check. Also retain fixed triples 1/2/4,
1/1.5/4, 1/3/4 and 1.5/3/4 and simple fixed steps from 28A.
Log every live trial, teacher decision and frozen coefficient
array before generating new tasks. Pay for three solver edits
plus the incumbent per assessment for each sequential planner.
All policies share the model proposal and precomputation costs.
Charge all eight scales on each fit problem. Give the flat
regressor all 384 fully scored rows. This is a stronger,
more expensive control. Report actual pilot runtime separately.

## Test after fit

Key 8405. New raw 27G revisions generated on fresh drill data
for Live, Independent, Sep0 and Matrix, six each. Eight more
worlds per revision. Reuse the protocols for the scout and jury,
and test the resulting procedures on independently generated
20-site networks, widths 12 through 64, 16 starts, node cap
64. Carry paired per-world outcomes. No monitor feedback.

Necessary screen in **both** regimes, averaged over the three
orders: positive alignment gain over G0 in at least three
consecutive changes, at least two one-change improvements over
both teacher forks and positive final alignment gain over all
fixed triples and permanent teachers. Require positive net
effect against same-age swap, and beat the flat fit. Report
@1, @4, @16, D* at 50% @1 and validity gaps, with the standing
public downstream gate still binding. Neither good choices
for solver training alone nor an improved training loss prove
that the program acquired a better way to change itself.
