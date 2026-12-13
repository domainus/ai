# 30A · Can the learner improve how it trains the next learner?

One public path, fit key 8601, fresh reset 8602. The signal
from [29D](FLAGS_RESULT.md) leaves little room for improvement
by choosing when to switch signs. Give the procedure the
*content* of verified solutions. Ask Qwen3-4B to write a new
update step. An installed step changes how later training
classes build their own solvers and thus which demonstrations
are available for learning subsequent steps. Only the procedure
survives when starting a new class.

## Four blocks from a blank solver

Use the [tilted-plane law](MIRROR.md) at 1/3 novelty. A world
has a fresh orthonormal pair $h,g$ in 39 dimensions. The first
is the transferable direction, the second the unknown part of
a familiar direction. In the projected coordinates each option
gets an independent known standard normal $b$ and an independent
39-component standard normal $z$. This is exactly the joint law
of the component along the known score and the components outside
the three erased axes. For sign $\tau$ plant by the maximum of

$$c b+d z\cdot(Hh+\tau Gg),\quad
 c=\sqrt{17/32},\quad d=\sqrt{15/32},\quad
 H=\sqrt{2/3},\quad G=\sqrt{1/3}.$$

Use 16 sites of 16 choices and the same independent link law.
A solver substitutes its current estimates in this score, initially
both zero. At a block of eight new exercises, four per sign,
rank and search at cap 64 with [the fixed checker](network.py).
Keep only valid solutions including alternatives. Rebuild from
all accumulated solutions after every block. Four blocks. Never
use the intended choices outside simulation and logging.

**Starting procedure.** Use the measured count-aware linear
rule, refitted after each block. As in [29D](FLAGS.md) let the
mean normalized record given success be $A h+\tau B g$ with
$A,B$ estimated from [29C calibration](mirror-8521.json).
For rows $[A,\tau B]$ of a design $X$ and normalized records
$Z$, use $(X^TX+(1-A^2-B^2)I)^{-1}X^TZ$. This solves the
two ridge problems derived from the flag-conditional moment law.
The first block meets the ranking assumptions. On later blocks
this is an initial guess only. All adaptive procedures face
that shift.

**Upgrade.** One additional line per revision, at most six.
For each option take a softmax of the substituted score times
inverse temperature, scaling the estimated part by another
constant first. For every solved site subtract the softmax
average descriptor from the selected descriptor. Weight by one,
chosen probability, its complement, mean chosen probability in
that puzzle, square root of that mean, or square root of
16 divided by search steps. Sum separately without and with
sign, then normalize the two resulting directions (zero stays
zero). These choices come from the [model grammar](rebuild_fit.py).
Fit two coefficients for each latent row by least squares
across all four stages and all fitting worlds, mixing the
incoming estimate and its correction. Penalize squared distance
from weights (1,0) by .05 per example. Clip each resulting
vector to the unit ball. All earlier layers are frozen. At
each revision, accept the best strictly positive reduction in
average squared loss on an independent public jury. Resolve
ties in proposal order. No candidate changes its own tape.

## Who made the records?

At every revision create 24 new fit and 24 new jury worlds.
Strong scores against the public latent axes. Blind substitutes
a second independent 32-exercise class whose solver ranks only
by known scores. Divide each signed or unsigned sum of normalized
records by 32 times the corresponding 29C estimate of its mean
component per exercise. The reference scale can be wrong.
The squared norm of that reference cancels in comparisons.
Use fresh reference and exercise draws at every revision. Run
Strong first. The two paths share one pre-drawn Qwen menu
per revision to isolate the effect of the changing teacher.

* **Live** generates the training and jury records with the
  current procedure. Rivals receive the same number of
  opportunities, fit and jury worlds, branch caps, stages
  and coefficient trials.
* **Fixed** continues fitting every revision while always
  using the starting procedure to collect demonstrations.
  **First** keeps the collector from immediately after Live's
  first revision, even if that revision was rejected.
* **Fork0, Fork1** replace only the collector in that revision
  of Live. All earlier history is identical to Live. Deploy the
  resulting procedure after complete reset.
* **Grid** uses Live's training machinery with six repeated
  hand choices, including increasingly sharp softmax and
  confidence weighting. **Once** replaces its whole update with
  at most a single fitted line and keeps the old line if better.

Report physical time, model draws and logical opportunities.
Charge the common menu equally to model consumers even where
identical work is reused. Count non-model controls separately.
The programming budget is a cap. Accepted layers and early
search termination affect actual compute. This is a public
screen with paired budgets, not a verified FLOPs comparison.

## Fresh transfer before any promotion

Lock histories before evaluating any new worlds. On 64 new
worlds at 8602, build a solver with each procedure from scratch.
Use its normalized $h$ estimate in a novel task with target
$(1/4,\sqrt{15/16}\,h)$ and no familiar sign. A zero estimate
ranks by the known coordinate. Use all seven fresh 20-site
[client widths](twins_transfer.py) from 12 through 64, 16 starts
at cap 64 per task, shared scores, links and perturbations.
All starts independently pass the certificate checker.
Report pass@1, @4, @16 by sampling without replacement,
D* (largest width at 50% @1), intended hits and costs.
Also spend the entire branch allowance of offline fit and jury
practice on more search by the starting solver. Charge even
unused search caps. Include independent references in Blind.

Require at least three joint @1 and @4 gains in each mode,
at least .02 final advantage in both rates and higher D*
against Start, Fixed, First, Grid, Once and extra search.
No loss at @16 versus Start, no invalid hits, and at least two
revisions from 3 through 6 with strictly positive @1 effects
against **both** forks. A miss keeps the study exploratory.
Even a pass requires fresh replication, physical compute matching
and external review before a sealed run. No private questions,
changes to the checker or model weight updates here.
