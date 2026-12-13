# 17B · can an experiment selector teach its own replacement?

Public Tier 1. One pass, seed 7301. The [screen](SWAP_SCREEN.md)
suggests that the choice of a lesson matters for a blank scheduler
with only twelve labels. The privileged rehearsal tried all labels.
Here give the program one choice per solver lesson. Its own grades
come from **differences between downstream effects** on other tasks.
All models, keys and examples are public development. No sealed access.

## Intervention

[Each student](acquisition.py) starts with zero coefficients w and
unit inverse design matrix H. On each of twelve independent blocks
with at least one possible swap, show a row x for every move. Pick
one, observe ticks saved vs the best of the three drafts and make
the ridge update in [17A](SWAP_SCREEN.md). Keep w and throw the
training record away. At test time the student retimes the single
highest-scoring move or restarts if there are no moves.

An experiment selector acts on any ridge learner. Its input is a
list of 15 physical cues including a constant, and the learner's
candidate matrix X, w and H. Append four columns to the physical
cues. Each is shifted to a zero minimum and divided by its range
or 1e-9 if larger.

* Current prediction Xw and uncertainty √(xᵀHx).
* Norm of Hx/(1+xᵀHx), the change per unit residual.
* Euclidean distance from the mean row of X.

G0 ranks by prediction plus uncertainty in raw units. A learned
program ranks by a linear combination of all 19 columns and Qwen
interactions. Qwen3-4B writes six strings per round, each adding
two products, minima or absolute differences of pairs of columns
with four distinct arguments. Append all twelve terms, including
duplicates. Use one constant prompt and the same bank across arms.
Only its input and output language are fixed. The learner controls
which labels fit these terms. Scores round to nine decimal places
before choosing the first maximum for learned and Bonus policies.

To revise this program, give it a new learner with a different
job. Each exercise starts with a reference scheduler warmed by
0 through 11 Bonus examples in rotation, sampled without replacement
within that prefix from a pool of 64. On a new board with ≥2 moves,
build the 19 columns describing possible lessons for this reference.
The **receiving teacher** uses these and its own Qwen terms as X.
The **acting teacher** scores the options using the same 15 physical
cues and the receiving teacher's X, w and H. It chooses a lesson a.
Pair it with b by a uniform nonzero cyclic offset drawn independently.
Train two clones of the reference scheduler, one on each of these
two labels. On a panel of 32 further blocks calculate

    Y = mean(delay after b − delay after a).

Regress Y on X[a]−X[b] with unit ridge penalty. This trains a ranking
of lessons using the consequences of teaching. Each exercise discards
both clones. It sends back only one number. Full uses all 32 and Four
uses the first four. Compute both cloned predictions on all 32 in
both modes. Choose the panel uniformly from eight per course. The
public simulation precomputes response tables, identical across arms.
Unselected training labels stay outside scoring and regression.
Four is a noisy estimate on new tasks. Reusing panels can overfit.

## Change only how the system buys its revision data

[Train](swap_teaching.py) for six rounds of 192 paired exercises.
Refit all bought data in the enlarged basis at each round, including
data from failed proposals. Allow the receiving regression to change
within the round. Freeze the acting teacher for that round.

* Self acts with the currently accepted rule, starting with Bonus.
* Static always acts with Bonus, including its adaptive within-lesson
  responses. It learns the same type of new rule on the same number
  of examples, without ever using it to decide how to revise itself.
* First uses Bonus once, then freezes the first proposed rule even
  if rejected. This tests whether one rewrite would suffice.
* Flat samples a uniformly random first member of the pair. It
  also fits all its bought labels, with the same promotion process.

Each round, compare the new rule with its own incumbent on four
fresh schools. Direct lets the actor train four blank solvers.
Double lets the actor train a **blank teacher** on 96 exercises
and one fresh Qwen batch. Erase the actor and let that teacher
train four blank solvers on the same twelve-example courses as
Direct. Erase the teacher too. Each school compares the total
delay of the eight solvers on 128 other fresh blocks in common.
Promote only if the aggregate across four schools strictly falls.
No validation examples join the training archive.

After round six, repeat both resets from each accepted snapshot
including G0 on the same twelve fresh schools. Include the last
unselected Self and Static proposals for diagnosis only. Each
pupil gets a different set of twelve opportunities. Pair schools,
students, episodes and evaluation keys across arms. [Write the
histories and the resulting solvers](swap_trial.py) before making
any deployment graph. New Qwen draws, reference pools, validation
panels and deployment keys all have different seed namespaces.

## Compute, evaluation and falsification

Per arm per mode the practice budget is 1,152 paired exercises.
Promotion costs another 4,608 paired exercises (two actors per
school) and 384 twelve-label students. Per transfer snapshot
charge 1,152 pairs and 96 new students. Every pair includes two
scheduled interventions and 64 downstream decisions, plus the
common warmup. Physical lookup tables are shared. Charge one
batch of six Qwen drafts at every revision and per school for
every actor, even if identical. Each draft has 384 padded tokens
and seven generated tokens, with a fresh within-draft KV cache.
This is 54 batches through promotion, 12 per transfer snapshot.
Equal logical opportunities leave different CPU arithmetic costs.
Report wall time. Direct G0 and handwritten rules get the same
deployment budget and require less offline training. Static is
the full-budget control which spends practice under the G0 rule.

[Evaluate](swap_monitor.py) one fresh 2,048-block delay panel in
common and two new 12-kernel platforms per pupil, 96 total. Fix
[capacity splitting](SINGLETON.md) for all 29 calibration bits.
For each of sixteen independent attempts draw a compatible profile
uniformly and keep it for every prefix of the same platform's graph.
Test 1, 2, 3, 4, 6, 8, 10, 12, 14, 16, 20 and 24 barriered blocks.
Every solver gets three drafts plus one repair or restart per block.
Reuse pure calls on identical inputs, charge all 16 × 24 × 4
schedule constructions per platform. Include Local, Load and
Restart. Prefixes share draws. Do not treat rungs, students in the
same school or replicated controls as independent samples.

For each block check worker and precedence constraints at the
true profile and coordinate upper bounds independently. Every
draft starts at zero. A prior block must end by the guessed barrier
to precede the next block. Only the final one may use remaining
slack. A block longer than 82 cannot succeed even as the last
since every preceding guessed length is at least 78. Compare the
incremental checker to full witnesses in tests. As in 16B, record
actual and issued pass@1/4/16, maximum 50% issued pass@1 rung D*,
nominal and certified acceptance minus actual validity. A single
false certification vetoes advancement.

Forecast, separately for Full and Four, that Self changes ≥10%
of the practice first choices vs Static after round one, changes
the Double choices of ≥12 of 48 pupils vs First at round six, and
saves ≥2% of the final Static delay over the 48 × 2,048 Double
observations. Contrast trajectories on common exogenous tasks.
A later difference can also reflect earlier state changes.

To advance, in **both** modes and **both** resets require at least
three strictly improving issued pass@1 steps, final gains of at
least two points on issued pass@1 and pass@4 with strictly higher
D* over G0, Static, First, Flat, Local, Load and Restart, and no
loss of issued pass@16 vs G0. Require actual change to bought
lessons and students. Any public win needs fresh replication.
A schedule gain only on Direct would establish a better curriculum
for solvers while leaving improvement of teaching unestablished.
