# Can the system improve the procedure that trains a new proof planner?

Public 9B · one pass with seed 6501. The [allocation screen](ROOM_RESULT.md)
found little reason to learn to pause. Fix execution to finish in
predicted cost order. Move the editable part up one level. Teach a
**rule for obtaining evidence and learning from it**. Measure by
the downstream proofs a new planner buys.

## The editable object

A learner starts with six copies of one instruction. Each one
receives four unlabelled practice graphs. It chooses two, obtains
their actual bounded proof costs and updates a linear ranker. It
cannot inspect any other cost. An instruction chooses a projection
onto three structural features, a comparison policy and a step
size. All six instructions are run on each new course. Only the
30 characters of the final recipe transfer. Even a good predictor's
weights, graphs, traces and examples must be erased.

Write x for graph features standardized using only the 24 unlabelled
support graphs of this course, with constant coordinates set to zero.
Start with a score equal up to an additive constant to vertex count
divided by six. Lower means cheaper. For pair difference z, let
u be z restricted to the three selected coordinates with zeros
elsewhere, d the difference of the two revealed split counts,
and a the step size. A timeout at cap c costs c+1 for teaching.
The instruction sets

    v = a u / (1 + u·u)
    w' = w + v (d - z·w).

The residual on the purchased pair is multiplied by
1 − a(u·u)/(1 + u·u), since z·u = u·u. It cannot increase in
absolute value for 0 < a ≤ 1. That guarantee is local. Another
pair z' changes its prediction by (z'·v)(d − z·w), of either
sign. For fixed purchases, the response to changing lesson j's
label by one is v_j multiplied, in chronological order, by each
later map I − v_i z_iᵀ. This follows by subtracting the two
recurrences. It may vanish or grow. It need not describe a change
that alters a later purchase. Test that case by direct replay.

Each round a frozen Qwen3-4B-Instruct-2507 draws six instructions
for slot g. Draw once from common prompts, using no trial feedback
in the writer. Evaluate the current recipe and six alternatives
on six public practice courses with four starts each. Each course
has 24 portfolios of four graphs. Use the same tasks and start
keys for every contender. Only a strictly higher number of supplied
pairs wins. Resolve remaining ties by proposal order. Carry out six
rounds. The variable under test is **what evaluates the next edit**.

* **Live** fits every candidate in the learner edited so far.
* **Static** tests each slot in the unedited six-instruction
  learner. Assemble all accepted replacements in their slots.
  This can still learn and make feedback-dependent purchases at use.
* **Flat** compares the incumbent to six complete learners, each
  repeating one fresh instruction. Return the best over all draws.
* **First** tests later edits with only the first change active.
* **Plan** applies the Live procedure while computing *all* practice
  selections with the initial ranker. Fit still updates in order.
  Also run final Live unchanged with just its purchases preplanned.
* **Fixed ridge** uses the same twelve labels as the starter,
  regularized least squares on all features. **Pool** uses unmodified
  vertex order and receives the twelve study allowances as extra
  split budget, rounded up per portfolio. Report both as vetoes.

Charge 36 model offers per search arm and 42 full learner reviews.
Each review has the same number of graph probes and portfolio caps.
Use deterministic keyed cost tapes for pairing. Charge logically
even when the same result is reused. A tape contains no construction
data and must stay behind the query interface. Record the physical
cost of building it separately. Pool recycles the inner label budget.
Also report the price per portfolio of reallocating *all* public
development splits at this deployment volume. No credit for faster
prefix processing or weight reuse. This exploratory comparison does
not equate individual instructions, graph sizes or FLOPs.

## Judging changes

Strong teaching uses cap seven, Short uses three. Both use the fixed
7A case checker and 8A Hand menu in discovery and applications.
A target portfolio has seven splits for four independently drawn
statements. Give unused time immediately to the next. A client
asks for the refutations of two distinct statements. Count all six
requests separately and score each as successful iff both proofs
were bought and independently checked. This is a package of two
proofs. Do not interpret it as solving an arbitrary larger splice.
An internal estimate also predicts which jobs fit by spending its
positive predicted costs in order. Report that estimate minus
real coverage separately from false certificate acceptance.

Use practice support and target initial orders 18–30 inclusive.
Transfer support uses that same range. Transfer clients at initial
orders 18, 21, 24, 27, 30, 33, 36 use a new course and an increased
triangle-free fraction (three quarters to seven eighths). Order
is before critical thinning. Report actual vertex counts. Inputs
are shuffled critical graphs. Never pass construction labels, order
parameters, target outcomes or ticket keys to a learner. Trials
redraw both learning and application tie streams. Freeze every
recipe before creating the eight transfer courses. Per course
use four portfolios at each rung and 16 paired starts. Reuse within
a portfolio makes client outcomes dependent. No significance test.

Predict at least four distinct Live edits under Strong, at least
one strict reversal in a comparison between Live and Static review,
and a Live advantage of at least two points in Strong pass@1 over
Static. Test necessity of feedback separately. Require a strict
gain over the same recipe with purchases preplanned and over First.
Use the [public gate](DESIGN.md) for both budgets against Static,
Flat, Pool and fixed ridge. Any miss stops promotion. Preserve
negative results and do not open a sealed ladder.
