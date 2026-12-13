# Can an optimizer improve the optimizer that chooses its next update?

Phase III · Cycle 4A · one fast public pass 5801 · no sealed tasks.
The [paired trial](PAIRED.md) changed a verifier, but a fixed outer
procedure still made every change to it. Here an installed program
can take over that job too. Both levels execute the **same function**.

## One interface

Six switches describe the edits available on a task. Start by
scoring the unchanged object. Choose one untried subset of edits at
each of six steps and keep the highest observed reward, first on
ties. Only the selected vertex's scalar result is returned. A program
has six instructions, one per step. Each ranks the remaining vertices
using only their bits and the tried points' scores. A different
seeded permutation per task and step breaks ties. Initial program A0
chooses uniformly. A fixed mixed heuristic starts by spreading points
out, then uses linear influence, local search and nearest neighbors.

The menu in [autosearch.py](autosearch.py) includes moving near the
best, away from the worst, far from every trial or towards positively
ranked trials. With ±1 bit vectors their inner product is six minus
twice Hamming distance. Sum these similarities weighted by pairwise
win count minus loss count for a first-order model. The square of
each similarity minus six equals twice the sum of all pairwise bit
product similarities by expansion. This gives a second-order model.
The local rule discounts each extra bit of distance by half. No
instruction knows the meanings of bits or reads untested rewards.

**Solver edit.** Use the existing Qwen3-4B writer. Each call yields
six 12-clause programs. A project offers one of the three existing
inheritance levels as the parent, twice per batch. Switch j replaces
constructor clause j and repair clause j+6 with that pair from one
other Qwen program. Assign a shuffled donor to each switch, cycling
forward over donors on identical code. Each bit must change the
program. This prevents duplicated source strings. Semantic duplicates
can remain. Score by solved cases, then fewer remaining clashes.

**Optimizer edit.** Now each switch replaces one instruction of the
current search program by a different one, uniform among the other
seven. To grade a proposed optimizer, let it drive the same seven
queries on each solver project, starting from zero edits. Select its
solver using 18 unshifted scout graphs (three per size). Score the
returned solver by its hit count on a separate public jury. Aggregate
across projects. No weights or solver survive that evaluation.

Thus with A installed, the recursion is

    F(B) = sum over projects j of jury_j( search(B, scout_j) )
    m = search(A, mask -> F(combine(A, donor, mask)))
    next A = combine(A, donor, m).

This is one extra level of self-application. The interpreter, objective,
instruction set, source of edit offers and budgets remain fixed.

## Six revisions and controls

Each visit adds six fresh Qwen projects. Retain all practice projects
and apply the current procedure to the growing prefix. All arms buy
the same Qwen stream, public scout and jury graphs, and seven paid
queries at each level per search. Use identical tie streams at
corresponding calls. A strong teacher sees the full 18-case jury per
project. The noisy teacher sees only the first six (one per size).
Run the strong comparison first. Use the following controls at each
jury size.

* **Flat G0** buys the incumbent and six independent whole new
  optimizers per visit. Proposals never depend on previous winners.
* **Static** can install the same student edits as Self, but A0
  always decides which of those edits to try. The outer algorithm
  never changes. This is the main causal control.
* **First** freezes only the outer procedure at the first adoption.
  The student can keep changing. **Self** uses every installed
  procedure to decide how to improve itself on the next visit.

Report the fixed mixed heuristic at deployment as a separate
reference. It receives no discovery. A program written at visit six
has no opportunity to drive visit seven in the live history.

## Reset twice

Freeze all eight histories before fresh exercises. Use six new
projects for teaching and 18 other new projects for application.

1. **Direct.** Give every checkpoint the same 18 fresh projects.
   Pick its solver for each by seven scout calls. Lock the choices.
   Evaluate on six new two-community graphs per rung per project,
   16 restarts per graph. Use the existing pass@1/4/16, D*, certificate,
   coverage and [advancement criteria](DESIGN.md). Require Self to
   beat Flat and Static with its own jury size and to change the
   revision proposals after an adoption. Record both jury sizes.
2. **Teaching.** Reset the *student optimizer* to A0 as well. Give
   each teacher the same 48 independent instruction replacement
   menus. Each time it may try seven student revisions using only
   the six new exercises with full jury. Apply the winning student
   to the 18 new projects using the same seven scout calls. Bind
   all choices before measuring one start on two further shifted
   graphs per rung per project. Equal tasks and common answers
   make an exact matched-budget random-teacher reference possible.
   These separately sampled panels are for the teaching test alone.
   The 48 menus share both sets of projects and are not replications.

Predict for each jury size that Self beats both Static and First
on direct pass@1, and that the final teacher beats the first adopted
teacher and the exact random-teacher expectation on new student hit
rate by at least one percentage point each. Also compare practice and
application payoffs to detect teaching to the exercise. No transfer
credit for a better student already installed when the test begins.
A complete positive result requires both direct gates and both
teaching predictions. Preserve every miss. Any prospective confirmation
requires fresh public replication and independent adversarial review.

## Cost and boundary

For paired counterfactuals materialize common public reward tables for
all 64 vertices. Give the optimizer only its paid scalar calls, never
the table. Count table construction and the hypothetical isolated
calls separately. Same logical model positions, application tasks,
public data and interpreter budgets. No claim of equal wall time or
a win over exhaustive search given the analyst's tables. Measure the
direct monitor only at the deployed choices. No test data for a later
visit, no private generator, no inference cache across calls.

The [practice screen](landscape.py) used twelve old public Qwen calls
on fresh unshifted problems ([records](surface.json)). Six offered
only 32 distinct sources under simple permutation. The closest edit
to the worst trial's complement earned 32.02% against random's 28.69%
when choosing and scoring on all 18 graphs, 25.48% against 23.61%
when choosing on six and scoring on twelve others. Thirty-two search
orders per menu. Exploratory only. Correct duplication for the new run.
