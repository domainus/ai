# 26C · Change the update, clear the fitted solver

Public, one Qwen seed 8191 and one transfer key 8192. No sealed
tasks. [Rule compiler](twins.py) · [learner](twins_learn.py) ·
[reset test](twins_transfer.py) · [grading assumptions](TWINS.md)

**Question.** When two independent resets train each other, will a
successor learn a better way to use timeouts because its *teacher*
already improved? Count a causal gain only if the installed rule
beats both the existing rule and the update we would actually
install at this step with an earlier teacher.

## Intervention

G0 is Valid. A program is four pairs of temperature and message
gain and four continuous weights. It rewrites how the next
calibration consumes observations in a previously unseen world.
Use the six waves of 32 public boards and the skew filter of 26B.
The feasible branch still measures mean chosen descriptors less
site means. On timeout begin with the softmax of the first beta
times option scores. Apply four simultaneous softmax steps using
the current beta times score plus gain times compatible probability
mass divided by link density. Subtract the final *score-only*
distribution at that beta. Sum the descriptors with these signed
weights, normalize, and use that as the evidence row.

Interpolate row weight separately on successes and timeouts
between two endpoints at clarity 0 and 1. Clarity is the Frobenius
norm of the current map divided by .76 times the square root of 40,
capped at one. Only the program survives a reset. The current
program both collects the data and grades the next updates.

Each outer generation has a new sample of five fit worlds and
four selection worlds with two streams each. Generate six new
programs per generation by local Qwen3-4B, 512 tokens of context
including padding and ten constrained tokens per proposal. Share
the entire proposal tape across arms. The proposer is fixed to
isolate a change in the teacher. Include Hand's C4 schedule as a
seventh candidate. No incumbent appears in the prompts. Keep
duplicates. No fixed solution library and no access to labels
from the next generation.

* Fit weights by regressing evidence alignment with the unknown
  component of the direction (xJ) on the four interpolation
  coefficients. Use unit ridge and clip the fitted endpoints to
  [0,1]. Use the current teacher's observations, including its own
  scores and timeouts. These are proxy weights, without a guarantee
  of optimality on later states.
* Apply each candidate and the incumbent *from zero* on the
  selection worlds. Use 128 fresh queries per stream to estimate
  mean cosine as in [26B's counterexample](TWINS_RESULT.md).
  Normalize the predictor only. First maximum wins and must
  strictly beat the incumbent to be installed.
* Strong uses J for regression and selection targets. Blind uses
  the other stream's final teacher matrix divided by a common
  signed scale from the fit worlds. Use the Degree cross sign
  (zero defaults positive) and square root of mean self cross
  product floored at .05 before taking the root. The estimated
  scale reuses fit data. No unbiasedness claim. Both modes run
  inside each generation, Strong first. They share deterministic
  practice data and identical rule rollouts only. No exact-hit flags
  enter either update. Development is a trusted public simulation.

## Controls and falsification

Static always trains and grades from Valid. First freezes the G1
teacher starting after the first update. Expert always uses Hand.
All three still fit, select and veto on every round. Grid and Random
each update their own teacher, replacing Qwen by six constant
schedules or six uniform independent programs. All include C4.
These two ablations save proposal work. Also replace the teacher
only for the current Self decision, keeping its exact incumbent
for the veto. Repeat with just its grader or just its data producer
set to G1. The latter contrasts need not add. Changing source
changes the states at which a candidate is supervised.

After locking all rules and choices give every program the same
64 *new* worlds and one calibration stream per world. No fitted
matrix, calibration or generation history crosses the reset.
Use one new client graph per world and width 12,16,20,24,32,48,64.
Use 20 sites instead of 16 and density .91 times width to the power
−2/19. Each of 16 independent starts adds normal score noise with
standard deviation .15. Allow 64 branches each. Count any feasible
witness, checked independently of search. Also record agreement
with the preferred assignment. A feasible alternative is a good
client answer but can make a bad training target. Score pass@1,4,16
by subsampling without replacement, D* at mean pass@1 of at least
.5, and mean cosine on 128 additional sources. Geometry, density
and cap chosen after separate public smoke tests.

Budget per lineage and generation covers two streams per world,
one reset per fit stream and nine per selection stream (teacher,
seven candidates and incumbent). Identical computations may share
their output. Strong can skip redundant graders. Charge all offers,
caps and logical messages. All comparisons use the same client bank.
G0 and Hand can deploy unchanged. Direct spends every one of 49,152
practice branches on client search using only the source direction.
Long keeps G0 practice, then reallocates all 492 offline stream
caps to the 64 client worlds uniformly, with extra branches on
earlier widths for the remainder. These comparisons match search
caps. They do not match CPU time or model FLOPs. Teacher interventions
are diagnostic and cannot supply an extra choice to Self.

Require both Strong and Blind to have at least three strict joint
increases in pooled pass@1 and pass@4. Require two such increases
from G3 on that also strictly beat the frozen G0 and G1 interventions
on both scores, at least one using a non-C4 model schedule. Require
G6 at least .02 above each of G0, Hand, Direct, Long, Static, First,
Expert, Grid and Random at both scores, no pass@16 regression and
a strict D* increase over all. Failure closes this screen. Success
requires a fresh public replication, a cost audit and targeted
interventions before any private trial. Recount from the two
compact JSON files, or run the learning module then the transfer
module as separate processes in a clean copy with the local model.
