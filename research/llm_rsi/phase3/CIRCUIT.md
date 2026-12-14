# 39C · Can a learner invent checks that improve the next teacher?

**Public Tier 1.** One source fit per regime. No new LM calls. Keys
9154–9158. The [previous writer](GLOSSARY_RESULT.md) learned to get
more approvals. Most late examples repeated known directions. This
time a learner can turn several of its own uncertain word relations
into one new SQL test. Measure what survives two learner resets.

## What one check buys

Encode a descriptor as a binary vector of words with the same source
frequency cutoff as [39B](GLOSSARY.md). A pair gives a row equal to
the XOR of its two vectors. All linear algebra in this section is over
the two-element field. The downstream Qwen metrics still use real
coordinates. A span claim is a claim about the binary representation
only.

Let S be the span of the approved rows D. Let R be the intersection
of the spans after deleting any one row, with R=0 for an empty book.
Call a row backed if the other rows span it. Choose an independent
sublist B spanning S by adding rows in order. Every omitted row has
a unique representation in B. It and the basis rows it uses are backed.
Every untouched basis row is necessary, since all other rows have zero
coefficient there. Therefore

* R consists exactly of the vectors with zero coefficients at all
  untouched basis rows. Each such vector survives every deletion.
* Its dimension is rank(D) minus the number of untouched rows. The
  backed original rows span it.
* For any list of additional probes **in S**, mask each by the
  untouched basis rows in its representation. The gain in dim R is
  exactly the size of the union of the masks of approvals. This holds
  for every outcome, including correlated mistakes and repeated rows.
  The gain can exceed the number of questions.

[Implementation](circuit.py) carries bit masks through elimination.
Reducing two bags and comparing remainders tests membership of their
XOR in S. The XOR of their masked representations gives its gain set.
Empty gain also tests membership in R **when the remainders agree**.

For a fixed list A of probes with conditionally independent approval
probabilities p, a coordinate j remains uncovered with probability
$\prod_{i\in A:j\in M_i}(1-p_i)$. Sum one minus this product over j.
Adding i gives p_i times the sum of the remaining probabilities on its
mask. These gains can only fall as A grows. If the best set of at
most b probes has value V and the current set has value v, adding the
best set can gain at most b times the largest current marginal, and
the combined value is at least V. Greedy selection thus leaves at most
$(1-1/b)^b V$ unrecovered for positive b, by iteration. This comparison
uses the supplied probabilities, candidate shortlist, and one fixed
batch. It says nothing about performance of a migration solver.

## Where this guard must fail

Let T span all true differences in the panel. With at most one false
approval R lies in T, by deleting that approval. More generally if the
nonzero projections of approved rows modulo T are independent, none can
be backed. With two identical nonzero projections, the two can protect
one another. For instance approve 1,1,2,3 when only the direction 1 is
true. Either 2 or 3 alone leaves R of rank one. Both give R of rank two.
With U the span of all pair differences, let $d=\dim U-\dim T$. Under
an idealized model of f independent uniform nonzero projections in U/T,
the chance that R escapes T is **at most**

$$
 1-\prod_{j=0}^{f-1}\frac{2^d-2^j}{2^d-1}
$$

for positive d, with value one for f>d. Each new draw must avoid
the span of the preceding j independent ones. Equality holds if the
zero-projection rows already span T, by lifting a dependence back through
those rows. Otherwise a dependence may fail to lift. This calculation
is conditional on fixed f and that sampling law. Adaptive false approvals
need not obey it. On public source 0–3 we measured ranks 262 and 223,
so d=39. At f=20 the bound is 0.000001908 rounded up. At f=32 it is
below 0.008. Report the projection rank of R and compare with this
reference. No significance claim across visits.

Even T is **not an oracle**. Exact reduction merges four pairs of
distinct roles on 0–3. Thus every label still needs the SQL reply.
We used source and other public panels to inspect structural ranks.
Development at 9111 included a smaller source (0–1), two smaller
handoffs (2 then 3) and fold 4 solver scores. It shaped the weights,
budgets and constraints. Reusing the vocabulary limits generalization.
There is no private exam here.

## What the system changes

Use the [same frozen views](GLOSSARY.md), a fresh shuffle of 3,072
descriptors from folds 0–3 and the [same query](SIEVE_TRIAL.md).
The solver receives only features and one reply per chosen pair.
The public examiner flips each reply independently with probability
zero (Strong) or .04 (Blind), paired by question position across arms.
No repeated unordered pair per classroom.

[Source](circuit_teach.py) gets six visits of 128 queries, each
scoring a new block of 128 anchors against all descriptors. Refit
both 39B metrics from all approved pairs after each visit. Weight
each unbacked word difference by .15 in the quadratic loss. The
context fit uses all approvals at full weight. The nonlinear effect
on future question generation is the treatment.

* Base acquisition value is the 39B Live score. Add .12 times the log
  of .1 plus the squared length of the real difference projected onto
  the nullspace of the real accepted differences (Gram eigenvalue
  below 1e-7). Penalize dependence in the binary S by 10.
* From visit 3, up to 32 slots go first to checks of prior equations.
  For each distinct nonempty mask, retain the representative maximizing
  fitted context similarity plus .3 times raw context similarity.
  Use greedy coverage with optimistic probability $1-\epsilon$.
  This is a deliberate forecast that the proposed checks are true.
  Save expected rank under this model, the truth-conditioned reference
  and the realized gain **before** the other questions. Checks may
  reuse an anchor. Fill remaining slots from consecutive anchors.
* Unchanged fixes the entire writer at G0. Sparse uses the fixed sparse
  39B scorer and Old repeats 39B Live. Both keep the old full weights.
  Plain asks only for novelty. Random samples distinct verification
  masks without preference. Unweighted keeps full weights. Word
  uses the initial context for questions. Base keeps both initial
  scores but adapts the span and distance. Early and Mid freeze all
  instructions and scores including the space at G2 and G4. Stale
  lags the entire writer two visits. Every control refits the learner
  throughout. The exclusion of past questions always stays current.

[Handoff](circuit_send.py) at fold 5 and again at fold 6, 768 new
descriptions each time. Every source G0–6 and control writes a batch
for a new learner. Score the whole panel with the sender's 39B Live
score. For differences in its R use 20 minus raw context similarity
minus .75 times raw bag similarity, seeking distant supported pairs.
Keep the top 12 per anchor. Greedily take 160 binary-independent
questions by descending score. Every accepted subset is independent.
Discard the sender. From only its own replies, the learner fits both
metrics, then chooses up to 32 checks as above from all fresh pairs,
filling unused slots with high-novelty offers outside its current span.
Refit on 192 replies. **This learner alone** writes the next 160
questions on fold 6. No past scores, examples, vectors of fitted
parameters or answers are copied into the recipient. The common feature
cache, prior and algorithms persist. Choice of pairs is the channel.
G0 here is a fresh initial sender, with the same 384 handoff questions.
Also report Extra, four times as many inference draws from each
stage's G0. Extra is a sensitivity check, not a FLOP conversion.

* On the G6 path separately give priority to S instead of R (All),
  remove that priority (Soft), remove both priority and independence
  (Raw), or replace the check phase with new examples (None).
* [Diagnostics](circuit_trial.py) compare full retention of all 1,152
  replies for every terminal source policy plus two fully fixed
  collectors that use Sparse or initial Live scores from the start.
  Separately, **after** normal runs freeze, use public truth to thin
  each terminal policy's fold 5 approvals to the common minimum true
  count and the common minimum false count. Common random positions
  set priorities. Refit these pupils, repeat the whole fold 6 handoff,
  thin again, refit again. These privileged results can refute a
  volume explanation. They cannot qualify as deployable methods.
* All source arms have the same nominal 2,359,296 pair positions, six
  fits and 768 queries. Each handoff budgets two full square score
  passes, 192 queries and two fits. Same deployment assignment draws.
  Fits, mask search and sorts have unequal CPU costs. Report timings
  by arm. Open collectors are cheaper. No exact FLOP equality claim.

## Frozen predictions and decision

On both Strong and Blind predict G6 Live has >15 more backed dimensions
than Plain, beats G0 by >15 percentage points directly and >8 after the
first reset, and has a smaller advantage over G0 after the second reset
than after the first. These are pass@1 contrasts. In Blind also predict
at least eight more true questions in the first 192 than All, and at
least one Live source visit with a contaminated R despite the uniform
reference below .01. These last two are empirical bets about correlated
mistakes.

After freezing all ordinary learners use [39B evaluation](glossary_eval.py)
with fresh keys on fold 4 (calibration only) and fold 7 (public monitor).
192 vendors per rung, 16 tries. At source and both handoffs require

* three new joint records of at least .2 points on @1 and @4, final
  @1 and @4 above all G0–4, and no adjacent @16 fall over two points
* G6 margins at least 2/1/0 points on @1/4/16 and D* strictly greater
  against G0, Extra and every non-lag source comparator
* at least .5/0/0 points against Early, Mid and Stale
* maximum absolute rung acceptance gap at most .15 and pooled false
  approvals per attempt at most .12 for each G0–6.

Also require 2/1/0 points under retention and no loss on any of the
three rates after either count match, against all terminal competitors
in those comparisons. Variants are explanatory. Passing would justify
a fresh public replication only. A single seed gives no training-level
error bar. Run modules `circuit_trial` and `circuit_check` in the 39B
environment. The checker rebuilds the learner and calibration, verifies
every SQL bit against SQLite and checks two deployment vendors per cell.
