# 37A · Can learning which SQL inserts to run improve the next learner?

Public Tier 1. One fit key (9115), one public deployment key (9116), two
paired fresh classrooms under 9117. No private input. This file precedes
all three. Run `scope_trial` followed by `scope_monitor` as modules in
`research.llm_rsi.phase3`. Python 3.12, NumPy, SciPy 1.18.1. Use one BLAS
thread. Preserve the tracked receipts elsewhere before a clean
reproduction. `scope_encode` uses MLX-LM 0.32.2 and the cached 4-bit
Qwen3-4B-Instruct-2507 on the Mac. Only this encoding stage needs the LM.

### What survives a reset

Consider a vendor changing its table names. Each reference table has
one known uniqueness constraint on (code, s_j), with a distinct j.
The incoming release permutes the same business roles and uses a new
description for each. Reconstruct every incoming constraint. A wrong
column gives a two-insert counterexample. Set the code and only the
claimed scope column equal. A collision in the proposed database but
none in the actual database disproves it.

A **practice** vendor exposes the reference list and one incoming
table. Each yes/no test inserts two rows with the same code and a chosen
subset of equal scope columns, then rolls back. The optimized reply
is membership of the target column in that set. Checked against SQLite.
Strong returns the exact reply. Blind flips each reply independently
with probability .04. Each recovered match yields an example. Aborts and
abstentions yield none. There are no probes at deployment.

Fit on 6 independent panels of 168 practice vendors each, 16 columns
per panel member. Each writer has exactly 168 answer bits per panel,
including failed probes. Learning changes the retrieval score and, for
Live, the program that maps a new batch of scores to a test schedule.
Only the public practice transcripts supply supervision. Every
generation G0 through G6 is saved before any monitor scores are seen.

* Direct uses the accumulated pairs at layer 12.
* Reset starts the writer at that generation, presents a fresh pool
  of 336 practice vendors, and allows 336 bits. It then destroys the
  writer for that deployment. A new pupil at layer 6 receives only
  the multiset of recovered pairs. No scores, probe masks, previous
  pairs, or negatives survive. Row choice can transmit teacher
  preferences. The pupil has the same fixed metric update and a
  different representation. Repeat on a second paired pool with
  different deployment vendors. Both are parts of one training seed.
* Intervene at G2, G4 and G6 by holding all old pairs, inputs, coins
  and the pupil fixed. Replace only the eight learned coefficients by
  G0, G1 or the previous version (G1 and previous coincide at G2).
  This can reject an explanation entirely in terms of a better
  teacher-side solver or fixed design. It cannot prove a second
  independent generation of improved teachers.
* Report a diagnostic with each terminal reset book independently
  of label correctness cut down to the smallest common count per
  classroom using common random priorities. This probes a simple
  volume explanation. The value of a set of lessons is nonadditive.

### What the LM supplies

[Names](scope_names.py) form a synthetic English vocabulary of 32
entities times 12 actions. There are 16 distinct descriptions per role,
with distractors and six templates. Meaning is assigned by construction.
A privileged dictionary lookup would bypass the experiment. Agents see
only similarities and an opaque shuffled lookup address used to store
pairs. There is no decoding of row numbers. This is a test of transfer
within a restricted observation model, with no claim about real company
schemas. A random partition holds out entire entity-action combinations.
Folds 0–3 supply source practice, 4 supplied development, 5–6 supply
reset practice and 7 supplies deployment. Words and templates recur.
Each alias pair differs within a vendor. Different vendors may reuse
aliases. All splits are public.

[Encoding receipt](scope-encoding-9110.json) records all 6,144 individual
contextual embeddings, 51,563 logical input tokens, 51,840 padded,
320 extra to repeat one batch. The first tokenizer draft merged a
newline and aborted before saving. The recorded run appends an isolated
token. There is one fixed embedding cache for every arm, no LM calls
during fitting. Center on the unlabelled source vocabulary only, normalize,
whiten with ridge 2, then normalize again. Forward computation uses
mean contextual token features excluding the final newline. New aliases
need only their own feature and source normalization constants.
Development keys 9111–14 touched source and fold 4. They informed
features, scaling, budgets, test design and controls. On 9114 practice
the final Live design already trailed Price 603 to 647 exact pairs.
One earlier experimental normalization failed numerically and was
discarded. Counts alone are a poor reason to expect transfer.

### What changes

Write K for the Gram matrix of one frozen layer. For recovered pairs
(a,b), add to K(x,y) the sum of
`t [K(x,a) K(y,b) + K(x,b) K(y,a)] / 2`. Divide by the square root
of the two diagonal factors, each
`1 + t sum[K(x,a)^2 + K(x,b)^2] / 2`.
Use t=4. This is the normalized inner product of two unit-base feature
maps with extra paired coordinates in opposite orders on the two
sides. Hence each score stays in [-1,1]. It need not be a positive
semidefinite kernel. For one proposed pair (x,y) the derivative at
t=0 of the sum of scores on the archive is the added cross term at
unit scale minus the product-rule contribution
`sum K(a,b)[K(x,a)^2+K(x,b)^2+K(y,a)^2+K(y,b)^2]/4`.
[Implementation](scope_metric.py) checks this local proxy by finite
differences in the test suite. It is a heuristic for teaching value.

For layers 12 and 30 let x,y be base scores, u,v the two current
scores. The writer learns logits on
`10 (x,y,u,v,x²,y²,(u−x)²,(v−y)²)` starting at 40u.
Given a path with m_j answers inconsistent with column j, its likelihood
is proportional to `(.04/.96)^m_j` under Blind or the consistency
indicator under Strong. With adaptive probes, condition on the
pre-query information and each previously observed bit. Actions are
then known, and each factor is just the probability of the next
answer. Aborts, skipped columns and partial paths obey the same rule.
Freeze features before querying. Accumulate negative log marginal
likelihood `−log sum_j softmax(z)_j L_j` with squared distance to
initial coefficients weighted 3/2. Its logit gradient is the prior
minus the posterior. The fit restarts at the same prior after each
panel. The objective may be nonconvex, and the softmax model can be
wrong. The fitted logits change the next probes.

### Exact clean single-row benchmark

Given probabilities p and unit benefit for certifying a column, choose
a binary tree maximizing expected benefit minus a nonnegative price
times expected probes. A leaf holding one column can certify. Larger
leaves abstain. Every binary partition can be asked. With no noise
the optimum is the maximum over the following n options, including
doing nothing.

1. Retain k most probable columns, k = 0 to n−2 or n. Merge the rest
   into one abstention symbol if needed.
2. Join the two smallest masses repeatedly. The sum of merged masses
   gives expected depth. Expected benefit is the retained mass.

Proof. Remove empty branches. Move every abstention to the shallowest
abstention leaf, collapse unary nodes and certify any newly isolated
column. This cannot hurt. For an optimum with one abstention at depth d
and a certified column at depth e, if 1−price·e < −price·d, moving
that column into the abstention and pruning would improve the objective
for positive mass. Zero masses can be settled by continuity of the
finite maximum. Thus by pairwise exchanges a top prefix can be
certified. For each prefix put the smallest two masses at a deepest
sibling pair by the same exchanges. Contracting it subtracts their sum
from expected depth. Induction proves the merge rule. For all columns
certified, the cost equals entropy in bits plus KL in bits to the leaf
probabilities 2 raised to minus depth, since a full tree gives total
Kraft mass one.

[Price](scope_price.py) constructs each row's upper hull of cost and
benefit. An empirical weight multiplies its benefit by exp(.18 times
the standardized predicted derivative clipped at ±2). Marginal slopes
fall along each hull. Buying segments in decreasing slope optimizes the
fractional **expected** budget by exchange, assuming correct priors and
weights and zero noise. Implementation rounds the last purchase up,
orders purchases by mean predicted return per bit, tries spare singletons
if needed and stops exactly at the hard budget. The theorem gives no
optimality guarantee for this policy or Blind. For a full tree a true
leaf at depth d survives with probability (1−ε)^d since one corrupted
branch loses it forever. [Forecast](scope_code.py) takes both child
expectations recursively to include calls after a wrong turn.

### Alternatives and stopping rule

* Start freezes the initial writer but feeds it the improving solver.
  First fits once and freezes its coefficients. Price uses fixed
  20(u+v) and the same allocation and benefit. Once uses one test on
  each vendor's highest-scoring column under that blend.
* Flat uses balanced complete trees. Fixed uses 40x. Plug uses 40u.
  These three consume vendors in order. Easy ranks complete blend
  trees by inverse expected cost. Manual adds the same derivative
  weight. All static writers can collect as many pairs as the budget
  permits. This matches SQL and data budgets. Head fitting costs
  extra CPU work and cheap baselines keep their speed advantage.
* Naive learns only from completed matches treated as true. Full
  learns the path likelihood but commits to complete trees in
  Manual order. Both are diagnostics.

Deploy on 192 fresh public vendors at each of 4, 6, 8, 12, 16 tables.
Maximize the sum of scores over assignments. Use 16 independent
Gumbel perturbations per entry with scale .01 and common random
numbers across arms. Count only exact whole-vendor migrations.
Report mean @1, @4 and @16 with per-vendor estimate
`1−choose(16−hits,r)/choose(16,r)`, D* as largest rung with @1 ≥.5
(0 if none), and unperturbed assignment as a sharpening check. Internal
acceptance requires every assigned column to be the unperturbed row
maximum. Log acceptance minus accuracy and the unconditional rate of
false accepts. This binary checker can reject correct migrations.

**Predict** improvement over G0 but failure against Price on resets.
To justify another public seed, require in Strong and Blind on both
routes at least three @1 gains ≥.002 with one in the last two steps,
a rung increase, terminal @1 and @4 at least .01 above G0 and every
fixed control, no @16 or unperturbed deficit and ≤.05 false accept
mass. Additionally require .005 @1 over each same-state writer swap
at both G4 and G6. These are exploratory decisions. No sealed exam,
promotion, independent-seed inference or wall-time parity claim.
