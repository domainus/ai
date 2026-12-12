# How to test the signed update

[Plan](CYCLE12.md) · [phase law](MONOPOLY.md) · [finite forecasts](FINITE.md)

## What is being graded

The trainer sees 40 public input IDs at every visit. Each is the
pair of a novel operator and a starting residue. The random
permutation for each operator has one correct semantic output
on that input. Each of the eight outputs has two spellings.
Programs built from these operators are **compositions**. A
correct first transition can be followed by a wrong one. No
whole-program OOD test enters an update or routes a verifier.

The public simulator computes one hidden bit per proposal for
the first transition. The privileged training arm receives that
bit directly, the others get only a noisy pass. The simulated
preference is fixed before proposal generation. The activation
draw, shift and decision coin are independent on each proposal
and shared between arms at corresponding seed, visit and position.
Three random integers with denominators 7, 8 and 32 are drawn
even at rotation probabilities zero and one. The grader's saved
thresholds reveal public validity. Neither the selector nor the
update reads these thresholds. All draws, true bits, scores,
targets, body losses and calibration arrays go to the audit trail.

The ledger of signs for each input starts at zero. The gradient
control updates this ledger only for the tracking preference.
No feedback law uses a label to update the ledger, except for
the privileged arm. Body learning uses semantic cross-entropy on
the first passing proposal, with coefficient 1/2 for the KL
from the preceding body. After total rejection the first sampled
program supplies context and receives KL alone. No challenge
suffix receives a target. Anchors use token cross-entropy plus
KL. The reference is fixed within a visit.

### Distinguish teacher and student

The initial first-action proposal on public challenges is uniform,
including for the uncalibrated gradient and frozen controls. Warm
deployment always uses the trained warm model. After the first
update, the signed arm draws first actions from the current
student. The uniform control forces uniform first actions for
every training batch. The frozen control uses the original warm
model from visit two on. Both still accumulate evidence and fit
students. The visit-six public comparison uses the **post-update
student** on all rows in both arms. The forced uniform teacher
has mass .125 throughout by definition. The held-out contrast
uses the students' full deployed programs.

For the projected arms, the checkpoint buffer `first` is the
score plus 1,105 on active IDs, zero on inactive IDs. The common
offset leaves all ratios unchanged. Each score row has absolute
sum at most 1,104. The [sampler](lottery.py) forms integer
weights $65^{s_i-L}64^{H-s_i}$ between the smallest and largest
scores $L,H$. A 64-bit random word selects a half-open dyadic
interval. If the interval straddles a CDF cut, append words until
the entire interval lies in one bin. A finite set of cuts has
measure zero, so termination holds almost surely for ideal
independent bits. Real draws use domain-separated PCG64 streams.
The archive holds first words and an ordered sparse refinement
list. The first-position float uniform in the continuation stream
is reserved even if a ticket supersedes it, keeping later stream
positions paired. Continuations can differ when earlier actions
or weights differ.

The calibrated deployer uses log odds from the scores and the
warm conditional aliases at the first position. Separately, the
body learns a residual relative to its post-optimization logits.
That residual applies to **all** occurrences of the input ID.
The body and deployed first-action probes must both agree with
the student law within 10⁻⁵. The proof does not assert such a
fit at later positions.

## Evidence checks

- [Training audit](audit.py) reconstructs prompts, public
  permutations, all ordinary and privileged labels, noisy grades,
  shifts, first passes, exact ticket containment, all score updates,
  first logits and body calibration. It replays complete proposals
  and refits every checkpoint from the archived examples. A separate
  [objective check](objective.py) tests teacher inputs, scalar
  losses and derivatives of the 16 logits on every step. For
  semantic CE, a correct class receives the negative term in
  proportion to its two alias probabilities. In detail, if $p$
  is the token distribution, $P$ and $Q$ the student and reference
  semantic distributions and $i$ the class of token $j$, the
  derivative of $\log P_a$ with respect to logit $j$ is
  $\mathbf1_{a=i}p_j/P_i-p_j$. This follows by differentiating
  the normalized exponentials and summing the two derivatives
  in class $a$. Apply this identity to the one-hot target and
  separately to $Q$, then divide by the number of active tokens.
  All float64 reconstructions must be within 5×10⁻⁶ for loss
  and 10⁻⁸ for each derivative. Refitting shares the optimizer
  kernels. It does not independently certify their implementation.
- [Grading audit](recount.py) decodes packed votes and the earliest
  determining prefix, reconstructs all search choices and recounts
  all 1,840 rows. A perfect search with a nonzero miss mass can
  have binary64 discovery probability exactly one. The inherited
  count-only validator receives the next float below one in that
  case after checking equal coverage. Analytic checks retain the
  original probability. If a mean rounds to a boundary and a
  sample contradicts that boundary, retain a failed sampling test
  in the report with the counts. [Endpoint tests](report.py) compute the
  three analytic differences as exact rationals on binary64 path
  masses, including ties. The 110 corrected tests use integer
  numerators. Public mean thresholds use directed rounding with
  exact rational fallback.
- [Evaluation](evaluate.py) freezes the preferred warm residue
  before any grading using only the first input. This costs
  63 extra length-one diagnostic forwards per seed. A single
  equality bit is saved for each prompt inside the initial
  logged grading context. The [stress channel](stress.py) checks
  the bit against the first alias pair and every valid sample.
  It uses the same 903,168 proposal triples at five levels,
  hence 4,515,840 diagnostic grade decisions per replica. The
  whole-program stress judge does not select new samples for
  training, search or evaluation. Deployment still uses the
  earlier fallback judge. The pressure guard concerns expected
  gaps. Report sampled exceedances as well.

## Adversarial review before opening

Two independent GPT 6.3 Astra proof advisers derived the
competition and finite bounds. Gemini 4 Neon (provider reported
the high variant) checked the written proofs and independently
reproduced both integer certificates. We specified the
supermartingale version of the upcrossing proof and the
deterministic starting visit. The review's shared-shift objection
now has an [exact counterexample](FINITE.md). The occupation
result at a deterministic draw count cannot be transferred to
a policy-dependent visit count by substitution. Below 3/7 the
static wrong preference is a counterexample to uniform protection.
The more general changing-favorite law requires separate analysis.

Independent GPT 6.3 Astra reviews of sampling and scoring found
three boundary issues. The independent ticket checker needed the
order of assignments as well as the words themselves. Tiny
rounding differences between equal analytic sums could create a
seed win. The perfect-search endpoint could stop a count check.
All three have explicit regression cases. A separate review
also caught fractional stopping times silently cast to integers and
the need to handle a contradictory draw at a rounded endpoint.
The checks bind the reported mean stopping times and reject
fractional records. We also froze the
preferred residue earlier, separated valid contexts from taught
successes, added the derivative check and decoded deployment votes.

The [critical trial](trial.json) used 131,072 paths and two
independent processes with identical streams. Both outputs matched.
The largest distance to the nine forecast intervals was .000751
rounded up. Such a test cannot separate all pass rates sufficiently
close to one half. It checks the finite law on these horizons.

Run `./run.sh test`, `proof`, `forecast` and `simulate` in this
directory with the recorded Python environment. The scalar replay
can regenerate the decision archive in private temporary space
using just the tracked files. For the neural trial use the
inherited clean-tree train, freeze, score, verify and retired
replay sequence. The one-opening journal is local and append-only
in the harness. It does not attest to the behavior of a machine
administrator outside that harness.
