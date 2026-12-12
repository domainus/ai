# Cycle 17 · Audit before the locked exam

[Registration](CYCLE17.md) · [Hypotheses](DESIGN.md)
· [Feedback proof](BOUNDARY.md) · [Gate law](GATE.md)
· [Public predictions](FORECAST.md)

## Information paths

There are five operators, each with a hidden location in
a permutation. Public labels exist for 35 of 40 input rows.
The training grader table contains 255 at the other five.
No challenge, supervised label or grade is issued on those
five. The projected learner receives proposals, their
equality bits, a favorite and known channel parameters.
At a rejection, knowledge of what was proposed is part of
the evidence. It never receives the random suggestion as
an extra field. The privileged grader supplies true equality
bits. The supervisor gets all visible labels. Neither
receives the secret ladder.

Independent checks inspect truth and noise **after** training.
The model includes a discrete first-token head and a Transformer
body. All 40 possible novel IDs appear in an unlabeled batch
used for calibration. The inputs with zero exposure are
therefore known by name, and perfect visible labels identify
them by elimination. The experiment tests transfer under a
public bijection constraint. It cannot show invention of a
rule that has no observable implications. The labels of the
underlying challenge family are also computable by trusted
research code. The producer sandbox enforces separation
from the test key and examiner. Inside the public process
the conformity of code to the declared interfaces is checked
by reconstruction, not by treating the grader as a secure
service against arbitrary replacement code.

For each retained group, the learning kernel updates the
evidence on the queried row only. Marginalization then couples
all rows. The first position uses the resulting tickets, and
the fitted offset also affects later occurrences within
programs. The latter decision can depend on **all** earlier
semantic tokens. A perfect posterior need not give perfect
contextual behavior. Shield and Raw share proposals at the
first position and the same posterior. One teaches a
represented posterior mode and one teaches the first pass.
We require first-action identity and check it every visit.
The two full supervised controls share all optimizer steps.
Only the matching control changes the deployment head. It
also uses the same fair novel aliases as projected learners.

Before any correctness computation the examiner appends and
syncs one batch record for the local simulation and reference
phases. It binds the proposal hash, prompts, model, seed,
replica, arm and visit. The local simulator uses the complement
implied by public labels within the examiner. All six search
policies freeze their choices before the independent reference
phase. The privileged perfect selector is diagnostic. The
reference requires the same identity and matching proposal
and prompt hashes and consumes that registration once. A
reservation records intended access even on failure. Completion
requires the actual reference result, agreement with local
judgments and both replica hashes. The omitted-label contrast
uses the **already logged** warm call after choices are frozen.
The initial first action must agree at every occurrence of
the same operator. No extra score is requested.

## Costs and paired designs

For a length-ten padded batch use $S=506880$ nominal dense
operations per forward item and $3S$ for one supervised
training item. The ten causal prefixes cost $F=2745600$.
Every projected and native recursive visit, respectively,
costs

$$7200F+(4\cdot1160+40)S=7200F+4\cdot1170S
 =14560\cdot3S=22140518400.$$

These count every full output projection, reference calls
and body calibration. The separate validation of the full
projection, sampled prefixes, gradients and optimizer states
also checks the training witnesses. A supervised visit uses
$224\cdot65=14560$ full labels. At visit $g$ an inference-only
alternative spends $(g+1)\cdot63\cdot128 F$, since one
frozen rollout per decision equals one increment of work.
Recursive inference costs one such increment after $g$
updates. Warm training is common. Each noisy visit performs
7200 bit comparisons and draws 900 suggestion coins. The
routing and likelihood counters describe the random choices
and evidence used. They omit unused native uniforms reserved
on exact routes and candidate factors evaluated then discarded
on skipped groups. A skipped update can multiply by one.
A joint visit evaluates five permanents and their marginals,
15,360 edge contributions. Setup, bit lengths of products,
verifier runtime and calibration metrics are outside the
dense budget. There is no total time or data equality claim.

A diagnostic full rollout against the warm reference, greedy
and valid-prefix probes, public action probes and contextual
calibration probes are separate from deployment. Each paired
seed is a unit of evidence for OOD tests. The forecast applies
to 80 independent seed–operator pairs within a strategy under
ideal independent random streams. Selecting each public
operator once per seed is stratification. It has the same
mean as drawing one of those five operators uniformly. The
nonuniform prior does not justify replacing those five with
uniform random permutations.

## Adversarial findings

Two GPT 6.3 Astra reviewers challenged the original rate and
gate derivations. A further GPT 6.3 Astra check and Gemini
4 Neon (provider reported high) audited the written proofs.
The reviewers reproduced the cutoff constants, a finite
ideal-channel calculation and a counterexample to assigning
rate $B_iR$ to every exposed row. The clock proof needs
$q\ge4$, fixed list width, fresh suggestion coins and the
gate preceding the current grades. A three-state continuous
clock simulation showed unequal rates. It is outside that
theorem. Pass ignores rejections after seeing the grades
and does not satisfy the gate theorem.

Both later reviewers found the false first-mode preservation
claim. The scalar and vector implementations of rounding
already agreed on the corrected counts. The vector version
had an additional assertion that could fail before it used
the registered tie rule. A synthetic first visit gives the
counterexample in [Design](DESIGN.md). The tests also cover
a smaller two-ticket-step example and reject a denominator
outside the six-visit range. The imported layout check bounds
the largest unsigned product by $7(36\cdot2^{25})^2<2^{64}$.
Boolean matching matrices denote zero-one adjacency.

A separate finding on column-major histories was reproduced.
Updating a flattened copy lost events. Tuple indexing now
updates the intended operator and input for either layout.
The public replay additionally rejects non-injective visible
label vectors. Neither checker inspected any actual exam.
Independent synthetic verification compared 40,320 explicit
permutations for each visit in all 13 forecast arms and
exhausted 3,294,720 small support cases. These finite checks
complement the proofs and do not guarantee generalization.

### Producer and examiner attacks at `3880c61`

Two additional GPT 6.3 Astra reviewers used artificial
operators, no test queries and no real training data.

* The producer review recovered all 13 six-visit ticket paths
  by enumerating all permutations, reproduced forecast summaries
  within 1e−14 and checked Spread on 54,048 synthetic covers.
  A mask can be changed to a different **possible** mask
  while preserving a ticket path. The support replay alone
  cannot authenticate random draws. Both the original archive
  hashes and fresh deterministic regeneration remain mandatory.
* The examiner review constructed an internally consistent
  swap witness repeating a single operator. It could pass both
  visit-six thresholds despite violating the exposure schedule.
  Replay now compares the recorded operator, start, visible
  label, favorite and suggestion in order with the original
  training groups. It reconstructs the suggestion by testing
  all possible outputs against the eight tokens and pass bits,
  checks every start count and requires distinct alternatives.
  The visible labels cover seven outputs per operator.
* The inherited freeze check bound source and training hashes
  without validating the numerical fields a second time. Both
  scoring and verification now recompute the screens, enforce
  the strict inequalities and check the entire saved result.
* The trajectory separates the fraction of teaching targets
  (`training_taught`) from evidence retention
  (`training_evidence`). Gradient can have positive teaching
  with zero likelihood updates. The perfect arm has no inherited
  `training_retained` field. A regression covers both cases.
* Tests exercise missing, duplicated and altered registrations,
  absent numerical fields, an exact threshold violation and
  independent perturbations of the swap evidence. The
  registration, public forecasts and decision rules are unchanged.

A fresh independent review at `dd631b2` found one additional
malformed input. A signed missing label of −5 can index ticket
3 while altering the swap statistics. Both the pressure
witness and the ticket comparison now require integer labels
in the interval [0, 8). The numerical tests include an
otherwise consistent simultaneous shift of the missing and
alternative labels. The original writer uses unsigned labels.

For a retired `replay`, regenerate training in the private
temporary directory. Bind every regenerated training file,
recompute the numerical bounds there and pass that same
directory into the swap audit. This path works without
the original training directory. A small synthetic replay
tests the directory selection. The ordinary `verify` path
checks the retained archive. Neither invokes a new live trial.

### Second pre-opening review at `0db5147`

The Gemini 4 Neon review reproduced the stratified forecast
target, swap log ratios and ticket calculations. It found
three missing control screens. The first freeze candidate
`results/preaudit.json` was never opened. It included the
initial and calibrated alias checks only. Independent replay
of the hash-bound weights in 288 additional checkpoints gave
maxima below 4.429, 7.467 and 6.410 for Gradient, Anchor SFT
and Full SFT. The amended check includes all arms. Both
screen passes use deterministic Torch execution. Exact
equality and the separation threshold of 35 still apply.

The launcher already allocates a new private directory.
Scoring also tests writability and rejects an occupied
rescore path before opening. Retired replay uses its own
scratch directory and journal per invocation. It checks
the configuration digest, original access digest, regenerated
prompt digest, both file manifests and original batch records.
Archive verification authenticates the released key without
regenerating the ladder. Only a logged retired replay tests
the key-to-prompt mapping.

Registration compares array shapes and dtypes in addition
to the two journal hashes. Swap exposure requires retained
observations and exact start-array shape. The discovery
calculation checks both 63-row shapes before indexing.
Unexpected forecast directories already prevent freezing.
No proposal, training input, forecast or decision rule changed.
