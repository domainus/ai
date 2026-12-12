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

The examiner precomputes ordinary deployment judgments with
its separate checker, using the complement implied by public
labels only within that checker. The six inherited search
policies freeze choices before the hidden reference scoring
call. The privileged perfect selector is diagnostic. The
oracle independently interprets test programs and records
a batch entry before each access. The omitted-label contrast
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
updates. Warm training is common. Exact counters cover all
7200 bit comparisons, 900 noisy suggestion coins per noisy
visit, list routing, score factors and integer matching arcs.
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
