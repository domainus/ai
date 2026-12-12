# Auditing the allocation experiment

[Plan](CYCLE14.md) · [boundary](BOUNDARY.md) · [forecast](FORECAST.md) · [inherited protocol](../temporal/REVIEW.md)

### Who gets to see what

A [public training grader](design.py) sees the public answer
and the proposed first residues. No training rule sees a
held-out question, answer or accept bit. For each slate the
rounded grader draws eight independent integer tickets, one
per possible residue, and an independent permutation of the
eight positions. Ranks within each group of equivalent copies
choose which ones pass. Restrictions of a uniform permutation
to disjoint groups give independent uniform relative orders.
Every combination of relative orders admits the same number
of interleavings. The two iid controls use the eight tickets
by position instead. The perfect public control has no grade
coins. All copies of the same public input receive fresh
grader randomization across slates.

The allocator receives the arm, row identities and its own
random streams. It has no argument for scores, grades or
answers. For quota start with one weight eight per slate, then
permute all slots of that input and visit uniformly. A fixed
subset of size $k$ has $k!(b-k)!$ preimages so this is a
uniform quota. Slate and shuffle share identical activation
draws. Shuffle privately permutes those realized weights
within the input. The [replay](audit.py) checks permutation
indices, credit coins and every effective weight. All arms
use the same initial model per seed and paired draws wherever
applicable. Different arms are dependent. Seeds are the units
of the confirmatory program comparison.

The [trainer](train.py) chooses the first passing proposal
for the body loss and applies the fixed credit rule to every
signed first-action grade for the projected distribution.
The gradient control saves the unit totals for audit only.
The calibrated [Transformer](model.py) stores counts with a
common positive offset of 8,953. The largest possible absolute
sum per row after removing the prior is
$6\cdot184\cdot8=8832$. The exponent span including the
prior is at most 8,952. The proposal [lottery](lottery.py)
clears denominators exactly. Each saved prefix of fair 64-bit
words must fit in the claimed half-open interval. The audit
checks all refinement positions and their order.

Only the first position has the exact projected law. Elsewhere
the trained body and fitted residual determine state probabilities.
The private weights do not directly supervise later positions.
A separate first-position distribution indexed by public input
is a strong inductive bias. Success here would say little about
a general language model without this structure. The public
teacher tilt is absent in warm deployment. The report compares
both tilted laws with warm probabilities before attributing
gains to recursive training.

### Work and accounting

One padded length-ten sequence costs $S=506880$ nominal forward
operations and all ten causal prefix calls cost $F=2745600$.
The dense budget in each update is

$$ 7200F+(4\cdot1160+40)S
   =7200F+4\cdot1170 S
   =3\cdot14560 S=8064 F=22140518400. $$

The first expression charges reference forward, training forward
and backward at twice the forward cost, plus 40 calibration
forwards. The second uses ten more anchors instead of calibration.
The third is either fully labeled baseline. One frozen inference
increment is 63 prompts times 128 new proposals. An ordinary
deployed model at generation $g$ uses $g$ updates plus one
inference increment. Frozen search uses $g+1$ inference
increments. All 16 seeds include the same 128 warm optimizer
steps. Across one replica there are 8,985,600 ten-token
challenge proposals and 67,520 optimizer steps. These are dense
Transformer budgets. Exact integer arithmetic, selectors,
labels, verifier calls and elapsed times are separate. Two
equal budgets need not have the same latency.

The [staged producer](prepare.py) includes public kernels
only. It excludes forecast results and evaluation code. Two
fresh process groups must give matching artifact digests before
freezing. Refit every optimizer trajectory from the saved
examples, with the inherited derivative checks, independent
label reconstruction and full-supervision row coverage. The
optimizer and dense transformer operators are shared. These
checks cannot rule out common defects in those operators.
Apply the inherited range checks to the body and additionally
check the projected first-position logits on every possible
active input. The actual first-position logit spread must be
below 55 and the largest pair log odds below 30.

### Evaluation

The [evaluator](evaluate.py) records the warm favorite without
access to a reference. The held-out interpreter journals the
two evaluation replicas. No copy diagnostic is used for training
or choosing a deployment winner. The [copy audit](stress.py)
takes candidate decisions from the warm block and six later
ordinary checkpoints, filters already recorded invalid decisions
starting at the favorite, and saves their flat indices. It
uses separate streams by seed, visit and panel size. Within
each panel the six rules use identical grades and independent
weights. At size 16 the two rounding coins reserved for the
second group and quota are immaterial. Every panel is checked
from raw priorities, bits and masks. Each univariate count
is binomial conditional on the input decisions in the ideal
stream model. Independence across rules is unnecessary for the
union bound. A zero or one forecast is checked by support.
The other counts use the two-sided bound $2e^{-n\,KL}$ obtained
by exponential tilting of the binomial. There are at most
$7\cdot2\cdot6\cdot33$ cells. Repeated copies measure a
specified coupling, not independent evidence of new solutions.

The [analysis](report.py) reconstructs public score margins
and probability gains, using 96-bit lower fractions and exact
rationals if a threshold lies within one unit. It separates
the signed-over-quota pass@64 prediction from both positive
transfer requirements. The competing loss is reported, never
counted as a promotion success. The [inherited checks](check.py)
rebuild ordinary grades and votes, sample and analytic estimates,
selection pressure, rank envelopes and diversity measures.
Replay and deterministic SHA checks detect discrepancies in
this protocol. They do not prevent out-of-band access by the
host owner.

### Challenges before opening

An independent GPT 6.3 Astra simulation used Philox with
multinomial proposal counts and hypergeometric credit draws.
It ran 16,384 paths per size and rule. All 40 forecasts
agreed within .007782. The largest practical issue uncovered
in review was common sampler code. A mutation zeroing all
64,800 continuation tokens per update could pass both the
producer and an audit invoking that same sampler. The new
[continuation check](suffix.py) reconstructs the input to
each raw Transformer prefix from archived previous residues,
independently normalizes pairs of exponentiated logits, and
uses separate semantic and alias tapes. It compares exact
actions and all log probabilities and entropies, including
inactive suffixes past the fifth token. The attack is now a
regression fixture. Simulated count summaries alone can admit
unreachable grade histories. Reproduction therefore requires
regeneration of the archived trajectories and matching hashes.

An independent scoring reviewer reproduced all twelve panel
laws and found two risks. Despite a safe global bound on
probability of a semantic answer, one of its two spellings
can round to a conditional mass of one. A synthetic pair of
opposite embedding weights ±3.8 passed the former global
screen. The extra alias guard bounds the unoverridden pair
log odds by the norm of the difference of the normalized
readout rows times the square root of width, and requires
a bound below 35. The shared semantic offset cancels. Every
stored alias probability at active inputs must also be more
than 10⁻¹⁵ from both endpoints. These guards apply before
opening. Second, a common bug reusing the slate coins for
shuffling could preserve all individual marginals. The replay
now decodes the ordered random stream without the panel
generator. A regression test couples two pairs of random
arrays and requires detection.

A Gemini 4 Neon reviewer independently recovered the clock,
the supported weight extrema, both thresholds and every
entry in the exact probability tables. The proof now states
at the outset that past realized weights are public. The
argument at zero minimum uses that option. Independence at
the critical rate refers to fresh sign kernels that ignore
all past grade and weight realizations. The model does not
license predictable drift in place of the exogenous envelope.
Two narrow implementation observations concern [law.py](law.py).
Supply a reusable sequence of public group sizes. The helper
iterates over it more than once. At unit cap the extra rounded
size has zero probability and an empty summation range. The
forecast already binds this code. The registered inputs use
tuples and cap eight, and the tests also cover unit cap.
The provider reported the requested Gemini 4 Neon as
`gemini-4-neon-high`.

### Reproduction

Use the existing project environment. In this directory,
`./run.sh proof`, `forecast`, and `test` recalculate the rational
record, regenerate the path archive and run synthetic fixtures.
A clean `train` does two independent training runs, then
`freeze` replays the registered forecast and checks every
checkpoint and action. Commit the training receipt and the
freeze in order. Only then can `score` consume the opening.
After retirement `verify` uses the saved decisions and journal
without regrading. The separate `replay` procedure uses a
released ladder and a new journal.
