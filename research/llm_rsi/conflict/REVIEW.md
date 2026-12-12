# Checks before the tenth opening

The [registration](CYCLE10.md) is unchanged. The exact [forecast](forecast.json)
and [certificate](certificate.json) predate new trajectories. The
following clarifications and tests are part of the pre-opening lock.

## Independent checks

- A GPT 6.3 Astra design review derived the two switch values and
  both critical constants. It found finite-horizon reversals of the
  one-update ordering. Both examples were rebuilt by [exact
  enumeration](counter.py). It also identified an exact threshold
  atom and a pooling trap for the shared acceptance rate.
- Gemini 4 Neon (provider-reported high variant) challenged the
  written proofs and computed all 20 bounds independently, bit
  for bit. It reproduced the 2⁸ fresh words, six- and eight-step
  reversals, critical exponents and both numerical grids.
  The [proof](BOUNDARY.md) now specifies deterministic drift
  envelopes, c>0 and conditional independence across inputs.
  Both reversal examples check both optimizer signs. The new
  [kernel caller](finite.py) also checks the subprobability
  invariant before using the fixed historical kernel.
- Separate GPT 6.3 Astra reviews challenged the producer and the
  examiner. The concrete issues and regression fixtures follow.
  None of these reviews had access to experimental data.

## Producer

The first-position law for the five public forecast arms uses
one integer ticket per proposal. The first visit has eight equal
integer counts. Later counts come from the preceding checkpoint.
At visit t and batch size B, multiply old counts by tB and add
each new selected count times the old total. The largest possible
row total after six visits is 8·23⁶·7!=5,968,807,044,480.
Check the denominator, integer counts, and 8 times the numerator
for the 1/8 event. Never threshold fitted binary64 probabilities.

A deliberately broken sampler could pass a replay using the same
broken function. [Independent reconstruction](audit.py) now
regenerates all tickets from source counts, the public assignment,
and a separate derivation of chunk bounds. It locates the sampled
state using an independently implemented cumulative search.
A synthetic fault forcing all tickets to zero in both paths must
fail. The raw repeat uses the same deterministic attention backend
as the producer even when called individually. A direct fixture
previously omitted the backend context and failed on the log
probability before reaching the intended corruption test.
The other harness failure was a test-local dictionary masking
the stress module. Both fixture issues were resolved before training.

The statement about rejected slates in the selection law concerns
**counts and cross-entropy targets**. The inherited
[body objective](../aliases/train.py) also uses KL on active
contexts. On total rejection the deterministic representative
is the first proposal. It can affect the body through KL on
later positions. The review demonstrated this by changing a
rejected context in a public-only synthetic fit. This does not
change the exact public count law. The experiment retains this
registered body objective and makes no claim of independence of
body learning across rows. Conditional on the episode schedule,
the five fixed public semantic projections use disjoint draws
at different inputs and receive no feedback from this body.

## Examiner

The postprocessing stage consumes the validity arrays that were
already scored and sealed with their checksums. It makes no new
queries and supplies no labels to the experiment. Per generation,
rule and width there are 16·63·128/N groups, each with independent
proposals in the ideal stream model. Conditional on the frozen
model, use the first of the warm search samples at generation zero.
The subsequent models use paired uniforms across generations.
The 126 bounded-mean tests need only within-cell independence for
the union bound. Pooled signs across generations are descriptive
direction checks. They do not imply seven independent repeats.

An independent calculation found that p=.03265860110165075
and .4282874336732506 can put a computed sharing root just inside
a cutoff when the exact root is outside. Width five can likewise
be misclassified at .2564165589416723. The [pressure check](stress.py)
uses cleared integer denominators and exact fractions for the
roots, first negative width, and pooled observed signs on the
recorded binary64 inputs. The underlying model probabilities are
still numerical. The new tests include all three counterexamples.
Another fixture supplied overly wide intervals with a passing
flag. The [report](report.py) validates all endpoints, widths,
and names. The freeze recomputes every interval and the coupling
certificate. The [exam checks](check.py) also rederive all eight
inherited calibration cells, including the truncated width-ten
groups. A synthetic 16-seed, 1,648-cell layout exercises analysis.

The shared drift is strictly positive through width three on every
interior p and strictly negative at seven. For width three use
3(1+x+x²)>3>1+y+y². The pooled first negative width must therefore
be in 4…7 for any panel. This registered check tests the kernel.
It cannot establish neural transfer. The mixture root restriction,
observed signs and two contextual transfer margins remain at risk.

## Resources

Each charged stage uses 22,140,518,400 nominal dense operations.
The [meter](../policy.py) counts full padded passes, including all
64 output logits. The cost is 7,200F+(4·1,160+40)S for projection,
7,200F+4·1,170S for gradient only, 3·14,560S for either supervised
control, or 63·128F for a deployment batch. Here S=506,880 and
F=2,745,600. One seven-proposal frozen deployment costs seven
stages. The same budget after warm-up covers six updates plus
one deployment for a trained model. Each non-perfect challenge
update pays 7,200 binary grades. It generates 7,200 tag bits.
Fresh uses every tag. Other routes use 900 of them. The three
mixtures also draw 900 mode variables. A stored constant mode
array consumes no randomness and is excluded from the count.
Public labels are 260, 270 or 14,560 per update as registered.

Additional diagnostic dense work per examiner replica is
23,759,601,868,800 operations. This is 16 seeds times 66
reference KL deployments, 67 pairs of valid and greedy probes on
63 programs, 67 public double probes on 40 single positions and
8 projected arms with 17 additional 40-position probes each.
The [report](report.py) records the components. The auxiliary
pressure study scores 8,128,512 candidate–route–width combinations
per replica with shared coins and no additional model calls.
The full 195-vote deployment panels, diagnostic grades, table
operations, fitting overhead and wall seconds are outside the dense
comparison. Baselines are not matched in access to labels. Keep
elapsed times and timestamps separate from deterministic hashes
of decision records. Training, preflight replay and the second
exam pass are evidence costs, outside any one contestant's budget.

Run `./run.sh test`, `proof`, and `forecast` using the registered
Python environment. Run `train` once on a clean checkout, commit
its manifest, then `freeze` and commit the lock. Run `score` once.
Use `verify` on the retired evidence. The raw archive is under
`artifacts/c10/`. All tests use public fixtures and synthetic data.
