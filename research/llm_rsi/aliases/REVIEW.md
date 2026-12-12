# Cycle 8 · checks before the first training run

## Proof review

Independent read-only gpt-6.3-astra and Gemini reviewers (requested
gemini-4-neon, reported gemini-4-neon-high) looked for counterexamples
to the [finite-support classification](TIERS.md). They checked the
normalization, the jump at equality, martingale variance, the forced
tail construction and splitting of ties. Neither identified an
in-model counterexample. The second review prompted explicit indexing,
the two moving rates in the comparison, the e>1 jump argument and
the distinction between the stopped and unstopped process.

The first reviewer found a concrete numerical counterexample to
using floating inputs. For r=1/2, s=1/4, N=54 and c=2, e=1−2⁻⁵⁴
rounds to one in binary64. Threshold functions now accept only
integers and exact fractions. The ordered paths and the exact scalar
predictions in [the certificate](certificate.json) remain unchanged.
The scalar path archive is reproduced byte for byte at freeze and
verification. The probability bounds and their limited scope are
in [MOMENTS.md](MOMENTS.md).

The bounded-batch condition is substantive. For example replacing
one draw by Bₜ=t makes the critical jump in tπᵢ vanish, and adds a
factor 1/t to its conditional variance bound. An e=1 lower type
may then remain live. A time-varying rate or an infinite support
can also invalidate the stated classification. No infinite-horizon
claim can pass an external gate on the five-visit evidence alone.

## Training and measurement audits

A public-fixture reviewer found that the training sampler applied
the conditional table at the first position regardless of opcode.
An additive-first toy produced nonfinite entropy. A novel instruction
later in the sequence changed a log probability by 2.41 compared
with direct deployment. The corrected code dispatches by input at
every position. A regression test compares token probabilities to
direct forward passes. Registered public challenges have exactly one
novel instruction first. The reviewer flipped challenge aliases and
found the 18 semantic gradients, losses and priors unchanged on a
fixed-logit toy.

A separate reviewer supplied synthetic records in which mean coverage
was correct, but fabricated integer numerators could pass all paired
tests. [Recount](recount.py) now reconstructs all integer signs from
raw decisions, verifies coverage bit strings on all rungs, reconstructs
search indices and cross-checks the means. It matched all 1,296 cells
in the retired seventh study. An example with half and raw on
opposite sides of keep also exposed the risk of checking distances
only to keep. Compare all three pairs, 15,120 itemwise differences.
Tests include a corrupted count and a 1.8×10⁻⁸ displacement invisible
to a single reference at tolerance 10⁻⁸. Check warm alias probabilities
from the logits, matched initial H, continuity of H and the shared
semantic transcript. Comparing the common body hash includes the
offsets. It excludes only the separately measured alias table.
A broken common transcript invalidates the conditional prediction
and stops opening.

The pre-opening screen retains the [previous](../rotation/REVIEW.md)
body logit and semantic pair bounds. It uses the offset for both
members of the pair. Their summed mass is unchanged by alias
calibration. With a pre-split span below 55 and smaller conditional
mass above 10⁻¹⁵⁰, both aliases remain representable in binary64.
The low-probability bound concerns evaluation of log probabilities.
An arbitrarily small positive probability need not be realized by a
53-bit sampler. Overflow, nonfinite values or rounding to a degenerate
conditional law halt the study. No floor, clipping or label-based
repair is used.

## Resources, scope and commands

One ten-token forward costs S=506,880 dense operations and one
ten-prefix rollout F=2,745,600. The projected budget is
7,200F+(4×1,160+40)S. Gradient training uses 7,200F+4×1,170S
and full supervision 3×14,560S. All equal 22,140,518,400. For
deployment 63×128F equals one such unit. Surface operations,
semantics, label and verifier queries, audit passes, storage and wall
time are measured separately from dense training and deployment work.
Every projected batch uses 260 fully labeled anchors. All non-perfect
training slates use 195 simulated calls per candidate. This is a
controlled simulator with a known public instruction family.

The sandbox and exclusive opening follow [the prior study](../rotation/CYCLE7.md).
Use `./run.sh test`, `proof`, and `simulate` with PYTHON set to the
local project interpreter. Use `train` on a clean checkout once,
commit its receipt, run `freeze`, then commit the lock before
`score`. Use `verify` to check the archived run after retirement.
The local raw artifact directory is `artifacts/c8/`. The one-shot
opening has no monitoring or tuning path to the trainer.
