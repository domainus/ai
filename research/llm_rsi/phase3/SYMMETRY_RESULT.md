# 32C · The first edit erased half the useful directions

[Plan at ba60ae2e](SYMMETRY.md) · [model decisions at c4574551](symmetry-fit-8822.json)
· [reset](symmetry-reset-8823.json) · [independent recount](symmetry_check.py)

**Both screens failed.** One fixed statistical estimator recovered the
entire correct operator using only the static collector's fitting data.
It needed neither the validation data nor an LLM. The first model edit
restricted the search with insufficient evidence. The following edits
could never undo that restriction.

## Exact diagnosis

A Walsh character j takes value (−1) to the parity of the set bits in
j AND i at source i. Translation by d multiplies it by that character
at d. An instruction leaves matching signs intact. On a disagreement
the multiplier is zero for hard pooling, one half for soft. All later
operations multiply those same factors. Orthogonality follows by pairing
indices that differ on any bit where two characters disagree.

Here the simulator's six independent signed constraints leave exactly
16 of 1,024 characters, all nonconstant. The source residuals always
lie in that subspace. Every first fit board failed and just one harder
board succeeded. No true relation appeared among the first 12 options.
Strong and Blind both installed a hard spurious relation. Each erased
eight target characters. The incumbent can be retained or extended,
never shortened. The same filter processes votes about future edits
except in the designated interventions.

| Blind edit | Valid masks / 12 | Signed proposals / 4 | Installed | Target modes left | Squared gain on target / 16 | Reset hits |
|---|---:|---:|---|---:|---:|---:|
| 1 | 0 | 0 | HPH | 8 | 8 | 153 |
| 2 | 2 | 1 | KNS | 8 | 5 | 163 |
| 3 | 1 | 0 | ENH | 4 | 2.5 | 163 |
| 4 | 1 | 1 | none | 4 | 2.5 | 163 |
| 5 | 1 | 0 | APH | 2 | 1.25 | 158 |
| 6 | 1 | 1 | JPH | 1 | .25 | 169 |

The squared gain is the sum of squared multipliers over those 16
directions. The only survivor for Blind is halved. This is a property of
the linear filter. The whole nonlinear solver can still solve boards.
The count of signed proposals tests the named relation itself, not
equivalence on a wrongly restricted subspace. On the fourth Blind edit
the check tape was empty. All five evaluations tied. Strong finished
with eight target modes and squared gain five. All 24 direct programs
had the exact planted multiplier vector. They are correlated analyses
of one law. Even the unfiltered cumulative static ranking sufficed.

## Full population and solver reset

Each procedure learned fresh source ratings 48 times with six warmup
and six harder boards. The shared first stage supplied 140 solutions
out of 288. The G6 second stages supplied 91 Strong and 58 Blind.
Every population then trained a fresh solver from 384 reports.
The direct graph control uses extra graph computation on test tasks.

| Rule | Legal starts / 5376 | @1 | @4 | @16 | D* |
|---|---:|---:|---:|---:|---:|
| G0 optimizer | 201 | 3.74% | 6.28% | 8.04% | 0 |
| G0 double cap | 334 | 6.21% | 9.02% | 11.31% | 0 |
| G0 with graph inference | 2,215 | 41.20% | 47.70% | 51.49% | 16 |
| Strong G6 | 218 | 4.06% | 5.63% | 7.44% | 0 |
| Strong static teacher | 484 | 9.00% | 12.17% | 15.48% | 0 |
| Strong greedy | 593 | 11.03% | 14.59% | 17.56% | 0 |
| Blind G6 | 169 | 3.14% | 5.13% | 6.85% | 0 |
| Blind static teacher | 209 | 3.89% | 5.62% | 6.85% | 0 |
| Blind greedy | 240 | 4.46% | 6.81% | 9.23% | 0 |
| Any direct estimator or known relations | 2,294 | 42.67% | 58.92% | 68.45% | 16 |
| Given true ratings | 4,118 | 76.60% | 97.07% | 100.00% | 64 |

Two joint increases per mode. Neither mode beat all four one-step
substitutions on any increasing step. Blind never exceeded G0 on @1.
Strong did so once but stayed below G0 on @4. No illegal acceptance.
Each main model path used six logical calls, 3,456 input and 78 output
tokens. Including all interventions there were 47 physical calls after
sharing. Fit took 43.65 s and reset 119.98 s. These are opportunities
with different execution costs. The direct fits avoided model calls.

The independent gpt-6.3-astra reviewer confirmed the algebra and gates
and noted that excluding whole cosets after soft instructions also
excludes distinct edits. We did that, making the menu unnecessarily
narrow. An affine-flat search was suggested as a stronger static
estimator. Static already achieved exact signed recovery. The reviewer
also identified the common structure across resets. Even a win would
only show transfer across fresh coefficients with that same structure.

**Next test.** Allow reversible updates. Reset the shared structure
too. A procedure that transfers should learn which evidence to trust
on a new structure and produce more productive subsequent edits at a
fixed budget. Keep direct pooling and graph inference as controls.
No private evaluation. Use `python -m research.llm_rsi.phase3.symmetry_check`
for the count and spectrum audit.
