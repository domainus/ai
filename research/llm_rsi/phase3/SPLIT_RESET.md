# 27D · Reset and cost checks before client scoring

The fit used 14bdfab. After seeing fit code choices and before
reset, add two controls suggested by a gpt-6.3-astra skeptic.

1. Grid offers the six constant programs C4, D4, E4, F4, G4, H4
   (each repeated three times) to the same selector in place of
   Qwen. Both modes. Produces no LLM costs.
2. Degree omits judge selection. Transfer those four worlds ×
   48 boards per generation to 12 new degree measurements per
   world in each of the four four-world minibatches, costing
   the same number of boards in total. Use the exact same
   student solve on X. Replace the gradient target with the same
   independent degree statistic as used for Blind approval.
   This gradient before clipping has expectation proportional
   to Direct conditional on the current solver and world.
   The [degree calculation](TWINS.md) applies to skew outputs
   and every derivative of those outputs. Blind approval.

Keep the decision in [SPLIT.md](SPLIT.md). Additionally apply
the G6 comparisons to Grid and Degree, the latter for Blind.
Long is a cost falsifier. Count data preparation, one Self
trajectory and the 36 shared Qwen proposals, excluding model
startup, as time available for additional search with G0.
Allocate fixed branch caps 256, 1024, 4096, 16384 and 65536
on the same clients. Measure each as a separate run. Compare
against the largest cap whose entire client pass fits the saved
time in each mode. This favors the candidate because the original
64-branch client time is still unspent. If no larger cap fits,
charge 64. These unequal wall times are a lower bound on what
can be done by reallocating work, not full compute parity. The
ordinary comparisons against Static and First keep the same
training budgets, the same data, and the same 64-branch clients.
Use the public model transfer contract, no Qwen at deployment.

Measure the selected judge on the fixed reset panel as a
separate diagnostic, after locking all choices. On each world
generate X using the same .75 split on the 48 practice boards.
Reset the pre-update teacher on X. Record the true pair Brier
quality of the selected program against E4 and the G1 program
on that same teacher. Include the G1 teacher with its own code.
This diagnostic is retrospective and cannot alter training,
scoring, or gate decisions. No held-out sealed data.
