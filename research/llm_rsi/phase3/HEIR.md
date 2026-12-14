# 40C · Can a checker train a better replacement?

Tier 1, public only. In [40B](CASCADE_SHARED.md), one repeated check
could beat all six transferred checks. Does letting one program write
the next program's curriculum improve *how that next program teaches*?
Test this before adding any answer acquisition or increasing scale.

## Intervention

Keep the [40A](CASCADE.md) graphs and solver. Frozen Qwen3 4B
description and word views, 768 descriptions per graph. Fix 576
random distinct candidate-pair SQL collision questions per graph,
including shared flip coins (Strong 0, Blind .04). A literal SQLite
check validates each answer before noise. Use the same 1,152 observations
over all six outer generations, including G0. A program w has 25 scalars.
For each school initialize its provisional edge logits to the heuristic.
Recompute graph features X from those logits and apply Xw six times.
The teacher writes a trajectory of six different views of every paid
question. No answer enters that trajectory. During source training
the teacher may already have fitted the same answers.

For a trajectory j let L_j(w) sum logistic losses over the six views
of all questions. Each fit starts from zero. With b trajectories minimize

    (1/b) sum_j L_j(w) + (3/2) ||w||².

Thus even exact replays keep the same effective penalty. Passing
stacked features divided by √b to the old optimizer, then dividing
its output by √b, gives this objective by substitution. The positive
quadratic gives a unique solution. The teaching operator is nonlinear
because the previous teacher chooses the graphs. Repeating one fixed
teacher on the same questions cannot improve this solution, even if
all its trajectories are retained.

* Source 9163, folds 0–1. G0 fits just the initial graph once with
  penalty 3/2. G1 uses G0's trajectory. Each new generation appends
  its predecessor's trajectory and retrains from zero on the archive.
  **Open** replaces the six parents by (g/3)G0, g=1…6, matched for
  fits, replay, SQL, graph depth and starting program. **Stop2/4**
  freeze the teacher at G2/4 for all remaining trajectories. **Last**
  discards replay. **Tied** uses a single full-information 40B
  trajectory, **Batch** sends the six separate 40B rows instead.
* Child 9164, folds 2–3. Transfer only the parent's coefficients.
  Use a new, common 1,152 answers. A fresh child fits one shared row
  from the parent's six graph states. Discard the parent. **Local**
  has no source teacher. On the child's own answers it learns a
  separate row at each stage to generate its trajectory, then fits
  the shared student. **Naive** fits on the initial child graph once.
  Both use fewer total SQL answers. Direct0 and Direct send G0/G6
  around this stage to measure attenuation. Batch, Tied, Local and
  Naive are cheaper challenges, not full-work controls.
* Reset 9165, folds 5 and 6 separately. Each child writes 4,096
  unverified positive examples after six passes. No SQL here. Only
  these examples train a fresh matcher. Deployment 9167 on fold 7,
  fixed calibration observer 9166 on fold 4, same 192 vendors/rung,
  exact whole assignment, retry estimates and .5 acceptance as 40A.
  Extra gives G0's child four times the deployment attempts per try.
  All use the same precomputed Qwen views. No model training or
  additional tokens. Names, templates and graph density carry over.

## Forecast and decision

On public development key 9111, source 0–1 directly teaching matchers
in 2–3, greedy widths 12–24 on fold 4, changing parents and unnormalized
replay went from 63.67 to 68.36% clean and 58.89 to 61.43% noisy.
Fixed parent repetition ended at 64.06 and 58.89%. Reweighting the
same live histories to constant mean penalty gave 67.48 and 59.86%.
These informed the design. No transfer through a child was measured.
Predict >1 point G6–G0 pass@1 after the child, a smaller absolute
effect than direct, and Local within one point or ahead in each mode.

[Gate](heir_trial.py) for a **fresh public replication** in both modes.
Three new pass@1 records by ≥0.2 points with simultaneous new pass@4
records, one in G5–6. No >1 point step down at any k. G6 must lead
G0, Extra, Open, Tied, Batch, Local and Naive by ≥2/1/0.5 points at
1/4/16, exceed all their D* (max width at ≥50% pass@1) and lead both
stops by ≥0.5/0/0. At every G, max absolute rung acceptance gap ≤.15
in both schools and pooled false approvals ≤.12. G6 lesson precision
≥.89 and above G0. Last and direct sends diagnose mechanism. No
independent training replications within a key. No sealed access.
Run module `heir_trial` in the 40A environment.
