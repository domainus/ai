# 41B · Does feedback improve what a new teacher learns to teach?

[Feedback law](STEERING.md) · [question policy](steer.py) · [runner](steer_trial.py)

Public mechanism screen, one source draw, Strong then 4% independent flips.
No private tasks or training on deployment. Keep 39B's cached pretrained
Qwen3-4B role and word features, [SQL migration task](GLOSSARY.md) and
[40B shared checker](CASCADE_SHARED.md). All conditions charge the same
feature extraction. There are no new LM calls. The question schedule is
fixed code. Success alone cannot qualify for a sealed run.

## Prospective test

1. Source 9173. Sample 576 pair collision tests in each of folds 0 and 1.
   Fit a 13-parameter classifier on the intercept and static features.
   Fit 40B Tied on the same replies across six graph states. Its six
   applications in an unlabeled recipient room predict a reply probability.
   This richer teacher sees graph features that the new classifier lacks.
2. Reset 9174. In fold 5 sample 768 pairs from the candidate graph.
   The parent selects 64 distinct tests. Only the chosen 13-feature rows
   and the SQL bits go to a **new** ridge logistic fit. Use coefficient
   target .30 times the static source fit. In each batch greedily minimize
   the squared norm of the predicted residual after adding one probe.
   After the batch replace all its expected contributions by observed
   ones. A batch has no access to its own outcomes. Allocate 64 in
   one batch, two halves, six equal as possible (11,11,11,11,10,10),
   six decreasing (32,16,8,4,2,2) or individually. All five scan the
   same 768 slots 64 times. Also run one and six decreasing at .65 times
   the source fit, uniform sampling and closest to .5. Flip coins are
   attached to questions within each pool. Check selected bits against
   SQLite. Keep the same pool and coins across policies and modes.
3. The replacement ranks candidate pairs in fold 6 using just static
   features. Train a fresh word and context matcher from its top **512**
   unverified pairs. Also directly rank by static source score, Tied
   logit and proximity to logit 2 with no replacement or reset replies.
   Reverse 5 and 6. The prior and either positive rescaling have the
   same mathematical order. These bypasses make the advantage of the
   parent over the recipient visible.
4. Record 16 paired pool draws per direction for residual and coefficient
   error. Only the **first two** per direction incur downstream training
   and scoring. These are repeated subsets on shared roles and a shared
   source, never 32 independent training seeds. Calibrate the acceptance
   diagnostic on fold 4 (9175). Score exact whole migrations on public
   fold 7 (9176), 192 vendors per width 4,6,8,12,16,20,24 and 16 draws
   with the usual common perturbations and within-vendor scale control.
   Save pass@1,4,16, largest width at 50% pass@1, signed acceptance
   gap, false accepts and greedy. Verify all hit and gap aggregates
   from stored bits and re-decode two random vendors per cell.

Forecast for the .30 target, checked separately per mode. Mean squared
residual for six decreasing will be below 1/4 of one batch, mean
Euclidean parameter error below .65 times one batch. Six decreasing
will have smaller residual risk than six equal. Expect over two points
of pass@1 gain over one batch but a loss to the best of the three
direct policies. The .65 comparison checks sensitivity to the size
of an order-equivalent target. This is a test of how far the mechanism
travels under poor probability forecasts and a finite menu. There is
no assumption that the convex hull or independent-noise conditions of
Theorem 1 hold here.

## Development disclosure

On old public key 9111 I examined feature sets, label budgets, target
scales, overlaps, schedules and quiz losses. In one prototype the
highest-precision 512-pair set taught a much weaker matcher than some
lower-confidence sets. A straight-through gradient through two discrete
selections often had the wrong sign and made practice loss worse on fresh
subsets. I therefore separated steerability from task value and picked
a small target and 64 tests where a feedback effect looked visible.
These pilots informed the design. The held-out public numbers are
descriptive and do not address model, vocabulary or task-family shifts.
