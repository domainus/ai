# What the paired feedback experiment can identify

Written during the first public pass, before seeing the transfer
outcomes. [Experiment](TRANSFER.md) · [paired upper bound](MODULES.md).

Under the active-stage construction each inactive edit gives exactly
the same six residuals as doing nothing. Because every input feature
subtracts the corresponding baseline feature and uses a common
comparison set, every such edit scores zero. That includes the signed
rank. In a tie the earlier no-op wins. Hence every upgrade returned
by a test rule is either a no-op or an edit of the active stage.
Exchanging the complete feedback tables always returns an inactive
edit or a no-op. Both obtain the no-op outcome vector exactly.
The same is true of the fixed scout and stage-only controls.

Thus the predicted interaction from first to final **equals the
ordinary gain** on these paired episodes. A positive swap difference
alone only establishes improvement over the baseline action. It
provides no further evidence of better learning. This argument also
predicts a check on the sealed-off public output columns before
reading them. The common-action bound addresses fixed preferences,
but a learner could infer the active stage with one bit.

## Additional one-bit control

Even the fixed per-stage code fit can be weak. Give a stronger fixed
preference model the correct stage and *all* practice evidence,
then remove its access to results on the current menu. For each
stage separately, fit the relative count vocabulary of the six
eligible edits by ordinary ridge regression on jury-hit differences
to no-op. Use unstandardized counts and squared loss summed over
observations. Choose the penalty from 1, 4, 16, 64, 256 by the most
hits in leave-one-practice-batch-out prediction, taking the smallest
penalty on ties. Refit on all practice cases. Include the no-op when
maximizing predicted utility. This diagnostic is privileged, and
costs extra regression work. No new model calls or graph starts.

Also permute the six **active** edits' scout reports, preserving the
baseline, all inactive evidence and the active stage. Consider all
720 permutations including identity, the same permutation within
each menu. Report identity minus the mean for first and final. This
isolates correspondence within the active stage. For a rule using
only scout reports, systematic selection of a preferred index in a
tie need not be uniform. Recomputing winners after each permutation
keeps that tie behavior. No claims of statistical significance.
Both controls are diagnostic. Neither alters the original decision.
