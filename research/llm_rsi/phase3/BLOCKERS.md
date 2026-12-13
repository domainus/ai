# 18D · what can a failed search teach?

Public diagnostic, key 7402. No model revision or sealed access.
[18C](MARKET_RESULT.md) replaced solved assignments without
changing any of the jointly solved tasks. Measure the value of
information available **on a miss** before choosing a new learner.

For a search prefix of disjoint workers P, suppose job j is
uncovered and every worker serving j overlaps some member of P.
Delete members while this remains true, in order of choice. Call
the remaining workers C. No solution can contain all of C. It
would still need j and every provider is blocked. Every worker
retained blocked a provider by itself at the time we tested
deleting it. Further deletions cannot supply a new blocker for
that provider. Hence C is inclusion minimal for this job.
This need not minimize cardinality. Only a singleton labels an
individual worker impossible by this argument.

One development screen (740228) had many usable certificates on
larger tasks even when there were no successes. An unrelated
linear relaxation check (747123, specs 740215) occasionally
found covers, depending on the objective. Neither enters the
comparison. Use the same kernel as 18B with an optional record of
depth, worker and first uncovered job lacking any provider at
the next node. No diagnosis on hitting the selection cap.

Use 640 practice and 320 independent transfer markets drawn as
in 18C. For each take four calibration tasks each at (10,4,8)
and (18,4,12). For the two sizes separately, train a linear rule
to choose between Co and Anti from the average calibration signal.
Training labels are the paired difference in verified successes
on two starts per action at (24,5,12). Test on four starts per
action at each of (32,5,14) and (36,5,16), after freezing the
fits. Predict Co on a tie. Standardize on practice with standard
deviation floor 0.000001. Add .1 times sample size to the normal
matrix diagonal except the intercept. No hyperparameter search.
Also compare taking the sign of the mean repeated-pair signal
on successful assignments, Co on a tie.

Compare choosing the better fixed action on practice and seeing
only the number solved, the matrices' pair recurrence statistics,
the whole decision list on misses or certified cores on misses.
Use means over workers per core then cores per task, with zeros
on a solved case or no certificate. Also include sizes. Compare
full solved witnesses, combined summaries and rotation of the
same signals by one market. Count all starts, the subset with
**no calibration successes**, and the hindsight choice between
the two actions for each market pooling both target sizes and
all starts. One choice serves the entire market. No extra search
is allowed after choosing. The alternative policy's test scores
are retrospective only.

Forecast that over the 320 larger-calibration markets at least
half have zero successes, at least 90% of all missed calibration
searches at that size yield a certificate, and on the zero-success
subset the rule using the proofs beats seeing only successes by
two percentage points. To motivate specializing in proof feedback
also require a two-point gain vs using the decision list without
the proof or the matrix statistics alone on that subset. A joint
gain does not establish that the proof itself was necessary.
All diagnoses on these public data are exploratory.
