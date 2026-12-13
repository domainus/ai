# 25E · Change the experiment, or change its selection?

**The fixed change to the experiment beat the bound on selecting
old experiments in mean training yield.** This is a public mechanism
test. It locates room for improvement inside the measurement. It
does not demonstrate recursive improvement.

[Prediction and proof](POSTERIOR.md) locked at 8aa86d6 ·
[raw counts, error frequencies and conditional bounds](posterior-8151.json)
· [recount](../../../tests/test_rsi_phase3_posterior.py)

## Result

In 6,144 new labs, Degree with the fixed Share planner made 60,543
measurements, reported 31,349 words and recovered **26,377** exactly.
It used 5,941,396 branches on the selected measurements. The
conditional upper bounds for the original service summed to
25,623.5468784. Averages were 4.29313 observed and 4.17050 for the
conditional bound. The difference .12263 is a sample statistic.

The precommitted one-sided log mixture was **6.86667**, above
log 100 = 4.60517. Under the stated independent-draw model this
rejects the null that Degree plus Share has no greater population
mean than the oracle selecting Index paths using all timeout flags
and the true error distribution. That oracle bounds every
outward-only Index acquisition policy in expectation. The test
assumes no direct use of simulation seeds, work counts or masks.
It gives no ordering per individual lab.

A secondary inversion brackets a conservative one-sided 99% lower
confidence endpoint between .0185 and .0186 extra correct words per
lab against that oracle. For mean margin m each log term is
nonincreasing in m since the derivative of (D−m)/(6+m) is
−(6+D)/(6+m)² for D in [−6,6]. The sorted marginal construction
is a convex combination of these log factors on the seven possible
counts. Therefore the mixture is nonincreasing. If the inverted
endpoint exceeds the true nonnegative mean, the fixed test at that
mean also rejects. For a negative mean even reporting a positive
endpoint requires rejection at zero. This is a per-experiment
statement, with no correction over other public studies.

## What changed

[25D](REACH_RESULT.md) failed against a different benchmark that
saw all realized errors and could exploit them in unlimited walks.
Here the selector could still see every erasure in advance, use
different ten-hop paths for each word and know the full probability
law. It could not see which returned words were wrong before selection.
A future system that obtains new information about those errors
would leave the class covered by this result.

An independent GPT-6.3 Astra reviewer reported no counterexample
after 40,000 mixed-density prefix checks and 470,596 conditional
product comparisons. They did not see the outcomes or inspect
the search kernel. The tracked tests recompute the log mixture two
ways. Run `python -m research.llm_rsi.phase3.posterior_trial` in a
fresh output location to regenerate the public trial (75.47 s here).
No model revision, equal-time claim, client evaluation or sealed
access. Degree used extra preprocessing at the same branch cap.
