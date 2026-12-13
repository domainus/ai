# 25D · Can a change inside a measurement beat every choice of measurements?

[25C](ACQUIRE_RESULT.md) improved the acquisition policy twice and
then stalled in both modes. Here the learned object of interest is
the fresh solver's training data. Keep the same [labs](NETWORK.md).
Ask how much **any** calibration policy could gain with the original
probe service. Compare to the same fixed Share planner with a single
change in that service. Public development only.

## All-walk ceiling

Fix one realized lab, including even the boards never queried.
Omit erasures from its undirected graph. Let $w_v$ denote each
true word, $w_0=0$. On an available edge e between u and v the
released word is $w_u\oplus w_v\oplus x_e$. The residual $x_e$
has 48 bits. It may be zero. Only the analyst sees it.

An outward-only acquisition always leaves each learned word equal
to the XOR of replies along a simple path from the reference. This
holds initially and extending adds one edge to that path. All
interior true words cancel in pairs. Thus the word at v is correct
only if the path residual is zero. Even an omniscient policy cannot
exceed the number of targets admitting some such path. Relax this
to **any walk** for each target separately, allowing unlimited
time, reuse of observations and inconsistent choices between
targets. An incorrect measurement might help cancel another one.

Take any rooted spanning tree of the reference component. Let d_v
be the XOR of residuals on its path to v. Set $z_e=d_u\oplus x_e
\oplus d_v$. Tree edges have $z_e=0$. Let L be the binary linear
span of all these z in the component. Then the set of residuals
obtainable by walks from the reference to v is exactly

$$
d_v\oplus L .
$$

For necessity sum the identity for each edge along the walk.
The d values cancel at each intermediate visit. For sufficiency
the tree path to u followed by e and the tree path back from v
is a closed walk with residual $z_e$. Concatenate the required
closed walks before following the tree to the target. Thus a
reachable target counts exactly when $d_v\in L$. The count W
over all targets is a pathwise upper bound on correct words under
**every** such acquisition rule. No independence of edge errors
is needed. W need not be attainable by a tree. For example a
triangle at the reference with residual seven can repair a
single incident bridge of residual seven on a walk but never on
a simple path to the bridge's leaf.

[Implementation](reach.py) inserts vectors by highest remaining
bit. Each XOR by a stored pivot preserves membership and clears
the highest set bit. A nonzero reduced vector adds one independent
pivot because no combination of the earlier pivots can have that
leading bit. [Tests](../../../tests/test_rsi_phase3_reach.py)
enumerate all 15,625 four-vertex networks with two-bit residuals
or erasures and compare to search on (vertex, residual).

The bound does not cover a solver allowed to guess arbitrary
words, infer new replies, change its search order, resample a
measurement or update the descriptor model. It says nothing
directly about client hits or partial agreement.

## One fresh test

[Driver](reach_trial.py), public key 8141. Use 4,096 fresh labs.
Keep the original 256-branch probe in Index. In Degree rank each
site's options by the number of links to other sites, descending,
then by index. Keep the same smallest-domain rule, branch cap
and verifier. Both online planners use Share with the frozen
Blind estimates from 8131, even when changing the service makes
those estimates inaccurate. Neither sees the analyst's data.
Simulate the complete paired potential replies to compute W.
Also check a stronger Index with 512 branches as a diagnostic.

Predict positive mean D, the number of **actual** correct Degree
words minus **W for Index**. Prior to locking this prediction, a
scratch test with approximate probabilities gave 3.74 clean words
for Share and an optimistic 4.16 with separate ten-hop paths and
foresight. On a second scratch screen, 512 probes per density,
Share with Degree under recalibrated probabilities gave an estimated
4.28. Both are proxies. No key 8141 outcomes were used.

Allow a single one-sided .01 test conditional on the frozen inputs.
Under the null of nonpositive mean, for a fixed b in [0,1) the
factor $1+bD/6$ is positive and has expectation at most one.
For independent lab draws the product also has expectation at most
one. Average the five products with b=.1,.25,.5,.75,.95. The
probability that this mixture reaches 100 is at most .01 by Markov.
For a mean null at positive m the corresponding factor uses
$(D-m)/(6+m)$ in place of $D/6$. Only m=0 is the original test.
As elsewhere this models pseudorandom draws as independent.
Report a failure if the threshold is missed. No inference on
client pass rates or additional keys from this test.

The planner in each arm buys ten probes unless none remain.
Degree charges an additional 12 × 16 × 12 population counts and
a stable sort per site per measurement. This experiment isolates
a change at equal branch caps. Record actual branch counts and
wall times. It cannot establish a compute-matched RSI win.
