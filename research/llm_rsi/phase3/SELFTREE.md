# 48B · The search program must build the next search program

Public Tier 1. A depth-limited binary tree has to match every specified
input and output. Search can fail by exhausting its node budget. Checking
a tree takes just one traversal per example. All programs here operate
on Boolean tables. No sealed data, external process or executable model
output enters a program.

The key restriction is that the upgrade itself is a collection of these
same decision trees. The current solver has to synthesize every tree in
its successor. It can influence search order inside that synthesis. It
cannot change the specs, their labels, the depth, the checker or the fuel.
A new policy contains no inherited votes. The test of recursion is whether
using that capability helps *another* replacement on fresh data.

## Fixed before the public trial

Qwen3-4B on the Mac proposed 128 predicates in [four batches](selftree-qwen-9302.json)
via [bounded decoding](selftree_qwen.py). Each input to a predicate is a
within-menu midrank. Use a different sampled 32-predicate subset plus
32 direct thresholds per book. Charge all draws including redundant and
constant tests. All arms share this one pretrained library. Development
on 9300–01 used direct thresholds and then a subset of this library.
Unrestricted votes performed poorly, so we constrain their influence.
The pretrained model writes the vocabulary once. Weights stay fixed.

[Builder](selftree.cpp). Search depth first, try the higher minority count
child first, cache only complete negative subproblems and always take
a proved solution of depth at most two. Use one expansion per mixed,
uncached state with depth left. This includes the exact two-level base
case. Compute the same one- and two-level cues under every branch order.
G0 maximizes negative worst child Gini after the best second split in
each child. A new program adds half the fraction of positive votes to
G0's midrank. At transfer all policies swap the winner with a uniform
alternative with probability 1/8 and randomize ties. The random source
is independent by job and attempt and paired across arms.

[Shared training inputs](selftree_data.py). Start from 512 random
planted partial specifications of depth three or four. Force each
possible first bit in turn under G0 with 32 or 64 nodes. Sample a
checked hit and a miss on the same job. A miss includes a timeout.
Convert the pair into two labeled rows of predicates about the two
splits. Sample new writing jobs from these rows. On 288 jobs of 30
rows at depth three and 160 of 54 rows at depth four repeat the forced
comparisons with three and eight nodes. This second set of pairs gives
the evidence for the next generation. Holding collection fixed isolates
the effect of which solver actually synthesizes the policy code.

[Trial](selftree_trial.py). Six updates on independent public panels
from key 9303. Each policy gets the same 192 compilation attempts per
round, 30 rows, depth three, four states. Pick the 32 exact programs
with most hits on the same separate 64 pairs, earliest on ties.
Replace the whole policy. No score from the final monitor influences
replacement. Compare the following on the same evidence.

* Live uses its latest policy. Frozen always builds with G0. First
  freezes the first policy. Replay uses Live from two updates back
  when available. This last intervention is a fork, not a separate
  learning trajectory.
* Entropy uses the fixed worst-child entropy builder. Direct runs its
  own live chain with a second direct threshold on every cue in place
  of the 32 model predicates. Direct still faces model predicates in
  the shared evidence and final exams.
* Also test G0 and fixed two-level entropy, worst errors and sum of
  squared Gini gains as cheap standalone algorithms.

Give every parent one fresh identical book (9304) to build a child,
then remove the parent. Test both on 9305. Make 64 policy-synthesis tasks
at each of 44,48,52,56,60,64 rows from a fresh pool and predicate set.
Use depth four with eight mixed states. Separately solve or refute every
job with a 20,000-state cap to measure available headroom. The scorer
rejects any unresolved census job or invalid success. Include infeasible
tasks in every denominator. Report the fraction solved by a uniform
1, 4 or 16 attempts out of 16, and the largest rung above or at 50%.
Record per-job successes, per-policy wall times, and work in the order
hits (or forced trials for collection), expanded states, column probes,
ranked branches tried and cached refutations. The node and data caps
are matched. Probes, voting work and elapsed time can differ.

Require in **both** parent and child tests at least three half-point
gains with one in the final two rounds, a two-point final pass@1 lead
over every comparator and G1, a larger pass@1 frontier than G0 and
Frozen and no loss at either retry count. The exact checker gives zero
false approvals by construction with independent row replay. Validation
accuracy of the selected predicates is a different quantity. It predicts
split success, not the overall frequency of solving tasks. Success here
could only justify a second exploratory check with a weaker teacher.
