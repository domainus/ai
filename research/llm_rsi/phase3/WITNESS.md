# 29A · What can an independent solver learn from checked witnesses?

Public screen, key 8501. Before asking a system to change how it
creates its own training data, check that the data can change the
next learner. Stay in the same family of constraint problems.
Drop the [third-probe restriction](REUSE_RESULT.md).

## Information flow

For each of 64 new worlds, give the teacher 48 unlabelled
[boards](SPLIT.md) to learn its local skew map. Give it another
64 boards drawn independently with that map. Every demonstration
requires a full assignment that passes every pair constraint.
The teacher ranks options by predicted projection, branches on
the smallest remaining domain and stops at the first witness
or its cap. Use the same attempt at caps 16, 64, 256, 1024 and
4096 by truncating after the fact. Check on a small fixture
that this is identical to an actual smaller cap.

Teachers are no learned map (source), 27D initial (G0),
G1, G3 and G6, from the [archived fit](split-fit-8311.json).
The matrix oracle knows the local map for ranking but follows
the same search. A privileged lesson set uses the intended
assignment on every board without search. No LLM calls.

Give a different learner **only** the demonstration source
vectors, site descriptors and successful assignments. For
each, sum the chosen option descriptors minus their site
means. Normalize the result to get row $b_i$. Accumulate
$S=\sum_i(x_i^T b_i-b_i^T x_i)$. Use the same regularized
polar readout as 27D. No demonstrations gives the zero map.
Evaluate on fresh 20-site clients, seven widths, cap 64,
16 starts. The deterministic pair checker remains fixed.
Report any accepted assignment that differs from the planted
one separately. The task accepts every feasible assignment.

## Falsifiers and interpretation

At cap 64 predict G6 teaches a student with at least .10
higher matrix alignment and .02 higher pass@1 and pass@4
than G0, and improves the 50% @1 frontier. Measure all caps
even if that fails. At every cap match the number of lessons
per world by retaining the first min(G0,G6) successes from
each. Compare the paired subsets. A disappearing advantage
indicates information through example count. Also compare
G0 and source with the full 4096 cap. These are search
substitution controls, not an exact wall-time match.

This is a ceiling and data-value test. The teachers came from a
different training method. It cannot establish recursion. A new
loop must learn to generate subsequent training records this way,
and must survive teacher replacement, own-history and richer
fixed controls. No private evaluation.
