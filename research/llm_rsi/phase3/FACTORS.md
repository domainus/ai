# 46A · Can Qwen learn to compile simultaneous sums?

We need a learning problem before we can ask a system to change how
it learns. This public screen tests the first requirement only.
No hidden generator, no reference use in training.

## The task

Compile distinct rows $x_i+x_j+x_k$ over formal variables. There
is one output per row. Emit a straight-line program of additions.
Reuse any register. The last $m$ destinations are the $m$ outputs
in order. Pass if the program computes them all within its budget.

This has a simple optimality reduction. Trace a row's last addition.
In the free commutative monoid its two operands have disjoint supports
of sizes 1 and 2. Multiplicity cannot decrease. Each distinct pair
costs an addition, in addition to the $m$ outputs. Conversely a set
of pairs hitting every triple gives code of exactly that size.
Thus optimum cost is $m$ plus the minimum hitting set size. This
applies even if unused registers contain repeated variables.

The reduction contains ordinary graph vertex cover. Add a common
input $h$ and make one row $(h,u,v)$ per edge. A pair $(u,v)$
helps only its edge and can always be replaced by $(h,u)$. A
cover by hub pairs is exactly a vertex cover on the original
graph. Checking a proposed solution uses a forward scan of bit
sets. Track repeated coefficients by a sentinel. Neither optimality
nor the solver's internal representation enters that check.

## How the learner writes a program

Draw distinct triples uniformly without replacement. With $n$
inputs and density $d$ use round-to-even of $d$ times the number
of possible pairs. Each policy repeatedly chooses a first addition
and removes **all** rows it covers. If both alternatives of one
row have degree one, take its third choice, breaking ties in row
and pair order. This preserves some optimum by replacing the
single-use add. Else score each pair by the sum over its rows of
a message depending on its unfinished count and the sorted counts
of its two alternatives. Cap counts at eight **only** in the
message. Draw from softmax over all remaining pairs by independent
Gumbels. Recompute after every shared addition.

[Qwen3-4B-Instruct-2507](factor_model.py) answers one short
English compiler question at each of the 288 possible contexts.
Its message is the Yes minus No logit. The resulting lookup
table compiles the model policy for arbitrary input sizes.
The model sees local structure only. We change real weights
by rank-eight LoRA on block 36's down projection. Freeze its
input $V$ and the original residual $H$, evaluated in MLX. The
branch reads in FP32 and recomputes final RMSNorm and the two
vocabulary logits. For column $u$ along the mean input, update

$$
 H'=H+2V(I-uu^T)AB.
$$

$A$ starts random, $B$ zero. Free removes the projection. The
projection protects a very large common input component.
No trainable prefix or downstream logit is cached across steps.
Each Qwen policy pays 26,496 logical prompt tokens, amortized
across all uses. Each update evaluates the changed projection
on all 288 contexts. Reuse the identical frozen computation.
Report its measured cost separately. Messages, timings and
candidate counts are public. Private model files stay local.

## Public development and test

Development keys 9230–36 included planted packings (easy to
peel), uniform tasks, comparisons with mixed integer solutions
([9232 witnesses](factor-reference-9232.json)), and tuning
learning rates. The 9232 public panel was reused. Do not treat
that panel as a fresh test. Large Adam steps often gave near
deterministic choices.

* 9237. Train for 96 batches. Each has 48 new jobs at 10–14
  inputs, density 1.2. Try eight programs each. Use total extra
  additions times the likelihood score with leave-one-out
  centering. The score sums local log probability gradients
  along the path. Conditional on the job, other attempts
  are independent, so this estimates the gradient of expected
  length. Validate every program. Use Adam, as specified in
  [factor_trial.py](factor_trial.py). No reference is needed.
* Compare Qwen, Free, shuffled adapter responses (Random, same
  initial policy), direct training of the table (Table), and
  adaptation of a hand policy by Qwen (Blend) or a table
  (Direct). Same jobs, trials, steps and random numbers.
  The hand start is 24 times the reciprocal geometric mean of
  the two other counts. Include the original model, quadruple
  its logits, and eleven hand policies. Include every sixteenth
  Qwen checkpoint. No best checkpoint selection.
* 9238. After training use 32 new programs per width
  12/16/20/24/28/32, density 1.25. Each budget comes from the best
  of 96 independent hand-policy attempts on that task. Use
  32 each at scale 48 for reciprocal geometric mean, reciprocal
  maximum and reciprocal arithmetic mean of alternative counts.
  This is a feasible benchmark, with no claim of optimality.
  Give every arm 16 independent deployments per job. Record
  mean pass@1/4/16 by sampling attempts without replacement,
  largest width with at least half at each, mean integer
  excess, and validity by symbolic execution. Negative excess
  is allowed. The larger widths are public extrapolation.
* Predict Qwen will beat its starting policy by five points at
  one attempt but fall short of the best fixed hand policy.
  Compare retries too. One run for finding headroom. Even
  success would establish only first-order learning. The next
  question is whether the model can improve the training rule
  of a new solver.

Reproduce with modules `factor_cases`, `factor_model`, then
`factor_trial` in `research.llm_rsi.phase3` on an empty output
path. The files are exclusive. The first two need SciPy HiGHS
and the local MLX model respectively. Only the latter cache is
needed for the trial. No credit for shared training speedups.
