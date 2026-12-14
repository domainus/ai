# 53C · Repeated changes to the lessons

[Trial](parcel_cycle.py) · [Numbers](parcel-cycle-9359.json) ·
[Derivative audit](parcel-audit-9359.json) · [Sharp local bound](PARCEL_PRICE.md)

**Stop at Strong.** Recomputing what to teach before each step improved
retry coverage over teaching once. Direct training on the same public
jobs was cheaper and stronger at one attempt. Every learned rule
reached the largest tested load count at the first checkpoint.

## Comparison

One CPU training seed, the [53A cached Qwen adapter](PARCEL.md) and
the same 48 optimizer steps. All arms start with eight steps of uniform
teaching. For the next 40 steps compare the following.

* Uniform holds the original labels. Live uses the current solver at
  the beginning of each round to compute the labels.
* Once, Twice, Round and Step use the [53B derivative](PARCEL_PRICE.md)
  through the next AdamW step. They select labels that maximize
  first-order gain on a second practice panel, requiring the teacher
  to solve every recoverable root. Once selects at G1, Twice at G1
  and G2, Round at G1 through G5, Step before every remaining update.
  Each selection starts from the current Live labels. Labels persist
  until replaced. Round is called price and Step is each in the JSON.
* Direct takes the gradient of the actual ideal queue score on all
  1,920 practice jobs. It needs no teacher labels after the warm start.
* The objective for both selection and Direct is the equal average
  of pass@1, @4 and @16, except in the two @1-only arms.
  The last two controls omit the Qwen branch throughout.

All have access to the same fixed public data. Label training uses
1,536 forests (9356) and extra teacher feedback uses 384 (9358).
Direct can spend the feedback on the solver itself. One full-batch
update is a common unit. The internal work **differs**. Step needs
40 higher-order gradients, Round five and Once one. These are
optimistic ceiling probes. There is no equal-compute win here.

## Results

Use the ideal queue probabilities from 53B. First three columns are
the 960 jobs of 9357, last three the 1,024 shifted jobs of 9359.
All these public jobs had already been used. Times are cumulative
training seconds on M5 Max with one Torch thread. They exclude
shared Qwen features, forest generation, queue setup (0.27 s),
scoring and post-training temperature sweeps.

| Arm | @1 | @4 | @16 | Shift @1 | @4 | @16 | s |
|---|---:|---:|---:|---:|---:|---:|---:|
| G0 | 66.96 | 81.39 | 87.33 | 53.55 | 71.53 | 80.27 | — |
| Uniform | 74.18 | 82.68 | 86.60 | 62.21 | 73.71 | 79.23 | 1.27 |
| Live | 74.11 | 82.78 | 86.81 | 61.81 | 73.43 | 79.17 | 1.44 |
| Once | 74.29 | 82.16 | 86.21 | 61.70 | 72.48 | 78.35 | 1.45 |
| Twice | 74.14 | 82.38 | 86.33 | 62.11 | 72.84 | 78.43 | 1.67 |
| Round | 73.96 | 82.39 | 86.56 | 61.18 | 72.57 | 78.64 | 2.11 |
| Step | 74.14 | 83.26 | 87.01 | 62.24 | 74.50 | 79.91 | 5.04 |
| Round @1 | 74.74 | 81.70 | 85.54 | 62.53 | 72.07 | 77.54 | 1.99 |
| Direct | 75.77 | 82.60 | 85.88 | 64.15 | 73.90 | 78.77 | 1.99 |
| Direct @1 | 76.53 | 78.82 | 80.40 | 65.52 | 68.99 | 71.64 | 2.41 |
| Round, no Qwen | 73.28 | 82.63 | 86.97 | 60.86 | 73.32 | 79.43 | 0.99 |
| Direct, no Qwen | 76.12 | 82.26 | 85.14 | 64.39 | 73.11 | 77.86 | 1.11 |

On the ladder, Round minus Once at @1 was −0.32 ± 0.19 percentage
points. Round minus Direct was −1.81 ± 0.49. On the shift they were
−0.53 ± 0.22 and −2.97 ± 0.49. These are descriptive paired standard
errors over jobs, conditional on one fit. Step gained 1.10 points @4
over Once on the ladder but lost 0.15 @1. Every final @16 trailed G0
there. D* at @1 went 20 → 22 after the common warm start and stayed
there for every arm. Every vote for success requires a winning node.
Rebuilt forests matched all previous digests and every winning path
passed physical replay. Zero invalid approvals in this tree.

The 9359 jobs include 416, 275 and 167 whose shortest
solutions take one, two and three edits respectively, plus 166 unreachable
within the tree. On the three-edit group Step reached 36.17% @1
versus 37.01% Once, 40.00% Direct and 42.57% Direct @1. The JSON
also gives results after choosing a deployment multiplier by the
three-rate average on 9358. The chosen multiplier for Step was
unchanged. Direct @1 at multiplier .5 recovered 82.22/85.46 @4/16
on the ladder at a cost of 1.33 points @1. A comparison on one metric
can easily misread a change in policy concentration.

## Checks prompted by review

The Astra reviewer recomputed the 53A hit rates and flagged the
comparison point. High and Low in 53B lie on opposite sides of the
**Live step**. Both can improve or regress against pre-step weights.
[The audit](parcel_audit.py) checked a forward difference along the
actual High direction including both Qwen factors at G1 and G5.
Extrapolating from mixture weights .025 and .05 gave 16.422 and 9.050
basis points against derivatives 16.439 and 9.057. Increasing only the
post-Live logit scale by 2.5% gained 4.52 and 6.58 basis points @1
on 9359, while losing 14.58 and 8.01 at @16. Maximizing only @1 on
9358 selected the highest tested multiplier (4×) at both checkpoints.
It gained 0.97 and 1.61 points @1, costing 7.27 and 7.50 points @16.

The Gemini reviewer also identified the temperature confound and
the cost of deliberate off-path misses. For High versus Live the
paired @1 changes on 9359 at G1 and G5 were +8.31 ± 3.00 and
+9.71 ± 1.65 basis points. Neither the scalar test nor full-round
scores isolate ranking improvements from sharpening. The bound
applies only to choosing one continuation per node. A deployment
policy that prices a return to a sibling has a different state.

A first run stopped when an assertion compared warm starts across
different architectures at the first no-Qwen arm. It saved no report.
The corrected run checks identical warm starts within each architecture.
The completed 53B Live trajectory also matches the shifted endpoint.
Focused tests include fallback to a winning sibling, an exhaustive
forest, a finite difference, both score objectives and an optimizer
replay. Run the parcel_cycle and parcel_audit modules with the 52E
cache in a fresh output location. The checked-in outputs are exclusive.

## Decision

Solving more teacher jobs is insufficient. A teacher with ideal
information can direct a small local move, but here the same feedback
can update the solver directly. Giving the teacher a gradient through
every step did not produce a sustained frontier advantage or a
transferable change to the improvement procedure. Stop changing
targets on a fully observed queue. The next test needs an improvement
that can **create evidence unavailable to the starting procedure**.
