# 24C · Six useful edits formed one bad program

**Public exploration only. Both paths failed.** In the [trial](ROLLOUT.md)
the solver for each new lab started with zero weights. Only the six
instructions and their branches could survive a reset. Compared with
[24B](CLINIC.md) this used two practice boards instead of three and
28 dimensions instead of 24. No result is a comparison across keys.

## Is it getting better at improving?

For the same pre-edit program, the same labs and the same six Qwen
offers, replacing both teaching roles with G0 changed the next
program's mean alignment on 96 fresh labs. The rows below give live
minus frozen after the jury, in units of cosine similarity.

| Grader | G2 | G3 | G4 | G5 | G6 | Strict gains |
|---|---:|---:|---:|---:|---:|---:|
| Strong | −.00114 | +.02782 | +.01153 | 0 | 0 | 2 |
| Blind | −.00189 | 0 | 0 | 0 | 0 | 0 |

Strong benefited twice from forecasting the rest of training with
a better continuation. At three gains required, that failed. In
Blind the G2 edit won its jury by .0187 but lost .0041 against the
actual jury directions. The control freezing the teacher after G1
reached the identical final solver batch. Later rewrites were
rejected. There is no evidence here of sustained improvement in the
ability to improve. Fixed prompts give no evidence Qwen learned.

## What failed in the rewrite

[Post hoc replay](rollout-split-8002.json) on the spent Blind G3
jury kept G2 fixed and changed one sweep at a time. The six real
alignment changes were +.01715, +.06391, +.02898, +.03551, +.01935
and +.00360. Together they moved alignment from .60635 to .49042.
Five of six also raised the blind score alone. The full edit lost
.10363 on that score. This is a counterexample to installing every
beneficial local change at once. It does not show they would all
transfer. In Strong G5 all three changes helped on the same oracle
jury separately, but together lost .0086. Test sequential edits
that recompute the next decision on the changed solver. Give a
fixed algorithm exactly the same opportunity.

## Reset to new labs

| Program | Valid / 9216 | @1 | @4 | @16 | D* at @1 |
|---|---:|---:|---:|---:|---:|
| G0 | 3327 | 36.10% | 48.57% | 59.20% | 6 |
| Flat (both), Residual | 4647 | 50.42% | 60.15% | 66.15% | 14 |
| Strong Static | 5045 | 54.74% | 64.28% | 68.92% | 14 |
| Strong First | 5233 | 56.78% | 67.44% | 72.57% | 22 |
| Strong Self | 5096 | 55.30% | 67.19% | 73.44% | 14 |
| Blind Static | 4963 | 53.85% | 64.83% | 70.49% | 14 |
| Blind First and Self | 5045 | 54.74% | 65.34% | 70.83% | 14 |

Strong gained 114 and lost 32 of 576 boards at 16 attempts relative
to G0. Blind gained 113 and lost 46. The search declaration and
complete pair check agreed on every start, enforced by
[solve](clinic.py). This check concerns the final certificates only. The
teacher can still misgrade updates. The pass estimates share labs and starts. One public
key gives no replication or sealed evidence.

[Programs](rollout-programs-8002.json) were locked before
[transfer](rollout-reset-8002.json). The source list includes
the plan. Run modules `rollout_learn` and `rollout_transfer` in
that order in a clean output location, then optionally
`rollout_split`. Discovery took 94.4 s including the shared Qwen3-4B
tape and extra causal probes. Reset took 18.4 s with identical
rankings deduplicated. Arms each paid 19,008 logical lab sweeps,
3,072 prompt and 42 output positions per revision. Extra diagnostic
calls never entered a selection.
