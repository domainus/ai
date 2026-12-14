# 46F · Does a located error teach a useful repair?

Public, one training draw. A ceiling check before paying for a
recursive intervention writer. Freeze 9257–58 after development
on 9256. No ladder or private inputs.

Given a [BP](FACTOR_FORK.md) straight-line program, select an
addition, keep the prefix, forbid that addition and rebuild the
suffix with the same BP settings and fresh messages. Keep only
a strict saving. A dominated first choice on a residual costs
one extra addition under optimal completion. Every optimal cover
omits that choice, since otherwise it could start with it. Thus
a better suffix avoiding that addition **exists**. Neither the
diagnosis nor BP's ability to find the better suffix is guaranteed.
A useful veto can also occur on an optimal choice followed by a
mistake. Saving length is the target.

## Supervision

9257 has 128 programs each at 12, 14, 16 inputs and 2.4 rows per
possible pair. One full [public census](factor_repair_trial.py)
per program. Score every non-forced choice on a separate tape.
Banning an addition leaves two legal alternatives on each affected
row. Any row with at most one non-singleton choice can still be
peeled by selecting that choice, or any allowed one if all are
singletons. We never ban one of these free eliminations.

* Locate. If eight more attempts yield a shorter program,
  [bisect](FACTOR_SQUARE_RESULT.md) at non-forced choices.
  At each midpoint take the cheaper completion of a fresh BP
  attempt and the rival restricted to the remaining rows using
  first owners. Teach the inferred index.
* Verify. Teach that index only when the veto actually saves.
* All. Teach a uniform draw from all successful vetoes in
  expectation. Discount reweights them by inverse measured
  work plus 0.025 in units of the original search.
* Direct. Fit free logits using Verify labels. G0 has no updates.

Use identical census inputs. Discard programs without a target.
Minimize mean per-program cross-entropy over the indices for
24 full-batch Adam steps. Fit rank-eight last-projection LoRA on
Qwen3-4B at 0.0006 or the direct table from zero at 0.08. No
policy weights, orders or labels from the old experiments.
[Prompts](factor_repair_model.py) describe stage, reuse, final
exclusive uses and score margin. Every model instantiates the
same 880 prompts once. Only the frozen network input to the
adapter is cached. MLX checked the first 16 against a direct
forward pass. Use the same FP32 readout from G0 on.

## Readout and stop rule

9258. Twelve new jobs per width 16/20/24/28, same density.
Sixteen common starting attempts per job. Reference is the
shortest of eight BP runs at each (sweeps, gain) in
(1,5), (3,5), (3,12), (1,1.5) on separate tapes. Check all
programs by symbolic replay. Report success against this
feasible budget, pass@1/4/16 and largest width at 50% at each k.

1. Take just the top proposed veto, breaking ties early. Report
   the fraction of original programs strictly shortened. Compare
   to smallest exclusive-use fraction, weakest BP belief, minimum
   sum of inverse alternative frequencies over exclusive rows,
   G0, Direct and an independent restart.
2. Instead buy a prefix of the ranking. The cheap model score
   divides logits by their across-prompt standard deviation,
   then subtracts 1.75 log(remaining row fraction + .015).
   Compare to reverse order, negative exclusive-use fraction
   and negative belief each with the same log penalty at weight
   one, cheap G0, cheap Direct and restart. Search allowance is
   the original recorded compile. Charge four per message, one
   per scored choice and per instrumented row visit. Include
   the trace pass on original and restart, never on a veto.
   Reserve remaining allowance on the first overrun. No skipping
   or use of that answer. The [simulator](factor_repair_trial.py)
   actually computes the whole census once across policies.
   Record physical totals and elapsed time. The schedule can be
   implemented by interruption but is **not** wall-time parity.
   Setup, indexing, vector arithmetic, LM and symbolic replay
   are outside these search counters.

Advance only for Verify at least 2 points up on the listed
one-edit controls, cheap Verify 1.5 points up on listed
search controls and 1 point up on Late at pass@1. Forecast
cheap Verify at least as many improvements as cheap All.
This tiny screen is for choosing a mechanism. It cannot
establish compounding or a significant advantage.
