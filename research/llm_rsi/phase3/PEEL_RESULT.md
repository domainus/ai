# 35A · The order of SQL tests can buy labels without solving more reports

**The three public forecasts passed.** One neural training seed, 256
new starting points and 16,384 independent portfolios. No private
access. [Plan](PEEL_TRIAL.md) at `0b20390c`, [exact law](PEEL.md),
[forecasts](peel-forecast-9072.json) at `5d8ba7c1`,
[observations](peel-check-9073.json). The inference is conditional on
the starting errors. It does not predict which errors a rising
generation will make.

## Recovery from a known number of errors

64 fields. Each of 32 uniform test reports needs all eight of its
fields correct. Flip each field once, keep strict gains. At closure
repeat to a scan with no gain. Test client success on 32 more distinct
reports. Means over portfolios, percent. The first four rows are
controlled starting conditions. They visit wrong fields first.
The last two use the actual guesses from Blind practice on size eight.
Uncertainty is absolute final logit, smaller first.

| Initial errors | One scan predicted | Observed | Closure predicted | Observed |
|---|---:|---:|---:|---:|
| 20 | 17.55 | 17.57 | 89.78 | 89.83 |
| 23 | 6.63 | 6.64 | 60.88 | 61.38 |
| 24 | 4.69 | 4.74 | 45.55 | 46.52 |
| 28 | 1.19 | 1.19 | 4.29 | 4.34 |
| G0, mean 25.00 | 7.82 | 7.74 | 38.91 | 38.84 |
| G6, mean 23.84 | 10.20 | 10.25 | 47.76 | 47.46 |

The largest absolute error across all 48 values was .9722 percentage
points, below the simultaneous 1.6729 point limit. The observations
cross half success between 23 and 24 errors, as predicted. The
different cost of closure matters. It is an evaluator diagnostic,
never a training or deployment allowance. [Code](peel_check.py) uses
parallel singleton removals at closure. The [test](../../../tests/test_rsi_phase3_peel_net.py)
compares this shortcut with repeated scalar scans on 120 portfolios.

## What the teacher can change at fixed cost

For each anchor, reverse the order on the same reports using the
same word. The objective here is the fraction of fields certified
in **one** scan. Each strict direction proves a label.

| Starting point | Predicted low / high first | Observed low / high first | Same teams, low / high first |
|---|---:|---:|---:|
| G0 | 28.78 / 25.56 | 28.57 / 25.54 | 38.41 / 35.30 |
| G6 | 33.72 / 29.06 | 33.67 / 28.94 | 44.11 / 40.06 |

At G6 on fresh uniform reports the two orders solved 10.25% and
10.20% of clients after one scan. The exact equality in expectation
does not need independent starting errors. Correcting a field earlier
can enable later certificates on already correct fields. The best
order for collecting labels need not maximize their training value.

The right column reuses the two teams that supplied each initial
practice portfolio with **different** reports. No symmetry prediction
applies. At G6 remaining errors were 26.79% vs 27.07%, at G0 29.50%
vs 29.36%. Neither column shows that changing a policy improves how
it trains a new learner. [35B](PEEL_TRIAL.md#35b--how-well-does-each-policy-train-a-new-one)
tests that intervention separately.

## Reproduction and limits

In a clean checkout with NumPy 2.5.5 and PyTorch 2.15.0, one thread
per math library, run `python -B -m research.llm_rsi.phase3.peel_audit`
after the fit for the local label checks. The fit and forecast writers
create new files exclusively. Use a scratch tree without the numbered
outputs to rerun `peel_fit`, `peel_forecast` then `peel_check` under
that package. Keep the original Qwen menu. Wall times vary. Source
and model hashes sit in the manifests, weights and label arrays in
ignored `research/llm_rsi/artifacts/phase3/9071/`. Generating the
panels and checking both orders took 3.16 s. The [forecast program](peel_forecast.py)
reads error flags only **after** learning is complete. No model has
access to the flags. The 256 anchors are reused. Treat portfolios as
independent conditional on those anchors, never as new training runs.

An independent GPT-6.3-astra checker at `9ce64116` used a simultaneous
wave recursion and a separate grouping by last wrong field. It
reproduced the four closure forecasts, both extremes for the 23-error
label count and its one-scan success. The checker identified the
stronger correlated-prior count statement now in the proof. An
independent experiment review is separate from that theorem check.
