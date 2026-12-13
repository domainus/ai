# 26C · Two improvements after reset, zero productive later teacher changes

**Both public screens failed.** A useful new training rule survived
erasing the fitted solver. In Blind, freezing the teacher at G1
produced *exactly the same installed rule at every generation*. In
Strong the frozen G1 teacher did slightly better.

[Protocol](TWIN_RULES.md) b95d273 · [rules and offers](twin-rules-8191.json)
19b9a4d · [reset scores](twin-clients-8192.json) ·
[integer recount](../../../tests/test_rsi_phase3_twin_rules.py)

| Teacher or search | @1 | @4 | @16 | D* |
|---|---:|---:|---:|---:|
| G0 Valid | 7.16 | 9.92 | 12.28 | 0 |
| Hand | 37.74 | 52.02 | 61.83 | 20 |
| Direct, convert all practice to search | 9.86 | 13.34 | 16.96 | 0 |
| Long, convert all offline caps to search | 44.38 | 48.97 | 51.34 | 20 |
| Strong Self | 51.27 | 67.19 | 77.46 | 20 |
| Strong Static | 49.60 | 66.76 | 78.57 | 24 |
| Strong First | 51.95 | 68.37 | 78.79 | 32 |
| Strong Expert | 51.37 | 68.14 | 78.79 | 20 |
| Blind Self = Blind First | 51.53 | 68.76 | 80.13 | 20 |
| Blind Static | 50.47 | 67.36 | 77.68 | 24 |
| Blind Expert | 51.30 | 68.05 | 78.79 | 20 |
| Blind Grid | 46.50 | 63.91 | 75.45 | 20 |
| Blind Random | 43.12 | 59.69 | 69.64 | 20 |

Percentages. D* takes the largest qualifying width even after a
miss. Blind Self got 499/1024 at width 24 and 511/1024 at width 32.
Do not interpret this as a smooth frontier. One additional success
would have moved D* to 32. All accepted client answers passed
the independent pair check. Against the stricter planted answer,
Blind Self had zero gap on the clients, Long +1.88 points. On
practice, Blind Self returned 3,525 feasible answers, only 2,543
planted (982/12,288 gap). The two targets differ by design.

## Attribution

Strong Self hits out of 7,168 were 513, 2,979, 3,116, 3,318,
3,318, 3,675, 3,675. At G3 and G5, replacing the data producer
by G1 at the same decision returned 3,337 and 3,724 with better
@4 as well. Grading uses J so replacing the grader alone is inert.
In Blind, G1 gave 3,147 hits. Vetoes followed until G5 gave 3,694.
The G1 teacher then vetoed another change just as the new teacher
did. Its other choices had been identical by construction through
G5. Blind's grader intervention jointly changes fit labels, their
scale and the selection targets. Zero productive updates in either
mode, including on the exact recount.

All four model lineages in both modes selected Qwen proposal five
at G5, D3 D8 C5 F4. Each had the same tape. Only the four fitted
coefficients differed. This suggests value in the proposal itself.
It cannot show that the model improves the next proposal or that
its exact order matters.

## Audit and work

The independent GPT-6.3 Astra reviewer supplied a constructed tie
in pass@4 that the floating comparison ranked strictly. The
experiment ran the locked version. We then replaced comparisons
by integer counts of successful subsets and independently recounted
all growth, productive, model, level and margin decisions. No
decision changed. The test retains the counterexample.

Per model arm, 36 distinct proposals of ten constrained tokens,
18,432 padded input tokens, fresh per-call cache. The shared MLX
tape took 8.71 s, the whole search including diagnostics 185.85 s
and reset 89.85 s. Times on a shared M5 Max. Per main lineage
charge 492 stream slots (94,464 practice boards, cap 24,182,784
branches) before transfer. In Blind the nine selection slots per
stream include the teacher even though the JSON branch receipts
only include candidates and incumbent. Budget four message passes
on all reset observations plus all seven fit alternatives, or
116,736 board passes per Blind generation, excluding Degree.
Split interventions can require a separate fit judge and are
diagnostic only. We did not meter exact uncached judge work.
On transfer, Blind Self spent 2,502,245 practice branches and
308,005 client branches. Long spent 2,928,874 and 16,708,333.
These are cap comparisons, with no equal-time or equal-FLOP claim.
Public keys only. No significance claim, promotion or sealed opening.

## Secondary question fixed before fresh key 8193

Does the schedule itself help? Use [one public pass](twins_order.py)
on 64 additional worlds with the same client law. Cross Blind's
G1 and G5 schedules and weights. Also take the C4 weights fitted
on exactly G5's slate. Require the new schedule at G5 weights
to gain at least .02 in @1 and @4 against both C4 at the same
weights and C4 at the weights fitted for it in G5. Separately,
permute all four pairs at G5 weights. Require the selected order
to rank in the top six of 24 at @1 and @4, counting ties against
it. The latter tests a specific order conditional on a particular
set of steps and fitted weights. No replacement or further
selection. Neither result can change 26C's conclusion.

## Schedule effect on 8193

Both secondary checks passed. [Raw counts](twin-order-8193.json)
from one new 59.02 s pass after 9c64e85.

| Schedule | Weights | Hits of 7,168 | @1 | @4 | @16 | D* |
|---|---|---:|---:|---:|---:|---:|
| Constant C4 | G1 | 3,030 | 42.27 | 57.10 | 67.41 | 16 |
| Qwen | G1 | 3,457 | 48.23 | 64.69 | 75.89 | 16 |
| Constant C4 | G5 | 3,003 | 41.89 | 57.79 | 68.53 | 12 |
| Constant C4 | G5 C4 refit | 2,994 | 41.77 | 57.44 | 69.42 | 12 |
| Qwen | G5 | 3,520 | 49.11 | 65.49 | 75.45 | 20 |

At G5 weights the program beat C4 on 45 worlds and lost on 19 by
total hits. Among 24 orders it ranked 1, 2 and 3 at @1, @4 and
@16. Its lead at @1 over D3 C5 D8 F4 was only 10 hits. It won
on 29 worlds and lost on 31 against that order. We cannot
distinguish those near neighbors reliably. Moving F4 into the
second position often hurt. Across six orders per position, mean
@1 was 32.37%, 25.80%, 44.88%, 45.03% as F4 moved from first to
last. This last split is exploratory.

The given tape contained a useful edit. It appeared in a shared
batch independent of the teacher. None of these comparisons
establish that Qwen has a higher *rate* of useful proposals than
other generators, or that the system learned how to generate them.
