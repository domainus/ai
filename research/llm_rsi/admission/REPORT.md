# A reliable score did not create enough learning targets

**Cycle 3 rejected the neural discovery prediction.** On all 16 initial
models, a five-call panel with 5% exact copying exceeded the ten-point
acceptance-gap limit at width 64. The 25-call rule passed in all 16.
It also stayed inside the bound in all 96 seed-generation cells at
widths 8 and 64. Yet only two seeds gained a strict discovery. None
of the 75 paired tests survived Holm correction.

## The noise threshold survived its test

Among 2,016 initial groups of 64 neural proposals, 1,998 contained no
correct program. The registered two-sided simultaneous tolerance for
2²⁰ fresh noise trials per condition was 0.1785 percentage points.

| Votes | Copy probability | Predicted false acceptance | Observed |
|---:|---:|---:|---:|
| 5 | 0.4% | 9.7072% | 9.7188% |
| 5 | 0.5% | 10.4216% | 10.4431% |
| 5 | 5% | 37.4064% | 37.2932% |
| 25 | 5% | 9.4522% | 9.4109% |

All four estimates passed both the band and side-of-threshold rules.
These are repeated corruptions of fixed error groups. They give no
additional independent neural observations. All eight unconditional
calibration and 4,864 sampling integrity checks also passed. There were
1,001 seed-prompt pairs below the predicted width-eight selection
crossover, seven above it and zero in its narrow uncertainty interval.
The two policies tied in observed valid winners at width eight in both
nonempty strata (8/16,016 and 109/112). This test cannot resolve their
small predicted difference. The sharp guarantee assumes an all-or-none
copy event. [Partial copying breaks it](../dependence/BOUNDARY.md).

## Where the neural claim failed

Each generation introduced another opcode, with no new-opcode anchors.
The independent interpreter required all states to be correct through
lengths 6, 8 and 10. The primary mechanism trained on a single selected
program even when the verifier rejected the entire slate.

| Policy | Sampled pass@1 | pass@4 | pass@16 | pass@64 | Covered / 1,008 |
|---|---:|---:|---:|---:|---:|
| Initial | 0.513% | 0.683% | 0.784% | 0.916% | 8 |
| 25 calls | 0.632% | 1.143% | 1.522% | 2.177% | 18 |
| 5 calls, shared | 0.577% | 0.919% | 1.191% | 1.793% | 16 |
| 25 calls, frozen teacher | 0.361% | 0.674% | 0.898% | 1.091% | 10 |
| Frozen search, 25 calls | 0.712% | 0.831% | 1.011% | 1.432% | 17 |
| Privileged whole-program verifier | 0.494% | 0.930% | 1.301% | 2.096% | 16 |
| Full supervision | 93.445% | 96.955% | 97.559% | 98.194% | 989 |

Strict discovery was possible on 879 initial seed-prompt pairs. The
25-call model gained 11 covered pairs and lost one, a net **0.992**
percentage points versus the required five. Two new pairs exceeded
the initial order-preserving decoder bound in the required sense, one
each in seeds 202 and 204. The target was at least 12 seeds. Its mean
analytic validity exceeded the shared five-call arm by 0.034 points,
which passed the one-point noninferiority condition. The joint prediction
failed. The full-supervision arm made 862 strict discoveries.

The 25-call training selector accepted just 13.46% to 16.44% of returned
programs per generation, averaged over seeds. Even the privileged verifier
found a correct program in only 12.55% to 15.76% of its training groups.
The comparisons keep dense neural compute fixed. Full supervision has
more labels, including correct unseen transitions on the public task.
The result isolates a shortage of correctly selected whole trajectories.
It does not identify the best way to use the rejected examples. A
[separate study](../dependence/CYCLE4.md) was already registered to
compare the two update rules.

Of 57 failed diversity cells, 54 had undefined raw distinctness ratios
because nine initial seeds had no sampled correct answer. Three more
fell below the registered threshold with a nonzero denominator. The
raw entropy, both conditional alias diversity metrics, weight rank and
activation rank all retained at least 75%. Calling these failures proof
of representational collapse would be unwarranted.

## Evidence

- [Registration](CYCLE3.md), [theory](BOUNDARY.md), [review](REVIEW.md),
  [freeze](results/freeze.json) and [training record](results/training.json).
- [Full results](results/summary.json), [receipt](results/receipt.json),
  [access log](access.jsonl). Training and scoring each used fresh worker
  processes and reproduced all 816 checkpoint slots. The two noise-only
  postprocessing runs initially used the same coordinator. A third run
  in a new interpreter reproduced the three noise files byte for byte.
  It used the saved initial validity masks and made no oracle calls.
- An independent GPT 6.3 Astra audit matched 2,480 training and 1,267
  scoring files, all 1,632 batches and 4,194,304 encoded noise decisions.
  The access log belongs to this retired ladder only.
