# A stronger proof library and an unchanged improvement loop

**6A failed** · [public plan](ACADEMY.md) at `2070084` ·
[run 6201](academy-6201.json) · [reviewer intervention](review-effect-6201.json).
One seed, 24 public transfer worlds. No sealed exam.

After clearing all facts, Qwen's first accepted edit made the
compiler value uses three and five levels away. This increased
the fraction solved on one start by **18.91 percentage points**.
Changing the reviewer contributed zero. On exactly the same
parents and offers, G0 chose the same two challengers on every
later round in both regimes. No self-directed purchase changed.

| Compiler after reset | Hits / 18,432 | @1 % | @4 % | @16 % | D* |
|---|---:|---:|---:|---:|---:|
| G0 immediate | 7,451 | 40.42 | 59.57 | 71.35 | 8 |
| Fixed future count | 10,951 | 59.41 | 63.10 | 64.76 | 128 |
| First change, both regimes | 10,936 | 59.33 | 65.01 | 67.36 | 128 |
| Strong G6 = Static = First = Sum | 10,778 | 58.47 | 62.42 | 63.89 | 64 |
| Strong Flat | 9,094 | 49.34 | 55.34 | 57.12 | 16 |
| Sparse G6 = Static = First = Sum | 10,874 | 59.00 | 62.62 | 64.15 | 128 |
| Sparse Flat | 10,073 | 54.65 | 60.81 | 63.19 | 64 |

These equalities compare realized results. The fixed future rule
passed its five-point prediction. It already solved 53.71% at
the last rung. This made the strict D* gate impossible on this
sample. Both predictions about self-review failed independently
of that ceiling. Strong rose on one step, Sparse on two. Their
one-start scores both beat G0 in 23 of 24 worlds. Relative to
G0, Strong lost all 16 starts on 206 previously covered clients
and gained 120 others. Sparse lost 206 and gained 123. Even
with correct proofs, a higher mean can mask lost coverage.

## Why no later breakthrough?

[Replay](academy_effect.py) reproduced the history hash, purchase
hash and every reported transfer hit. On each recorded Self
parent, it replaced only the reviewer. It then graded **all six**
challengers on both practice and transfer. These extra labels
were unavailable during learning. Rows 3–6 give 24 paired edits
in each regime.

* Strong had 13 edits beating the incumbent on transfer. All 13
  tied on practice. None of the 24 beat it on practice even if
  all proposals were tested. The best transfer-only margin was
  183 starts (0.99 points). More accurate shortlisting alone
  could not unlock this path with the strict promotion rule.
* Sparse had ten better edits on transfer. Seven tied on practice.
  In the last round full screening would have picked offer 3,
  scoring 10,730 transfer starts against 10,874 for offer 5.

## Scope and checks

The first two edits in Strong were worth +3,485 and −158 hits.
Subsequent edits earned nothing. The two regimes share prompts,
worlds and restarts. They give two feedback conditions, one
public experiment. In 48 worlds the checker accepted a conditional
proof for each of 6,336 support and client graphs. Every graph had
a single prerequisite mask. No proof passed on 288 colorable
controls. The compiler only received dependencies. Its claimed
success sets had to match independently discharged prerequisites.
The zero gap is an assertion on certificate validity, enforced by
aborting on any mismatch. It is not a calibrated probability of
how a proposed compiler will transfer.

The run took 66.6 s on the M5 Max, including 7.16 s for 36
physically shared model draws. The [protocol](ACADEMY.md) charges
every learning arm all 14,148 logical forward positions. The
pre-run two-batch determinism check used a separate test key.
It reproduced all six strings and log probabilities. The checker
tests include explicit small graph color enumeration and comparison
of independent separator finders. A read-only GPT-6.3-Astra
skeptic checked the bound and construction and independently
flagged the risk of D* saturation from a pair-only model.

Next, look for cases where two plausible strategies actually disagree
before paying to grade them. Measure which decisions a changed
reviewer can affect, and keep a fixed planner that looks ahead.
A harder rung alone cannot restore a missing learning signal.
