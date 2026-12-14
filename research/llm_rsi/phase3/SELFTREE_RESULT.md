# 48B · Making a search program build its successor

[Plan](SELFTREE.md) · [Raw programs, hits and work](selftree-9305.json)
· [Model draws](selftree-qwen-9302.json)

**No promotion.** The most useful comparison was inside training.
Give the current builder and G0 identical problems defining the next
policy. After the identical first round, G0 returned more exact trees
in **all five** comparisons. Both could still fill 32 places. The
additional code failed to give Live better replacements.

| Builder | Own pass@1 / 4 / 16 (%) | D* | Fresh builds / 192 | Successor pass@1 / 4 / 16 (%) | D* |
|---|---:|---:|---:|---:|---:|
| g0 | 23.80 / 29.86 / 32.55 | 44 | 156 | 21.45 / 26.04 / 27.60 | – |
| g1 | 22.44 / 27.42 / 30.21 | 44 | 156 | 20.65 / 24.89 / 26.82 | 44 |
| g2 | 22.74 / 27.79 / 30.47 | 44 | 157 | 21.19 / 25.58 / 27.34 | – |
| g3 | 22.95 / 27.87 / 30.21 | 44 | 155 | 21.16 / 25.48 / 27.34 | 44 |
| g4 | 20.96 / 25.63 / 27.86 | 44 | 155 | 21.84 / 26.39 / 28.91 | 44 |
| g5 | 25.41 / 31.11 / 33.33 | 44 | 154 | 21.70 / 26.11 / 28.39 | 44 |
| g6 | 20.85 / 25.35 / 27.60 | 44 | 159 | 19.79 / 23.95 / 26.30 | – |
| frozen | 22.27 / 27.28 / 29.69 | 44 | 156 | 21.65 / 26.43 / 28.91 | 44 |
| first | 21.32 / 25.91 / 28.13 | 44 | 161 | 19.24 / 23.38 / 25.26 | 44 |
| replay | 21.40 / 26.39 / 29.69 | 44 | 158 | 19.58 / 23.65 / 25.52 | – |
| entropy | 21.88 / 26.93 / 29.69 | 44 | 156 | 20.61 / 25.28 / 27.60 | 44 |
| direct | 22.82 / 27.54 / 29.43 | 44 | 159 | 21.01 / 25.44 / 27.08 | 44 |
| hard2 | 23.62 / 29.47 / 31.77 | 44 | 151 | 21.52 / 25.86 / 27.60 | 44 |
| errors | 21.42 / 31.83 / 38.02 | 44 | 153 | 21.37 / 26.34 / 28.65 | 44 |
| square | 2.95 / 4.44 / 8.07 | – | 127 | 21.91 / 26.57 / 28.91 | 44 |

The G5 lead over Frozen fell from 193 successes in 6,144 attempts to
**three** after replacement. Those three came from 36 tasks with more
hits, 25 with fewer and 323 tied. The advantage at G5 itself disappears
by G6. Conversely, Square, the weakest standalone parent, returned 127
exact trees on the fresh book and produced a competitive successor.
There is little separation between its child's 1,346 hits and Frozen's
1,330. One seed cannot order these children reliably.

## What was binding?

* At 44 through 64 rows the feasibility counts out of 64 were 60,
  53, 36, 27, 17 and 8. Thus 52.34% of jobs admit a tree. Even
  unlimited search cannot push this D* beyond 52 rows. G0 already
  reached 44 rows at one try. There was still substantial room to
  improve ordering. A fixed worst-error rule led all parents at
  pass@16 despite trailing G0 at one try.
* Training produced 165, 175, 150, 163, 179, 125 exact trees for Live
  and 165, 177, 158, 167, 185, 131 for Frozen. All children refit from
  scratch. No parent programs are retained in a child. At G6, 20 of
  the 32 trees used at least one model predicate. Direct obtained a
  higher own pass@1 and a better child. This gives no evidence of a
  gain from those predicates. The control still used the common tasks
  whose inputs include Qwen predicates.
* The 32 chosen trees of G6's child classified 83.37% of the separate
  validation examples correctly, against 83.62% for Frozen's child.
  Selection uses those same cases. This reward gives no credit for
  choosing the best split among many, preserving useful diversity,
  or writing code a second generation can improve. The experiment
  replaces all 32 trees unconditionally. It tests whether the replacement
  operation helps on its own. An acceptance filter could keep a useful
  earlier generation, but would need a matched fixed search comparator.

The 32 shared Qwen draws used 16,384 padded input and 672 output
tokens (17.94 s including setup and hashing). Collection and transfer
used 243,332 forced-root trials in total. The pilot then took 67.87 s
including that collection and excluding native compilation. The 30
policy evaluations cost 184,320 attempts and 4,969,402,755 column
probes. Every one of 38,798 accepted outputs passed independent row
replay. Measured G0 / G6 / Frozen parent times were 0.94 / 1.86 / 2.13 s
including replay. G6 used 165.6M probes against 163.1M for G0. The node
cap allows extra work for voting and different probe counts. No wall-time
or compute advantage is claimed. No weaker-signal run or sealed opening.
