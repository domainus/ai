# 43B · The writer that won each contest made worse compilers

[Public decision rule](FORGE.md) at `a0058b63`, [source receipts](forge-fit-9201.json)
and [readout](forge_read.py) at `4abb8077` before the fresh builds.
One Qwen source run, three new alphabets, 16 builds per alphabet and
576 public transfer programs. [All final lengths](forge-reset-9203.json)
include the internal panel as well. **No promotion. All four gates failed.**

## A real edit, a weak training signal

Qwen proposed 48 sparse changes to the 16 weights used to decide which
equations to install. All six Live ballots picked a change. Their
margins over the incumbent were 0.027, 0.133, 0.284, 0.071, 0.211
and 0.165 percentage points on that visit's practice programs. We
chose the maximum of 18 noisy, correlated scores, so these margins are
optimistic. Of 48 directions, the sign Qwen wrote beat the opposite
only 21 times. Three of the six winning changes used the opposite sign.
This run gives little evidence that the model understood the feedback.

Each trained writer saw 324 logical slates, 62,208 practice programs
with repetitions across the ballot, and 3,456 reference programs.
Every Qwen path accounts for 24,576 padded input tokens and 624 output
tokens. Live and Passive shared proposals, as did Quiet and Open.
Random used no LM. The five paths tested 284, 281, 280, 282 and 282
distinct slates respectively, summed within contests. Their overlap
checks ranged from 110,138 to 112,069. The source run took 45.9 s.
These are logical budgets. Processor costs differ.

## Fresh builds

Each cell reports the percentage of programs for which at least one
build cuts the starter compiler's output by 6% or more. The last
two columns give the 50% thresholds in whole percentage points and the
total gate saving averaged by input volume, respectively.

| Writer | @1 | @4 | @16 | D* (1 / 4 / 16) | Gates saved % |
|---|---:|---:|---:|---|---:|
| G0 | 41.00 | 60.10 | 73.96 | 4 / 7 / 9 | 5.811 |
| G1 | 42.34 | 59.34 | 70.49 | 5 / 7 / 8 | 5.965 |
| G2 | 42.51 | 57.88 | 71.18 | 5 / 6 / 8 | 5.983 |
| G3 | 41.95 | 56.93 | 68.06 | 5 / 6 / 8 | 5.891 |
| G4 | 40.65 | 56.72 | 68.40 | 4 / 6 / 8 | 5.795 |
| G5 | 38.19 | 55.09 | 67.19 | 4 / 6 / 7 | 5.471 |
| **G6** | **37.79** | **53.50** | **64.41** | **4 / 6 / 7** | **5.470** |
| Quiet = Open | 40.85 | 58.43 | 71.70 | 4 / 7 / 8 | 5.764 |
| Passive | 40.85 | 59.02 | 71.88 | 4 / 7 / 8 | 5.744 |
| Random proposals | 41.95 | 59.76 | 73.26 | 5 / 7 / 8 | 5.937 |
| G6, initial parents only | 38.82 | 52.62 | 62.33 | 4 / 6 / 7 | 5.541 |
| Fixed short + frequency | 41.75 | 59.86 | 72.92 | 5 / 7 / 8 | 5.909 |
| Fixed single-edit trials | 32.61 | 53.86 | 70.66 | 3 / 6 / 8 | 4.732 |
| Target contests | 40.89 | 59.63 | 72.74 | 4 / 7 / 8 | 5.812 |
| **Profiled four-wire table, 96 slots** | **45.84** | **61.29** | **72.22** | **5 / 7 / 8** | **6.225** |
| Full lookup, thousands of slots | 90.97 | 90.97 | 90.97 | 15 / 15 / 15 | 15.939 |

The 96-slot table wins @1 and @4, G0 wins @16 within the storage
budget. The full lookup is deterministic, so retries have no effect.
G6 lost @1 to G0 in all 16 paired build indices, on both uniform
and walk programs and on all three target alphabets. Its internal
success was 2.68 points *below* its transfer score. Exact matrix
mismatches were 0 of 305,856 outputs including controls and internal
cases. The reset took 127.9 s across eight workers. A G6 build averaged
0.85 s, the profiled table 0.13 s after caching the exhaustive basis,
and local contests 2.02 s. The local search used the eight fixed
heuristics, G0, all eight positive Quiet edits from G0 and the first
negative edit each visit. It paid for 18 target trials each round.
Neither the table construction nor this local baseline is optimal.

## Was the writer at least a good late specialist?

[Post hoc replay](forge_stage.py) on the same public keys reconstructed
every G0 bank digest and final gate total and reproduced every original
score. At each stage hold the G0 compiler fixed *before* the 16 edits,
change just the writer of those edits, and measure gates saved relative
to G0 on the same larger programs. Positive is better. The denominator
before any edits is 1,661,040 starter gates across all builds.

| Replacement | Visit 1 | 2 | 3 | 4 | 5 | 6 |
|---|---:|---:|---:|---:|---:|---:|
| G2 | +769 | +2,421 | +1,841 | +676 | +677 | +997 |
| G6 | +233 | +1,122 | +445 | −1,104 | −403 | −905 |

[Using the learned sequence](forge-stage-9203.json) gave 40.42% @1.
Reversing it gave 41.58%. Using G6 only in the last three visits gave
39.44%. Late specialization does not explain the loss on these states.
These interventions share a public readout. They cannot promote a
schedule or turn one source seed into 16 independent training runs.

Gemini 4 Neon independently caught that Quiet, Open and Passive reset
to the starting weights at visit five. Quiet and Open then chose the
same update and produced identical lengths. Passive also receives
suggestions tailored to a different incumbent. These cuts are weak
causal evidence. On visit five Live beat the anchor by only 11 gates
over 576 programs, losing 17 gates on ab and saving 3 and 25 on the
other two sources. Even on the last source jury its winning batch
emitted 42,146 gates, more than the other four winners. The independent
review also suggested fitting a fixed regression to single-edit returns
and a fully reprofiled table. Already a single profile pass beats the
learned writer. The 6% cutoff was fixed before the source run, after
public development. The regression in mean savings and at all three
retry counts makes this result insensitive to the choice to lead
with @1.

The next question is whether a compiler upgrade can improve the
*production of subsequent upgrades*. Ranking edits by their immediate
payoff gave no incentive to preserve that capability. A stronger test
must reward a later independent gain and beat direct use of the same
work on the target.
