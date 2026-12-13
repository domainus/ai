# 30A · The procedure transfers. Changing its teacher adds little.

Tier 1 only. One Qwen3-4B-Instruct-2507 MLX-4bit proposal tape and one
set of 64 fresh public worlds. [Plan](REBUILD.md) at b6c98ac.
[Locked training](rebuild-8601.json) and executable reset at ba970c2.
[All reset rows](rebuild-8602.json). The sealed ladder stayed closed.

## What survived erasure

Each learner starts empty, gets the same 32 practice puzzles in the new
world, and transfers its estimate of the first direction to fresh clients.
Client and practice share that direction by construction. The transfer
projection is given. No world-specific estimate survives between worlds.
These are legal completions on seven widths, 448 clients, 7,168 starts.
D* is the largest width at or above half solved at one start.

| Procedure | Hits | pass@1 | pass@4 | pass@16 | D* |
|---|---:|---:|---:|---:|---:|
| G0 | 2186 | 30.50% | 41.53% | 50.45% | 16 |
| Strong extra search | 2750 | 38.36% | 47.55% | 54.69% | 16 |
| Strong Live | 3192 | 44.53% | 59.57% | 68.75% | 16 |
| Strong Fixed | 3169 | 44.21% | 59.56% | 68.97% | 16 |
| Strong First | 3203 | 44.68% | 59.91% | 68.97% | 16 |
| Strong Grid | 3322 | 46.34% | 61.33% | 70.98% | 20 |
| Strong Once | 2799 | 39.05% | 53.85% | 64.73% | 12 |
| Blind extra search | 3030 | 42.27% | 51.70% | 58.26% | 16 |
| Blind Live | 3065 | 42.76% | 57.38% | 67.19% | 16 |
| Blind Fixed | 3079 | 42.95% | 57.18% | 66.96% | 16 |
| Blind First | 3068 | 42.80% | 57.43% | 66.96% | 16 |
| Blind Grid | 3240 | 45.20% | 60.09% | 70.31% | 20 |
| Blind Once | 2881 | 40.19% | 54.22% | 64.73% | 16 |

Live won more starts than G0 in 52/64 worlds in each mode. Mean first
direction cosine rose from .8340 to .8983 and .8854 respectively. Live
collected 695 and 675 valid practice records against G0's 589, out of
2,048 opportunities each. On the clients 34 and 26 of its legal answers
differed from the planting. Those are valid, so a verifier of feasibility
makes no false accepts. That says little about other verifiers.

## Where the causal test failed

The back-to-back comparison resets only the last teacher. Each pair of
columns gives Live minus the G0 or G1 teacher at the *same* Live prefix,
menus, budget and world seeds. Positive means more valid starts.

| Revision | Strong Live | vs G0 | vs G1 | Blind Live | vs G0 | vs G1 |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 2518 | — | — | 2354 | — | — |
| 2 | 2978 | +23 | 0 | 3010 | +43 | 0 |
| 3 | 3052 | −32 | −8 | 3032 | −4 | −2 |
| 4 | 3009 | −11 | −28 | 3065 | +26 | −1 |
| 5 | 3057 | +23 | 0 | 3065 | 0 | 0 |
| 6 | 3192 | +33 | −2 | 3065 | 0 | 0 |

Five Strong and four Blind joint gains at @1 and @4. Zero later wins
against both forks. Strong at G5 tied the G1 fork in total hits with
different coefficients. Blind rejected G5 and G6. The hand menu with a
live collector won both endpoint comparisons. As early as G2 it had
3,356 Strong hits. Neither Live arm increased endpoint D*. Both fail.

The independent gpt-6.3-astra reviewer inspected ba970c2 before seeing
reset scores. It found the decisive invariance in training. Every Live,
Fixed, First and corresponding last-step swap chose the same codes and
keep decisions within mode. Strong installed IIE IDE EID EFA BCA HED,
Blind the first four. Teacher changes affected only fitted coefficients.
Qwen supplied menus before seeing data. Grid also updates its collector,
so it isolates the menu comparison only at the level of a full trajectory.
A frozen external strong collector was absent. The forks change fit and
jury puzzles' solved records together. A fork win could in principle
occur on a regression. Even the weaker criterion fails here. In future
count only simultaneous improvement and fork wins. The archived fit
omitted a direct hash of [calibration](mirror-8521.json), unchanged from
enrollment through reset and bound in the result ledger.

Training took 71.33 s including 2.51 s to load Qwen and 6.09 s to generate
36 four-token programs. Reset took 66.11 s with 50 distinct evaluations.
The two extra baselines spend the offline branch allowance at deployment.
These caps match search opportunity, with no wall time or FLOP parity
claim. We have evidence for a better reusable learning procedure than
G0. Updating the data collector after its first change is unnecessary for
nearly all of this gain on the observed worlds.
