# A good answer matters. Does a better teacher choose it?

[5B plan](LESSON.md) · [single public pass 6101](lesson-6101.json)
· **failed**. Six changes to the experiment buyer altered what it
learned. Both final teachers gave reset students useful information.
The original teacher could already do that. Every student system
in the main comparison stopped at 88 vertices. None advanced to
sealed evaluation.

## Isolate the effect of changing which trials teach the teacher

Students get a single comparison. All teachers use their latest
fit at deployment. Static buys training examples with the initial
rule. First freezes buying after one update. Flat buys uniformly.
Source discards the effects of its lessons when fitting. Both
Self policies changed all 30 training purchases after visit one
relative to Static. Against First the counts were 16/24 and 20/24
after visit two. Self changed the experiments, but did not clear
the two-point margin or improve D* against these controls.

| Grading cases | Buyer | Hits out of 110,592 | pass@1 % | @4 % | @16 % |
|---|---|---:|---:|---:|---:|
| 18 | G0 | 45,756 | 41.37 | 72.97 | 90.93 |
| 18 | Self G6 | 45,716 | 41.34 | 72.66 | 89.68 |
| 18 | Static | 45,839 | 41.45 | 72.46 | 89.37 |
| 18 | First | 45,623 | 41.25 | 72.81 | 89.95 |
| 18 | Flat | 46,019 | 41.61 | 73.04 | 90.02 |
| 18 | Source | 47,782 | 43.21 | 75.63 | 92.88 |
| 6 | G0 | 42,918 | 38.81 | 69.01 | 86.92 |
| 6 | Self G6 | 45,495 | 41.14 | 72.20 | 89.08 |
| 6 | Static | 44,728 | 40.44 | 71.48 | 88.89 |
| 6 | First | 41,922 | 37.91 | 67.31 | 83.94 |
| 6 | Flat | 43,454 | 39.29 | 69.47 | 86.36 |
| 6 | Source | 44,440 | 40.18 | 71.84 | 90.13 |

Hits from G0 to G6 were 45,756 → 46,819 → 45,719 → 45,799 →
47,487 → 47,177 → 45,716 and 42,918 → 44,984 → 46,155 → 45,505
→ 45,688 → 42,758 → 45,495. Both passed the rising-step count,
neither sustained the early lead. The six-case gain over Source
was 0.95 points, short of the required one. The primary predictions
of gains over G0 and Source held only with six cases. The
[record](lesson-6101.json) includes the Gap and Wide comparisons,
all rung counts, choices and all failed conditions.

## Across a second reset

Reverse the **first** comparison and keep the offers and outcomes
fixed. Hit counts use the same denominator throughout.

| Receiver of the first answer | Correctly reported vs reversed, 18 | Same, 6 |
|---|---:|---:|
| Student solves | 45,716 vs 5,769 | 45,495 vs 6,970 |
| Student teaches, bare | 44,876 vs 44,876 | 44,701 vs 44,701 |
| Student teaches, anchored | 45,566 vs 40,938 | 43,734 vs 40,075 |
| G0 lineage, anchored | 47,256 vs 45,385 | 43,882 vs 42,314 |

“Correctly reported” means reporting which solver won its small
source panel. It can be poor evidence for other tasks. Reversal
changed 576/576 and 552/576 direct choices. **No bare purchase
changed.** The teacher ranks offers by a product of two predictions.
Reversing both leaves it unchanged. A directed reference reopened
the channel in 24/24 and 23/24 cases, as predicted. With the original
answer, adding that reference gained 690 hits in one regime and
lost 967 in the other. Both fell short of the original anchored
lineage. A sensitivity test alone could have misidentified this
as a recursive improvement.

## How much could choosing a different lesson have helped?

[After-the-fact enumeration](room.py) over all 630 pairs per
demonstration, keeping the recorded source grades, gives ceilings
50,620 and 50,502. Choosing independently to maximize only the
112-vertex rung could reach 9,595 and 9,524 of 18,432. Both exceed
the 9,216 cutoff. These are separate, infeasible hindsight choices.

In the 18-case arm Self, Static, Flat and First all bought pair
111 (zero-based) on demonstration nine. One program won 3–0.
Yet reversing that lesson alone gained **1,738** shifted hits.
No other reversal improved the Self total. Even repairing that
one error would leave Self 328 behind Source. Testing only the
original solver pair can reward a direction that harms other
programs. Measure what a message teaches on independent tasks.

## Secondary predictions outside the launch hash

[Sign transmission](PARITY_TEST.md) was specified during practice.
For reference strengths 0, 1/16, 1/4, 1, 4 and 16 the counts of
changed purchases were 0, 2, 13, 24, 24, 13 and 0, 2, 12, 23,
23, 15. Both inequalities at 1 held. Replacing the anchor by a
second lesson gave 44,028 vs 41,842 and 43,220 vs 36,205 when
flipping only the first answer. Reversing both changed no purchase.
At independent flip probability 1/4 the advantage above a fair coin
fell from 1,093 to 273.25 and from 3,507.5 to 876.875 hits.
[Exact derivation](CHANNEL.md) · [reconstruction](transmission.py).
This equality follows from the design. It supplies no evidence
that real errors are independent.

[Changing only the objective](VALUE_TEST.md) was specified after
decisions froze, before inspecting the transfer counts. The
[proposed correction](absolute.py) lost **both** predictions of
higher student utility. Against these 45,716 and 45,495 original
hits it gave 44,471 and 42,662 (reversed 7,624 and 13,915, ties
0 and 3). The corresponding Flat results were 45,934 and 45,724.
Source margin alone gave Self 44,257 and 45,501. Predicted midpoint
alone gave 32,071 and 33,139. The sharp bound for independent
identically distributed trials with a known mean and fair ties
does not guarantee a good result with estimated means, stratified
graphs and a deterministic tie solver.

## Cost and limits

One public run, 108 frozen Qwen3-4B calls on M5 Max. Six drafts
per call supplied 36 recombinations. Every arm uses the same
logical proposals, token budgets, available menus and number of
labels within a regime. Per complete history the long training
allowance is 36 × (one source pair + five response pairs) ×
two solvers × n cases. That is 7,776 outcomes at n=18 or
2,592 at n=6. A two-stage deployment adds 48 more paid pairs.
Source drops its response grades from the fit but pays for them.
G0 can buy the Static data and discard it. This matches the
expensive work units and public exposure. The CPU work to rank
pairs and fit weights varies. The arms share the deterministic
solver table. All decisions including tie order freeze before
the shifted monitor runs. The harness computes unused rows for
counterfactual scoring. The selector reads only funded grades
through its prescribed array indices.

In a student score, each of 24 students acts on the same 24
application menus, each with two graphs per size and 16 starts.
This yields 110,592 logical starts. The underlying 288 graphs
are reused across all students and arms. Reversing an answer
does not buy extra labels. These paired interventions measure
the consequences on this particular table. They do not supply
110,592 independent data points. No private ladder was constructed.

The 600.24 s pass used 317,520 logical model forward positions,
69,984 short starts and 243,648 full starts. Independent checks
agreed with 6,250 short and 71,354 long successes and all reported
failures. No false certificate was observed. The launch record
binds the code and plan present at launch. The later analyses and
public evidence have separate ledger hashes. The record retains
scores and verdicts, not individual assignments. Independent
GPT-6.3 Astra review reproduced the refits, purchases, reversal
counts, sensitivity sweep and negative objective test. All relay
comparisons agreed with an exact integer and radical calculation.

```sh
python -B -m pytest -p no:cacheprovider -q tests/test_rsi_phase3_curriculum.py
python -B -m research.llm_rsi.phase3.transmission
python -B -m research.llm_rsi.phase3.absolute
python -B -m research.llm_rsi.phase3.room
```
