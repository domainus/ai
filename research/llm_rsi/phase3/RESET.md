# Six local wins failed to improve the editor

[Public plan](OFFSPRING.md) · [raw counts and decisions](offspring-5401.json)
· [recount](recount_offspring.py) · [generator](patches.py)

Every accepted change scored higher on its own practice jury.
After resetting the solver, the first learned editor still beat the
last on all three pass estimates. **The gate failed.** This is one
public seed with two batches of six shared starting points.

| Editor | New jury hits / 432 | Changed children / 36 | Changed returns / 12 | Transfer hits / 6,912 | pass@1 | pass@4 | pass@16 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Parent | | | | 1,729 | 25.01% | 47.33% | 64.35% |
| Uniform E0 | | | | 1,948 | 28.18% | 53.36% | 71.53% |
| E1 | +5 | 33 | 11 | 2,105 | 30.45% | 56.37% | 74.31% |
| E2 | +3 | 14 | 4 | 2,005 | 29.01% | 54.91% | 73.38% |
| E3 | +5 | 11 | 1 | 2,061 | 29.82% | 56.49% | 75.23% |
| E4 | +8 | 6 | 0 | 2,061 | 29.82% | 56.49% | 75.23% |
| E5 | +5 | 4 | 0 | 2,061 | 29.82% | 56.49% | 75.23% |
| E6 | +1 | 7 | 1 | 2,046 | 29.60% | 55.90% | 74.07% |
| Best standalone delta retained | | | | 1,943 | 28.11% | 52.64% | 69.21% |
| Full donors | | | | 2,031 | 29.38% | 57.45% | 77.31% |

Jury deltas are relative to the previous editor on a different set of
six parents each round. Each is the winner of six contests against
the incumbent, a selection-biased quantity. The next two columns
compare successive editors on the **same** fresh transfer problems.
A return is the program selected among the parent and three children.
D* was 64 for every editor and full donors. Parents alone missed 50%
at every size. The witness checks detected zero invalid acceptances.

## What the change actually did

* Each win after E1 came from **one** parent. All other five tied.
  None of those five wins came from a fully inherited repair. Before
  picking the winners of rounds 3–6, the incoming editor scored
  270/1,728 versus 306 for the standalone rule. Selection erased this
  warning from the sequence of positive margins.
* E2 added `-3A +4J`. On these resets the age term alone reproduces
  all 36 E2 children. It favors removing positive age bonuses. Scout
  hits for two-slot edits fell from 79 to 8 of 432, four-slot hits
  from 48 to 29, and six-slot hits held at 23. E2 lost 100 monitor
  hits. This isolates a change in the ranking program.
* The first program learned to favor editing repair. All six learned
  versions spent **144/144** replacement slots there, versus 77 for
  uniform. The six-slot proposal then always replaced the whole repair.
  Two later revisions changed ten candidate programs between them
  without changing a single returned program.
* Against E1, E6 won on two parents, lost on four and made six identical
  returns. Its two batches gained 28 and lost 87 hits. Across fresh,
  half-inherited and fully inherited repair, the differences were
  +41, +16 and −116 out of 2,304 per class. E6 kept seven parents
  intact versus four for E1. It missed opportunities on stronger starts.
* An independent read-only GPT-6.3 Astra review reproduced the contrast.
  One parent accounts for a loss of 97. Removing it reverses the pooled
  sign but still misses the two-point margins. In three missed upgrades
  the new rule overwrote an age bonus kept by the earlier candidate.
  Several slots changed, so this does not identify a single-clause effect.

## Accounting and limits

The two discovery strategies share 108 model draws, 51,624 forward
positions and 36,288 logical graph starts each. Reset testing shares
another 24 draws and 11,760 positions across versions. Each editor gets
1,728 scout starts and 6,912 transfer starts. Including the parent
reference, there were 157,248 logical starts and 53,892 executions after
reusing identical program results within each panel. Total wall time
was 187.0 s on the M5 Max. This isolates deployment under common proposals.
It does not compare lifetime cost with training-free controls.

The space-prefixed grammar produced 366 negative repair coefficients
out of 576. The earlier grammar produced 2/1,728. Prompts and materials
also changed. No isolated tokenizer effect is established.

From the repository root use
`python -m research.llm_rsi.phase3.recount_offspring` for the public
recount. The [MLX setup](CYCLE0.md) and module
`research.llm_rsi.phase3.offspring --seed 5401` reproduce the run in
a copy without the output file. The record retains proposal strings,
token log probabilities, decisions, costs and success counts. Rechecking
individual witnesses requires replay. No private graph was constructed.
