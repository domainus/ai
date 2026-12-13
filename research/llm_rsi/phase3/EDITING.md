# Public editing result · higher success at the same frontier

**The gate failed.** With one fresh public seed, the learned editor
improved pass@1 on four of six updates and beat both controls on all
three pass estimates. The strong selector improved on three updates.
Both reached the same 136-vertex rung as flat search. Neither earned
a sealed run. These numbers describe bounded 3-coloring on a public
distribution shift, with a frozen model and changing programs.

[Plan](CYCLE1.md) · [model and device](inventory.json) · [seed 5201](editing-5201.json)
· [compact replay](recount_edits.py) · [earlier result](CYCLE0.md).

## Where the gain stopped

| System | Successful starts at G0 … G6, out of 1,152 | pass@1 | pass@4 | pass@16 | D* |
|---|---|---:|---:|---:|---:|
| Strong selector | 455, 462, 541, 616, 616, 616, 616 | 53.47% | 82.02% | 94.44% | 136 |
| Flat G0 search | 455, 455, 455, 455, 547, 547, 547 | 47.48% | 76.79% | 94.44% | 136 |
| Static loop | 455, 462, 534, 529, 516, 516, 525 | 45.57% | 78.08% | 95.83% | 88 |
| Learned editor | 455, 462, 500, 500, 602, 602, 613 | 53.21% | 83.61% | 98.61% | 136 |

Each size needs 96 of 192 starts for the 50% threshold. At 136,
adaptive had 101 and flat had 100. At 160 **both had 66**. Flat missed
the intermediate 112 rung with 77 hits. The recorded D* is the largest
qualifying size, regardless of gaps. This definition stands. Each rung
has only 12 graphs and its 192 starts are clustered by graph.
Of the 66 additional hits over flat, 55 came at sizes 64–112,
one at 136, none at 160 and ten at 192.

The last adaptive edit gained 11 starts but lost one of the 72 graphs
covered at G4. Pass@4 fell from 84.85% to 83.61%. Relative to G0 it
added seven covered graphs and lost one. Zero claimed solutions
disagreed with the independent public edge checker. The separate
upgrade decision still carries error. On the largest step, G3 to G4,
the adaptive scout predicted +8/72, the jury observed +2/72 and the
transfer monitor gained 102/1,152. Static's final edit gained 4/72 on
the scout and lost 7/72 on the jury.

## Did a new editor actually affect search?

All arms started with the same six repair terms from Cycle 0, plus
a neutral greedy constructor. Qwen3 4B wrote proposals for the
constructor, repair and future edit priorities. The first adaptive
editor rewarded gains from deleting a term, especially on sizes with
15–40% public success. At visit 3 the solver stayed fixed while the
editor changed. It put more weight on newly solved cases and less
on the frontier subset. That affected which version of the next
proposal could enter the tournament.

One **post-hoc** intervention held the G3 state, all six G4 proposals,
random numbers, scout tests and transfer graphs fixed. Only the rule
that maps deletion tests to edited slots changed. All rules selected
proposal three. [Raw comparison](decision.json) · [replay](decision.py).

| Edit priorities | Slots replaced, zero based | Scout hits / 72 | Monitor hits / 1,152 | Graphs covered / 72 |
|---|---|---:|---:|---:|
| Current editor | 6, 10, 11 | 37 | 602 | 72 |
| First editor | 2, 6, 11 | 36 | 592 | 68 |
| Uniform | 1, 2, 11 | 38 | 572 | 68 |
| Deletion hit change alone | 1, 2, 11 | 38 | 572 | 68 |

Thus only 10 of the 102 additional successes separate the current
editor from the first editor under this intervention. The current
editor gained starts on 31 graphs, lost on 29 and tied on 12. It added a
history-weighted repair term near the final clashes instead of changing
the vertex order. We selected the largest gain after seeing the
trajectory. The comparison conditions on the prompt and proposals
that occurred. It cannot identify a full alternative trajectory.

## Cost and reproduction

Each arm used 36 draws, 23,040 padded prompt tokens, 2,412 output
tokens, 25,416 forward positions, 16,416 development restarts and
8,064 monitor restarts. Each deployment builds n assignments and
scans 6n repair states. Per-arm improvement / scoring times in seconds
were 53.5 / 24.3 strong, 58.9 / 24.4 flat, 63.5 / 22.7 static and
60.4 / 28.5 adaptive. Wall time including setup was 344.2 s.
The separate intervention cost 720 extra scout and 2,304 extra
monitor starts. It reused identical records and made no model calls.
It did not change a primary result.

All arms use the same token budget, interpreter, public panels,
deletions and six candidate evaluations per visit. Flat replaces
all 72 term positions across its six proposals. Recurrent arms
replace 28, carrying the other 44 from the parent. Flat makes no use of prior
validation feedback in the next proposal. Static sees deletion
results but keeps uniform placement. The stronger selector pools
both public panels. The learned editor gets jury supervision while
its solver is promoted on scouts only. The jury is a reused training
signal. Editor updates affect both the next prompt and the placement
of edits. Comparisons concern the entire systems. They do not isolate
the value of the pretrained model against a random proposal generator.

A read-only GPT-6.3 Astra review independently recomputed all 28
public snapshots, confirmed the failed gate and found no path from
monitor results back to selection. It identified the distinctions
above. Only counts and programs are retained. The reviewer could
inspect the validation code but could not recheck individual witnesses.

From the repository root run
`python -m research.llm_rsi.phase3.recount_edits` for the model-free
recount. The [Cycle 0 setup](CYCLE0.md) applies with module
`research.llm_rsi.phase3.editing --seed 5201` for a fresh public
run. Use `python -m research.llm_rsi.phase3.decision` in a source
copy containing the seed record without the decision output to
recreate the single-step intervention. No private material is required.
