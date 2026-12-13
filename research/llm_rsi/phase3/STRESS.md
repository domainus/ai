# Learning an editor once matched continued revision

**Both public tests failed on seed 5301.** The improved solver beat
uniform editing on pass@1 and pass@4. Freezing its first learned editor
gave exactly the same solver at every generation. No system advanced
the 50% single-start frontier beyond 88 vertices.

[Fixed comparison](FREEZE_EDITOR.md) · [run record](editing-5301.json)
· [recount](recount_edits.py) · [prior seed](EDITING.md).

| Public system | Successful starts G0 … G6, out of 1,152 | pass@1 | pass@4 | pass@16 | Update / score seconds |
|---|---|---:|---:|---:|---:|
| Strong selector | 475, 475, 501, 501, 503, 503, 493 | 42.80% | 74.28% | 93.06% | 78.4 / 25.7 |
| Flat G0 search | 475, 475, 475, 475, 475, 475, 475 | 41.23% | 72.57% | 91.67% | 74.0 / 21.5 |
| Static uniform edits | 475, 475, 426, 494, 456, 521, 521 | 45.23% | 76.17% | 97.22% | 72.6 / 28.4 |
| First editor frozen | 475, 475, 501, 501, 553, 550, 550 | 47.74% | 79.44% | 95.83% | 67.5 / 26.3 |
| Continued revision | 475, 475, 501, 501, 553, 550, 550 | 47.74% | 79.44% | 95.83% | 73.3 / 32.6 |

The adaptive and strong arms each gained on only two transitions.
At the six increasing sizes, adaptive finished with 163, 129, 80,
89, 41 and 48 hits out of 192 each. It covered four new graphs at
16 tries and lost one relative to the start. Static covered one more
graph at the end. Validity agreed with the independent checker on all
attempts. In contrast, the adaptive solver promotion at G5 gained
2/72 on the scout, lost 1/72 on the jury and lost 3/1,152 on transfer.

## Where the second editor stopped having an effect

1. Both loops adopted `+6F +7Y +8L` at G1. It scores a slot by frontier
   gains, reduction in residual clashes and lost solves when deleted.
   Their prompts, proposals, edited sites and solver choices matched
   through G5. Adaptive then adopted `+2Y +3L +2A`, where A measures
   net hits from deletion.
2. At G6 the new editor changed the prompt, all six proposed programs
   and the relative priorities of just two slots. The six sampled sets
   of slots stayed identical. The programs differed on 17 of the 28
   terms assigned to those slots.
3. Neither proposal batch beat the incumbent's 41/72 scout hits.
   The best alternatives reached 37 and 36 respectively. Both retained
   the incumbent. The two histories match graph by graph on transfer.

The comparison estimates the joint consequence of later prompt and
placement changes. The second editor had **one** opportunity to act.
This run gives no evidence that continuing to rewrite the improvement
procedure added capability. It cannot exclude effects under longer
exposure. On both larger public seeds the adaptive system beat flat and
uniform editing on pooled pass@1 and pass@4. Neither seed shows a strict
D* win against both. No seed is promoted or pooled for inference.

## Scope and reproduction

Each arm used 36 proposals across six visits, 23,040 padded
prompt tokens, 2,412 output tokens, 25,416 forward
positions, 16,416 development starts and 8,064 monitor starts. The
rows use paired randomness across arms. Each call gets a fresh KV
cache. No weights change. Total wall time including setup was 510.5 s.

Run `python -m research.llm_rsi.phase3.recount_edits` for both public
edit records. A fresh run under the [Cycle 0 setup](CYCLE0.md)
uses `python -m research.llm_rsi.phase3.editing --seed 5301 --freeze-editor`.
The public run records include hashes of their producing source files.
Use revision `6f430bc` for seed 5101 and `1af605c` for 5201.
No sealed Phase III graph, key or result exists.
