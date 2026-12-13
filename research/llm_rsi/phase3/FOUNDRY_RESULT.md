# A good memory helps, provided the solver can find what it learned

**Cycle 8A · public 6401 · failed joint gate.** [Plan](FOUNDRY.md) at
`c2321b5` · [observations](foundry-6401.json). All four forecasts held.
The strong system cleared the registered numerical checks. The
one-proposal system missed the search and graduate comparisons.

| 84 new tasks · 16 starts | Learned / 84 | pass@1 % | @4 % | @16 % | D* | Graduate @1 % |
|---|---:|---:|---:|---:|---:|---:|
| G0 | 0 | 16.44 | 20.65 | 22.62 | 1 | — |
| G0 plus search | 0 | 32.44 | 39.13 | 45.24 | 2 | — |
| Full · store only | 30 | 31.70 | 33.28 | 34.52 | 2 | 41.67 |
| Full · bank | 57 | 43.53 | 44.89 | 45.24 | 3 | 73.81 |
| Full · stop updating at G3 | 68 | 49.18 | 51.70 | 52.38 | 5 | 76.19 |
| Full · Self | 82 | 54.84 | 56.79 | 57.14 | 5 | 90.48 |
| Full · Hand | 82 | 55.43 | 58.05 | 58.33 | 5 | — |
| One · store only | 30 | 24.11 | 27.57 | 28.57 | 1 | 22.62 |
| One · bank | 57 | 27.90 | 31.87 | 33.33 | 1 | 34.52 |
| One · stop updating at G3 | 45 | 27.31 | 31.14 | 32.14 | 1 | 29.17 |
| One · Self | 53 | 30.06 | 33.53 | 34.52 | 1 | 32.96 |
| One · Hand | 63 | 30.88 | 35.62 | 36.90 | 1 | — |

**Activation.** All arms received the same practice graphs. Letting new
proofs influence later discovery with Full gave 221, 313, 394, 489,
573, 657 and 737 successes across G0–6 out of 1,344. Full Self added
19 clients with at least one success over storage alone and lost
none. Full D* jumps over rung 4 (41.7%) to 5 (57.3%). Only the first
three rungs clear 50% consecutively. With One, 43 of 73 discovery
offers and 1,143 of 1,404 deployment offers failed exact matching.
A rejection costs the opportunity, never validates a false proof.
Checked release gap zero. The Python checker aborted on any inconsistency
by design. That does not estimate checker fallibility.

**Overlap.** All 28 attached cases, 22 of 28 twice-extended cases and
12 of 28 independently drawn cases exposed an applicable practice
candidate. On the other 22, Full and One exactly matched the original
50/352 successes, versus 114 with extra search. On the 28 independent
draws Full went from 135 to 149 of 448, exactly G1's count. No evidence
of gains beyond structural reuse.

**Teaching.** Full Self transmitted 76 expanded proofs with 1,745
nodes. Static sent 35 with 415. The graduates could invoke only the
new statements. The proof content and amount differed. The JSON
`reset.*.totals` groups by the paired direct arm's condition. Every
graduate task actually extends a teaching statement. Only pooled and
rung results describe graduate difficulty. One Self and Bank each
sent 40 proofs. Self lost 21 of 1,344 starts to Bank on new contexts.

**Limits.** This was one pass in 43.6 s including model work (19.5 s),
preparation (9.3 s) and measurement (14.8 s). Full Self charged
132 of 336 acquisition splits vs 278 in Static. Search geometry,
matching, verification and shared caches affect physical cost. The
hand menu beat the language-model menu in both regimes. The fixed
compiler updates its inventory but uses the same matching algorithm
throughout. An independent GPT-6.3-Astra reviewer proposed a stronger
control. Preplan dependencies on unproved earlier statements, then
verify the plan in order. This could capture most of the effect with
no feedback. Test it, and transfer only the recognition procedure to
a new discovery problem after erasing every proof. No sealed work.
