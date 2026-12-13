# Filtering tactics worked. Better selection among 15 recipes cannot suffice.

[Plan](PORTFOLIO.md) at `4d7b7f4` · [6701](portfolio-6701.json)
· [recount](portfolio_test.py). One public capacity check. No teacher
was trained. Keep this result as a new **fixed control**.

| Rule | Hits / 2,016 | pass@1 % | @4 % | @16 % | D* |
|---|---:|---:|---:|---:|---:|
| 6301 with the same update | 1,394 | 69.15 | 82.29 | 89.68 | 7 |
| Unranked First | 1,430 | 70.93 | 81.21 | 86.51 | 7 |
| First with one extra round | 1,454 | 72.12 | 82.47 | 88.10 | 7 |
| Distinct endpoints regardless of outcome | 1,397 | 69.30 | 83.09 | 92.86 | 6 |
| Total productive attempts | 1,648 | 81.75 | 92.08 | 97.62 | 7 |
| Distinct productive pairs | 1,678 | 83.23 | 93.84 | 97.62 | 7 |
| Distinct endpoints of productive pairs | 1,690 | 83.83 | 94.93 | 98.41 | 7 |
| Separate hindsight maxima | 1,715 | 85.07 | 95.69 | 98.41 | 8 |

Both forecasts held. Productive pairs gained 248 hits over First.
On inspection, productive endpoints (P-vertex) did best. It added
successes on 51 graphs and reduced them on seven, covering 15
previously missed graphs and losing none entirely. This comparison
changes which tactics run and how they receive slot-specific tie
coins. No isolated information effect follows.

The strongest single rule was identified **after** scoring. Against
that reference the two-point margins require 41 more hits and
4,587 more successful four-subsets. Even choosing a different one
of the 15 rules per pool with all outcomes revealed can add just
25 and 1,751. The four-subset counts are 217,695 and 219,446 out
of 229,320. Rung eight alone could improve from 135 to 155 hits
out of 288. No one assignment is assumed to attain all maxima.

The independent GPT-6.3-Astra review reconstructed the 90 builds
and the endpoint bounds. The conclusion survives adding 6301
and the extended First to the hindsight options. It applies to
these public graphs and these rules only. A stored lock does not
establish chronology or replay the certificates.

The pass took 17.47 s to prepare and 24.55 s to evaluate. There
were 28,560 physical evaluation starts and 21,741 successful
proof checks across all building methods, with no disagreements.
Use `python -m research.llm_rsi.phase3.portfolio_test --seed 6701 --check`.
No private access.

Next keep the same candidate pools across arms but let a rule learn
from the structure of the probes. Test its choices on future proof
states, where a fixed set of six tactics cannot respond to evidence
that earlier tactics are now redundant.
