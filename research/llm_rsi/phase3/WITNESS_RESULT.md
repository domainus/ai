# 29A · The productive difference was how many examples arrived

[Public plan and search](WITNESS.md) 0c64f18 · [record](witness-8501.json)
· [code](witness.py) · [tests](../../../tests/test_rsi_phase3_witness.py).
64 new worlds, 64 opportunities per teacher per world. Identical
tasks and cap, one start per attempt. A fresh student received
only checked solutions. All teachers except Source and Map came from
[27D](split-fit-8311.json). They did not learn from these students.
The depth prediction failed, so this is evidence for a mechanism,
not a passed screen.

| Teacher and cap | Accepted | Intended | Alignment | @1 % | @4 % | @16 % | D* |
|---|---:|---:|---:|---:|---:|---:|---:|
| Source 64 | 111 | 34 | .038 | 2.34 | 3.21 | 4.02 | 0 |
| G0 64 | 388 | 261 | .199 | 5.09 | 7.89 | 10.04 | 0 |
| G1 64 | 646 | 467 | .324 | 8.36 | 12.10 | 16.29 | 0 |
| G3 64 | 1,634 | 1,447 | .670 | 19.41 | 28.34 | 35.04 | 0 |
| G6 64 | 1,945 | 1,769 | .747 | 25.29 | 34.95 | 42.41 | 0 |
| G6 64, matched count | 388 | — | .214 | 4.58 | 7.14 | 8.71 | 0 |
| Source 4096 | 2,883 | 667 | .393 | 7.39 | 9.71 | 12.05 | 0 |
| G0 4096 | 3,435 | 1,577 | .638 | 13.71 | 19.89 | 26.12 | 0 |
| G6 4096 | 4,014 | 3,290 | .879 | 35.69 | 48.24 | 58.26 | 12 |
| Privileged labels | 4,096 | 4,096 | .927 | 45.55 | 61.45 | 72.77 | 16 |

G6 at 64 attempts per board beat G0 on alignment in every
world. The smallest G6 class had 19 examples, the largest G0
class had 17. Reducing G6 to the same counts as G0 left .0153
of the .5482 alignment gain and reversed the hit advantage (328
vs 365 out of 7,168). This intervention takes the earliest
successes. It does not hold their identities fixed. On the
easiest client width G6 reached 44.0%, short of the required
50%. Caps 16, 256 and 1024 are in the record. At cap 4096
the count-matched G6 still achieved 30.54 / 43.44 / 54.24.
Content matters when search is deep.

Validity is weaker than fidelity to the hidden rule. All accepted
solutions pass a second scan. G0 at cap 4096 finds more valid
demonstrations than G6 at 64, yet fewer intended demonstrations.
No intended flag entered a student. G0 and G6 at 64 used 249,151
and 178,473 assignments respectively. A single 30.996 s run
served every cap from each teacher's 4096 search, so the saved
timings include work beyond cap 64. Tests verify truncation on
both a weak and a fully informed ranking. No private evaluation.
