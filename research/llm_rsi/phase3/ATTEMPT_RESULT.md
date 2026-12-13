# A rule transferred. Repeating its discovery failed.

[Plan](ATTEMPTS.md) at `5d5c768` · public [6602](attempt-6602.json)
([original](probe-6602.json)), [6603](attempt-6603.json),
[6604](attempt-6604.json) · [recount](probe_match.py).

**No advance.** The update Full found on 6602 increased pass@1 by at
least two points on all four fresh panels. Learning again on each
new seed failed both the Full and Scout gate each time. Deploying
a successful update and learning to find another one are different
tests.

## Freeze the update, erase the solver state

Endpoint penalizes attempts at each endpoint. Both adds two penalties
only when two open branches imply the same new fact, one for the
endpoints, the other for common neighbors. These columns give **hits
of 1,792**. The deltas compare Both with Endpoint in percentage points.

| Seed / tactics | Endpoint | Common only added | Vertex only added | Both | Δ@1 | Δ@4 | Δ@16 | D* |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 6603 original | 1,047 | 1,085 | 1,100 | 1,125 | +4.35 | +2.84 | +1.79 | 5→5 |
| 6603 new | 821 | 853 | 856 | 939 | +6.58 | +10.80 | +9.82 | 4→4 |
| 6604 original | 1,164 | 1,202 | 1,192 | 1,205 | +2.29 | +2.33 | +1.79 | 6→6 |
| 6604 new | 1,002 | 1,031 | 1,034 | 1,055 | +2.96 | +3.50 | +4.46 | 5→6 |

Each seed has 112 graphs. Menus share the same graphs and starts.
The joint effect minus the sum of the separate effects is −13, +51,
−25 and −8 starts. No uniform synergy. Both loses all successes on
3, 4, 2 and 1 formerly solved graphs. The weakest margin is fragile.
On the original 6604 panel, removing any one of four influential
graphs takes the aggregate below two points (post hoc sensitivity).
The forecast is descriptive evidence on two seeds.

## Erase the update too

| Seed / view | G0 | Pool | Independent reviews | Flat | Attempt | Live G6 | Live @4 % | @16 % | Live / Attempt D* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 6602 Full | 990 | 1,102 | 1,108 | 922 | 1,156 | 1,211 | 81.72 | 89.29 | 5 / 5 |
| 6602 Scout | 990 | 1,102 | 1,108 | 922 | 1,156 | 1,209 | 82.11 | 91.07 | 6 / 5 |
| 6603 Full | 951 | 1,068 | 1,052 | 1,097 | 975 | 1,092 | 73.18 | 83.04 | 5 / 4 |
| 6603 Scout | 951 | 1,068 | 1,144 | 1,020 | 975 | 1,050 | 75.18 | 87.50 | 5 / 4 |
| 6604 Full | 1,095 | 1,191 | 1,194 | 1,146 | 1,165 | 1,182 | 75.83 | 81.25 | 6 / 6 |
| 6604 Scout | 1,095 | 1,191 | 1,166 | 1,063 | 1,165 | 1,063 | 70.94 | 78.57 | 6 / 6 |

On 6602 only Attempt was new, a retrospective control. The Full
advantage fell from 107 starts over Blind to 55 over Attempt.
On 6603 both views beat Attempt on all three required endpoints
but failed the original protocol. On 6604 Full gained 17 starts
yet lost 0.16 points at @4 to Attempt. Scout lost 102 starts,
refuting the sign prediction. All original gates and added vetoes
remain in force.

The six fresh Live checkpoints in hits were

| Seed / view | G1 | G2 | G3 | G4 | G5 | G6 |
|---|---:|---:|---:|---:|---:|---:|
| 6603 Full | 1020 | 1061 | 1061 | 1061 | 1061 | 1092 |
| 6603 Scout | 1020 | 1061 | 1061 | 1067 | 1049 | 1050 |
| 6604 Full | 1117 | 1117 | 1108 | 1108 | 1135 | 1182 |
| 6604 Scout | 1074 | 1074 | 1060 | 1060 | 1063 | 1063 |

The independent GPT-6.3-Astra reviewer reproduced the contrasts
and flagged proposal diversity. Suppressing event conditions leaves
29, 32 and 33 distinct within-batch challengers out of 36 across
the three seeds versus 36 for Live. We confirmed those counts.
The independent tuning control matches the number of offers and
logical work. It does not isolate a pure value of information.

Single passes took 9.81 s for the add-on and 65.88 and 63.15 s for
the two fresh studies, including the alternate menus. No private
access. No rejected certificates. These are logical search and
token allowances as in [10B](PROBE.md), with extra diagnostic work
reported separately in each receipt. Recount with
`python -m research.llm_rsi.phase3.probe_match --check --seed 6603`
and the other two keys. This checks decisions and outcome tables,
without recreating the proof traces or establishing chronology.
