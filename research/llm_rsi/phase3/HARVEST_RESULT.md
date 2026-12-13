# Discarded probes sometimes carry a proof

[10A plan](HARVEST.md) at `48c0483` · [6601](harvest-6601.json)
· [additional control](winner-6601.json). One public panel. This
changes inference. It establishes no change to a learning algorithm.

| Method | Starts solved at 12 / 1,792 | pass@1 % | @4 % | @16 % | At 24 / 1,792 |
|---|---:|---:|---:|---:|---:|
| Branch | 793 | 44.25 | 47.29 | 49.11 | 1,015 |
| Force | 818 | 45.65 | 48.38 | 50.00 | 1,038 |
| Agree | 866 | 48.33 | 53.23 | 59.82 | 1,167 |
| Winner only, added after review | 801 | 44.70 | 49.30 | 51.79 | 1,083 |

D* was four at 12 rounds and five at 24 for every method. Force
gained 28 and lost three versus Branch. The +1.40 points missed
the two-point prediction. Agree gained 73 and lost 25 versus Force.
The +2.68 points exceeded the one-point prediction. Against Branch
it gained 92 and lost 19. None of the 12-round methods caught
Branch given twice as many rounds.

## Which probes mattered?

The independent GPT-6.3-Astra reviewer supplied a counterexample to
attributing the gain to discarded proposals from that contrast alone.
On the [12-vertex example](../../../tests/test_rsi_phase3_implication.py)
give all eight tactics the same initial probe (2,6). Both children
remain open with nine vertices, so Branch needs at least three rounds.
Both children imply that 9 and 11 differ. Adding this fact lets (0,5)
close both branches in the second round. The two-round trace is
checkable even though there was just one distinct probe.

The [extra control](winner.py) keeps implications only from the Expert
winner. It computes the same eight probes, replacing tentative facts
on a strict score record. Graph digest, tie streams, score and menu
match the original. There were **81 gains and 16 losses** from allowing
the other probes to teach too. The net +65 came from 28 graphs with
more hits, seven with fewer, and 77 ties. At 24 rounds the difference
was 92 gains and eight losses. This is the total effect of using the
extra facts throughout a proof. Later menus can differ. No decomposition
of credit by individual fact follows.

## Measured cost

The 24-round pass includes every smaller cutoff. Branch, Force and
Agree performed 431,968, 423,584 and 398,768 hypothetical child
reductions. They replayed 1,015, 1,038 and 1,167 distinct completed
traces across graphs. Their summed worker seconds were 2.58, 2.54
and 3.15 for solving and 1.34, 4.66 and 9.96 for checking. Total
wall time was 6.53 s on the M5 Max. Winner separately took 7.24 s
including startup, 423,552 reductions and 845 distinct replays.
These are concurrent timings, unsuitable for a speed comparison.
No rejected certificate or private access. No new model calls.

Next keep the cold solver identical and change **only the mapping
from earlier probe results to later probe selection**. Test whether
that mapping can improve on fresh restarts after erasing all graph
state. Require comparisons against a fixed learning rule and against
planning before any probe returns.
