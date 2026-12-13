# A failed attempt can teach a preference

**18D · proof specialization failed** · [development protocol](BLOCKERS.md)
· [action choices and counts](blocks-7402.json) · [code](blocker_screen.py)
· [proof extraction](blocker.py). One public screen in 30.86 s
after kernel load. The plan existed locally before the screen.
Plan, code and results land together. The script hashes choices
before generating outcomes, then saves both together. No sealed
test, independent replication or language-model revision.

| Signal from four searches | Small | Larger | Larger, no wins |
|---|---:|---:|---:|
| Training winner, Anti | 580 | 580 | 537 |
| Count of wins | 580 | 585 | 537 |
| Input pair statistics | 655 | 653 | 580 |
| Successful witnesses | 838 | 620 | 537 |
| Choices on misses | 642 | 752 | 661 |
| Verified conflicts on misses | 548 | 705 | 623 |
| Conflicts rotated one market | 530 | 497 | 460 |
| Combined | 836 | 757 | 666 |
| Hindsight | 853 | 853 | 762 |
| Available starts | 2,560 | 2,560 | 2,272 |

A learner here can only pick a positive or negative preference
for workers whose jobs recur together. Each market keeps that
choice on two new tasks with four starts each. Hindsight sees
the answers and picks the better direction per market. Training
and transfer both found more Anti wins. The 2,560 starts share
320 markets. The last column selects markets before scoring by
whether their four larger calibration attempts all failed.

Larger calibration produced only 38/1,280 successes vs 788/1,280
for small. All 1,242 larger misses gave a verifiable dead end
in the logged search. There were 11,253 distinct forbidden sets
counting within misses, 699 of them singletons. Every proof is
checked from the original matrix. A set of multiple workers is
a joint prohibition. [Tests](../../../tests/test_rsi_phase3_blocker.py)
give two individually feasible workers who cannot work together,
compare against exhaustive covers, check that logging preserves
runs and recount all chosen starts.

The 284/320 zero-win markets and proof coverage cleared both
forecasts. On this subset, proofs beat win counts by 86 starts
(3.79 points) and input summaries by 43 (1.89), losing to
the mean features and maximum depth of the full choice trace
by 38 (1.67). Thus the promised two-point gains over both
alternatives failed. This does not isolate proof logic from
how we compressed evidence. The complete trace already
determines every proof given the matrix. The combined rule
added only five wins over using choices alone. With the small
tasks the witness rule got all but 15 of the hindsight wins.
More work on the same binary choice has little room there.

Use both failed and successful decisions for the next question.
Does controlling which trajectories a new learning rule trains
on improve it beyond a fixed, well-chosen set of experiments?
