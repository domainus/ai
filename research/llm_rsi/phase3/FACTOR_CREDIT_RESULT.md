# 46C · The learned rule repeated itself

[Protocol](FACTOR_CREDIT.md) · [fixed-policy result](FACTOR_RISK.md)
· [data](factor-credit-9250.json). Public M5 Max, 134.6 s, one chain.

**No advance.** Replacing the training rule first helped a new
student at one attempt and hurt retries. Every later replacement
missed the growth criterion. The final student got 576 hits in
2,304 tries, against 577 when the collector never adapted. The
stronger hand start lost 22.91 points at 16 attempts under G6
versus G0. The best longer fixed training reached 35.42% at one
attempt. No weaker verifier run or sealed access.

## The two different experiments

At fixed Qwen, update a grader six times on **one** estimate from
4,096 jobs (9246). The following percentages use only the other
4,096 jobs (9247), without eigenvalue clipping or a ridge on the
scoring side. Both directional forecasts held. Fidelity is
explained squared target norm after optimal scalar rescaling.
These are ratios of estimates, with no confidence guarantee.

| Pass | Repeatability | Fidelity |
|---|---:|---:|
| G0 | 12.42 | 12.42 |
| G1 | 66.85 | 59.45 |
| G2 | 72.05 | 57.25 |
| G3 | 73.91 | 54.07 |
| G4 | 74.65 | 51.79 |
| G5 | 74.96 | 50.35 |
| G6 | 75.11 | 49.49 |

Now change the adapter throughout every cohort (9248). A new
student at 9249 starts from zero adaptation each time and keeps
only the received rule. The passive and changing collectors'
last rules had cosine 0.99785. The realized G6 and Null **changes**
to the 288 message logits had cosine 0.98917. Null picked its
comparison program by index, without seeing length. Even on the
hand start G6 moved along this direction (cosine 0.94357), where
the cost-trained hand start moved against it (−0.32971). This is
consistent with sharpening. It does not isolate the effects of
temperature and ranking.

The 9250 sample below uses the highest qualifying width for D*
at each k. A high width can pass while a lower one fails. The
reference is feasible, not necessarily optimal. The recipe at G6
improved over G0 at one attempt but missed every performance gate.
G1 was the only new half-point record.

| Pupil | @1 | @4 | @16 | D* | Excess | Logit SD |
|---|---:|---:|---:|---|---:|---:|
| start | 17.27 | 27.72 | 38.89 | 12/16/16 | 1.975 | 2.30 |
| best1 | 34.11 | 47.82 | 61.11 | 16/16/32 | 1.048 | 16.21 |
| best16 | 36.28 | 59.60 | 78.47 | 16/24/32 | 1.048 | 3.88 |
| both | 31.64 | 52.77 | 74.31 | 16/20/28 | 1.161 | 4.29 |
| g0 | 23.22 | 34.80 | 47.92 | 12/16/16 | 1.626 | 3.65 |
| g1 | 24.96 | 33.49 | 43.75 | 12/16/16 | 1.496 | 5.39 |
| g2 | 25.39 | 34.28 | 43.06 | 12/16/16 | 1.493 | 5.59 |
| g3 | 24.96 | 33.50 | 41.67 | 12/16/16 | 1.509 | 5.67 |
| g4 | 24.91 | 33.11 | 41.67 | 12/16/16 | 1.499 | 5.73 |
| g5 | 24.87 | 33.14 | 41.67 | 12/16/16 | 1.500 | 5.73 |
| g6 | 25.00 | 33.24 | 41.67 | 12/16/16 | 1.498 | 5.74 |
| live_once | 24.96 | 33.57 | 43.75 | 12/16/16 | 1.490 | 5.42 |
| live_power | 24.96 | 33.20 | 41.67 | 12/16/16 | 1.500 | 5.74 |
| anchor | 24.91 | 33.49 | 43.75 | 12/16/16 | 1.494 | 5.42 |
| passive | 25.04 | 33.33 | 41.67 | 12/16/16 | 1.500 | 5.74 |
| passive_once | 25.04 | 33.70 | 43.75 | 12/16/16 | 1.488 | 5.40 |
| passive_power | 24.91 | 33.20 | 41.67 | 12/16/16 | 1.501 | 5.74 |
| fixed | 24.96 | 33.23 | 41.67 | 12/16/16 | 1.501 | 5.74 |
| fixed_once | 25.22 | 34.26 | 44.44 | 12/16/16 | 1.497 | 5.45 |
| fixed_power | 25.00 | 33.24 | 41.67 | 12/16/16 | 1.500 | 5.74 |
| stop | 25.00 | 33.32 | 41.67 | 12/16/16 | 1.497 | 5.74 |
| early | 24.65 | 33.58 | 45.14 | 12/16/16 | 1.503 | 4.75 |
| reject | 24.65 | 33.17 | 43.06 | 12/16/16 | 1.514 | 4.76 |
| late | 24.35 | 34.79 | 44.44 | 12/16/16 | 1.562 | 4.26 |
| best | 23.78 | 35.07 | 45.14 | 12/16/16 | 1.597 | 3.88 |
| duel | 23.09 | 34.61 | 47.22 | 12/16/16 | 1.615 | 3.54 |
| null | 24.83 | 34.04 | 45.83 | 12/16/16 | 1.506 | 4.83 |
| fast_reward | 24.87 | 32.19 | 40.28 | 12/16/16 | 1.463 | 7.11 |
| long_reward | 35.42 | 46.65 | 54.17 | 16/16/32 | 1.126 | 9.93 |
| fast_early | 26.82 | 35.75 | 44.44 | 12/16/16 | 1.395 | 9.01 |
| long_early | 32.25 | 43.12 | 52.78 | 12/16/24 | 1.184 | 13.15 |
| fast_reject | 26.78 | 35.36 | 44.44 | 12/16/16 | 1.394 | 9.74 |
| long_reject | 31.47 | 45.11 | 56.25 | 12/16/24 | 1.108 | 10.77 |
| fast_live | 25.09 | 31.59 | 37.50 | 12/16/16 | 1.423 | 12.30 |
| blend_early | 33.81 | 58.45 | 78.47 | 16/20/32 | 1.043 | 4.24 |
| blend_g0 | 32.68 | 56.62 | 81.94 | 16/20/32 | 1.104 | 4.23 |
| blend_g6 | 32.42 | 46.35 | 59.03 | 16/16/28 | 1.138 | 6.53 |
| blend_passive | 31.81 | 45.75 | 59.72 | 16/16/28 | 1.149 | 6.59 |
| blend_anchor | 34.24 | 52.73 | 68.06 | 16/20/28 | 1.090 | 5.34 |

All 89,856 test programs replayed. The internal size check and
independent output check agreed on all accepts. Recomputed the
reference witnesses, table of hits, costs, D* and each rule
replacement from the saved moments. Live, Passive and Fixed
took 10.65, 10.65 and 10.63 million candidate comparisons for
18,432 training attempts each. G6's new student used another
1.78 million. Long Reward used 12.39 million in its 21,504
attempts. Actual elapsed seconds for those five fits were
10.28, 2.22, 2.00, 0.31 and 2.72. They ran serially in that
relative order with other arms interspersed, with optimizer
startup in Live. These are workload checks, not speed claims.

## Why Null can learn, and the limit of 46B

With one free action, let the first sibling choose from $p$.
For a second independent sibling, penalize its log probability
only on a mismatch. The expected gradient of that penalty is
$\sum_i(1-p_i)\nabla p_i=-\nabla\sum_i p_i^2/2$.
Descent increases concentration even if every action has equal
cost. Along a longer path, condition on the current state and
hold its occupancy fixed. The same calculation uses the first
sibling's **inclusion** probabilities in place of $p_i$ in the
factor $1-p_i$. There is no claim about the gradient through
future states. The effect needs no compiler proof.

The independent 46B review (Gemini 4 Neon High) flagged this
alternative, disparate update sizes, winner ties and a broader
misreading of the matching theorem. This run added Null, gap-only
Early/Late, Reject, a two-sided Duel and rate/length controls.
Duel is a symmetric log-probability contrast on nonshared free
choices, not a likelihood for a set of repairs. Replace in 46B
used a log sum of competing scores. A certified replacement
constructs a feasible whole program. It need not be a good action
at the charged step.

A small witness shows exactly why the owner restriction matters.
Request 234, 023, 013, 034, 134 on five inputs. Take ordered lists
$A=(04,01,23,13)$ and $B=(01,34,02)$, writing pairs as two digits.
The restriction keeps 01 and charges A's first choice 04.
Inside the unrestricted union of the two lists, 04,23,13 suffice.
No two suffice there. Only 34 hits three rows and the remaining
two would need 03, which is absent. After committing 04 and 01
the remaining 023 and 134 have disjoint pair menus. Thus the true
costs in that union are 3,3,4,4,4 along A's prefixes. The loss
has moved to the **second** step. The restricted prefix theorem
still holds.
