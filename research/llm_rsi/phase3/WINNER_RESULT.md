# 44C · Keep the alternatives when teaching from a winner

[Protocol and reward bounds](WINNER.md) · [program](choice_proof.py)
· [results](winner-9217.json). Both public predictions passed.
The fresh successor recovered **756 additional moves** when trained
to imitate the choice instead of regressing its count. Repeating the
same winning questions with new search randomness lost another 96.
Random sampling still matched imitation at lower training cost.

| Training target | 9215, 3,023 problems | Fresh 9217, 3,022 |
|---|---:|---:|
| Uniform question | 3,732 | 3,803 |
| Same, new answer | 3,724 | 3,820 |
| Winner count | 2,963 | 3,042 |
| Winner, random tie | 2,889 | 3,030 |
| Winner, new answer | 2,964 | 2,946 |
| Winner, full-menu feature scales | 2,952 | 3,036 |
| Index of winner, one-hot | 3,769 | 3,798 |
| Lower bound | 3,809 | 3,799 |
| Upper bound | 3,670 | 3,608 |
| Midpoint | 3,811 | 3,805 |
| All counts | 3,813 | 3,852 |

Each number counts extra certified moves in a new problem set
after a cold fit. On 9216 the verifier changed 236 of 2,000 winning
answers in count, dropping the total from 3,506 to 3,284. Feasibility
did not change for **any** of the 7,283 questions. Random-question
counts moved from 2,119 to 2,113. Hindsight-biased search luck is
insufficient to explain the inversion here. Choosing on the same
problem's hidden structure remains consequential even when query
features are identical across the two search tapes. No causal split
between feature omission and model misspecification follows.

A winner report pinned 2,948 of 7,283 counts, including the winners
themselves. Total interval width was 8,961. Midpoints sufficed to
match random on this draw despite that uncertainty. Full-table
regression kept unit training mass per task. As we shifted 0, 20,
40, 60, 80, 100 percent of this mass onto the winner, fresh student
returns fell from 3,852 through 3,827, 3,764, 3,622, 3,398 to 3,042.
These are weighted fits to a full panel, not draws from randomized
logging policies.

The first training table cost 1,361,494 search nodes on 9216, versus
395,313 for just the uniform selection. Hindsight's 197,921 selected
nodes would omit the cost of locating winners. The reroll table used
1,361,568 and evaluation 3,684,053. All arms shared the same tables.
The contrast between imitation and reward regression uses the same
questions and answers but different design matrices. A free intercept
adds a constant to every choice, so it cannot affect ranking once
slopes are fitted. Replacing the input scales in the ridge penalty
did little. The exhaustive unit test realizes every feasible vector
of counts and every tie pattern in the abstract model through four
questions.

**Decision.** Keep random as a cheap control. Use comparisons or
the full evidence left by the certificate to supervise future changes.
This is a public diagnostic of how a learner failed. No recursive
advantage or sealed result.
