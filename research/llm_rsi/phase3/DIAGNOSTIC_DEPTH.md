# 24A · A whole learning curve, including saturation

Take disjoint binary cycles from [the diagnostic game](DIAGNOSIS.md).
Each completed cycle reveals one distinct bit of the fault. Inside an
unfinished cycle each answer is fair and uninformative until closure,
since a proper subset is a forest. Use a balanced factorial population,
L candidates per bit string, L any positive integer. Allow t remaining
tests, and let $r_i$ now denote **remaining lengths**, sorted, of
uncompleted cycles. For cutoff b define

$$
 C_b(t,r)=\max_{k:\,r_k\le b}\ 2^k(1+t-S_k),
 \qquad S_k=\sum_{i=1}^k r_i.
$$

Always include k=0 and skip unaffordable prefixes. Given N candidates
with equal multiplicities, the score of $G_j$ is exactly
$\min(N,C_{j+1}(t,r))$. A single cutoff limits the length of **each**
cycle that can be started. Their total mask rank can greatly exceed j.

### Proof

Forbid starting or touching any cycle longer than b. The subset
upper bound from 24A is $C_b$. There is no benefit to buying only
part of a cycle, and for k bits the cheapest k suffice. The same
upper bound applies after direct eliminations. To attain it without
clipping, it suffices that for **every** subset I of eligible cycles
each assignment to I has at least $1+t-\sum_{i\in I}r_i$ survivors.
Then the best prefix followed by direct tests attains the bound.
Call this the capacity condition. For a balanced population it is
equivalent to $N\ge C_b$.

Direct failure reduces each required count by one and removes at
most one. Shortening an eligible cycle preserves the requirements
for sets containing it and relaxes the rest. On closure, apply
the old bound including the completed cycle to each child. Hence
the condition persists at cutoff b under eligible actions. If an
arbitrary first move is followed by a lower cutoff b−1, it still
persists there. A still longer cycle cannot become eligible in
that one step.

First work under capacity at cutoff b. Prove $G_{b-1}$ attains
$C_b$ and uses only eligible actions by induction on b and within
b on t. With b=1, completing all possible unit cycles before any
direct tests works. Each doubles the number of classes while
removing one test and ties at the last test. For b>1, first-action
scores see the previous procedure at cutoff b−1. Choosing a cycle
longer than b wastes a check and loses to a direct test. The best
score is at least $C_{b-1}$ by retaining the old action. If that
equals $C_b$, horizon induction on the new continuation suffices.
Otherwise, the increment in the objective from cycle k+1 is

$$
 2^k(1+t-S_k-2r_{k+1}).
$$

The parenthesis strictly decreases. Thus the first new length-b
cycle **already** strictly improves over the old optimum. Only
starting such a cycle can attain that increase under the old
continuation. The shortened cycle now fits. Any winning first
move therefore spends one test of a maximizing new prefix.
Horizon induction finishes the argument.

For arbitrary balanced populations, induct in the same order.
At b=1 closing unit cycles first keeps balance and attains the
clipped value. When $N\le C_{b-1}$ the old policy is perfect,
and greedy improvement preserves perfection. The capacity proof
covers $N\ge C_b$. In the remaining strict interval the old
capacity condition holds. Direct, shorter and still longer moves
score at most $C_{b-1}$ under the old continuation. A length-b
move keeps balance and gives the old policy a strictly higher
prefix value even after clipping by N, by induction on b. Thus the
winning action preserves a maximizing prefix, and induction on t
on the balanced successor proves saturation.

### A check on the size of a grading panel

With one length-s cycle, $N\ge2(t+1)$, compare **two fixed plans**.
Finish the cycle and then test individuals versus individuals alone.
Their correct counts are $a=2(t-s+1)$ and $c=t+1$. For B independent
uniform cases for **each** plan, let
$w_h(k)=\binom Bk h^k(N-h)^{B-k}$. A strict empirical promotion
occurs with probability

$$
 N^{-2B}\sum_{k=0}^B w_a(k)\sum_{i<k}w_c(i).
$$

Count the k successes and each possible smaller independent
control count. This formula excludes pairing, reused evidence
and selection across multiple proposed plans. At N=128, s=6,
t=12 the true advantage is one correct case. Even B=64 gives
only .499636 chance of promotion. At t=11 the plans tie and
the same empirical rule promotes .439152 of the time.

### Executable checks

Run `python -m research.llm_rsi.phase3.diagnostic_certificate`.
The [record](diagnostic-certificate.json) covers 50,160 independent
cycle length, horizon and revision configurations without clipping,
30 enumerated panel comparisons, and all 32,768 simple labelled
graphs on six vertices for k=5, with 172 positive. The simulator
enumerates all hidden vectors and their transcripts for 1,101
unordered small games over prime fields including repeats, plus
four larger examples. It checks both optima, every policy score
against the simultaneous lower bound, monotonicity and the onset
test. None of the 1,101 tiny cases has enough checks and population
to strictly benefit from a delayed experiment. The added overlap
panel therefore tests **both** sides of the onset, moving each
row to the front in turn. The four designs have 3, 5, 3 and 4
orders. At the first strict horizon they cross from 5 to 8,
7 to 8, 4 to 6 and 5 to 9, respectively. Focused tests also
check clipped values on raw populations.

With five cycles of lengths 3 through 7, 64 tests and L=65, scores
are 65, 65, 124, 232, 424, 752, 1,280 out of 2,080. One fixed sort
by length reaches 1,280. This isolates gains from using the learned
continuation without a claim of beating a competent static planner.
Two independent GPT-6.3-Astra reviewers checked the reasoning,
including the strict interval at saturation and the possibility
of attaining optimality earlier than the mask-rank bound.
A separate GPT-6.3-Astra audit of the first certificate at
`e987db9` reported 3,620 independent capacity checks and 115
raw games (59 delayed gains). That reviewer identified the
exhaustive panel's coverage limit and an undocumented sorted
input assumption. The policy simulator now sorts remaining
lengths at entry and checks divisibility in both raw counters.
