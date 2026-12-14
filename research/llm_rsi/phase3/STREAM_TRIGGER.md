# 47D · How many commands does the shortest integration test need?

Public development. [47C](STREAM_PEEL.md) gave a fixed solver the
full machine. Here it can only run commands. Each run starts from
zero. A diagnostic reports the number of stages each command passed
before stopping. It reveals no latch contents. Cause port x to be the
**first** command that reaches the end. The independent checker only
needs the packed word operations in [stream_peel.py](stream_peel.py).

## An exact length law

A stage either always passes an arriving event or passes it only at
a specified old bit. It then sets, clears or preserves that bit,
even on a stop. There is at least one A (pass at 1, set) and one
B (pass at 0, clear). Silence makes no change.

To send a word through a stage, go left to right. If the next command
would fail, issue A at 0 or B at 1. This inserts one silent change,
which lets the requested command through. Apply this construction to
the last stage first, then to each earlier stage. Each layer at most
doubles the length, so on h stages every request of length n admits
an input of length at most n times 2^h. This works from arbitrary
known latch settings.

**Sharp family at fixed port count.** Use r data ports and one
common B. At stage i make one data port the setter A and the others
D (pass at 1, clear). Starting from zero, let L be the number of
data commands through the current interface, including a final
requested data command. Let c be the vector of counts *before*
that last command. The shortest inverse at a stage with setter a
obeys

    c'[a] = L = 1 + sum c,    c'[i] = c[i] for i != a.

In fact each outgoing data command must have an immediately
preceding incoming A, since only A sets this latch. These
predecessors occupy distinct positions before the last data
command. At least the outgoing counts of all other data commands
must enter too. This lower bound still holds with extra B's or
data. The silent insertion algorithm attains every coordinate.
Each change is monotone in its input counts, proving optimality
for any number of layers. No shortest solution needs trailing
commands after the first requested output.

For a single data request start with c all zero and L_0 = 1. For
the worst cascade replace the smallest count by L at every step.
After sorting, that result dominates the outcome of replacing
any other entry, and the sorted update preserves dominance.
Cycling through all r setters in reverse layer order attains it.
Writing L_j = 0 for j < 0 gives

    L_(j+1) = 2 L_j − L_(j−r).

This is exact for the specified family. With r ≥ h it gives 2^h
and proves the general bound sharp if port count can grow. With
r = 1 the cost is h+1. With r = 2 it is the Fibonacci sequence
shifted down by one (1, 2, 4, 7, 12, 20, …). Thus even three
ports suffice for exponential growth. No claim that this wheel
maximizes length over all nine roles at fixed r. The tests compare
all setter schedules through four layers at r up to four and
shortest paths through eleven layers on the wheel.

## Exact inference from a diagnostic trace

Draw a pair of different anchor positions uniformly among 30,
then give the other four ports independent uniform roles among
the nine. A code with several possible anchors has proportional
multiplicity. Draw stages independently. Given a tape and all stop
depths, the arriving word and its pass bits are known at **every**
stage. A candidate stage must reproduce those bits on that word.
This condition factors over stages by forward induction. Even a
tester choosing tapes from its own past answers contributes no
further parameter-dependent likelihood. This uses the diagnostic
trace, not just the final output.

[The sampler](stream_posterior.cpp) retains up to 3^6 assignments
of writes per stage. Given writes, the old bit on each occurrence
is known and a pass or stop intersects one port's allowed tests.
If the remaining counts of tests are n_i > 0, give this assignment
weight

    (product n_i) (sum_{i permits A} 1/n_i) (sum_{j permits B} 1/n_j).

Each term fixes a distinguished pair and leaves the rest free.
The anchor sets are disjoint. Select a write assignment by this
weight, draw its anchors independently by inverse counts and
fill the other tests uniformly. The implementation multiplies
the two sums by six and divides the product by 36 in integers.
It uses the exact counting law and seeded pseudorandom draws.
A test enumerates all 196,830 initial possibilities for one trace.

## Public control screen

[Run](stream_posterior_trial.py) · [per-attempt data](stream-posterior-9273.json).
Exploration on 9266–71 informed the design. 9272 draws 96
independent services and goals per depth 6, 8, …, 16. 9273 gives
16 fresh attempts each. Each attempt can submit up to eight
tapes of length 4h and stops on the first win. This is a **probe**
budget. CPU work differs. The table gives percentages for the
usual without-replacement estimate from the 16 attempts. D* is
the largest tested depth reaching 50% for each k.

| Fixed tester | @1 | @4 | @16 | D* | search seconds |
|---|---:|---:|---:|---|---:|
| Repeat goal | 12.33 | 12.33 | 12.33 | –/–/– | 0.12 |
| Two goal, one random other | 24.50 | 26.28 | 27.78 | 6/6/6 | 0.12 |
| Random, half goal | 28.73 | 34.93 | 40.97 | 6/8/8 | 0.16 |
| Posterior shortest | 61.07 | 73.79 | 81.94 | 12/14/16 | 10.94 |
| Uniform first, then shortest | 61.13 | 73.26 | 80.38 | 12/14/16 | 10.45 |
| Posterior driver | 59.08 | 70.86 | 79.17 | 12/12/14 | 5.98 |
| Driver, keep sending | 62.19 | 73.66 | 80.73 | 12/12/14 | 6.55 |

Shortest runs BFS on a sampled service, truncating to the cap.
Driver prepares the highest blocking latch first, preferring an
anchor whose own highest blocker is shallowest. It repeats on
strictly earlier stages until it can issue a real command. The
usual driver and BFS pad a short answer with uniform commands.
Keep sending instead compiles further random requests from the
predicted end state until the tape is full. The final output of
each probe determines success. All 395,588 submitted tapes replayed
with zero disagreements, including all probes before the winner.
Time covers attempting the panel, excluding compilation, true BFS
and independent replay.

True shortest-path feasibility at depth 16 was 79/96. The gap
to a single posterior attempt remains large. This is fixed code,
with the goal known during questioning. For a teaching test,
withhold the requested port until the last question is over.
No LM, recursion evidence, private data or promotion here.
