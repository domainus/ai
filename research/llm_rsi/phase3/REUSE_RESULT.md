# 28B · No policy choosing the third trial could pass this test

**Public negative.** The program did choose trials for revising
its own coefficients. The resulting procedure had too little
control over the changes accepted. With the registered gradients,
starting point, data orders and Qwen basis, even choosing the
third trial with knowledge of all final outcomes could never lift
the measured frontier beyond width 12. This is a statement about
these finite records only.

[Design](REUSE.md) · [fit](reuse.py) c38a7fd · [fit record](reuse-8402.json)
and [transfer](reuse_clients.py) c03c76a · [new tasks](reuse-8405.json)
and [enumeration](reuse_paths.py) bb26e64 · [tests](../../../tests/test_rsi_phase3_reuse.py)

## Why the outer controller failed

Let $W_g$ be the complete set of distinct learner coefficient
arrays immediately before outer step $g$. Start from the zero
array. For each $w$ and admissible third probe $k$, the next
array $F_g(w,k)$ is deterministic given the public batches.
Therefore

$$W_{g+1}=\{F_g(w,k): w\in W_g,\ k\in\{.25,.5,1.5,2,3\}\}.$$

The set contains every successor by construction, and every
state has a witness prefix by induction. Past actions and
observations could affect the policy's next choice but cannot
affect $F_g$ conditional on $w,k$. This is why merging identical
array bytes is safe. The claim would fail for a learner with extra
optimizer memory unless that memory were also part of the state.
The count weighted by path multiplicity is $5^6=15,625$ per
order and regime. Compare the numbers of distinct final states
and the separate endpoint maxima, allowing the best path to
differ by data order and metric.

| Grading | Final states by order | @1 upper % | @4 upper % | @16 upper % | D* upper |
|---|---|---:|---:|---:|---:|
| Strong | 1, 5, 7 | 38.655 | 53.521 | 64.683 | 12 |
| Blind | 30, 15, 19 | 38.956 | 53.924 | 65.303 | 12 |
| Starting program | — | 38.867 | 53.687 | 65.030 | 12 |

A second independent gpt-6.3-astra reviewer grouped histories
by accepted multipliers, reproduced the terminal counts and
found maxima of 24,937 and 25,131 starts out of 64,512. Across
every terminal policy width 12 had at least 1,831 hits and all
later widths had at most 1,504 against the 1,536 needed.
The pass@1 bound is for the average. Blind 8402 alone can
reach 8,413 out of 21,504 (39.12%).

Freely picking the third trial separately for each
of the 192 test worlds by its realized pass@1 gives 41.05 / 55.90 /
66.67 and D* 16. Even that extreme privilege barely clears the
two-point margin over Start. Picking by true matrix alignment
instead gives 39.21 / 54.29 / 65.70 and D* 12. Both use forbidden
information as post hoc ceilings or sensitivity checks. Neither
belongs to the fitted controller family.

## Where did self-application matter?

Replace only the third-trial decision for updating the planner
by its initial decision. Of 36 matched revisions just two
accepted a different update. Both were on order 8404.

* Strong revision 6 tried and took 1.5 instead of taking 1.
  Eight of 192 resulting solver updates changed. Mean alignment
  rose .000294, yet valid starts fell by 22 of 21,504.
* Blind revision 5 tried 1.5 but took 4. The replacement tried
  and took 2. Sixteen solver updates changed. Mean alignment
  rose .000289 and valid starts rose by 42. The live procedure
  lost its advantage at the next revision.

An independent gpt-6.3-astra critic found a sharper post hoc
counterexample. Let $u,v$ denote the two observed mean gains
for 1 and 4 over the incumbent at the upper step. Probe 1.5
if $u>0$ and either $v>u$ or $-10u<v<-4u$, otherwise 2.
The [independent reconstruction](reuse_ceiling.py) reproduces
all 36 Live coefficient states using the fixed teacher.
It reads no age or order. This witness was found after fitting.
Its generalization has not been tested.

## What transferred?

Each arm faced the same 192 worlds (four fresh trajectories,
six ages, eight worlds each), seven widths and 16 starts per
width. The three orders share both the 384 training worlds
and the transfer sample. The following are order means. D*
is 12 for each listed controller. The public transfer record
contains every realized action and per-world validity count.

| Controller | Alignment | @1 % | @4 % | @16 % |
|---|---:|---:|---:|---:|
| Recorded solver step | .82037 | 32.57 | 45.93 | 57.14 |
| Fixed trials 1,2,4 (start) | .86313 | 38.87 | 53.69 | 65.03 |
| Strong Live | .86220 | 38.00 | 52.67 | 63.76 |
| Strong fixed outer teacher | .86210 | 38.03 | 52.72 | 63.81 |
| Strong flat ridge | .86447 | 37.92 | 52.57 | 63.39 |
| Strong raw features | .86369 | 38.44 | 53.16 | 64.48 |
| Blind Live | .86683 | 38.65 | 53.50 | 64.76 |
| Blind fixed outer teacher | .86827 | 38.79 | 53.73 | 65.03 |
| Blind other-order teacher | .86797 | 38.90 | 53.80 | 65.18 |
| Blind flat ridge | .86523 | 38.16 | 52.83 | 63.99 |
| Blind raw features | .86521 | 38.68 | 53.53 | 64.66 |

The constraint checker accepted only legal witnesses. Some
differ from the planted solution (113 of 8,358 starting hits).
The observed certificate versus true validity gap was zero.
The scout utility, learned matrix and @1 are different quantities.
Both Live curves failed the alignment and downstream screens.
There is no measured advantage for the model-authored products.

## Budgets

One shared Qwen3-4B draw of six programs, 448 padded prompt
positions each and 11 output tokens each, no weight updates to
the LLM. Fit with frozen 28A data took 8.79 s. Transfer took
93.94 s including precomputing all eight columns, grades, a
single-precision polar retry, and fresh deployment. Each
sequential arm/order logically charges 192 × 8 fit evaluations
and 192 × 4 × 4 assessment evaluations, 4,608 total. Physical
lookup tables reuse identical deterministic evaluations. Three
columns are common to all four choices on an assessment world,
so at most 192 × (8 + 7) = 2,880 distinct evaluations are
needed. Ridge uses 384 × 8 = 3,072. The plan's “more expensive”
for ridge holds for distinct solver evaluations only, and
reverses under logical charging. No cost win claimed.
No private access or confirmatory run.
