# 33A · One useful self-update followed by a plateau

[Plan and code at 9ec69238](HYPER.md) · [fit locked at dc770d01](hyper-fit-8903.json)
· [all solver resets](hyper-reset-8904.json) · [additional static
challenge](hyper_challenge.py) and [result](hyper-challenge-8903.json).

**Both gates failed.** At G3 the Blind optimizer wrote a better revision
of itself than either older version did on the same evidence. At G4,
G5 and G6 all three kept the incumbent. A fixed hand rule, selected
before this run, beat every learned endpoint. All results are public.

### What actually transferred

On 48 new populations and 5,376 starts, Blind Live reached 2,612 →
3,122 → 3,269 → 3,431 → 3,431 → 3,431 → 3,431 legal starts. Strong
reached 2,612 → 2,999 → 3,751 then never changed. No invalid acceptance.
All source locations, magnitudes and solvers were new. The population
size doubled and clients used 24 sites and widths 16 through 64.

| Which rule made the third Blind edit? | Hits | @1 | @4 | @16 | D* |
|---|---:|---:|---:|---:|---:|
| G0 | 3,286 | 61.12% | 67.26% | 71.73% | 56 |
| G1 | 3,364 | 62.57% | 68.32% | 72.62% | 56 |
| Current G2 | 3,431 | 63.82% | 69.90% | 75.00% | 56 |

The incumbent, gradients, metric, offered columns, training examples
and opportunity to choose length were identical in this intervention.
Changing the direction operator mattered once. The optimizer never
produced a second such gain. All Strong late interventions tied.

| G6 or fixed alternative | @1 | @4 | @16 | D* |
|---|---:|---:|---:|---:|
| G0 | 48.59% | 56.57% | 63.10% | 32 |
| G0 twice the branch cap | 51.23% | 59.39% | 65.48% | 32 |
| Strong Live | 69.77% | 74.59% | 78.87% | 56 |
| Strong full metric | 75.32% | 79.70% | 83.33% | 64 |
| Blind Live | 63.82% | 69.90% | 75.00% | 56 |
| Blind fixed teacher | 62.33% | 68.00% | 73.81% | 56 |
| Blind Adam direction | 73.12% | 77.81% | 80.65% | 64 |
| Blind full metric | 76.99% | 81.45% | 84.52% | 64 |
| Blind full metric with all columns from the start | 78.05% | 82.34% | 85.42% | 64 |
| Fixed YB6 at 1.5 | 80.75% | 84.40% | 86.90% | 64 |
| Given the true ratings | 100% | 100% | 100% | 64 |

Blind Live beat the fixed teacher on 24 populations, lost on 17 and tied
on seven. The difference in @1 was +1.49 points. A descriptive paired
95% percentile range was [−.07, 3.24] points. Against YB6 the counts
were 7, 33 and 8, range [−23.34, −10.84]. For each contrast use NumPy
default_rng(8905), sample 48 whole populations with replacement 20,000
times and average the paired differences, keeping all widths and starts
together. This conditions on **one** fit and cannot measure repeatability
of training.

### Why progress stopped

1. Qwen chose t=.5 in all 24 terms, eight distinct triples. No term
   used t=3, which suppresses small gradients much more aggressively.
   The best single emitted term in Blind scored 67.76% @1.
2. The [step audit](hyper-challenge-8903.json) replayed public objectives
   without changing decisions. All 24 late proposals, including swaps,
   had a positive directional derivative and improved practice at
   .03125 or .0625. In seven of eight Live cases even the smallest
   offered nonzero step (.125) reduced practice score. Shorter steps
   could move. This does not establish transfer of those moves.
3. The independent gpt-6.3-astra reviewer suggested two post-fit controls.
   Regressing the Strong targets divided by .65 minus one on the stacked
   final feature matrices gave 4,275 hits. Taking the best of all 63
   distinct instructions at 12 scales on the practice archive picked
   YB6 for **both** teachers. Strong chose 1.5 (4,341 hits, identical
   to the original hand rival). Blind chose 1.25 (4,371 hits, 81.31%
   @1, 85.89% @4, 89.29% @16). This larger search is an analyst's
   challenge, excluded from the original screen. G0, long and true
   rating checks matched the original reset exactly.

The reviewer pointed out that a recorded schedule of Live teachers
would reproduce the trajectory. A prospective transplant from another
fit is needed to establish that *matching this learner* matters.
G6 swaps were scored separately from endpoint rivals in the code.
Including them leaves both failures and all margins unchanged.
The implemented tangent assumes a norm above 1e-15. Below that floor
the derivative of the floored normalization is just J divided by the
floor. Do not use this implementation as a derivative at zero. The
exercise and practice checks here produced finite scores.

### Cost and next decision

391/720 support and 304/576 check exercises supplied legal training
examples. Fresh supports yielded 383/768. Each main path had six
logical Qwen draws, 3,072 input and 78 emitted tokens, 72 populations,
a common gradient evaluation schedule and equal branch caps. Only six
physical draws were needed in total. Total fit took 19.78 s and reset
134.48 s. Post-fit challenges took 40.78 s. Computation varies with
successful witnesses, inverse costs and retrospective data access.
Fourteen focused tests passed. A separate recount reconstructed every
pass rate from per-population successes. Run the post-fit checks as
`python -m research.llm_rsi.phase3.hyper_challenge` in a copy without
their output.

The optimizer transferred despite new source identities. Its small
instruction space still admits direct search. The next test needs to
measure what *future* improvements the procedure can actually create.
No private task was generated or scored.
