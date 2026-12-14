# 43C · What did the first pass miss?

[Prediction and argument](CARRYWORD.md) · [public traces](carryword-9204.json)
· [fixed builders](carryword-build-9206.json).

For the constructed chains the native reducer gives the predicted
signs. A separate Python prefix-switch test checks both paths on
small random programs. The other tests cover
all subsets through nine distinct switches and all sequences of up
to five primitive tiles, including repetitions. On the 16 longer
examples per sign, the starter used 1,184 and 1,152 gates. The four
primitive rules reversed the totals. Full lookup beat both, with
1,007 and 1,009. Thus even the negative example can be bypassed.

## Ordinary circuits · 9204

Each of six alphabets got two panels of 96 independent programs.
A short rule in this section can apply at *any* translation. One
visibility question is per program, the other pools an entire panel.

| Program distribution | F firings invisible on the same input | Full savings | Savings still missing after the first panel profile |
|---|---:|---:|---:|
| Uniform, 13 wires | 12,339 / 21,860 (56.4%) | 10,173 | 1,067 (10.5%) |
| Walk, 19 wires | 33,427 / 51,863 (64.5%) | 20,231 | 1,566 (7.7%) |

Both forecasts held. The first wave installed 5,778 and 11,946
optional rules summed over the six independent panels. Another
program could expose a needed rule, and another path could shorten
the same word. We reached exactly the full output in 5–10 waves.
A single pass recording full-trace firings also sufficed. All final
matrices agreed. Full lookup still **lengthened** 9 uniform programs
and 1 walk relative to the starter.

The F-path assigned the hidden firings 6,520 and 15,391 gates of
net credit. On the S-path, length-preserving opportunities received
3,836 and 14,276 gates. These partition the same savings in *two
different ways*. Adding those credits together double counts effects.
The small residual from the panel test shows why one cannot read
the charges as damage caused by removing a set.

## Fixed search under the cap · 9205–06

For each of ac, ad and abd, 16 independent builds get the same inputs
across methods. Each uses all valid four-wire minimal obstructions
as options above the starter. The 96 slots are extra rules, with
constant-time indexed trie traversal per inspected suffix digit.
Unlimited lookup is an upper reference for storage only. One build
draws six disjoint batches, each with 96 seven-wire and 192 nine-wire
circuits. Static pools all six. Adaptive takes 16 rules after each
batch. All use the same random tie order per build.

* Short takes the shortest patterns. Count uses opportunities in
  starter profiles. Table scores 4 log(1+count) minus half the
  pattern length, as in 43B. Freq and Fit use those same two scores
  on actual firings in the unrestricted compiler.
* Single uses exact isolated whole-program savings. Forward and
  Backward use the S and F credit paths, respectively. A negative
  charge remains negative. All methods fill 96 slots.
* The adaptive cases recompute the small bank and remaining options.
  The comparison changes batch size and commitment timing as well as
  supplying feedback. It tests fixed building strategies. It cannot
  identify the benefit of evolving the strategies.

A pass requires at least 6% fewer gates than the starter on a
program. Each attempt builds a whole compiler from new practice
programs. All tasks share those builds. D* is the largest integer
percentage saved at 50% coverage for k=1,4,16. Gap is practice-width
pass@1 on separate inputs minus shifted pass@1, in points. Savings
use the ratio of summed lengths. The other rates weight programs
equally. Times are mean elapsed build milliseconds under seven-way
parallel work, excluding shared table enumeration, data generation
and grading. The timing includes library initialization on first use.

| Method | Saved % | @1 % | @4 % | @16 % | D* | Gap | ms |
|---|---:|---:|---:|---:|---|---:|---:|
| short | 5.25 | 36.61 | 51.22 | 62.85 | 4/6/7 | 0.59 | 6 |
| count | 6.00 | 44.52 | 57.54 | 67.01 | 5/6/7 | 1.07 | 133 |
| table | 6.01 | 44.64 | 56.87 | 65.97 | 5/6/7 | 0.95 | 134 |
| freq | 5.97 | 44.09 | 52.59 | 59.20 | 5/6/6 | 3.20 | 202 |
| fit | 5.98 | 44.01 | 52.27 | 59.03 | 5/6/6 | 3.15 | 150 |
| single | 5.85 | 43.22 | 60.67 | 70.66 | 5/7/8 | 0.94 | 1621 |
| forward | 5.44 | 39.00 | 61.70 | 74.83 | 4/7/8 | -0.30 | 3855 |
| backward | 6.07 | 43.99 | 61.71 | 71.35 | 5/7/8 | 3.06 | 3604 |
| adaptive_count | 6.04 | 44.48 | 62.24 | 73.61 | 5/7/8 | 1.64 | 229 |
| adaptive | 6.10 | 44.63 | 60.62 | 71.18 | 5/7/8 | 2.14 | 210 |
| adaptive_single | 5.95 | 43.78 | 65.29 | 77.60 | 5/7/9 | 0.16 | 1715 |
| adaptive_forward | 5.08 | 35.59 | 58.42 | 73.26 | 4/6/8 | 0.24 | 3448 |
| full | 15.51 | 89.93 | 89.93 | 89.93 | 14/14/14 | -10.42 | — |

Table beat Adaptive by one pass out of 9,216 paired attempts.
Adaptive saved slightly more total gates. Adaptive Single scored
best with retries. Its @1 was lower than Table on ac and ad, higher
on abd. Retrying a more variable builder can cover different cases
without improving the typical build. None strictly improved the
one-build frontier beyond 5%. Full lookup used 4,884–12,853 extra
rules and reached 14%.

Profile methods read 1,728 programs. Single replayed 31,049 whole
programs per build on average, Adaptive Single 26,704. We computed
both credit paths even when keeping one. Each static credit build
made 6,912 whole scans plus 117,126 suffix continuations on average,
with 47.8 million rewrites in the reference and suffix computations.
Adaptive Forward used 99,045 continuations. The expensive search
methods did **not** have matched execution cost with simple profiles.
Short used no profiles.

All 167,616 graded outputs passed the symbolic checker. We also
recreated the 576 small tables from stored indices, checked their
lengths against the compressed records and recomputed the retry
fractions directly. Reproduce with the two modules
`research.llm_rsi.phase3.carryword_trial` and
`research.llm_rsi.phase3.carryword_build` in a fresh output location.

**Decision.** Credit conserves savings and isolates long dependencies.
It is a poor ranking signal by itself. On ad, Adaptive Forward
reached 22.1% at one build against Table's 34.4%. A teacher could
measure a real advantage under the full continuation and omit the
supporting rules when installing a small subset. This is a candidate
explanation. No single causal mechanism was identified. Test it by
retaining dependencies and comparing with fixed direct search under
the same slot cap. No claim of recursive improvement or sealed test.

## Review correction · credit depends on the available partners

A Gemini 4 Neon review of 97a1d22a challenged my conclusion about
ranking. The original Backward method priced actions with thousands
of partners available, even though the deployed compiler could keep
only 96. I repeated the comparison with a 192-rule shortlist. I also
added the missing adaptive direction and a fixed method that reuses
all practice programs. This is a **post hoc** test on the same public
tasks. The original records and tie order are unchanged. The profile
control regenerated exactly the 48 earlier Table banks and every
reported output length.

| Method | Saved % | @1 % | @4 % | @16 % | D* at 1/4/16 | Gap pp | ms |
|---|---:|---:|---:|---:|---|---:|---:|
| Table again | 6.01 | 44.64 | 56.87 | 65.97 | 5/6/7 | +0.95 | 91 |
| 192, full-path credit | 6.23 | 46.09 | 63.05 | 71.70 | 5/7/8 | +2.02 | 577 |
| 192, firing count | 6.12 | 44.53 | 53.47 | 59.90 | 5/6/7 | +3.15 | 557 |
| Prune by firing count | 6.14 | 44.67 | 53.79 | 60.07 | 5/6/7 | +2.48 | 320 |
| Adaptive Backward | 5.82 | 41.89 | 63.19 | 74.83 | 5/7/8 | +1.55 | 1,007 |
| Reuse all profiles | 6.27 | 46.58 | 58.47 | 66.67 | 5/6/7 | +1.64 | 619 |

Both 192 methods make the same Table shortlist, run the full-path
credit calculation against it, then rank by net charge or firings.
A pure firing control could skip continuations. Prune starts with
384 Table choices and retains 224, 144 then 96 on firing count.
Adaptive Backward adds 16 by full-path credit at each of six
disjoint batches. Reuse adds 16 by Table score each time with all
1,728 inputs. The small shortlist makes the F-path closer to
deployment. It improves @1 by 2.11 points over unrestricted Backward
and 1.56 over its paired firing control. I retract the broad
dismissal of credit. Its value depends on the reference bank.
The simpler reuse method still leads these arms at @1 and in total
savings. Retry rates allow a different compiler to win for each
program and can reward variability across builds.

[Single direction](rewrite_credit.py) now skips all S-path
continuations on request. The 192 method used 5,184 whole scans,
16,891 continuations and 7.21 million replay and reference rewrites
on average. Reuse needed 10,368 whole scans and no continuations.
Timings include first-use costs and exclude shared setup as above.
All 82,944 additional outputs passed. [Source](shrink_credit.py) ·
[lengths and work](carryword-short-9206.json).

Even agreement in sign can mislead. The review supplied six words
on rules 0 and 1 from 43C. Take three rewarding chains 01, two
rewarding chains 10 and one costly singleton 0. Rule 0 gets +4 and
+2 credit on the two paths but raises the gate count from 76 to
78 alone. Both together use 68. The [regression test](../../../tests/test_rsi_phase3_shrink_credit.py)
also checks the one-direction implementation against the original
on both signs. Visibility by opportunities equals the optional
full choice at that decision only when no higher-priority suffix has
already won. For example a shorter optional cancellation of 00 can
preempt a 0000 rule across decisions. The comparisons above use
minimal patterns. The unbounded chain needs wider joint patterns
once it has more than four distinct switches.
