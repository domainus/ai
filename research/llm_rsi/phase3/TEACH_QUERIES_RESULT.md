# 16B · different questions, same final solver

[Public protocol](TEACH_QUERIES.md) at `847876b`, [run 7202](query-trial-7202.json),
70.61 s. One Qwen3-4B trajectory per arm, paired by proposal.
All forecasts failed in both regimes. We have evidence that a change
in the acting rule affected the next revision. We have no evidence of
a better method for teaching new teachers.

## Main result

Every row counts issued starts out of 13,824. There are 12 independent
transfer schools with 12 platforms each, six graphs per platform,
16 restarts per graph. Schools share the trained ancestors. A Single
solver is a new teacher after one lesson. Double is a fresh solver
taught by that teacher after we discard the ancestor.

| Feedback and reset | Self from G0 through G6 | Static6 | First6 | Donor6 | Flat6 |
|---|---|---:|---:|---:|---:|
| Full Single | 7727 7727 7817 7586 7584 7584 7657 | 7584 | 7584 | 7657 | 7817 |
| Full Double | 6995 6995 6918 6995 7064 7064 7064 | 7064 | 7064 | 7064 | 6918 |
| Four Single | 7362 8050 7976 7976 7976 7976 7976 | 7976 | 7976 | 7976 | 8050 |
| Four Double | 7699 7397 7162 7162 7162 7162 7162 | 7162 | 7162 | 7162 | 7397 |

Self6, Static6, First6 and Donor6 produced **identical Double programs
at all twelve schools** within each regime. Median alone issued 7,503
and Bisect 4,700. Every Self6 D* was four. Valid counts include
uncertified plans. Nominal FP counts plans meeting the guessed deadline
that failed the check with the actual durations. There were no nominal
false negatives and no false issuances in these rows.

| Double Self6 | Profiles identified /144 | Issued pass@1 / 4 / 16 (%) | Valid | Nominal FP | Valid withheld |
|---|---:|---:|---:|---:|---:|
| Full | 93 | 51.10 / 59.70 / 63.54 | 8973 | 2011 | 1909 |
| Four | 94 | 51.81 / 60.45 / 64.35 | 8956 | 2014 | 1794 |
| Median | 99 | 54.28 / 63.41 / 67.59 | 9200 | 1762 | 1697 |

On the six practice lessons, compare Self with Static from identical
starts, menus and lab functions. In Full 18 of 36 ordered questions
changed, but only seven acquisitions differed after dropping order.
The first five winners agreed. In the sixth, Self chose candidate one
and Static kept the parent. Deployed directly they issued 7,842 and
7,563. Only one school differed after the first reset, none after two.
In Four, 17 positions changed, just one acquisition changed and all
six winners agreed. Both direct deployments issued 7,305. The six
questions are adaptive within a lesson even with a fixed actor.

## Two post-hoc interventions on the same retired pilot

1. **Force each possible intermediate teacher.** Each new lesson
   returns one of seven fixed vectors. Even an unrestricted ancestor
   can send at most log₂ 7 bits through the first choice per school.
   [Replay](handoff.py) every such teacher on the **same** second
   lesson. [The map](handoff-7202.json) reproduces all 8,928 logged
   comparisons of posterior size, transcript hash and outcome matrix
   across arms and snapshots, counting repeated uses. In five schools
   per regime all seven teachers pick the same solver. With hindsight,
   sum the best issued count per school over reachable solver indices.
   This gives at most **7,439 Full, 7,837 Four**. Bypassing the lesson
   and using all seven final candidates gives 9,220. These are ceilings
   for these exact offers, keys and starts only. The Full ceiling is
   below Median. A more clever ancestor alone cannot solve this.
2. **Change only the last calibration question.** The expected guessing
   reward summed over a uniform catalog counts occupied leaves.
   Issuing a schedule on ≥5 blocks requires a leaf of size one.
   [Replay](terminal.py) the original 28 questions, preserve question
   29 if it maximizes singleton leaves, otherwise choose the first such
   maximum. Use identical graph and dispatcher keys. [Changes](terminal-7202.json)
   occurred on 33 Median, 31 Full Double Self6 and 26 Four Double Self6
   platforms. They identified 6, 5 and 7 additional profiles respectively.
   Issued counts grew to 7,963, 7,436 and 7,676. Raw valid counts became
   **9,054, 8,793 and 8,980**. Certification and raw accuracy can move
   in opposite directions. D* stayed four. No training or promotion
   used this information.

### Why the last test matters

Given m ≥ 3 possibilities, a nonconstant test can isolate at most
one. A cumulative mass of 1 or m−1 achieves this. For m=2 every
informative test identifies both. For m=1 no question is necessary.
So [the edit](singleton.py) only replaces tests with **zero** singleton
replies. On ≥5 blocks an original plan in such a case could never
be issued. This weak dominance does not apply to raw success.

An independent GPT-6.3-Astra reviewer of the public source at
`847876b` supplied this counterexample. Fix ranks 12 down to 4 by
asking each corresponding kernel about cutoffs j−3, j−2, j−1 and
observing negatives. Then observe d₁ ≤ 2. After 28 informative tests
the four feasible triples are 123, 132, 213, 231. The balanced 2+2
and imbalanced 1+3 splits both earn two leaves. Only the latter can
identify a profile. In either row admitting a 1+3 cut, the alternative
2+2 scores at least 6 more for balance and loses at most 4.5 elsewhere
under the legal coefficients. Every original policy misses the edit.
[Tests](../../../tests/test_rsi_phase3_singleton.py) check that margin.
The reviewer also flagged the seven-choice limit and the need to
compare against a separately optimized static teacher. They reviewed
the code, not these results. No private access.

### Reproduction

Use `python -B -m research.llm_rsi.phase3.handoff` and
`python -B -m research.llm_rsi.phase3.terminal` to regenerate each
post-hoc JSON on stdout. Original schedules and statistics use
[query_trial.py](query_trial.py) at the protocol commit. Cache reuse
is only for equal inputs. Logical accounting is per arm. The donor
trajectory is additional. These counts give no wall-time advantage.
