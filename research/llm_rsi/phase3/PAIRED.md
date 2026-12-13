# A learned verifier used feedback. A fixed rule used it at least as well here.

Phase III · Cycle 3B · one public run · **failed**.
[Design](TRANSFER.md) · [data](transfer-5701.json) ·
[paired bound](MODULES.md) · [additional controls](SWAP.md).

A Qwen3-4B call supplied six new constructor and six repair edits
per menu. In one environment only constructor edits took effect.
In the other only repair edits worked. Both received the same
public graphs and restarts. A test rule had to decide from six
scout outcomes per action. Its eighteen possible instructions
summarized differences to the no-op. The system could rewrite three
weights at each visit. It adopted five changes in six visits.

## New menus, independent shifted problems

Each pair of entries under Hits is for constructor and repair.
The totals are out of 20,736, from 18 paired menus × 36 graphs ×
16 starts × two settings. D* was 64 for every rule except the
no-op, which scored zero rungs.

| Promotion rule | Hits | Total | pass@1 / 4 / 16 (%) |
|---|---:|---:|---:|
| No-op | 3,948 + 184 | 4,132 | 19.93 / 37.53 / 53.70 |
| G0, count solved | 3,926 + 954 | 4,880 | 23.53 / 45.29 / 64.74 |
| G1 | 3,913 + 1,062 | 4,975 | 23.99 / 46.67 / 68.13 |
| G2 | 3,958 + 1,121 | 5,079 | 24.49 / 47.86 / 69.14 |
| G3 | 3,934 + 1,132 | 5,066 | 24.43 / 47.19 / 68.21 |
| G4 | 3,948 + 1,205 | 5,153 | 24.85 / 48.66 / 70.14 |
| G5 and G6 | 3,969 + 1,207 | 5,176 | 24.96 / 48.62 / 69.68 |
| Fresh search | 3,969 + 1,186 | 5,155 | 24.86 / 48.73 / 70.83 |
| Infer stage then use fixed code fit | 4,004 + 924 | 4,928 | 23.77 / 46.01 / 65.05 |
| Fixed hits then fewest clashes | 3,928 + 1,301 | **5,229** | **25.22 / 49.14 / 71.14** |

G6 gained 201 over G1. Of 21 changed choices, twelve improved and
eight declined. Replacing seven no-ops contributed 89 hits. The
other fourteen changes added 112. Four rising steps and the pass@4
gain over G0 survived. The remaining two-point margins failed.
G6 lost on all five repair choices where it differed from the fixed
tie-breaker. One accounted for 66 of the net 53 lost hits across
both settings. No claim that the fixed rule wins in expectation.

Even the best **common** action for each pair in hindsight reached
5,455. Separate winners could reach 5,693. Selecting retrospectively
on each rung separately gives at most 41.50% for any size above
64. These offers leave no room for an improved D* over the fixed rule.

## What relied on the evidence?

* The feedback swap yields exactly 4,132 for every rule, a structural
  consequence of inactive edits. The apparent interaction equals
  the ordinary gain. It gives no independent evidence of learning.
* A privileged stage label and a fixed ridge fit on practice code
  gave 4,957. It knew only the slot and the proposed code at test.
* With the correct slot preserved, reassigning the six active
  reports in all 720 ways gave an identity advantage of 2.84 points
  for G1, 3.70 for G6 and **3.99 for the fixed rule**. G6 earned
  794 more repair hits and 26.93 fewer constructor hits than its
  permutation mean. This control preserves each rule's no-op
  decisions. Different rules may abstain on different cases.
* G6's chosen scout hit rate exceeded its shifted rate by 6.52
  points, compared with 12.28 for fixed. These gaps include selection
  and distribution shift. The JSON field `gap=0` refers only to
  certificate disagreement. [The runner](loop.py) aborts on any
  such disagreement. It does not store individual witnesses.

## Scope and replay

[Replay](transfer.py) rebuilds the 65-entry contests and choices
from stored evidence. [slot.py](slot.py) supplies the extra analysis.
Run `python -B -m pytest -q tests/test_rsi_phase3_transfer.py`.
A GPT-6.3-astra reviewer independently reproduced the key choices,
totals, bounds, permutations and digest links, without rerunning
Qwen or graph search. The swap analysis was added during scoring,
outside the launch hash. Comparisons with the fixed permutation
advantage and per-stage breakdown are post hoc.

324 model samples, 158,760 positions. Practice, reset and monitor used
39,312 / 2,808 / 269,568 logical starts and 21,168 / 1,512 / 145,152
physical starts after exact within-menu reuse. Total wall time was
325.5 s. The rules share evidence. The loop that searches for a
new rule is still fixed. Next test whether a learned procedure can
also choose **which changes to itself to try**. No private access.
