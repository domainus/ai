# 19B · The reset erased the advantage

**Negative.** [Protocol](PROFILE_TRIAL.md) fixed at 18419ca ·
[draws, programs and history](profiles-7502.json) ·
[school counts and gates](profile-counts-7502.json) ·
[capacity check](profile_capacity.py). Public 7502 only.

With every training answer given, Self and Static installed the
same final rule. With checked solutions only, the rules diverged.
Static still won 1,202 to 1,191, differing on two of 112 tasks.
When teaching replacements they returned the **same 46 of 72
answers** with identical eligibility and witness hashes. The paths
differed. The new coefficients differed by .01008 in Euclidean
norm. All 112 hit counts matched. This comparison holds the inputs,
answers and new learner fixed. Allowing revised state trajectories
did not buy a measured benefit. Static here learns a final rule
from a fixed collector. Its final rule teaches the new student.
The original teacher is a separate reference.

| Teacher and test | Starts / 1,792 | @1 % | @4 % | @16 % | D* |
|---|---:|---:|---:|---:|---:|
| Initial, Direct | 1,178 | 65.74 | 67.89 | 68.75 | 30 |
| Ceiling Self or Static, Direct | 1,159 | 64.68 | 66.74 | 67.86 | 24 |
| Ceiling all 36 products, Direct | 1,227 | 68.47 | 69.27 | 69.64 | 30 |
| Checked Self, Direct | 1,191 | 66.46 | 67.49 | 68.75 | 27 |
| Checked Static, Direct | 1,202 | 67.08 | 68.83 | 69.64 | 27 |
| Checked random products, Direct | 1,201 | 67.02 | 68.25 | 68.75 | 27 |
| Ceiling Self or Static, Rebuild | 1,167 | 65.12 | 67.64 | 69.64 | 24 |
| Checked Self or Static, Rebuild | 1,184 | 66.07 | 68.04 | 68.75 | 24 |

Direct Checked rose once, from 1,178 to 1,192 at G4, then lost
one at G6. Ceiling promoted only at G4. Three rises were therefore
unattainable. The 36 Qwen draws offered 18 distinct terms before
the reset. No evidence for their superiority.

**A defect in the screen.** Initial hits at the last three rungs
were 118, 115 and 133 of 256. A disconnected crossing at m=30
already attained the maximum D*. Even a perfect method could not
clear the strict Direct rung test on this realization. Retain the
failure. Use a longer ladder and report contiguous coverage as a
secondary check next time. Other criteria failed independently.

## Would rewarding successor quality alone fix this?

After closure, give a selector the results of **every scored
replacement** in its mode. Allow a different teacher on every
task. If hᵢⱼ counts hits for task i and teacher j, the selector can
attain Σᵢ maxⱼ hᵢⱼ by choosing each maximizing teacher. It cannot
exceed this by randomizing over teachers, since every mixture is
bounded by that maximum. The same choice maximizes all measured
pass@k because adding hits never removes a successful subset.

| Rebuild | Static | Best single | Per-task maximum | Tasks helped | D* at maximum |
|---|---:|---:|---:|---:|---:|
| Ceiling | 1,167 | 1,170 | 1,184 | 3 | 24 |
| Checked | 1,184 | 1,194 | 1,201 | 3 | 24 |

Even this hindsight selection adds only 17 starts (0.95 points)
in either mode. Two points require 36. All children agree on
105/112 and 106/112 task counts. The bound applies only to these
recorded outcomes, one child per task. Rewriting how a teacher
builds the child, selecting unscored candidates, picking per start
or running a new history fall outside it. Independent GPT-6.3
Astra review recomputed these results and flagged the rung issue.

The 51.05 s run included 5.89 s inside the seven Qwen calls.
Ceiling and Checked used 37,399 and 37,379 actual selections
including sources and reset, vs 37,384 and 37,346 for Static.
Extra offered 100,352 more selections in cap, but spent only
34,384 more on Direct and 34,832 or 34,160 more on Rebuild.
It added no hits and did not equalize actual work. No false
acceptance, sealed access or promotion. Next measure the change
available if a teacher edits what the successor learns from each
observation, before fitting an editor.
