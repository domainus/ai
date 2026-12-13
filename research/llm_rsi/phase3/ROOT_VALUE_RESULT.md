# 14C · useful structure survived a change of host

[Plan](ROOT_VALUE.md) at d1c5739 · [public counts](root-value-7003.json)
· 919,296 search starts across all roots in 9.45 s. No new LLM run.
The 48 structures are the independent units. Multiple versions and
shuffles within a structure must stay together for inference.

| Policy or ceiling | pass@1 | pass@4 | pass@16 | D* |
|---|---:|---:|---:|---:|
| W (14A raw wins) | 48.68% | 80.73% | 97.08% | 7 |
| Simple | 48.94% | 82.18% | 98.06% | 7 |
| Extra (best control at each k) | 50.79% | 83.59% | 98.38% | 7 |
| Shared-root hindsight | 58.52% | 90.16% | 99.86% | 11 |
| Per-version hindsight | 60.23% | 92.09% | 100% | — |
| Rehearse on next version, post hoc | 56.55% | 88.22% | 99.36% | 9 |

**Both forecasts missed.** Requiring a single decision on all
versions cost 946 of 55,296 starts (1.71 points). The shared ceiling
exceeds the controls by 7.73 and 6.56 points respectively at one
and four attempts. At q=11, 4,673 hits out of 9,216 are attainable
by focusing on that rung. This clears half by 65. The separate
maxima use answers and need not describe one solver. The difference
between ceilings includes sensitivity to shuffle noise.

[Follow-up](rehearsal_value.py). Choose the root with most hits
on the *next* independent version, wrap after version 12, and apply
it unchanged to the held-out version. No images cross versions.
This yielded 56.55%. Using two, five and eleven neighboring versions
gave 57.50%, 57.97% and 58.11%. These are descriptive, overlapping
cross-fit estimates. A full rehearsal uses 96 starts per root,
well beyond a fair deployment cost here. Its purpose is to show
that there is information about useful decisions in other versions.
A practical teacher must extract it more cheaply. No private access.

## Independent review and 14B correction

The GPT-6.3-Astra reviewer checked the finite maximization and
scope at d1c5739 before seeing 7003 counts. The reviewer also
reproduced all 114 pass records in 14B and found that re-running
`transmit.analyze` on sorted JSON used dictionary order instead
of the saved row order. The original in-memory computation used
the correct order. The reader now requires that order. All eight
summaries reproduce unchanged. First's small Both advantage was
at pass@1 only. Self won Both pass@4 in each regime. Ten focused
tests passed including the saved-file replay. The First comparison
measures the effect of changing the actor and all its later effects.
Later slates need not agree once the two paths diverge.
