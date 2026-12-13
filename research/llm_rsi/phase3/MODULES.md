# When can two sets of feedback demand different choices?

Phase III · paired public feasibility check, after Cycle 3A.
The [failed reset](TEACHING.md) left open a specific shortcut. A
learner can reuse one preference when every new task wants the same
thing. We need a comparison where even the best fixed choice has a
measurable cost.

Give two learners identical public code, menus, graphs and random
streams. Vary the measured returns. In setting C the host accepts
the submitted constructor and supplies its own local repair. In R
it accepts the repair and supplies its own constructor. The supplied
stages come from START. Both real solvers attempt the same coloring,
using the same number of scans. Only the support feedback may reveal
the setting to a student. This deliberately controlled intervention
is easier than deployment where both stages change. Even one bit can
identify the correct slot.

## A finite upper bound on the benefit of conditioning

Write C(j) and R(j) for the realized hit counts of option j on
paired panels of the same size. For each menu define

    common   = max_j [C(j) + R(j)]
    separate = max_j C(j) + max_j R(j).

Every policy forced to take the same action in both settings earns
at most common, even with hindsight. This holds in expectation for
identical action distributions since a weighted average cannot exceed
its largest term. A realized bound requires shared random draws or a
deterministic policy. With different choices even an informed policy
cannot exceed separate. Add across menus and divide by total starts
in both settings. A policy can use feedback and still miss common.

If each option changes only one stage and a no-op is available,
write the two optimal gains over the no-op as u and v. Separate
adds u+v to the no-op total. Common adds max(u,v), since at most
one setting can benefit from a patch. The available difference is
exactly min(u,v). This calculation concerns an empirical decision
on one menu. It gives no out-of-sample guarantee.

## Does this leave room?

Use only the first three **practice** blocks of [5601](lessons-5601.json).
No new model calls. Measure each offer on a new panel of 36 unshifted
public graphs per menu, 18 menus and one paired start. These are two
different menus, not a causal estimate of the effect of splitting.

| Menu | No-op / first | Common | Separate | Difference per 1,296 |
|---|---:|---:|---:|---:|
| [Original seven programs](module-room.json) | 351 | 425 | 459 | 2.62 points |
| [Greedy plus six offers per slot](patch-room.json) | 233 | 358 | 420 | 4.78 points |

The second menu starts from neutral ordering, least-conflict coloring
and plain gain repair. Split each complete Qwen donor into two offers.
The C host changes from 225 to at most 313 of 648 and R from 8 to
at most 107. Original and split menus used 8,388 and 9,072 physical
starts (9,072 and 16,848 logical). Wall times were 18.7 and 20.7 s.
We reused identical programs only inside a common panel. See
[modules.py](modules.py). The two ceilings use the very outcomes they
optimize, including noise. A fixed learner that infers the slot and
reuses its usual ranking remains essential as a control.
