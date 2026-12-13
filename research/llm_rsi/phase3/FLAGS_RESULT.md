# 29D · Little room left for a planner using only success flags

[Conditional proof and forecast](FLAGS.md) 22b5a92 · [code](flags.py)
· [all reductions](flags-8522.json) · [tests](../../../tests/test_rsi_phase3_flags.py)

**Public screen passed.** Conditioning on successes strengthened
both controls. Switching sign after each success gained .14790
over one sign and .04430 over the fixed scalar. It gained just
.01134 over count adjustment with a fixed 16/16 schedule. The
paired standard error of that last difference was .00639,
computed as the sample deviation over 512 independent groups
divided by the square root of 512. That comparison was descriptive.

| Policy | Predicted | Measured | Hits (+/−) |
|---|---:|---:|---:|
| One sign and count | .47803 | .47251 | 3009 / 0 |
| Equal attempts, fixed scalar | — | .57611 | 1522 / 1476 |
| Equal attempts and count | .61321 | .60907 | 1522 / 1476 |
| Switch on success and count | .63003 | .62040 | 1610 / 1351 |

32 opportunities per group. Both potential sign banks cost
1,878,116 branches combined. Only one sign per step reached
each policy. Runtime 12.55 s. The student fit uses only previous
calibration groups. Switching gave the highest reduction while
receiving the fewest hits.

An independent gpt-6.3-astra critic reproduced all three
predictions and the .6323135265 relaxed ceiling. **Condition
also on the fixed axes throughout the proof.** Marginally the
records share axes. The conditional moments and resulting bound
are identical for every such frame. In the model, even perfect
dose adaptation to the flags could add at most .002287 beyond
the predicted switching performance. This is a bound for the
estimated moments, not a bound for all possible observations.

The next learner should be able to inspect what was solved.
Only changing a schedule in this fixed experiment offers little
headroom. No sealed, LLM or self-improvement claim.
