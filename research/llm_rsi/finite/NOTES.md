# Cycle 2 pre-opening checks

After training replay, before the second ladder was generated. The public
producer and all neural hypotheses are unchanged.

- The disjoint unit is the **active instruction sequence including length**.
  A length-7 item ending in zero could have the same padded instruction
  tensor as a retired length-6 item. The analogous case applies to 9 and 8.
  The last zero is an additional required transition. No public training
  example can share the padded input because the penultimate opcode is
  nonzero. No experiment assumes independence across ladders.
- Retain the 30 calibration comparisons, observed search ordering and
  width-4-to-6 reversal gate at initialization. The pooled function
  relabels only the new seeds for indexing. Keep the 75% transfer check
  separate from the intervention hypothesis. Recompute the counterfactual
  for each step using that step's selector, including the first step after
  switching. The acceptance guard checks the next selector as registered.
  Rung non-regression means the average of paired seed differences on each
  length. The diversity and gap checks remain cellwise.
- A zero alias probability can make a naive entropy computation nonfinite
  even in padding. In all 1,936 checkpoints the largest exact-arithmetic
  logit range bound evaluated in binary64 was below 14.212. The final
  RMS-normalized vector has norm at most √32 before its learned gains.
  Multiply that norm by the largest Euclidean norm of a difference of
  output rows after applying the gains. Even a range of 20 would leave
  every token above exp(−20)/16. The existing nonfinite veto remains.
- The scalar training cost covers dense neural matrix products as specified
  in [Cycle 1](../CYCLE1.md). The control that continues supervised training
  gets more labels. Frozen distillation matches label and verifier counts.
  Capping affects selection. The recorded mean grade is the raw grade.
