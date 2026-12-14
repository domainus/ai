# 36F · A static planner and an incompatible pair of specialists

[Precommit](UNIQUE_VALUE.md) at `9ea64211` · [public population](unique-planner-9104.json).
All three predictions passed. Independent review pending. The phase
boundary concerns a hard query limit and a solver that uses the same
policy on each independent attempt.

**The recursive control.** In the arbitrary-pair school, resetting
and learning from the last teacher at each visit gave pooled @1
66.666845, 71.300732, 71.959131, 72.102612, 72.129340, 72.135396,
72.137961 percent. All six strict improvements together reached the
fixed planner's root value exactly. They cost 21,736,176 split
evaluations including initialization. One backward pass cost 3,404,940.
Only the root equality is asserted at visit six. Even six real gains
from installing predecessor values can have a cheaper fixed explanation.

**The SQL control.** Under the actual two-insert rule the one-pass
planner obtained the following population percentages on tape 9104
with independent uniform column renaming. Its complete tree had
4,192,870 visited branch points and 4,186,597 counted leaves, including
graphs with fewer than three keys. Evaluation took 15.57 seconds
including setup. This census is separate from planning work.

| Keys | pass@1 | pass@4 | pass@16 |
|---|---:|---:|---:|
| 3 | 100 | 100 | 100 |
| 4 | 99.994 | ≈100 | ≈100 |
| 5 | 81.784 | 99.879 | ≈100 |
| 6 | 3.355 | 12.751 | 41.960 |
| Equal mean over rungs | 71.283 | 78.158 | 85.490 |

D* is five. The pooled @1 shortfall from the relaxed nested maximum
is .855 points. Every output is transcript consistent. On the public
population the difference between that local check and @1 is 28.717
points. This is not an exact certificate that a schema is correct.

**Conflict.** At b=.695 the registered population @16 limit is
87.759433%, below [Review's](UNIQUE_ORBIT_RESULT.md) 88.676065%.
Substituting b=41329517/57979350, the measured planner @1, sharpens
the limit to 85.608199%. Thus a single common policy on the same
population cannot even tie these two controls simultaneously. This
includes non-nested SQL tests and arbitrary amounts of offline
learning. It depends on 22 binary responses, a uniform distribution
within each rung, no side information and independent restarts.
Different retry-specific policies and adaptive reuse across restarts
are outside the comparison. It does not preclude improving a joint
objective, surpassing an individual baseline or improving how
quickly a learner acquires a new prior.

For recursive teaching the next experiment needs reusable information
across installations. The uniform, independently redrawn graphs here
leave none about which pairs future installations use. Keep the
control and change that assumption explicitly. No hidden access.
