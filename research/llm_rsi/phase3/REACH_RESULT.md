# 25D · Hindsight beat the better ordering

**Failed prediction.** [Lock](REACH.md) 2d713db.
[Public data](reach-8141.json), key 8141, one pass. No promotion.
The static measurement change helped at the old branch cap.
It missed the all-walk ceiling by 532 words. The log mixture was
−12.884 against a required log 100. The original comparison is final.

| Order and cap | Exact words | Correct links only, unlimited routes | All walks | Probes taken | Branches used on those probes |
|---|---:|---:|---:|---:|---:|
| Index 256 | 15,414 | 18,227 | 18,232 | 39,853 | 5,460,245 |
| Degree 256 | 17,700 | 20,649 | 20,659 | 40,375 | 3,956,211 |
| Index 512 | 19,504 | 22,151 | 22,158 | 40,655 | 6,155,182 |

There were 24,576 target words. Every online arm used the same
Share rule and old Blind rate estimates. Degree has a preprocessing
cost. Searching and checking the 180,224 potential probes in batches
took 3.58, 4.35 and 4.48 seconds respectively in table order.
Total run time 45.79 s. The board generation, offline graph bounds
and online action selection are outside those search timings.
The doubled budget was a diagnostic. No compute parity claim.

The distinction between the two upper bounds mattered little.
Allowing all XOR cancellations and revisits added only five Index
targets to the connectivity count. The early scratch estimate of
4.16 words with separate paths charged for the chance that a valid
reply was incorrect. Hindsight instead picks paths **after** learning
which links were actually correct. This gave 4.45 words. A policy
that sees only masked replies and erasures cannot generally do this.
Failing to beat the ceiling does not exhibit an attainable policy
that matches Degree. Test that weaker information model separately.

An independent GPT-6.3 Astra reviewer checked the walk argument,
outward-only implementation, conditioning and test interpretation.
They found no counterexample. Their scope excluded the original
rate bank and seed generation. Recreate with
`python -m research.llm_rsi.phase3.reach_trial` in a clean output
location with NumPy 2. The four-vertex test includes non-simple walks.
