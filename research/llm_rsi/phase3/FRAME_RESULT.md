# 26A · A fixed algorithm can look like a better teacher

**The numerical challenge passed.** A fixed update produced six
successive increases in pooled exact recovery. Each improvement
helped collect new teaching data. No new update rule was invented.

[Prediction](FRAME.md) at 4386ec8 · [one-board measurements](frame-law-8171.json)
· [public trial](frame-trial-8172.json) · [recount](../../../tests/test_rsi_phase3_frame.py)

The original order and the live order differ only after the first
wave. Static always uses the original order to collect feedback.
Both fit every pair they earn. Each readout precedes the corresponding
update, with 128 fresh worlds and 48 measurements per world per wave.

| Completed waves | Live exact / 6,144 | Forecast | Static exact / 6,144 | Forecast | Live full rank |
|---|---:|---:|---:|---:|---:|
| 0 | 304 (4.95%) | 4.57% | 304 (4.95%) | 4.57% | 0 |
| 1 | 492 (8.01%) | 7.49% | 492 (8.01%) | 7.49% | 0 |
| 2 | 844 (13.74%) | 12.78% | 662 (10.77%) | 10.58% | 0 |
| 3 | 1,584 (25.78%) | 24.08% | 909 (14.79%) | 13.91% | 0 |
| 4 | 3,472 (56.51%) | 52.44% | 1,133 (18.44%) | 17.52% | 30 |
| 5 | 5,425 (88.30%) | 84.41% | 1,431 (23.29%) | 21.42% | 101 |
| 6 | 5,981 (97.35%) | 96.97% | 1,737 (28.27%) | 25.62% | 122 |

Mean and worst absolute forecast errors were 1.38 and 4.07 percentage
points, both within the development tolerances. The final margin
was 69.08 points. All 128 worlds favored Live on the last readout.
Only **six** worlds had six strict increases individually. At wave 2
Static still led in 32 worlds.

Each data producer received 36,864 problems capped at 256 branches.
Live spent 6,847,088 branches, returned 12,217 feasible witnesses and
received 12,121 exact teaching pairs. Static spent 9,185,890 branches,
returned 1,877 feasible witnesses and received 1,815 pairs.
Exact feedback dominated. The remaining gap between feasibility
and intended recovery on the last readout was 3/6,144 vs 24/6,144.
The advantage is in data collection under equal caps. Static's
separate readouts never entered training. No equal-time claim.

## Scope after adversarial review

An independent GPT-6.3 Astra reviewer reproduced both predicted
curves from the histogram and found no in-scope counterexample.
They identified two ways to overstate the result.

* Higher cosine helps in distribution. On identical descriptors a
  higher-cosine predictor can reverse a comparison the old one got
  right. The proof couples scalar projections instead.
* At 31 planes there are two possible completions. Picking one by a
  fair coin guarantees at least half expected success on that query.
  The deterministic rule can be worse on rare inputs concentrated
  in the unknown plane. Reflection exchanges the two completions.
  This randomized alternative has symmetry only in distribution,
  outside the pathwise equivariance condition.

The exact service supplies a continuous target vector after an exact
solve. That makes this a strong reference. The sharper question is
whether the system can **learn a better update from its own imperfect
solves** and retain that advantage when all solved pairs, coordinate
maps and client solvers are replaced. Any fixed algorithm, including
one that uses its new student to collect more data, is a control for
that question. No sealed access or RSI claim.

Run modules `research.llm_rsi.phase3.frame_law` then
`research.llm_rsi.phase3.frame_trial` in a fresh output location.
They took 11.06 and 54.03 seconds respectively on this M5 Max.
