# 34F · An editor helps once, its revisions fail the reset

**Public Tier 1 failure.** One 9052 training history per mode. Twelve
9053 resets with a single second menu in different orders, 16 attempts
per installation. [Plan](WRITE.md) at e35bb127, [frozen histories](write-fit-9052.json)
and [reset code](write_reset.py) at 5074acde. [Strong](write-strong-9053.json)
and [Blind](write-blind-9053.json) include every proposal, practice and
feedback means on returned answers, and client hit counts. Read with
`python -B -m research.llm_rsi.phase3.write_read`. No private access.

| Role | Editor | @1 | @4 | @16 | D* | Exact practice − client, pp |
|---|---|---:|---:|---:|---:|---:|
| Strong recipient | no edit | 16.86 | 41.96 | 66.21 | 0 | 6.26 |
| | G0 | 31.80 | 69.09 | 92.42 | 3 | 12.04 |
| | G6 | 32.49 | 70.12 | 93.49 | 0 | 11.98 |
| | static path | 32.18 | 69.98 | 93.75 | 0 | 12.30 |
| | fixed ridge | 32.92 | 70.61 | 93.52 | 3 | 11.85 |
| Blind recipient | no edit | 9.68 | 26.07 | 48.63 | 0 | 4.39 |
| | G0 | 18.03 | 43.42 | 70.08 | 0 | 10.09 |
| | G6 | 18.39 | 43.84 | 70.64 | 0 | 10.05 |
| | static path | 18.63 | 44.57 | 72.01 | 0 | 9.89 |
| | fixed ridge | 18.76 | 44.73 | 71.00 | 0 | 9.90 |
| Strong direct | G0 | 37.35 | 74.42 | 93.85 | 4 | 12.67 |
| | G6 | 36.90 | 74.39 | 94.76 | 3 | 13.53 |
| | static path | 37.94 | 74.84 | 94.40 | 4 | 13.64 |
| | fixed ridge | 40.65 | 76.61 | 95.18 | 4 | 13.98 |
| Blind direct | G0 | 19.82 | 45.50 | 72.36 | 3 | 9.60 |
| | G6 | 19.77 | 46.07 | 72.75 | 0 | 10.16 |
| | static path | 19.80 | 45.63 | 70.87 | 0 | 10.41 |
| | fixed ridge | 19.85 | 44.94 | 71.52 | 3 | 9.32 |

Rates in percent. A zero D* means no rung averaged 50%. Static path
keeps editing with G0 for six steps. Fixed ridge skips those steps.
Strong feedback credits partial solutions and exceeds exact client
success by 33.14 points on G6 recipients. The registered gap uses
exact practice hits. The Live histories retained G0 @16 and passed
the exact gap limit. All four missed record, margin and frontier
gates. No late edit beat all four counterfactuals on recipients.

| Recipient @1 (%) | G0 | G1 | G2 | G3 | G4 | G5 | G6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Strong |31.80|32.08|32.14|32.14|32.14|31.61|32.49|
| Blind |18.03|18.03|18.67|18.67|18.57|18.39|18.39|

## Adversarial checks after the fit

An independent GPT-6.3-astra review flagged that rejecting a proposal
can win a comparison against a worse accepted offer. It also suggested
trying a monotone merge. These [additional tests](write_challenge.py)
use [the same public cases](write-challenge-9053.json). They cannot
rescue a failed screen.

* Changing probes to G0 changes 34–36 of 36 later trials per step.
  Initial guesses coincide. Live kept 28, 27, 24 and 27 bit changes
  in Strong G1,2,5,6 and 32, 28 and 27 in Blind G2,4,5. Each accepted
  update rewrites about two fifths of the program. From G3 on only
  Strong G6 and Blind G5 changed after a change on the prior step.
* Rewind only the probes **one** revision, from G(g−1) to G(g−2).
  Preserve the actual starting program, readout, tapes and jury.
  Strong G6 gained .875 points over both the prior program and
  rewind. It still lost .045 points to G0 probes with the same
  readout. Blind G5 lost .183 to its parent and .193 to rewind.
  Other steps cannot show two consecutive installed changes.
* Test 12 random guesses, then flip 36 distinct bits of the leader
  individually in order of least agreement with ridge. Merge strict
  practice gains. Each strict improvement must correct a wrong field,
  since each report is monotone in coordinate correctness. No client
  report that passed at the leader can break. This does **not** make
  an unobserved direction identifiable. Blind ties occur if another
  field already blocks every affected report. At equal 48 queries
  this fixed method scored 44.24/84.45/98.93, D* 5 Strong but only
  13.46/34.09/59.47, D* 0 Blind. As an editor it scored 30.66 and
  17.93 @1. Program bits interact and lack the monotonicity guarantee.

A large first gain on fresh recipients is easy here. A necessary
improvement to the editor is harder. Qwen's two menus share many
covariance terms. This test transfers across one pair of menus. It
cannot establish generality across models or programming languages.
Wall time 25 s for both fits, 83 + 87 s for resets and 12 s for
challenges, excluding model generation. Single public key per stage,
no inference across training seeds.
