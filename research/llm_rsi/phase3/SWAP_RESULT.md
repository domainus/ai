# 17B · the teaching change reached students and failed

[Protocol at 970f5a6](SWAP_TRIAL.md) · [frozen lessons](swap-lesson-7301.json)
· [transfer](swap-transfer-7301.json) · [recompute](swap_results.py)
with `python -B -m research.llm_rsi.phase3.swap_results`. One public
seed 7301. All four gates failed. No private access.

## Does anything get through a fresh teacher?

Yes. Compare Self with Static. Of 960 first choices after round
one, 342 differed with Full, 415 with Four. Counting unordered
pairs gives 341 and 414. Reversing a pair negates both ΔX and Y
and hence leaves ΔXΔXᵀ and ΔX Y unchanged. Counting even these
new pairs measures interventions, not their usefulness.

In both regimes all 12 fresh teachers got different paired traces
and **48/48** pupils got different sequences of lessons in Double.
The latter also held against First. The first two forecasts passed.
The third failed twice. On the common panel of 2,048 blocks with
known runtimes, summed Double delay fell just 1.63% vs Static
in Full (47,407 vs 48,193, six schools won and six lost). It
**rose** 2.33% in Four (48,093 vs 47,000, five won and seven lost).
A lower delay would have been better.

## Did those changes help the next generation?

Each row has 18,432 starts over 96 platforms and 12 nested sizes.
Pass columns are percentages for certified schedules. Valid uses
the actual runtime. D* uses 50% certified pass@1.

| Solver | Issued | Valid | pass@1 | pass@4 | pass@16 | D* |
|---|---:|---:|---:|---:|---:|---:|
| Local | 12115 | 12334 | 65.73 | 81.01 | 87.41 | 14 |
| Direct G0 | 10427 | 10607 | 56.57 | 70.84 | 79.60 | 10 |
| Direct Full Self6 | 10380 | 10579 | 56.32 | 70.48 | 79.43 | 10 |
| Direct Four Self6 | 10368 | 10538 | 56.25 | 70.92 | 79.77 | 10 |
| Double Full G0 | 9400 | 9553 | 51.00 | 64.76 | 74.65 | 8 |
| Double Full Static6 | 9043 | 9208 | 49.06 | 62.41 | 71.88 | 8 |
| Double Full First6 | 8954 | 9109 | 48.58 | 62.03 | 72.22 | 8 |
| Double Full Flat6 | 8946 | 9125 | 48.54 | 61.98 | 71.70 | 8 |
| Double Full Self6 | 9114 | 9282 | 49.45 | 62.78 | 72.74 | 8 |
| Double Four G0 | 9292 | 9450 | 50.41 | 64.29 | 73.61 | 8 |
| Double Four Static6 | 9208 | 9364 | 49.96 | 63.51 | 73.00 | 8 |
| Double Four First6 | 9302 | 9466 | 50.47 | 64.10 | 74.05 | 8 |
| Double Four Flat6 | 8761 | 8939 | 47.53 | 60.88 | 71.35 | 8 |
| Double Four Self6 | 9079 | 9231 | 49.26 | 62.31 | 71.96 | 8 |

Self made only two promotions per regime, so three strictly
improving steps were already impossible before scoring. Full
Double issued 9,400 through G3, then 8,799, 9,114, 9,114.
Four Double issued 9,292 through G2, then 9,305 twice and
9,079 twice. All four trajectories improved on **one** step.
The 29 calibration questions identified 86/96 platforms.
Using nominal runtimes alone falsely accepted 957 Full and
858 Four Double Self6 starts. There were no nominal false
negatives on these two arms. The final certificate vetoed all
false acceptances and withheld another 168 and 152 valid plans.

## Where the credit signal failed

In Full round four, the first accepted proposal reduced Double
validation delay from 945 to 888, while Direct worsened from 823
to 827. On transfer both worsened. In round five Direct carried
the promotion by 64 ticks while Double lost 17. The pooled
promotion score permits a worse teacher. First also froze a
**rejected** initial proposal in both regimes. A win over it
would give weak evidence of sustained self-application.

An independent GPT-6.3-Astra review of the locked code identified
a mismatch. A pupil buys a single x. The teacher actually buys
a difference d = xₐ − xᵦ, yet the acting program sees uncertainty
and influence for xₐ alone. Adding the same vector to all x changes
those cues without changing any teacher update. For H=I, rows 1
and 3 have norms 1 and 3. Translating both by −4 reverses that
ranking while preserving the difference. Also, a one-step gain
after a Bonus prefix need not survive eleven more pupil updates.
These are possible explanations, not causal attributions. The
reviewer found no label bypass and independently checked the
incremental barrier argument. The review excluded the 7301 data.

Wall time was 88.0 s including 46.5 s of proposal draws on the M5
Max. Physically shared 42 batches, 96,768 padded input and 1,764
output tokens. Charge as in the protocol per use, with fresh
decisions for each teacher and 203,115 unique fourth actions on
the graph monitor across all policies. Response table construction
costs extra, and CPU FLOPs are not matched. Source hashes for all
162 inputs match. No statistical or sealed-transfer claim.
