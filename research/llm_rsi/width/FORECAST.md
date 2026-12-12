# Cycle 18 · Blind identity-operator forecasts

[Registration](CYCLE18.md) · [Why transfer is testable](INVARIANCE.md)
· [Values and SHA-256 manifest](forecast.json) · [Review](REVIEW.md)

## Chronology and limitation

The design was registered at `f3cffa2`, the theory at
`69af963` and simulator at `511938c`. Two invocations of
`width/run.sh forecast` at that simulator revision agreed on
all 352 compressed archives, 790,067,888 bytes in total.
Each invoked a second implementation of the list generation
and likelihood updates. The forecast record hash is
`c0ad702964d8358297e921da4bff55d8504aaadc02b938def28906b973735c6c`.

**Timing deviation.** While that two-process sequence was
running, a three-visit smoke test in private scratch used the
public Cycle 18 training operators with out-of-trial seed
88811. It exercised the 20 arms and printed visit-three
work, query, retained and taught counts. No test oracle,
omitted-answer evaluation or registered seed was involved.
Scratch was removed on exit. The simulator, forecast seeds
and hypotheses were already committed. The registered trial
has separate seeds, and its launcher requires the archive
and reproduces it in fresh workers before training. However,
the smoke test used real public operators before the
forecast reproduction finished. Under the strict reading of
“before any real training” in the registration, this closes
promotion for Cycle 18. Preserve all registered comparisons
and report what they test. Subsequent integration exercises
use substitute labels.

## Fixed predictions

Use 4,096 six-visit paths per strategy. The 11 arms use
separate initial-order streams. The intervals for each
forecast concern its individual mean. Paired comparisons
are reserved for the trial, where the order is shared.
Visible and Missing are mean correct probabilities. Strict
lead and hit in 64 concern only the missing row at visit six.
Pass is the fraction of queries with a pass. Event is the
fraction whose cell excludes the favorite. The last three
columns use six visits within each path before averaging.

| Arm | Visible 6 | Missing 1 | Missing 6 | Strict lead | Hit in 64 | Pass | Event | Calls / slots |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| switch | 0.82749 | 0.19805 | 0.62015 | 0.72144 | 0.99027 | 0.68092 | 0.07918 | 0.38148 |
| pair | 0.63014 | 0.15815 | 0.42929 | 0.56494 | 0.99002 | 0.61715 | 0.10005 | 0.50000 |
| triple | 0.74911 | 0.16998 | 0.54224 | 0.65381 | 0.98808 | 0.91770 | 0.12232 | 0.33333 |
| broad | 0.80640 | 0.19804 | 0.49700 | 0.63184 | 0.98522 | 0.98118 | 0.12251 | 0.14444 |
| wide | 0.75251 | 0.18454 | 0.42710 | 0.55200 | 0.98625 | 0.98247 | 0.12273 | 0.12500 |
| adaptive | 0.82583 | 0.19698 | 0.59987 | 0.70117 | 0.98936 | 0.67758 | 0.08299 | 0.38812 |
| rotor | 0.56568 | 0.15683 | 0.26506 | 0.39600 | 0.98497 | 0.61555 | 0.10007 | 0.50000 |
| static | 0.35654 | 0.15805 | 0.21153 | 0.26074 | 0.99474 | 0.61538 | 0.10010 | 0.50000 |
| separate | 0.67494 | 0.12500 | 0.12500 | 0.00000 | 0.99981 | 0.68023 | 0.07922 | 0.38148 |
| accept | 0.78139 | 0.18368 | 0.51496 | 0.59497 | 0.96694 | 0.68066 | 0.07915 | 0.38148 |
| fast | 0.58721 | 0.19706 | 0.29265 | 0.41528 | 0.98775 | 0.69951 | 0.03488 | 0.38148 |

In this projection the Switch advantage over Pair is about
.191 at one draw and only .00025 at 64 draws. Even a uniform
answer already gives about .99981 hit probability in 64 draws
over eight labels. The [whole-program gates](CYCLE18.md)
separately test whether there is a gain on the longer and
more complex challenge. The 88 simultaneous error checks
have absolute tolerance .287704 rounded up. They have little
power to separate close strategies. The prespecified paired
contrasts and numerical floors remain unchanged.

The raw archives are kept under
`width/artifacts/c18/forecast/` and reconstructed by
`width/run.sh forecast` in a fresh process. If no archive is
present the command only checks reconstruction against the
tracked manifest.

## Closure

The Phase II pivot cancelled the trial. These forecasts have
no canonical observations. No canonical training, freeze or
opening took place. The [registration](CYCLE18.md) remains
as written, including its timing requirement. The only
retained entry points are public tests, proof and forecast.
