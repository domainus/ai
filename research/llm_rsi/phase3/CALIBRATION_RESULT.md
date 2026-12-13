# 25B · Predicting label yield from searches without the answer key

**Both order predictions and all 12 original bands passed on fresh
public graphs.** This tests the specific graph law. No recursive
policy trained in this check. No sealed access.

[Derivation and plan](CALIBRATION.md) · [forecasts](network-forecast-8121.json)
committed at `a3a1ba7` before [responses](network-response-8122.json)
· [independent small-case checks](../../../tests/test_rsi_phase3_network_law.py)

## Correction to the mask condition

The forecast artifact and its source hashes remain as locked. Apply
this restriction to Section 1. Auxiliary inputs including any public
mask must give no information about X **conditional on the graph**,
and their conditional law given the graph must be reproduced in the
null experiment. Uniform X conditional on the mask alone is insufficient.

An independent GPT-6.3 Astra reviewer found the following counterexample.
Take two sites with two options at p=1/2. Let a public bit equal the
first preferred option XOR the parity of all four edges. Include a
second independent fair bit. For any fixed preference the parity is fair
because the three unforced edges are fair. Yet together with the graph
the public bit determines the preferred row. Choose its first available
column. This succeeds with probability 3/4, exceeding the graph-only
maximum (15/16)/2. The actual searches only see the graph. The solver
never sees the simulator's masks.

## Public record

Each entry compares forecast percentage to measured percentage of
**all attempts** recovering the entire word. The denominator is 4,096
per density. The two search caps are paired. The last column counts
feasible returns before checking the word.

| Density | 64 predicted → measured | 256 predicted → measured | Valid at 256 |
|---:|---:|---:|---:|
| .475 | 20.176 → 20.752 | 93.724 → 93.677 | 3938 |
| .515 | 12.219 → 12.109 | 56.643 → 56.177 | 2440 |
| .605 | 1.232 → 1.807 | 6.687 → 6.665 | 853 |
| .615 | 1.163 → 1.025 | 4.600 → 4.980 | 1094 |
| .635 | .459 → .342 | 1.669 → 1.904 | 2206 |
| .655 | .158 → .171 | .390 → .366 | 3478 |

At .615 and .655 the successful 256-branch searches recovered 204/1094
and 15/3478 intended words respectively. At 64 branches the counts
were 42/259 and 7/1541. More valid answers came with fewer correct
training labels in both comparisons. Mean absolute prediction error
was .2252 percentage points, maximum .5758. Six of the original bands
include zero. Passing these bands alone is weak evidence.

## A narrower secondary check

The reviewer, with only the locked predictors, reproduced all twelve
original bands and proposed an independent check. This was added after
the experiment. It has its own family bound and leaves the original
decision unchanged. Scale the forecast observations to [0,1] by s=1
locally and s=μ for these null runs. An observation T of mean u obeys
$E\exp(tT)\le 1-u+u\exp(t)$ by the chord bound on the exponential.
Multiply over n independent draws and apply Markov to the exponentiated
sum. At a candidate mean x above u take t positive, below u negative.
Minimize by setting $e^t=x(1-u)/(u(1-x))$. Substitution gives a
one-tail bound $\exp(-nD(x\Vert u))$ with
$D=x\log(x/u)+(1-x)\log((1-x)/(1-u))$, by limits at endpoints.

Keep u with $nD(x\Vert u)\le\log(4800)$. This interval follows because
the derivative in u is $(u-x)/(u(1-u))$. Divide by s, subtract the
local bias bound from the lower end only, and clip to [0,1]. Require
the same divergence test for the observed proportion against its
nearest point in this interval. A union bound over two tails on each
of 24 means gives .01 under the ideal sampling assumptions. The
[numerical inversion](network_check.py) accepted all twelve counts,
including 15 against a 3–35 range for .655 at 256. These inversions
use floating point. They do not certify model or generator adequacy.

The forecast and outcome passes took 4.93 and 4.54 seconds. Run
`python -m research.llm_rsi.phase3.network_check` for a recount. For
fresh execution in a clean output location run module
`research.llm_rsi.phase3.network_forecast` with `predict`, then `observe`.
