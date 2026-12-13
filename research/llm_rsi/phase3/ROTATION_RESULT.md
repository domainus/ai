# 27A · Which teachers can rank proposed edits?

The prediction held for the requested proxy. A later learner could
teach more demanding updates if it produced a better set of starting
scores. This says nothing yet about whether its students actually
solve more problems.

[Design](ROTATION.md) at `2f5bb3a`. The [forecast](rotation-8201.json)
was pushed at `4bcbddf` before the [test](rotation-8202.json).
640 new panels of 16 problems per cell. Read each triple in
forecast order 62.5%, 80%, 95%. The last columns show the signed
mean exact margin on calibration and on the pooled new panels.

| Left vs right | Input $r$ | Teacher strengths | Agreements / 640 | Fit | Test |
|---|---:|---|---|---:|---:|
| C4 vs Qwen | .20 | .23603, .39019, .70173 | 370, 534, 608 | +2.486 | +2.461 |
| Qwen vs C4 | .65 | .65179, .66246, .69777 | 392, 527, 615 | +5.027 | +5.025 |
| Qwen vs H4 | .65 | .65220, .66580, .71753 | 424, 518, 604 | +4.536 | +4.611 |
| H4 vs Qwen | .90 | .90099, .90693, .92758 | 411, 518, 614 | +3.297 | +3.395 |

C4 and H4 repeat their pair four times. Qwen is the fixed 26C
program D3 D8 C5 F4. Maximum error 30/640 = .046875 against
.1220651 rounded up. All four exact means were positive on each
test stratum too. The outer forecasts straddled 80%, as follows
already from the error gate. Training feedback from a single teacher
at $c=r$ would be independent noise for this particular procedure.

## Independent challenge

A read-only gpt-6.3-astra review found no error in the sharp split
or the inverse bound. A fully connected graph can tie the rules.
The ideal calculation conditions on nonzero differences and this
run had no zero panels. The trial printed the fraction positive
on the pilot alone. The additional [recount](rotation_trial.py)
checks the locked target inversions, SHA, hit counts and all 16
signed means from saved margins. A regression test also caught
that a Python list with zero entries evaded the inverse's rejection
check. Normalizing its type fixes this. The pilot supplied arrays.
The stored samples and predictions are unchanged.

The reviewer supplied two important controls.

* Give the grader a second direction. For scores $X,H$ of
  correlations $r,c$ to $Y$ and mutual correlation $t$ with $|t|<1$,
  take $W=(H-tX)/\sqrt{1-t^2}$. With fixed directions and independent
  Gaussian descriptors, the same regression gives residual slope
  $(c-rt)/\sqrt{(1-t^2)(1-r^2)}$ by direct covariance. At
  $r=c=.6$, $t=.36$, this is positive. Equal-accuracy teachers can
  teach one another through different errors.
* For a unit coefficient vector $f$ chosen from $X,A$, project the
  descriptor sum on the score and residual directions. Components
  on the other $D-2$ orthogonal axes are independent standard normals
  conditional on $X,E,A$ by Gaussian orthogonality. Thus the
  **normalized** residual projection is
  $(f\cdot E)/\sqrt{(f\cdot X)^2+(f\cdot E)^2+\chi^2_{D-2}}$
  without the implementation floor. A good linear margin can still
  waste effort repeating the current score. Try removing this
  component before the update.

No OOD access. Single public mechanism check. No algorithm promoted.
