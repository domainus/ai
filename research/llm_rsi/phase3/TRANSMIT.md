# 14B · carry a difference through the reset

One fresh public transfer pilot, 7002. Keep all six 7001 teacher
revisions fixed. No access to prior targets is needed. Reuse their
recorded proposals and public development slate digests to add
First, a branch frozen at the first revision's **acting** teacher
while the weights under training continue to change. Through the
second update First equals Self by construction. Match the observed
inputs at the third update, their first possible difference. No
model re-draw for these old proposals.

## Intervention

[14A](SELF_UPDATE.md) maps a ten-vector t to u(t M). Let b be
the first row of M (unit length or zero). Replace the other rows
C by a softened polar factor of their residual against b.
Write R = C − (C b') b = U diag(s) V' and set

    B = stack(b, U diag(s / max(s, 0.05)) V').

This preserves the starter e1's action exactly at the affected
step. R b' vanishes, so every right singular vector with nonzero s
is perpendicular to b. For any coefficients (a,c), squared length
after multiplication by B is

    a² ||b||² + sum_i (c U)_i² min(1, s_i/0.05)².

It cannot exceed a² + ||c||² and equals it if b has unit norm and
c is supported on left vectors above the floor. A null direction
cannot be recovered. Normalization and adding the old iterate can
still compress differences. Amplifying unreliable directions may
hurt accuracy.

## One paired comparison

Use only the Double transfer of 14A. Six new cohorts, one new Qwen
batch each. Apply the intervention in four places.

* Raw changes neither map.
* Teacher replaces M when a saved actor updates a new teacher.
* Student replaces M when the new teacher fits the solver from zero.
* Both changes both steps.

All four get identical data, offers, starting state and operational
search budgets. The first actor e1 must yield identical new teachers
in Raw and Teacher. Its **downstream** solver may change in Student
because the new teacher need not be e1. Record both spectra, choices
and the resulting transfer counts. All checks use the frozen program
list from 14A plus First.

Forecast that Both vs Raw at least triples the number of different
root choices between Self and Static and reaches at least 12 of 96
in both regimes. Forecast that Both loses pass@1 to Raw for Self
in at least one regime because the old teachers trained through a
different map. Against First, test the sign of additional updates.
All 14A gates still apply, including a two-point win and higher D*
against First. This transfer-only diagnostic cannot itself advance
to confirmation.
