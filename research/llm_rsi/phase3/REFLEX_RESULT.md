# 22A · The optimizer improved a solver, then trained a worse replacement

**Both gates failed.** [Plan](REFLEX.md) · [public 7801](reflex-7801.json)
· [exact sign limit and fixed correction](POLARITY.md). The outcome
is cosine with a fresh direction. No assignment trial or private
access after this screen.

| Mode | Direct G0 → G6 | Best control | Child G0 → G6 | Best control |
|---|---:|---:|---:|---:|
| Full grade | .64730 → .65210 | .65834 | .65259 → .65200 | .65661 |
| Blind | .64730 → .65214 | .65321 | .65914 → .65731 | .66130 |

Direct had five and four rising steps. Child had three and two.
Full lost to training with normalized momentum directly and
to momentum applied to the reset child. Blind lost to First
directly and a teacher trained with Adam on Child. All arms
started with the same 24 terms from six Qwen strings. Eighteen
distinct terms. One M5 Max run, 31.18 seconds. Same panels and
gradient calls within each level, with no claim of equal wall time.

The **direct effect of swapping the proposal** on the fixed G0
path was also negative. Compared with G0 the mean changes in
fresh cosine were −.000076 Full and −.000247 Blind. Keeping
just the new length gave −.000068 and −.000107. Keeping just
the direction gave −.000006 and −.000143. Each is the mean
of six interventions on one path graded on one common set of
1,024 panels. Neither the trials nor their effects are independent.
The two components can interact. The gate compares directions
at the new length. No first-order gain over descent at equal
length on the training gradient was possible.

An independent GPT-6.3-astra reviewer checked the gradient
and highlighted a scaling detail. Each outer gradient in
[the implementation](reflex.py) differentiates the **negative
sum** on 64 panels. The acceptance comparison uses means.
Linear gain units in the record use the sum. Replacing it by a
mean inside an update can change normalization with a nonzero
floor. Keep the original run. Four focused tests cover finite
differences through the entire program, joint likelihood, the
blind path and step swaps.

The review also identified a sign symmetry that no choice of
coefficients can break. A fixed initialization using the known
orientation bias improved the original optimizer more than six
revisions. [Proof and replay](POLARITY.md), three further tests.
Independent recomputation covers the stated probabilities,
not execution of the training run.

This objective rewards what a solver learns. It gives no direct
credit for how much *another optimizer* learns when the program
changes its next update. The next comparison should differentiate
through that intervention, with access to the missing cue in all
arms. Require a fixed optimizer and a teacher from a different
training history of the same age to test whether self-application
is necessary.
