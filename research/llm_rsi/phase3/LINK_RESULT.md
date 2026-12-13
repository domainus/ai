# Combining probe reports changed complete proofs

[12A screen](LINKS.md) at `3eb4057` · [public 6801](links-6801.json).
One pass on 126 fresh graphs. A fixed solver control for subsequent
tests. No improvement program was trained or private data accessed.

| Inference | Rounds | Hits / 2,016 | pass@1 % | @4 % | @16 % | D* |
|---|---:|---:|---:|---:|---:|---:|
| Agree | 6 | 1,443 | 71.58 | 82.81 | 87.30 | 6 |
| Survivor | 6 | 1,442 | 71.53 | 82.65 | 87.30 | 6 |
| Joint | 6 | 1,482 | 73.51 | 84.33 | 89.68 | 7 |
| Agree | 7 | 1,577 | 78.22 | 88.41 | 91.27 | 7 |
| Survivor | 7 | 1,576 | 78.17 | 88.39 | 91.27 | 7 |
| Joint | 7 | 1,614 | 80.06 | 89.09 | 90.48 | 7 |

At six rounds Joint won 48 and lost 9 starts against Agree. It covered
three new graphs and lost none entirely. The net 39 missed the
two-point prediction by two starts. Joint beat Survivor by 40 and
lost to seven-round Agree by 95 as forecast. Rung seven went from
142 to 157 hits out of 288 at six rounds. At seven rounds Joint
**lost** one covered graph against Agree even as pass@1 rose.

The independent GPT-6.3-Astra source review found no defect in the
binary conflict proof and clarified the scope. Only conditional
clauses reset at each step. The learner's score biases persist
through a proof attempt including siblings. Proposal parity needs
the same graph, key **and learner state**. The run checks the initial
candidate lists. Later choices can diverge. This estimates the whole
search effect of using the rule. It does not give credit to individual
clauses. The separate truth-table tests covered 560 random instances
in both modes. The run took 15.81 s for 6,048 physical starts and
4,764 distinct successful certificate checks within batches.
Zero invalid acceptances. Recount with
`python -m research.llm_rsi.phase3.link_screen --check`. This reads
receipt tables without replaying search. No confirmation claim.

Next test a policy that uses conditional evidence to generate later
questions while the eight-probe budget is still being spent.
