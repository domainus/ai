# Two flexible levels open new proofs but lose to longer fixed search

**Public 7B diagnostic** · [forecast](PREFIX.md) at `7c8b0e3` ·
[same 6301 panel](prefix-6301.json) · [source histories](continuations-6301.json).
Only prediction 2 held.

| Permitted hindsight at 24 returned splits | Hits / 1,792 | pass@1 % | @4 % | @16 % | D* | Extra expansions |
|---|---:|---:|---:|---:|---:|---:|
| Choose G0 or Expert for the whole proof | 1,083 | 60.44 | 67.75 | 73.21 | 5 | Reused |
| Choose first split and solver for each child | 1,138 | 63.50 | 71.28 | 76.79 | 5 | 235,324 |
| Choose first two levels and each continuation | 1,210 | 67.52 | 74.55 | 79.46 | 5 | 1,479,428 |

One level fell short of 1,173. Two fell short of 1,344.
The two-level set includes 73 starts missed by every one of 40
whole policies but misses 36 they cover. The policy classes are
not nested. Even their union gives only 1,246 starts. A single
fixed Expert run at 48 splits achieved 1,379 in 41,002 total
expansions, D* 7. Its 33-split prefix scored 1,182, D* 5.
The hindsight calculations are diagnostics, with no budget credit.

## Which labels passed through to the student?

Start from the original teacher and change only the labels supplied
by G6 on some reset problems. Erase all student history at each fit.

| G6 labels by rung | None | 2–4 | 5–8 | Both | Interaction |
|---|---:|---:|---:|---:|---:|
| Strong student hits | 1,004 | 1,030 | 1,019 | 1,048 | +3 |
| Short student hits | 1,050 | 1,053 | 1,055 | 1,051 | −7 |

Strong hard labels recovered 15 of 44, below the predicted 22.
Short easy labels changed three net hits versus five on hard,
also missing the forecast. Interaction equals both minus the two
single substitutions plus the original. A stronger solver's labels
can help on each slice separately yet interfere in the fit. This
is one menu and one batch, without a generalization claim.

The diagnostic took 20.9 s. It checked 2,722 distinct graph-proof
pairs including mixed fits. No additional model request or sealed
access. The next intervention should change how a subproblem can
be solved and learned from, beyond selecting two early splits.
