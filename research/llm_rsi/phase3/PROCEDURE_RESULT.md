# 20B · The schedule survived erasure. Personalization did not help.

**Both modes failed the [transfer test](PROCEDURE.md) and
[exchange check](PANEL_SWAP.md).** One public seed, 7602.
The editor sent code alone to 96 new panels. It discarded the
fitted corrections and student parameters. The new solvers
improved over Start, but a schedule identical for all panels
did at least as well. None of the six main edits to the learning
procedure moved the pass@1 frontier beyond multiplier 27. At
that rung each problem offers 756 candidate workers for 28 slots.

| Update given to a fresh panel | Checked starts / 18,432 | @1 % | @4 % | @16 % |
|---|---:|---:|---:|---:|
| Start | 10,805 | 58.62 | 61.30 | 62.93 |
| Informed Self | 11,947 | 64.82 | 68.15 | 70.23 |
| Informed Mean | 12,107 | 65.68 | 68.94 | 70.92 |
| Informed exchanged | 11,998 | 65.09 | 68.52 | 70.57 |
| Blind Self | 11,810 | 64.07 | 67.11 | 68.84 |
| Blind Schedule | 12,003 | 65.12 | 68.09 | 69.70 |
| Blind exchanged | 11,858 | 64.33 | 67.63 | 69.44 |
| Known correction, reference only | 14,115 | 76.58 | 79.71 | 80.90 |

[Code and editing history](procedure-code-7602.json) were saved
before [transfer](procedure-tasks-7602.json). Informed accepted
four changes, Blind five. Both improved @1 in rounds 1, 2 and 4,
lost in round 3, and kept at least the initial @16. Both passed
the edit and growth checks, missed both two-point margins and
the depth check. Blind added 112 solved tasks at 16 starts and
lost 44 relative to Start. It added 39 and lost 49 relative to
Schedule. Giving the draft model feedback changed most proposals
after round 1 but got six fewer Blind hits than Open. Informed
beat Open by 114 hits. No compelling attribution to the proposer.

## Who needed the conditionals?

[Cross all schedules](procedure_swap.py) over each group of 48
panels. With every history replayed on its original evidence, all
four arrays matched the saved corrections byte for byte. A first
attempt to replay one donor by broadcasting changed a floating
result by about 5e-15 and stopped before search. Replaying cyclic
permutations with contiguous per-panel controls restored exact
equality. The primary experiment ran once.

| Mean correction alignment | Own | Other panel | Best single donor | Best per recipient |
|---|---:|---:|---:|---:|
| Informed | .69682 | .69616 | .70501 | .74636 |
| Blind | .69416 | .69276 | .70018 | .73706 |

[Full matrices and fixed swaps](procedure-swap-7602.json).
The last two columns use the answer to choose a donor within
each group. They measure opportunities within this menu only.
The small positive mean advantage over random mismatching did
not carry through to student assignments under the prespecified
half-turn. The difference in @1 there was −0.28 points Informed,
−0.26 Blind. No test of significance. The independent units here
are panels, with two students and many paired searches each.

A useful warning for the next experiment follows from the
[gradient](procedure_editor.py). For each pass, let a and g
be the gate and the downstream gradient on a random development
panel. Then E[ag] = E[a]E[g] + E[(a−E[a])(g−E[g])], just by
expansion. The first term can improve the schedule with no useful
state information at all. A gate may exploit only that term.
Isolate the second contribution and test whether a change to
the editor improves its next proposals on fresh learning problems.

## Scope and cost

The exact-cover checker accepted no invalid answer. Its acceptance
gap is zero by construction. The blind development estimate of
squared correction alignment averaged .0230 above the true value
on fresh Blind G6 panels. It is a different quantity.

The clock read 61.71 s to the lock, 125.05 s through transfer,
and 27.87 s for the supplement on the local M5 Max. Six model
drafts per round per model arm, 18,684 logical forward positions
each over six rounds, 49,824 physical across 16 distinct batches
(24.09 s in the draft calls). Adam and Schedule get identical
counts of gradient and jury passes without the language model.
Wall time is unequal. Hand permits a final gain of 6 beyond
the interpreter's 4.2 limit. Its 11,602 hits did not determine
the verdict. One public key and an artificial error law. No
private test or claim of general improvement. See
[ledger entry 232](../ledger.jsonl#L232).
