# Tier 1 stress test · does a second editor help?

Seed 5201 missed the difficulty gate. That decision is final.
The [one-step analysis](EDITING.md) could not separate the effects of
further editor changes from their downstream effects on prompts.
Use one last **fresh public** seed 5301 to test a more demanding
control. This test cannot overturn the earlier miss or trigger a
private examination.

Use the unchanged [six-visit graph experiment](CYCLE1.md) with all
four original arms. Add a fifth arm, **first**, with precisely the
same initial conditions and data as adaptive. Use the same proposal
draws, public deletion tests and editor selection until the first
strictly better editor is chosen. Freeze that editor for all later
visits. It still uses the latest deletion results and the solver can
still improve. Compute the full tournaments in both arms even when
their outcomes cannot take effect. Never share a forward pass across
arms. Wall times and the same per-arm logical budgets apply.

Before looking at the transfer graphs require identical trajectories
through the first editor choice. If no editor is promoted, the arms
must coincide. If a second editor is promoted, the solver choices at
that visit must still coincide. Only later proposals may differ.
Measure when and how they diverge.

The additional prediction is that the evolving editor will obtain
at least two percentage points more pass@1 and pass@4 than first,
reach a strictly higher D*, and retain at least as much pass@16.
Require an actual second editor change before the last visit.
Report this test separately and retain the original gate against
both original controls. No search for a favorable seed or checkpoint.
