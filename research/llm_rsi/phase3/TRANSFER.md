# Does a better test rule make new upgrades?

Phase III · Cycle 3B · public causal experiment · one pass 5701.
Use the [paired intervention](MODULES.md). Test whether the system
can rewrite the rule it uses to turn its own limited tests of a
new program into a better choice of edit. No inherited solver, old
trial or new training fit at deployment. The test rule is executable
code with a small integer parameter vector.

## Public episodes

Each episode presents six new Qwen3-4B solvers split into constructor
and repair upgrades. One can take one upgrade or the no-op. C and R
receive identical code, graph draws and restarts. A learner sees no
host label. The evidence for each of the thirteen actions consists
of the final residual clashes on one unshifted public graph per
rung (64 through 192). The learner has no access to the checker on
any other graph. On the 36 practice episodes only, give the outer
loop a distinct jury of six new unshifted graphs per rung to score
the actions. Only jury hits count toward rewriting the rule.

After each successive batch of six episodes propose 64 mutations
of the incumbent test rule and keep the first strict best on all
public episodes so far. Scratch spends the same number of proposals
on new rules, retaining any previous winner on ties. The evidence
is already paid for. Neither contender gets extra graph tests. A
static proposal source plus a self-rewriting promotion rule isolates
one part of the loop. This is an intermediate experiment.

## The update

The initial rule rewards the number of hits. Allow integer linear
weights on baseline-relative responses of an edit. The features
include solved cases, change in residual rank or magnitude, and
transitions across thresholds. Keep features zero for any edit
indistinguishable from doing nothing. No-op first on ties. An
inactive patch can never beat the no-op. Search three coordinates
at a time. Fixed controls include raw hits, hits then residual,
and a rule that explicitly infers the stage from response changes
and ranks only by that stage's historical code preferences, ignoring
which individual edit worked. Use the same test budget and log the
number of programs and calls. Charge even inactive code.

The fixed code fit takes each stage separately. Use its Qwen clause
counts relative to no-op and their inner product with observed jury
hit gains from practice. Choose by predicted gain on fresh offers.
If no response changes, retain the no-op. Allow both signs and zero
for the evolved weights, integers from −8 through 8. Practice menus
are generated independently of policy. Buying them all in advance
permits exact replay of each growing prefix without changing proposals.

Freeze the history before drawing 18 fresh offers of six donors
each. Freeze all decisions, including those with C and R evidence
swapped, before running the shifted public monitor (six graphs per
rung, 16 starts). Score every action in both settings. Credit only
the deployed one. No monitor feedback. The three controls against
the final rule are the stronger fixed test rule, first adoption
and full-replacement search. Also report the one-bit control.

## Predictions

* Real evidence beats swapped evidence. The final rule increases
  this gap over the first adoption, and increases matched hits in
  both settings. Report when the swap simply returns the no-op.
* Final pooled pass@1 beats even the best hindsight **common** action
  per menu and beats the stage-only code control. Report the maximum
  if a different winner is allowed per setting.
* Require three positive pass@1 steps in six and two adoptions,
  at least two points final pass@1 and pass@4 gain over first and
  each fixed hits rule, a pass@1 win over Scratch and retention of
  initial pass@16. Show D* and check all witnesses. An improved
  decision here still needs a live matched trajectory and independent
  replication. No promotion or sealed access.
