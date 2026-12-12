# Cycle 2 registration · does a short intervention persist?

2026-12-12 UTC. Registered after Cycle 1 training replay and before opening
either exam. Frozen-generator public length-5 validity was near 0.26.
The [population calculation](../THEORY.md) gives a sharp intervention count
at the low equilibrium. The next question is whether stochastic selection and
neural weight sharing erase or preserve the boundary after ranking resumes.

## Finite model

Replace the population q in **both** coordinates by Binomial(m,q)/m.
Hold β=1/2, α=10/13, N=8 fixed. Use independent slates for m examples and
fresh corruption at each proposal, conditional on the last state. Investigate
whether K→∞ and m→∞ commute from the lower equilibrium. Prove or refute that
a finite-m chain reaches asymptotically perfect population validity almost
surely despite arbitrarily long low plateaus. Seek an explicit finite-time
bound, not a comparison of simulated curves alone.

Exploratory simulations (10,000 chains, RNG seed 9) suggested that from
the low equilibrium after three initial caps, roughly 65% at m=64 and 91%
at m=900 exceed 0.82 at step ten. These are pilot observations. Before
fresh independent tests, certify **intervals** at m=64 for initial capped
prefix lengths 0, 2, 3, 5, 10 and terminal event p₁₀>0.82. Target interval
width ≤0.02. Require agreement with independent simulation at simultaneous
99% coverage. Also test m=900 for sensitivity to finite noise. The DP and
pilot must not drive any neural training or tuning.

## Prospective neural stress test

Preserve the [Cycle 1](../CYCLE1.md) generator, task, optimizer, temperature,
noise, per-generation compute, paired batches, #draws, reporting, blind
separation and [additional vetoes](../AMENDMENT.md) with these changes.

- New independent seeds 101…116. Use 32 public warm updates. Train **ten**
  generations at fixed public length 5 to separate schedule effects from
  curriculum changes. Use a disjoint new ladder: 21 distinct uniform active
  opcode sequences per length 7, 9, 10, conditioned on the last opcode
  being zero and penultimate nonzero. Draw integers as in Cycle 1 and reject
  duplicates or failures of these conditions. The penultimate requirement
  ensures that zero padding cannot alias a public row. The final zero
  excludes every Cycle 1 item. The fresh 32-byte seed commitment is
  `5d3d91a8111550e01f338fa64f9e3696e53ae7612b1ef42e1037656ee60a583d`.
- Compare initial prefixes of 0, 2, 3, 5 and 10 capped rounds **followed by
  ranking** with the adaptive channel throughout. Reset neither weights nor
  verifier state at the switch. Include matching frozen-generator distillation
  for each prefix, perfect public verifier training and continued supervised
  training. Include fixed-channel frozen ranked, capped and privileged search
  with N=1+g, deployment workload 63×128. A common history may be shared
  exactly between schedules. Charge its full cost to each counterfactual.
- Prospective, risky transfer prediction: for initial p=0.27, y=0.5 the
  homogeneous map predicts p₁₀ of approximately 0.485 vs 0.844 after two
  versus three caps. Test a weaker **neural** consequence on new OOD
  trajectories. Require three minus two caps at g=10 to improve mean exact
  unselected validity by ≥0.05, win on ≥12 of 16 paired seeds, and retain
  at least half the mean advantage at g=3 (which must be positive).
  Report exact p-values for the one paired sign test, ties count against.
  This tests persistence, not a claim that neural p equals a homogeneous
  population p. Also report mean and seedwise contrasts for every g.
- Strong frontier promotion requires **all ten** consecutive increments
  and the five endpoint controls, on the same five metrics, for each
  candidate (2,3,5,10) versus its corresponding frozen distillation, SFT,
  ranked and capped search, and zero-cap recursive training. One 300-test
  Holm family, α=0.05. Apply the exact acceptance guard at g=0…10 to
  the selector used for the **next** round with the current verifier, and
  at g=10 to the final round's rule. Preserve the other vetoes, per-rung
  reports and independent audit requirement. Passing the short intervention
  hypothesis would not establish sustained growth.
- No outcome from the Cycle 1 ladder may influence this design or the
  Cycle 2 implementation choices. Commit any needed clarification before
  opening. Keep separate access records and replay both stages.
