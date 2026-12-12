# Pre-opening checks for the fixed-count trial

[Registration](CYCLE11.md) · [ordering](ORDER.md) · [limits](FOLD.md) · [forecasts](INTERVALS.md)

## Scope and separation

The preregistration precedes the tenth opening. The eleventh
interpreter uses an independent implementation of the transition
map. The trainer has only staged public code in a per-seed process
sandbox and no exam module. The one opening uses two scoring
replicas. The pairing uses the saved validity bits inside that
examination. The auxiliary judge receives whole-program truth
only to simulate its specified conditional noise. The selectors
operate on settings and grades alone. There are no extra proposal
draws or oracle calls for the paired experiment. Full public labels
and privileged search remain separate controls.

All proposals are independent at a fixed input before permutation.
Candidate zero receives the minority setting. It and its grade
travel together as its slot changes. The other seven keep their
relative order. A single uniform integer on 0…7 chooses shuffle
position and its low bit chooses prefix position. One independent
integer in 0…3600t−1 selects the mixture, with block threshold
1152t or 1152t+2C−900 when adapting to C prior passing slates.
The position of a failed first-pass search is −1 in the pressure
archive. The producer uses original candidate zero for all-reject
KL contexts. Rejects contribute no target or projection count.

The calibrated law uses integer ticket sampling. The first visit
uses uniform semantic probabilities at exposed inputs. From visit
two onward the frozen proposer uses the uncalibrated warm model
while its student evolves. Measured warm deployment always uses
the original checkpoint. The ideal probability recursion applies
to the five registered projected forecast arms. The contextual
body is a different quantity. Its learned offsets also affect
later positions, outside the stochastic dominance proof.

## Independent attacks and fixes

- Two GPT 6.3 Astra proof advisers separately derived the
  fixed-count law and the critical dynamics. They found the
  disjoint-dual example, the shared-slate caveat and the need
  to exclude convergence at a repeller even for rapidly
  increasing batch sizes. The proof now includes an explicit
  conditional fluctuation argument. Exact tests include all
  fair panels of four equally weighted length-four words and
  a complete physical mark enumeration.
- Gemini 4 Neon (provider reported the high variant) independently
  checked the written proofs, certificates, finite enclosures and
  calibration inequalities. We specified the enlarged filtration
  for the auxiliary signs. The stronger mean counterexample for
  dependent slates, the ordering reversal with crossing rates and
  a broken physical pairing now have regression tests. The
  stochastic rates assume gain one and a common polynomial order
  of batch growth. They are asymptotic, even at the very slow fold.
- A GPT 6.3 Astra producer review checked the constraints and
  flagged a blind spot in auditing optimizer steps. Replaying
  proposals and comparing two deterministic workers could miss
  an identical error in both, such as saving the warm model on
  every supervised visit. [audit.py](audit.py) now refits the
  warm start and every arm from recorded inputs and requires
  exact loss arrays and every checkpoint tensor. This reuses
  the optimizer kernels. The separate ticket, label, ordering,
  histogram, winner, calibration and work checks do not depend
  on an identical call to the producer. A deliberate unchanged
  supervised checkpoint must fail. A public six-visit rehearsal
  on a seed outside the roster reproduced all 388,800 proposals
  and all fitted weights.
- A different GPT 6.3 Astra examiner review reproduced the six
  indicator formulas, exact mixture threshold and dense budget.
  It showed a synthetic false sampling pass if an analyst trusted
  a corrupted search mean or true count. The new [checks](check.py)
  bind all first-draw counts to raw winners via the comparison
  numerators, multiply the active valid-alias probabilities, then
  recompute the search law at each width and the rung means.
  A negative-control fixture with seven identical search outcomes
  now fails the analytic sampling test. Supplemental reconciliation
  on the six retired studies with that evaluator found no changed
  verdict. A separate synthetic test caught an unsigned −1
  abstention before any trial. The stored winner index is signed
  and the audit reconstructs the first pass without sentinel indexing.
- Recomputing the formal forecast checks the exact coefficients,
  endpoint signs, critical intervals and all 20 discrete enclosures.
  The pressure archive uses one grade per proposal and a common
  slate acceptance mask. It preserves each of four winners. The
  summary checks 42 bounds and uses exact integer arithmetic for
  the final fair-coin tail and the root cutoff, conditional on the
  saved binary64 model masses. The floating-point KL checks use
  natural logs. Reporting seven generations does not supply
  seven independent replicates.

## Budget and reproduction

Each projected update spends 7,200 full proposal forwards plus
4,680 length-ten forward equivalents. These are 1,160 examples
with four equivalents each, plus 40 calibration forwards. The
gradient control uses 1,170 examples without the calibration
pass. Supervision gets 14,560 labeled sequences at three forward
equivalents each. Each choice costs 22,140,518,400 nominal dense
operations. The projected arm uses 260 public additive anchors
and at most 900 admitted first actions. Each noisy training arm
also spends 7,200 binary grade draws, 900 settings, 900 position
draws (including unused ones), and 900 additional draws for fold
or adaptive. At deployment the ordinary verifier budget is 195
votes per proposal. Noisy grades, label count, optimizer overhead,
permutations, table operations and wall time are separate. The
paired diagnostic spends 903,168 whole-program grades per replica.
Each replica spends 23,759,601,868,800 additional nominal dense
operations on probes and reference probabilities. Repetition
and evidence checks do not add to any competing arm's budget.

Use `./run.sh test`, `proof` and `forecast` in the registered
environment. For one prospectively committed study only, run
`train` on a clean checkout, commit the manifest, run `freeze`,
commit the lock and run `score` once. Use `verify` after
retirement. Raw records are local under `artifacts/c11/`.
A fresh run on an already retired ladder can demonstrate
reproducibility only.
