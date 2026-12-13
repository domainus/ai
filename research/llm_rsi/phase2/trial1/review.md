# Trial 1 · independent checks after the freeze

**Decision held. No promotion.** The signed-off [rules](../TRIAL1.md)
and [pre-fit additions](../PREFIT.md) remain unchanged. The
[decision](results/decisions.json) fails timing, growth, controls and
safety. The token-order forecast is unresolved. This review records
the basis for retiring the exam. [Pre-opening challenges](../AUDIT.md)
and [reproduction commands](../EVIDENCE.md) give the earlier checks.

## Evidence custody

* **Gemini 4 Neon (provider reported High), `eaec329`.** A separate
  read of Git objects reproduced all 90 frozen hashes, the 17 producer
  entries, eight worker hashes, 16 training and inference pairs, all
  public role-intersection counts, and the first eight journal entries.
  Setup was 360,280,101,809,553,408 nominal FLOPs across 16 seeds.
  [Ledger line 167](../../ledger.jsonl#L167) corrects an eight-FLOP
  reporting error. Integer counts agree.
* Two local SSH interruptions affected the captured launcher stream.
  For 3114 the [primary worker output](primary-3114-receipt.txt)
  was pinned in `29c6f31` 156 seconds before its repeat matched.
  The missing 107-byte receipt came from that output. The missing
  repeat start time stays unknown. No worker was restarted. In the
  second interruption, the join between 216 and 648 received bytes
  is recorded in [the transport note](TRANSPORT.md) and
  [ledger line 169](../../ledger.jsonl#L169), outside the accepted
  [composite](transport.txt). Each seed's two receipts preceded
  transfer of **its own** archive. Some transfers overlapped later
  seeds. All pairs preceded local grading.
* The receipt parser checks payloads and ignores surrounding metadata.
  File presence alone cannot establish empty stderr. The later
  [two-host check](worker-logs.json) recorded 32 stdout digests and
  32 empty stderr digests. The acceptance step hashes the archives
  before journal reservation. Failures in that preparation would
  leave no reservation. It calls no grader. Hashes check continuity
  given trusted operators, machines and Git history. They cannot
  establish uninterrupted observation or exclude off-journal activity.
* **GPT-6.3-Astra, `1419093`.** An independent journal and grade review
  checked the 2,986 entries through the first analysis, including
  both receipts for every one of the 736 grade batches, the worker
  logs and the expected common first visit of early, recent and
  frozen. It checked push/reduce patterns at arities 3–8 and invented
  arithmetic cases. Both interpreters can accept equal-valued cards
  in different slots on an invalid input. The constructor requires
  distinct cards. Agreement applies to the specified domain.
  [Examiner](../EXAM.md) · [access record](access.jsonl).
* The local run compared the two sets of 11,080,704 labels and both
  analyses, then rebuilt the [compact release](results/manifest.json).
  The second analysis closed at journal entry 3,020 (counting from
  one). The [source record](results/sources.json) binds that prefix.
  No reviewer reran the hidden examiner or acquired the test key.

## What the numerical audits changed in interpretation

**GPT-6.3-Astra and Gemini 4 Neon (High), independently at `936822e`.**
Both recomputed 79 paired tests, 279 safety decisions and 20 one-sided
lower bounds from released counts. The GPT review also checked six
margins and 68 two-sided bands. The Gemini review reconstructed the
half-sample forecasts, full curves, vote invariants and ranking.
No decision changed. Reported numerical differences were below
$10^{-15}$. No mixed-validity tie in the 1,536 initial native score
rows could change the 32-to-64 decline.

The reviewers challenged four readings of the results.

1. **Learning from a win against search.** All three positive
   primary comparisons are against frozen selectors. At 16 retries
   the initial raw policy already beats both on every seed. In the
   same 1,408-draw pools, another check holds the service computation
   fixed and returns the first draw of every group, ignoring all
   scores. Under uniform permutation the first positions of any
   $k$ disjoint groups form a uniform ordered sample without
   replacement. With $w$ wrong programs the miss probability is
   $\binom{w}{k}/\binom{1408}{k}$. This also follows by counting
   $(w)_k(1408-k)!$ permutations out of $1408!$, with a falling
   factorial. At 16 retries this gives 28.317% against the
   all-permutation ranked 22.682% and guarded 25.461%. The comparison
   is post hoc and conditional on the pool and realized coins.
2. **Shared errors.** The registered fivefold triple test uses pooled
   wrong draws within each seed. Task composition matters. For one
   seed and task with $m$ wrong draws, write $u_i,b_{ij},t$ for single,
   pair and triple counts. Among ordered triples of **distinct indices**,
   the all-pass fraction is
   $(u_1u_2u_3-b_{12}u_3-b_{13}u_2-b_{23}u_1+2t)/[m(m-1)(m-2)]$.
   Subtract each pair collision once and add back two triple collisions.
   The minimum $m$ is 45. At native .50, the equally weighted mean of
   $t/m$ is .044003 versus .012583 on distinct indices. Their ratio
   is 3.50. Only 3/16 seeds clear fivefold this way. Distinct indices
   can encode identical strings. The positive registered within-task
   **pair** test remains evidence for dependence.
3. **Teaching precision.** Early passes the pooled majority rule at
   each visit. Only 1,003 of 2,482 programs admitted on public
   arities 5–8 are right. Every one of those four arities has a wrong
   majority when pooled across visits. The training data have at most
   one large card. This comparison isolates the arity range. It cannot
   estimate hidden-label precision. The service guard uses rotated .70 even
   when the teacher uses native .70 on cold queries.
4. **Forgetting.** On 172 initially covered cells with exactly two
   hits, early retained 95 at the final checkpoint and the privileged
   teacher retained 94. Conditioning on two observed hits selects
   partly on sampling noise. The registered retention veto stands.
   The separate retest intervals cannot resolve whether replay
   protected earlier solutions. No estimate of irreversible loss
   follows from the veto alone.

The exact budget is for one 96-task **scored** service. Both
supervised controls use twice the batch size at the same optimizer
step count. Runtime, label budgets, a different deployment volume,
unscored sampling and retuned optimizers are outside this comparison.

## Secondary calculations and batch sensitivity

**GPT-6.3-Astra, `dce37e5`.** Independent recomputation reproduced
all seed-level [coupling bounds](coupling.json), the 48 [retest
effects](turnover.json) and their intervals, and all eight
[all-permutation search means](shuffle.json) with a different
recurrence. Maximum discrepancy across these checks was below
$5\cdot10^{-14}$. The review checked the availability flags but
had no raw inference arrays. The two conditional interval methods
require independent draws across seed-task cells. Pseudorandom
stream checks cannot prove independence.

**GPT-6.3-Astra, `f1b4324`.** A separate review enumerated compatible
vote triples, recomputed the arity split and all 128 seed-by-service
conditional means. Maximum search discrepancy was below
$7\cdot10^{-16}$. All same-pool comparison signs agreed. The
[post-hoc counts](contrast_audit.json) reproduce with
`python -B -m research.llm_rsi.phase2.trial1.contrast_audit`.
[Tests](../../../../tests/test_rsi_trial1_contrasts.py) exhaust small
histograms and permutations. The extra contrasts have no place in
the locked test family.

[Archived prefix readback](prefix_audit.json) examined existing
logits without inference or grading. Every repeated legal prefix
among sampled and forced paths agreed. Including greedy produced
70,479 conflicts in 70,656 rows. In 849 rows a strict pair reversed
and in 709 the first maximum changed. No root conflicted. The
initial check combines all traces scored by the initial model,
including cross-evaluations. It failed on all 1,536 seed-task cells.
[The frozen rule](../scored.py#L106-L110) therefore removes all
checkpoints, including the 177 rows without a direct conflict.
Zero-valued order fields have no evidential content.

The [public probe](batch_probe.py) forced the same paths through
the same code at two batch sizes. Two clean GPU processes reproduced
[identical output](batch_probe.json). For the 96 one-large-card
development inputs, use the archived greedy and first sampled paths
of seed 3101, initial and early/5, stream 2902. Retain those 96 rows
at the front and repeat them to pad to 1,024. At the original batch
size, every active legal logit agreed with its archive, including
regrouped sample rows. Across sizes all 384 paths changed after the
root. The maximum absolute difference was .0625. Thirteen paths
changed a local first maximum, possibly involving ties. This
reproduces batch sensitivity under BF16 on this public fixture.
It cannot identify a kernel, establish that BF16 is necessary or
recover the missing order measurements.

For a public replay on the original GPU host, stage only the eight
worker modules listed in [the rehearsal](rehearsal.json) at their
package paths plus that JSON and `trial1/batch_probe.py` in private
scratch. Use the recorded runtime and `CUBLAS_WORKSPACE_CONFIG=:4096:8`.
Run `python -B -m research.llm_rsi.phase2.trial1.batch_probe` from
that package root. It verifies source, public task, manifest and
weight digests before use. The independent reviewer checked code and
receipts. Raw GPU and prefix files stayed on their respective hosts.
