# Cycle 5 · Can verified transitions start a new skill?

Registered before any trials on this task and before reading the fourth
study's scores. A [public training diagnostic](diagnose.py) from Cycle 3
found that every new (seed, opcode, incoming state) cell appeared in
proposals. Of 640 cells, 39 never had a locally correct proposed step,
92 lacked a valid path and 104 lacked an admitted valid winner. Even
the perfect program verifier had 82 cells with no correct path. These
diagnostics use no holdout data. The question here is whether ensuring
that correct targets actually reach the optimizer suffices for repeated
OOD gains.

## A sharp training prediction

For a new first transition let p be the policy probability of its two
valid aliases. On each proposal draw from the policy with probability
1−η and uniformly from all 16 tokens otherwise. Let q=(1−η)p+η/8.
A verifier sees only this transition. Use the [Cycle 4 panel](../dependence/CYCLE4.md)
with fresh independent calls **between** candidates, correlated votes
**within** a candidate, and separate private coins. Let a and f be
the exact probabilities of admitting a correct or incorrect transition.
Admit the first passing candidate. With no passes, skip its CE target.
The chance of training on a correct transition from a slate of N is

    τ(q,N) = a q Σ_{i=0}^{N−1} [1−a q−f(1−q)]ⁱ.

This is the sum of disjoint first-pass events. Increasing q can only
move a proposal from wrong to correct. Couple the grade with one uniform
coin per proposal, using thresholds f and a with f<a. The change cannot
replace a correct winner by an incorrect one. Thus τ≥τ(η/8,N).

Each newly exposed cell gets 60 designated slates. Across 16 seeds,
five steps and eight states, the chance that **all 640** cells receive
at least eight correct CE targets is at least

    [1−P(Binomial(60,τ(η/8,N)) < 8)]^640.

Condition on the history and training inputs in each round, use
independence of the proposals and panels within that round, then iterate
the conditional lower bounds. The bound is sharp for arbitrary policies
that put zero mass on correct states at first exposure. It is an infimum
for unconstrained logits. At η=1/2 it is about 0.92816 for N=7 and
0.99282 for N=8. Width eight is the first to guarantee 99% in this model.
At width eight the 99% exploration threshold lies strictly between
0.49158282 and 0.49158283. This is a training target count, with no
guarantee of learning, useful composition or protection from false targets.

## Public curriculum and optimization

Seeds 401…416. Start from the same 24,224-parameter causal Transformer
with 128 AdamW warm updates on additive opcodes 0…2, learning rate 0.003,
lengths 3…5, start state zero. Independent Cycle 5 streams. Use the
public permutation task with namespace `domainus-rsi-c5/j/x` in place
of Cycle 4. Transition j≥3 maps x to the zero-based lexicographic rank
of SHA-256 of those ASCII bytes among the eight possible x. The two
tokens encoding any state differ by eight. The first input token is
8j+x for the supplied start state x. Later inputs use the preceding
sampled state as before.

- At g=1…5 expose j=g+2. Make 60 prompts per start state with j first.
  Add 420 rehearsal prompts with independent uniform start states and
  first opcode uniform on 3…j−1, or 3 at g=1. Retain a designation bit
  for the original 480. The remaining four steps are iid additive opcodes.
  Shuffle prompts before training. Issue eight complete proposals for
  every prompt. Only the first output mixes in uniform exploration.
  Record the base and sampling log probabilities, exploration mask,
  first-step logits, programs, all panel votes, scores, indices and
  training masks. Use common random numbers across counterfactuals.
- For each selected program retain the old-to-new token KL on every
  active prefix, including all rejections. CE applies only on admitted
  tokens specified below. Always include 270 fresh, fully labelled,
  length-five additive anchors from zero and use CE and KL at every
  active position there. Keep β=1/2, 18 batches of 50+15, normalization
  over all active tokens, and a new AdamW optimizer per generation at
  0.003. The verifier's raw top-grade channel uses the preceding number
  of valid returned candidates in its own task (initially 450). The
  195-vote rule depends only on middle counts, which are invariant to
  this feedback. All arms update through generation five. No tuning.
- **local50** is the sole candidate. Judge the first transition with
  η=1/2 and apply CE to just that admitted token. **local0** and
  **uniform** set η to 0 and 1. **frozen_local50** proposes from the
  warm model with η=1/2 and keeps a separate evolving student, KL
  reference and feedback. **perfect** uses the exact public first-step
  verifier with η=1/2 and the same mask.
- **first50** judges the full path with η=1/2 and trains on the first
  admitted token only. This controls for CE scope. **whole50** and
  **whole0** judge the full path, retain CE for all five tokens on
  admission and use η=1/2 and 0. All panel arms execute 195 votes per
  candidate. Selectors receive scores only. Validity and true-class
  diagnostics are isolated from the loss and selection, except for the
  named privileged controls and the simulator producing noisy grades.
- **anchor_sft** and **full_sft** spend 224 batches of 65 fresh labels
  per generation on additive prompts and on challenge prompts
  respectively. For full SFT draw the new opcode with probability 8/15
  and a rehearsal opcode otherwise, with uniform start and additive
  suffix. Same AdamW settings and generation-specific curriculum.
  These are dense-compute controls with different label budgets. Keep
  the [same budget](../CYCLE1.md) of 22,140,518,400 dense Transformer
  FLOPs per generation, including complete ten-step generation, padded
  training and the full projection. Meter actual calls. Log grade draws,
  labels and time separately. No wall-clock or label parity claim.

## Independent exam

Use new private seed commitment
`631de339dda9a9409f598e6d630264d785b11af7177e512ceb8a40786a141725`.
Follow the [fourth ladder construction](../dependence/CYCLE4.md) with
this seed, a separately implemented Cycle 5 interpreter, start state
zero and the first 2, 3 and 4 positions of each random permutation
respectively. The 63 prompts include repeated and mixed new opcodes
at lengths 6, 8 and 10. No teacher or algorithm sees the exam during
training. No exam exploration. The independent oracle scores fixed
choices only, after the freeze. Keep public-only staged training, OS
sandbox, exclusive journal, two fresh-process training and scoring
replicas, SHA-256 source, checkpoint and trace receipts, full access
accounting, replay and retirement. An incomplete opening cannot be
silently repeated.

Report the unselected model with 128 independent decisions per prompt.
For trained arms evaluate **whole** programs with the 195-call rule
at widths 8 and 64, including when training checked one token. For
perfect use privileged whole-program grades. The frozen initial
model also spends width 1+g on each decision under rank, cap, short5,
copy25, fallback (195 calls) and privileged perfect search with initial
channel state. Follow the Cycle 4 search accounting, telemetry, analytic
path mass, rank envelope, exact covered-item test and unbiased
pass@1,4,16,64. Report realized and expected gaps separately.

## Falsification

1. Require ≥8 correct admitted first targets in every designated
   local50 cell. Predict at least one local0 cell fails this count. On
   local50 use the logged policy probabilities to predict hits at N=7
   and 8 (first seven or all proposals). Compare predicted versus
   observed mean hit fractions for each of 80 seed-rounds and pooled
   over all 38,400 designated prompts, at each width. Require each
   absolute error ≤sqrt(log(2·162/0.01)/(2n)), n=480 or 38,400.
   Within widths the slate residuals are bounded martingale differences
   with conditional range one. Independence between widths is unnecessary.
   Width seven can succeed on a particular neural run. Its worst-case
   guarantee is below 99%.
2. **Transfer prediction.** At generation five, local50 exceeds local0
   in OOD coverage by at least 0.10 on the 16-seed mean, wins this
   paired comparison on ≥12 seeds and makes ≥1 strict rank-certified
   discovery on ≥12 seeds. Test all three clauses jointly. Separately
   report the contrast against first50 to distinguish local verification
   from exploration. Positive training exposure alone cannot satisfy
   this prediction.
3. Retain the eight initial accuracy calibration checks for copy25 and
   fallback and the simultaneous all-cell sampling audit. Keep all
   [Cycle 3 guards](../admission/CYCLE3.md), including the raw diversity
   floors, both conditional alias checks, |expected gap|≤0.10 at 8 and
   64 for every seed and generation, no endpoint mean pass@64 or coverage
   loss on any rung and at least one strict discovery per seed.
4. For promotion require all preceding tests and all five metrics
   (sampled pass@1,4,16,64 and exact coverage) on each of five successive
   increments and at the endpoint against the eight other unprivileged
   or supervised learners and five unprivileged searches. One family of
   90 one-sided paired sign tests, ties as non-wins, Holm 0.05 and
   positive means. Both perfect arms are diagnostic. Require independent
   adversarial audit before any promotion. No post hoc subgroup,
   gate replacement or ladder reuse.
