# 39A · Public check of search pressure in retained lessons

This is a diagnostic, outside the advancement gate. [SIEVE](SIEVE.md)
predicts how a teacher trained on its own easiest examples can stall.
For Qwen we transfer just the direction of the clean width effect.
Noise has a different role here. With few true partners, broadening the
search can greatly improve precision. We predict a reversal under noise.

## Fixed before 9148 and 9149

Use the [public field matching task](SCOPE.md) and
[whole migration scoring](CARRY.md). Each public SQL check inserts
two descriptors with the same code after private normalization to
business roles. A unique constraint on (code, role) rejects the second
row exactly when they mean the same thing. Use vector equality, check
128 cases literally with SQLite. The exercise is a simulated legacy
service with one collision bit. It is different from the deployment
oracle, which checks an entire unseen assignment.

In key 9148 permute the 3,072 descriptions on folds 0–3. Take the
first 1,536 as successive anchors, 256 per visit. For each one request
all 3,071 ordered partner bits. Use the same 4,717,056 answers per arm
and regime, shared across arms. In Strong they are exact. In Blind flip
each independently with probability .04. Reciprocal questions count
twice. Shuffle approvals once per anchor, independently of both truth
and the scores. A prefix of length m gives up to m choices. Each arm
keeps one pair for every anchor and retains all such pairs.

For each pair of row vectors x,z use the frozen Qwen layer-12 features
of dimension d=128. Start at P=I. For a book of M pairs set

    D = d/(2M) sum (x-z)'(x-z)
    U = inverse(D + .15 I)
    P proportional to U [sum(x'z + z'x)] U, Frobenius norm sqrt(d).

Use the similarity xPz' divided by the geometric mean of xPx' and
zPz', flooring each factor at .1. P can be indefinite. Random takes
the first approval, Easy4 / Easy15 / Easy maximize the current similarity
over a prefix of four, fifteen or the full list. Half replaces Easy
with Random by a fair per-anchor coin. Hard minimizes similarity.
Raw maximizes using I. The list in Strong always has length fifteen.

After all visits, score the initial and 42 trained heads on fresh
public key 9149, fold 7, 192 clients per rung and 16 independent
tries, sharing draws. Use exact two-sided matching, normalized score
scale, pass@1/4/16, greedy success, highest rung at 50% @1 and signed
acceptance gap plus false approvals. Acceptance requires agreement
with independent row maxima on both sides. No practice data enter
deployment except the retained matrix. Store the packed outcomes and
partner indices. Verify proposals, fits and metrics against them.

* Strong G6 pooled @1. Random beats Easy15 by over six percentage
  points. Half beats Easy by over two. Hard beats Easy by over six.
  Random > Easy4 > Easy15.
* Blind G6. Easy beats Random by over fifteen points of cumulative
  pair precision and twelve points of pooled @1. Easy > Easy4 > Random
  on pooled @1.

The development probe on key 9111 used clean choices, no repeated
unordered pairs, flips **after** selection and 48 greedy clients per
size on fold 4. Random reached about 76% and Easy about 57%.
Blind here is a much harsher, prospectively distinct test. Without
selection the ratio of expected clean approvals to expected approvals
is 14.4/(14.4+122.24) in Blind (this ratio alone does not give the
exact mean of a per-anchor precision). The new word-level Qwen view
9147 is cached separately for a later limited-budget teacher. It
has no role in this pilot.

Run the modules `sieve_trial` then `sieve_check` in
`research.llm_rsi.phase3`. One public key, no sealed access or
claim of recursive improvement.
