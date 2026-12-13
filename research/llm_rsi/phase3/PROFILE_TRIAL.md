# 19B · Can a solver teach a better learning rule?

Tier 1, public 7502, one pass. 19A grew for six steps but used a fixed
rule to turn solved examples into a map. A static soft fit won.
Now evolve the update that estimates those examples and that map.
Then measure whether it can **teach a replacement** after removing
both the map and all inherited code. No sealed data or inference.

## Intervention

Use [the paired generator](DIALECTS.md), d=12. Each school gets a new
unknown orthogonal map. From a checked source take the profile sum
divided by 3 plus its residual length squared, or zero on a miss.
Use [marginal row log odds](profile_bp.py) L to initialize destination
worker fields. Repeat three times.

1. Compute soft assignment p by six damped sweeps on the current
   field H. Form the soft profile c = Zᵀp. Fit the partial polar
   factor of the 19A statistic using these sums over **other**
   examples in this school. This exclusion is for the current step.
   Previous steps permit indirect influence.
2. Compute local estimate c/(3+ρ), transferred source estimate and
   per-worker projections S,C. Use six base terms L,H,S,C,
   p−1/m and (p−1/m) times squared row norm divided by 3+ρ.
3. G0 uses 0.25L+S+0.5C. A new update may add products of one term
   and one diagnostic (concentration, cosine agreement, two vector
   lengths, disagreement norm, m/16). Its output becomes the next
   H clipped at ±6. Search with the last field. Use the same
   4-sweep search and independent exact assignment check as 19A.

Qwen3-4B-Instruct-2507 proposes six such products per round with
a fixed prompt. Append unique terms to the menu. Candidate coefficients
minimize mean within-case squared error across all three states of
each admitted case, plus .005 times the squared coefficient norm.
Target = Z Zᵀy/(3+ρ) with y the indicator of an assignment. It is a
local teaching signal, with no optimality claim for inferred labels.
No examples defaults to G0.

## What varies and what stays fixed

Six rounds. Three new schools of 24 examples for training and two
disjoint schools of 24 for the contest each round. Destinations have
18 slots, 4 jobs per worker and 14–18 workers per slot. Keep the
proposed rule only for a strict increase in verified contest hits
over the incumbent. Accumulate training states. Two parallel modes.

* **Ceiling** admits the same constructed assignments on every arm,
  including misses. Only the states can change when switching
  teachers under the same product menu.
* **Checked** admits only returned assignments passing the task
  checker, so teaching also changes which examples enter the fit.

Self collects states with its current rule. Static always collects
with G0, still fitting and testing a new rule every round. First
keeps the first fitted teacher after round one, independent of
promotion. Additional Self arms allow all products, none, or a
random permutation prefix of exactly the same unique count as Qwen.
They test the contribution of the grammar choices separately from
feedback. Every comparator can use the identical bank of Qwen
drafts, including when it discards them.

**Rebuild.** Each checkpoint acts once as teacher on the same three
fresh schools. Fit a blank replacement by the same regression on
only these states and eligible answers, using the same seventh
Qwen menu across parents. Discard the parent and all its earlier
training data. No contest here. Record all programs, coefficients,
teaching receipts and replacement identities before scoring.

**Direct and Rebuild evaluation.** For each of 16 fresh schools
infer a new map on 24 fresh cases (18 slots, 4 jobs, m=16). Use six
more sweeps on final fields to form the all-example partial polar
factor. Freeze it. On each independent target (28 slots, 5 jobs,
m=12,15,18,21,24,27,30) repeat the three updates using that fixed
map. No targets ever feed the map or other targets. Report pooled
pass@1,4,16 from 16 paired starts per target and the largest m with
at least 50% pass@1. Record per-school outcomes and map alignment.
All internal successes require a valid witness. No graded proxy.

## Costs and failure

All training arms get the same 36 proposed products, 432 collection
cases, 288 contest cases with two evaluations each, three updates,
six sweeps per update and 2b worker selections per destination
attempt. Each replacement gets six more proposals and 72 cases.
All draws charge six padded 320-token prompts and three generated
tokens per prompt. Identical programs on identical data share work.
No shared trainable prefixes. Log elapsed time, raw draws, proposal
log probabilities, actual selections, scans and forks. Dense fit
costs depend on retained rows and number of coefficients.

Also compare Direct with hand-set Local, Row, Bridge and Blend, and
both G0 references with 4b selections at deployment. This grants
100,352 extra worker choices, exceeding the 38,880 destination
choices plus 19,008 source choices for one training and replacement
path. Search alone does not price neural calls or matrix algebra.
Use this as a budget stress test. Static is the matched loop control.
No exact FLOP equality or general hardware speedup is claimed.

A positive screen requires both modes and both tests to have ≥3
strict increases at each of pass@1 and @4, and G6 to beat all
corresponding controls by ≥2 points at both, strictly increase
the 50% rung, and preserve @16. Compare each component even on
failure. A win against Static alone cannot establish the necessity
of repeated revision. A win in Checked alone can be explained by
obtaining more labels. A win here would require replication and
independent review before considering a sealed exam.

Development used separate keys 750230–237 and 750260–271 to check
costs and plausibility. With all products and no contests, a fixed
G0 teacher was competitive. No development result is held out.

Run `python -m research.llm_rsi.phase3.profile_trial` from the repo
root with the Phase III MLX environment and the public key unspent.
