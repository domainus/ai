# 13B · the better teacher did not come from better self-judgment

**Public 6901 failed.** Qwen supplied 84 proposals in one pass,
756 generated tokens, 26,880 padded input tokens, 30.30 seconds for
the pilot. [Protocol and evaluator](ASSAY.md) at 7e5e3bc.
[Record](assay-6901.json) contains the raw offers, edits, program
decisions and hits. Each cell below counts correct searches out of
6,144 attempts. The 384 host tasks share 64 schemas. No independence
claim about attempts or significance test.

| Reset | Jury | G0 | G6 Self | Static | Pooled | Flat | Mean | Extra | Best possible in menu |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Direct | Strong | 2,983 | 3,221 | 3,175 | 3,175 | 3,223 | 3,306 | 3,526 | 3,496 |
| Direct | Short | 2,983 | 3,187 | 3,204 | 3,229 | 3,223 | 3,306 | 3,526 | 3,496 |
| Double | Strong | 2,860 | 3,149 | 3,171 | 3,171 | 3,150 | 3,212 | 4,237 | 3,239 |
| Double | Short | 2,860 | 3,124 | 3,159 | 3,157 | 3,150 | 3,212 | 4,237 | 3,239 |

All forecast directions held. Both Double programs changed solver
choice relative to Static, on 16 and 15 schools. The jump at round
three came from the same edit in every arm. The first divergent
Strong screen at round five left both incumbents in place. At six
Self and Static shared the incumbent. The former promoted offer 4
(403 jury hits) and the latter offer 3 (389). The Short arms already
promoted different rules at five. This checks the required causal
difference separately from the automated endpoint checks.

No arm of Self reached three pass@1 increases. Strong Double G6
reached 51.25%, 82.33%, 97.14% on pass@1,4,16 and D*=9. Mean
reached 52.28%, 82.81%, 97.14% and 9. Even with the answers a
selector could obtain at most 52.72%, 83.37%, 98.18% and 9,
optimizing each endpoint separately. No invalid witness. Extra
matches panel allocations across the full 16-attempt deployment.
For just one attempt per task the same fixed panel cost would buy
16 times as many additional steps per attempt. No timing parity.

## What Double actually tested

An independent GPT-6.3-Astra source reviewer showed that replacing
each teacher by its chosen plan ID preserves Double. A judge can
win by reranking those plans within one school. This does not require
a transferable change in how a new solver is built.

[Follow-up](exchange.py) · [data](exchange-6901.json). Post hoc, in
each batch of eight, score each teacher over four schools, discard
their plans, and send a single winning teacher to the opposite four.
Swap halves. Recreated only the public probes, checked all 64
digests and the original choices, and indexed the existing transfer
table. No new model draws or exam attempts. The evaluator sees no
destination results. Teacher programs remain coupled across schools.
Strong Self reached 2,909, ahead of the original 2,815 and Static
2,884 but behind Mean 2,919 and Flat 2,924. Short Self reached 2,800.
All these judges have D*=7. Even the best teacher per destination
half with hindsight reached only 3,184.

The direct menu also fails an extreme test. Allow the choice to
vary by **school and rung** using answers for all 16 attempts.
Summing those cell maxima yields 3,645, four short of the required
3,526 + 123 against Extra. The same relaxation for Double gives
3,288, below the 3,335 needed against Mean alone. These are exact
sample limits for those menus and budgets. A compiler that can
build new solvers, or a different deployment cost, changes the limit.
No private access. No advance.
