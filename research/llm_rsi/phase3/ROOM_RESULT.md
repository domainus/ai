# Failure alone was almost worthless once the cost laws were known

[One public screen](HEADROOM.md) at 705704c · [all 96 cost laws](headroom-6500.json)
· [integer program](opportunity.py). The forecast held. All 1,526
completed case proofs passed replay. Ten attempts timed out. Time
3.36 s, M5 Max. No controller training or private access.

Each probability averages over 24 portfolios, 16⁴ equally weighted
cost realizations and six uniformly requested pairs. The tie streams
are the entire population here. Each table entry counts favorable
outcomes out of 9,437,184.

| What the allocator knows | Pairs supplied | Probability |
|---|---:|---:|
| Generation order only | 2,611,392 | 27.671% |
| Fewest vertices first, tie by input position | 2,981,312 | 31.591% |
| Exact laws, fixed local rate priority | 3,340,992 | 35.402% |
| Exact laws, best order fixed before any outcome | 3,379,136 | 35.807% |
| Exact laws, optimal contingent plan | 3,384,256 | 35.861% |
| Actual individual costs disclosed | 3,412,948 | 36.165% |

The order by vertex count was added after the run. Reorder the
ticket rows by the recorded orders, stably, and sum the given-order
counts. The rate rule maximizes Pr(remaining cost ≤ h) divided by
E[min(remaining cost,h)] over positive h up to seven minus local
work already spent. Between completion times the numerator is
constant and denominator nondecreasing. Ties favor input order.
The optimal policy price includes *all* switching after a failure
and after early completion, even if it never resumes a paused job.

**The entire 5,120-outcome difference** comes from portfolio 24.
The first job costs two except on one ticket where it costs three.
The second always costs two. The third costs two with probability
10/16. The fourth always costs three. Do the first two, then the
fourth if three splits remain, otherwise the third. This buys three
certificates on 250 of 256 first-by-third ticket pairs. A fixed
order using the fourth as the third job gets 240 of 256. Any fixed
first three including the variable third job can achieve at most
(15 × 12 + 10)/256 if it also contains both first jobs, or 10/16
if it contains the fourth. No schedule completes four. Completing
three instead of two supplies two more requested pairs. Hence the
count difference is 10 × 16² × 2. Never pausing an unfinished job
already attains the optimal value in all 24 portfolios.

The best order has free knowledge of the laws, which a deployed
learner does not possess. Taking cost-estimation work as free
would erase the problem of learning. The 4.22-point gap above
vertex count leaves a more useful question. Can the learner
improve which evidence it buys to predict the cost of a new proof?
This finite bound says nothing about changing the available proof
moves, correlated projects, or receiving a partial proof as feedback.
