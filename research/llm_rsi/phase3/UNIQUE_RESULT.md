# 36A · A fixed test policy exposed the cost of the last guess

[Forecast and derivation](UNIQUE.md) locked in `cee6c305` ·
[44 development rows and three public transfer curves](unique-public-9092-93.json)
· [recompute checks](unique_check.py). Tier 1 only.

All six public checks passed. On 11 columns with five keys, the
default policy solved 40.91% of attempts. How much was due to the
decoder? On each schema's first trial the actual and conditionally
predicted scores were 42.09% and 41.94%. Even if the decoder then
received the key count and unlimited search, the conditional mean
reached only 48.53%. The 6.59-point difference is recoverable by
that privileged decoder on these histories. Different test histories
can change both numbers. This is a sample diagnostic with no claim
that the population ceiling is strictly below 50%.

## First deployment

Qwen3-4B wrote [two disjoint-role panels](unique-menu-9091.json),
32 programs apiece, in 32.40 seconds including hashing and setup.
Each panel used 14,336 padded prompt and 544 generated tokens. On ten
columns at 20 queries, rule 22 (`-4BR+1DZ+4LR+3VU|`) won among the
32 source scores. It got 59.08% @1 vs Balance 56.88%. The winning
alternative probability was .12, with 57.76%. These development
estimates reuse 32 schemas per rung. The second panel did not compete.

New public 11-column schemas, 22 queries per attempt. Each cell in
the first four columns is pass@1 over 1,024 schemas × 16 tapes.
Pooled retry estimates weight the four rungs equally. All entries
are percentages. D* on one attempt is four for every policy.

| Test writer | 3 | 4 | 5 | 6 | @1 | @4 | @16 | Inserts used¹ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Balance | 100 | 95.51 | 40.91 | 4.48 | 60.22 | 76.05 | 87.67 | 1,402,648 |
| Rate .12 | 99.99 | 93.64 | 38.63 | 4.33 | 59.15 | 75.45 | 87.40 | 1,413,411 |
| Qwen rule 22 | 99.99 | 97.56 | 44.82 | 3.93 | 61.58 | 76.32 | 86.57 | 1,397,140 |

¹Paid second insertions before full resolution. Each cap is 1,441,792.
All practice checks accepted. Thus single-attempt optimism was 39.78,
40.85 and 38.42 points. Maximum absolute first-trajectory prediction
error across all 12 cells was 1.02 points. Rule 22 improved pooled
@1 by 1.35 points, @4 by .27 and lost 1.10 at @16. Its advantage
at five keys reversed at six, where Balance solved 520 distinct cases
and rule 22 solved 474 at least once. This is a tradeoff across rungs,
not evidence for a within-rung probability inversion or a new algorithm
learning itself. The fixed Qwen rule is a control for the next test.

Public development and measurement took 7.76 seconds including
native build. [SQLite parity, deduction and intervention tests](../../../tests/test_rsi_phase3_unique.py)
checked every pair of rows up to their equality pattern for all
four-column schemas and three eleven-column schemas, and exact forced
bits on all five-column schemas for one tape and six budgets.
[Count tests](../../../tests/test_rsi_phase3_unique_law.py) also
check the two-level relaxation by enumerating all first and second
queries at small sizes. No private tasks or confirmation.
