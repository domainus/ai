# 40A · Better examples at each step. Worse questions than random.

[Plan](CASCADE.md) at a634245f. [Exact replies](cascade-strong-9159.json)
and [4% flips](cascade-blind-9159.json), public 9159–62. One training
draw, two new schools, identical test vendors. No sealed access.
**Both failed.** All six steps improved pass@1 and pass@4 even after
the solver reset. A fixed question schedule gave a better final result.

## What did transfer?

Each program wrote 4,096 unverified positive examples per school.
The student fitted two kernels to those examples. It never saw the
program or the SQL answers. Percent exact whole migrations, averaged
over the two schools and seven widths. The last column is the fraction
of proposed examples that really were aliases.

|Program|Clean @1|@4|@16|True examples|Noisy @1|@4|@16|True examples|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|G0|35.61|42.07|46.58|49.52|35.61|42.07|46.58|49.52|
|G1|51.53|57.68|61.16|72.49|48.25|54.79|58.52|69.93|
|G2|54.74|61.29|64.62|81.48|51.67|58.74|62.24|77.87|
|G3|57.92|64.42|67.75|85.28|56.75|63.30|66.93|82.80|
|G4|59.39|65.78|68.90|87.90|56.99|63.58|66.78|85.83|
|G5|62.33|68.49|71.47|89.31|60.50|66.97|70.13|87.00|
|G6|63.86|70.69|74.48|90.80|61.76|67.66|70.72|88.02|
|G0 ×4 search|42.01|46.31|49.67|49.52|42.01|46.31|49.67|49.52|
|Repeat Random|54.95|62.01|65.29|78.66|56.47|62.92|66.22|80.02|
|Freeze4|61.53|67.95|71.02|89.03|59.19|66.12|69.61|87.23|
|Fixed|61.28|67.74|71.06|90.00|55.48|62.05|65.89|85.96|
|Random|65.28|71.33|74.52|91.03|64.09|70.19|73.18|88.66|
|Batch Random|66.01|72.20|75.41|92.59|64.61|70.76|74.11|89.32|
|Batch Fixed|64.95|71.69|75.19|92.05|64.73|70.52|73.55|90.03|
|Batch Live|64.76|71.88|75.37|91.87|65.15|71.71|75.00|90.17|
|Confident|60.28|65.70|68.19|83.40|63.14|68.94|71.95|84.92|

The two G6 programs gained 8.91 and 5.29 points at @1 over
the best repeated rule. G6 greedy was 66.11 and 64.32 vs Repeat
Random 58.22 and 58.74. D* rose from 8 to 12 at G1 and G2
respectively. A single row fitted to all random answers also reached
12. G6 reached 47.0% and 43.6% at width 16. The width gate failed.

## Which part actually helped?

The 1,152 questions from Live hit **786 and 765** true matches.
Random hit only **291**. Random still won by 1.42 and 2.33 points at
@1 with the same number of questions, fits and graph passes. Giving
all Live answers to the first fit improved the result too. Confident
also beat noisy G6. These last two are explicit vetoes on the
interpretation even though the automatic gate omits them. Five of
six forecasts held with clean answers, four with noise. Both missed
the adaptive lead, and noisy G6 missed .89 example precision.

The effect varies by school. Clean G6 lost to Batch Random by
4.22 and 0.08 points at @1. Noisy losses were 4.75 and 0.94.
Even the noisy G6 gain over Repeat Random splits into −0.80 and
+11.39. All four gaps use the same vendors. Variation across
training runs remains unknown. Seconds from source fit through
scoring all arms were 54.56 and 57.07. The G6 lesson writer took
0.44–0.54 s per school, Batch Random 0.41–0.60. No new LM calls.

G6 pooled acceptance minus exact was +1.28 and −1.18 points, with
10.85% and 9.56% false approvals per attempt. The worst absolute
gap across widths and schools was 17.97 and 22.88 points. Even G0
failed at 20.12. At clean G6, first school, width 20, the monitor
predicted 29.9% success on average, approved only 9.3% above its
half threshold and saw 27.3% exact. Mean calibration and threshold
acceptance differ. Keep the acceptance veto.

## Limits and checks

Gemini 4 Neon (High), independent read-only audit of a634245f,
confirmed the excluded-edge identity. It removes one row only.
Repeated word differences and previous self-scores remain. The
auditor points out cancellation for extreme artificial scales.
The recorded executions completed without an invalid denominator.

The audit also isolates a missing control. Repeat saw the initial
graph only during fitting. Freeze4 used just 768 answers. Both
reuse a check on unfamiliar later inputs. Test a shared row trained
across all six depths on all replies, including those of Live.
There are 5,760 true pairs per room before restricting to the menu,
so 4,096 represents 71% of them. The rooms share vocabulary and
template geometry. The fresh solver only learned from proposed
pairs. It never wrote its own tests. No result yet establishes
improved autonomous teaching or a new vocabulary frontier.

Twelve focused tests passed. [Replay](cascade_check.py) reproduced
the programs, lessons, calibrations and gates, checked every training
answer against SQLite and sampled deployment rows. Keys and raw
outcome bits are in the two files linked above. Ledger 322–323.
