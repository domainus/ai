# Cycle 18 · Exploratory calculations

These are design decisions on artificial permutations. The
[registration](CYCLE18.md) separates them from forecasts,
neural training and scoring. [Output](PILOTS.txt) preserves
the original console values in execution order. No neural
checkpoint, real task table, test key or ladder informed the runs.

## How the design changed

[The first pass](pilot.py) used 256 uniform random permutations,
factor four on guessed edges, ticket rounding, and slope 150.
Columns show the mean correct probability on exposed rows,
correct probability on the missing row, fraction of missing
row modes correct, fraction with true missing mass under .01,
analytic missing hit in 64 draws and fraction of lists with
a pass. Each line inside an array is one visit. Exact integer
weights can grow large on the naive arm. This first attempt
used a fixed guessed order rather than the registered random
tie order. Its wide list used every label with a declared tie
winner. The first visit of Scan randomizes the three roles.
Draw samples the first two roles from tickets without allowing
them to coincide. Draw1 does so on the first visit only.

At six visits Pair gave only .36335 visible mass and .22375
missing mass. Triple reached .43478 and .23725, Wide .48495
and .23027. Identical singleton observations under the two
assumptions gave .99275 and .27227 missing hit in 64 draws.
The correct first mass hardly changed. Optimizing long-run
precision appeared inadequate for identifying eight initially
plausible answers in six visits.

[The schedule pilots](schedule_pilot.py) use floating-point
edge weights, full permutations with a uniform prior, no
ticket rounding and no continuation model. The first sweep
used 192 permutations at each of slopes 150 and 30 with
the same underlying permutation sample. Values after the
strategy name give the same six measurements at visit six
and the fraction of rows still on the broad schedule. Then
come the six missing probabilities. Cold followed by an
integer counts how many initial visits use broad lists.
The first sweep put sixes first, used index ties and the
sum of marginal maxima for adaptive schedules. It allowed
the Wide tie as above. Two initial broad visits and four
Pair visits gave .60663 missing mass at slope 30 versus
.38790 for Pair and .50127 for Broad throughout. Both the
two-visit choice and the main slope used this information.

The next sweep used eight blocks of 128 artificial
permutations with cyclic ties, sevens first and a strict
favorite for Wide. The Switch mean at six visits was .61190
on the missing row against .39949 Pair, .50096 Broad, .125
Separate and .28775 Fast. A further 512-permutation check
reports visit-six conditional and observed log ratios divided
by the proposal count and the scale floor, then the fraction
of favorites outside the true pair. Switch gave .62867
conditional evidence on this scale, Broad .31385. These
values informed the registered thresholds. Combining the
three floating sweeps in one script reproduced their complete
printed outputs byte for byte. Their cyclic input order treats
the guessed labels as the identity, drawing random truths.

Run from the project root with the experiment environment.

```sh
python -B -m research.llm_rsi.width.pilot
python -B -m research.llm_rsi.width.schedule_pilot
```

During theory exploration we also evaluated the known-bonus
singleton and pair crossover by scalar bisection, and compared
fractional-moment bounds on the false matcher's hit rate.
At slope 30 even the .35 power bound summing all rival
permutations exceeded one. The sharper .37631 forecast
isolates the cycle through the missing input and tests a
count in its moved rows. The integer certificate will be
a separate pretraining milestone.
