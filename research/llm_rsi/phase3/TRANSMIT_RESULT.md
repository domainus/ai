# 14B · action changed more often than value improved

[Plan](TRANSMIT.md) at `62f94ce`. [Public transfer](transmit-7002.json)
on six fresh cohorts with the [7001](self-update-7001.json) histories.
No history revision or new private data. First matched Self's reloaded
inputs on their first possible divergence. The G0 equivalences held.
Eight focused tests passed. Six Qwen batches added 36 draws, 11,520
padded prompt tokens and 360 output tokens. Total elapsed 47.96 s.

| Evidence and change | Different roots vs Static / 96 | Self / 9,216 | Static | First | Self pass@4 | Self pass@16 |
|---|---:|---:|---:|---:|---:|---:|
| Full raw | 6 | 4,692 | 4,738 | 4,703 | .8293 | .9809 |
| Full teacher | 12 | 4,670 | 4,650 | 4,673 | .8281 | .9774 |
| Full student | 4 | 4,787 | 4,753 | 4,707 | .8340 | .9809 |
| Full both | 8 | 4,740 | 4,760 | 4,749 | .8330 | .9774 |
| One raw | 1 | 4,615 | 4,615 | 4,597 | .8193 | .9740 |
| One teacher | 10 | 4,559 | 4,575 | 4,615 | .8165 | .9688 |
| One student | 0 | 4,608 | 4,608 | 4,552 | .8191 | .9757 |
| One both | 8 | 4,521 | 4,439 | 4,526 | .8119 | .9740 |

**Failed.** Both missed the predicted 12 different choices in
each setting. Changing the transfer in Self itself changed 21 roots
in Full (+48 successes) and 31 in One (−94), confirming the predicted
loss in at least one setting. First beat Self in Both by nine and
five starts respectively. D* was seven for every entry above. The
stronger step at student transfer alone had a positive Full contrast
and *zero* different choices in One. No setting passed.

The signal cannot be diagnosed from coefficient distance alone.
These results address transfer through two fixed maps. They do not
tell us whether the original edits were learning a useful direction.
The next experiment should give the system credit for the actual
effect its teaching has on fresh solvers. Preserve First, Static,
G0, and the fresh reset. The public monitor remains retired.
