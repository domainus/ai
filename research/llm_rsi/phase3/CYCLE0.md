# Cycle 0 · one good repair rule, no compounding

**Public gate failed.** All four methods selected the same fifth proposal
on their first update. It solved 990 of 1,152 transfer attempts, up from
456, and covered all 72 graphs in 16 tries each. The learned tester
changed which cases drove later updates. It finished 31 single-start
successes behind the fixed tester. No sealed tasks were made or scored.

[Design fixed before the model run](DESIGN.md) · [single pass, seed 5101](pilot-5101.json)
· [devices and model revision](inventory.json) · [recount](recount.py).

| Public monitor | Hits at G0 → G1 → G2 → G3 → G4 → G5 | Final pass@4 | Final pass@16 | D* | Improve / score seconds |
|---|---|---:|---:|---:|---:|
| Strong jury | 456 → 990 → 990 → 990 → 990 → 990 | 97.53% | 100% | 72 | 31.0 / 8.1 |
| Flat G0 search | 456 → 990 → 990 → 990 → 990 → 990 | 97.53% | 100% | 72 | 32.4 / 10.8 |
| Static loop | 456 → 990 → 990 → 1029 → 1029 → 1029 | 98.84% | 100% | 96 | 32.5 / 8.5 |
| Adaptive loop | 456 → 990 → 990 → 1004 → 998 → 998 | 98.08% | 100% | 96 | 29.7 / 7.9 |

The first winner was `-4TG +4AA +4GA +4DS +4BH +4OA`. It rewards
older vertices, among other effects. The flat control found it with
no previous feedback. The strong arm then made no solver changes.
The adaptive arm had two positive transitions. Both miss the required
three. At G1 the 96-vertex rung had 95/192 hits, one short of D* = 96.
The static and adaptive finish with 118 and 108 hits there.

**Validity and selection differ.** Every claimed solution passed the
independent edge scan and every rejection failed it. At update 3 the
adaptive scout predicted +5/54, the jury saw −4/108 and transfer gained
14/1,152. At update 4 the scout predicted +7/54, the jury saw +6/108
and transfer lost 6/1,152. Even the exact public jury measures a finite,
different graph population. These are descriptive disagreements.

Each arm used 30 draws, 15,360 prompt tokens including padding, 1,290
output tokens including fixed delimiters, 16,620 model forward positions,
7,560 development restarts and 6,912 monitor restarts. Each generated
program used distinct feature letters before crossover. Token log
probabilities in the record condition on the grammar. Each row has a
fresh per-call KV cache. All arms used identical paired random streams,
without reusing generated sequences or solver results. Total wall time
was 175.3 s including setup. One seed supports no significance claim.

## Execution

Bazzite had an RTX 5080 with 16,303 MiB and SM 12.0. Its scanned caches
had no ready small instruction model. The 128 GiB M5 Max had larger
Inkling and Cyber-Frost variants. We fetched the pinned Qwen3 4B MLX
checkpoint and ran on the Mac. The short standalone decode reached
34.0 tokens/s. Device probes in the inventory measure isolated kernels.
No such figure discounted the logical comparison.

From the repo root with Python 3.12 and NumPy, run
`python -m research.llm_rsi.phase3.recount` to verify the saved choices,
history hash, hit estimates, work totals and gate. This requires no model.
The counts alone cannot certify raw witnesses. A fresh public run in a
source copy without the result file needs a C++17 compiler and MLX.
Use a private temporary directory and set TMPDIR, TMP and TEMP to it.

```sh
bash research/llm_rsi/phase3/fetch.sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
  uv run --no-project --with mlx-lm==0.32.2 --python 3.12 \
  python -B -m research.llm_rsi.phase3.pilot --seed 5101
```

The checked-in result is exclusive-create. Use the recorded software
versions to minimize drift. Timing fields vary across runs.
