# 49C · The cost fell, then a joint build did better

[Public design and proof](FACTORY.md) · [24 factories](factory-9317.json)
· [compiler](factory.cpp) · [run](factory_trial.py).
The live discount beat its frozen version in all 24 factories on the
sixth pass. The best simple alternative tracked it closely. The effect
survived losing the programs, weakly, but required the same factory.
No learned change to the update rule. **Do not promote.**

## Keep the libraries

Average expected extra bill over uniform orders. The last column
instead takes 64 actual orders per factory and trims their unions.
All timings here are Mac compiler calls summed over all factories,
including input packing. Common G0 compilation cost another 0.42 s.

| Method | G0 | G1 | G2 | G6 | Seconds after G0 | Joint trim |
|---|---:|---:|---:|---:|---:|---:|
| Live | 38.95 | 28.72 | 26.71 | 25.58 | 2.36 | 22.82 |
| Fixed | 38.95 | 28.72 | 27.60 | 26.78 | 2.62 | 22.93 |
| Sqrt | 38.95 | 28.12 | 26.61 | 25.69 | 2.40 | 22.58 |
| Inverse | 38.95 | 30.59 | 28.43 | 26.33 | 2.62 | 22.66 |
| List | 38.95 | 35.35 | 34.29 | 32.90 | 3.62 | 22.39 |
| Whole, one pass | 38.95 | 26.71 | — | — | 3.84 | 22.91 |

Live and Fixed made identical first edits. The six passes took
966 million versus 1,038 million recipe probes. Live won only 15/24
against Sqrt. Their paired difference was 0.111 with a descriptive
standard error of 0.148 across these heterogeneous markets.

After seeing the order, pruning straight from all stock cost **22.21**
(0.86 s for 1,536 orders). Constructing directly cost 22.95 (0.12 s).
Even trimming the original G0 unions reached 22.57 (0.066 s plus
G0), beating trimmed Live, which reached 22.82 (0.041 s plus training).
The separate compiler's objective stops being appropriate when tools
can be dropped at link time.

## Keep the prices only

Recompute the marginal prices from the indicated bank, then rebuild
every row independently without any inherited library. Frozen uses G0,
root_sqrt uses the square root of G0's discount, list has no discount.
Each from_* first runs the named control, then extracts exactly the
same kind of marginal prices as Live. F averages the exact uniform-order
expectations of 16 new builds. Percentages and D* use the sampled orders.

| Source | F | pass@1 / 4 / 16 (%) | D* @1/4/16 |
|---|---:|---:|---:|
| list | 38.747 | 18.97 / 22.88 / 25.64 | 1/1/1 |
| root_sqrt | 29.337 | 28.78 / 31.77 / 33.71 | 2/2/2 |
| frozen | 30.448 | 27.46 / 30.70 / 32.78 | 2/2/2 |
| g1 | 28.444 | 30.44 / 33.40 / 35.15 | 2/2/2 |
| g2 | 27.688 | 31.92 / 35.03 / 36.81 | 2/2/2 |
| g3 | 27.532 | 32.32 / 35.40 / 37.20 | 2/2/2 |
| g4 | 27.436 | 32.51 / 35.65 / 37.39 | 2/2/2 |
| g5 | 27.383 | 32.60 / 35.75 / 37.48 | 2/2/2 |
| g6 | 27.316 | 32.74 / 35.85 / 37.58 | 2/2/3 |
| from_fixed | 27.863 | 31.55 / 34.64 / 36.50 | 2/2/2 |
| from_list | 29.189 | 29.50 / 33.15 / 35.60 | 2/2/2 |
| from_sqrt | 27.528 | 32.34 / 35.41 / 37.16 | 2/2/2 |
| from_inverse | 27.700 | 31.77 / 34.96 / 36.89 | 2/2/2 |
| from_whole | 27.866 | 31.51 / 34.58 / 36.26 | 2/2/2 |

A price-only handoff recovered 0.55 per order over Fixed in 19/24
paired wins. The gain against Sqrt was just 0.21, 16/24 wins, and
0.41 / 0.44 / 0.43 percentage points. No late half-percent record.
Only the record count and pooled tail gates passed. Seven-cell @16
lost to a control. D* at @1 remained two. These rungs pool the two
geometries. Eight-cell prices turned out easier despite more tools.

All 1,250,368 reset programs passed the independent stock and recipe
check. Their unions are valid by the union proof. No extra noisy
judge intervenes. The first CPU pass printed the same gate verdict
but failed to serialize a NumPy boolean, leaving an 82-byte prefix.
Converted the aggregate to a native float and encoded before opening
the file. The stored run used the identical key and thresholds and
took 158 seconds including builds, compilation and replay. One
exploratory run, no new trial drawn after the verdict.
