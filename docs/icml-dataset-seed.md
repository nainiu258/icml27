# Dataset seed for the ICML-direction work (§11 of the paper draft)

`icml-dataset-seed.csv` contains **45 raw, per-round on-board measurements** extracted
verbatim from `/tmp/k230bench/attn_ab.txt` (the `attn_ab.sh` A/B script on K230). It is
the only complete raw per-round log preserved from the sweep; everything else in the
paper is reported as aggregated tables in `rvv-register-aware-codegen.md`.

Schema: `family, shape, bias, budget_point, round, time_s, checksum`.

- 15 configurations = 5 (family, shape, bias) x 3 budget points (`L=1/4/8`)
- 3 alternating rounds each
- checksum is the output sum; identical across all budget points for every shape,
  which is the numerical-correctness check
- `time_s` is per-forward wall time (`CLOCK_MONOTONIC`), CPU0-bound, static binaries

This is a **seed, not the dataset** described in §11(1). Missing for a real ML study:

- a shape grid instead of 2 shapes per family
- static features (live-set size, FMA count, access contiguity/stride,
  conversion-chain LMUL lock, probed `B` and `VLEN`)
- all other kernel families' per-round raw logs (only aggregated tables survive)
- a second target core for cross-core generalization

Do not treat the aggregated tables in the paper as per-round training labels; they are
means over alternating rounds, not independent samples.
