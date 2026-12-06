# Phase 11.5: Prefix Progression Robustness Report (`val` Complete 4-Stage Sessions)

**Evaluated Cohort:** `n=80` validation sessions (`320` prefixes across `20/40/60/80%`).
**Future-Event Leakage Guard (`prefix_len` truncation on `n=16` sessions):** max diff = `0.000e+00` (`PASS`).

| Transition | Mean `|Δp_hyb|` (Max) | Feat Cosine Mean (Min) | Feat Spearman Mean | Top-5 Overlap | Shared-Prefix Event Cosine | New Event #1 Driver Rate |
|---|---:|---:|---:|---:|---:|---:|
| `20%->40%` | 0.0484 (0.4080) | 0.6944 (-0.2978) | 0.6146 | 69.5% | 0.6277 | 67.5% |
| `40%->60%` | 0.0343 (0.3568) | 0.8211 (0.1512) | 0.7306 | 75.8% | 0.7965 | 68.8% |
| `60%->80%` | 0.0317 (0.3450) | 0.8523 (0.1201) | 0.7893 | 75.5% | 0.7885 | 77.5% |