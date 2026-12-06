# Phase 4: Hybrid Prefix Progression Report — Session `458133649_1` (`val`, target=`1`)

| Stage | Prefix (`k`) | Observed Sequence | Hybrid Prob | EASP Prob | LGBM Prob | EASP Delta (Logit) | LGBM Delta (Logit) | Event Cos vs Prev | Feat Cos vs Prev | Completeness Err |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 20% | 2 | `view -> view` | 0.0401 | 0.0478 | 0.0388 | +0.0106 | -0.5741 | — | — | 3.153e-06 |
| 40% | 4 | `view -> view -> view -> view` | 0.0370 | 0.0340 | 0.0376 | -0.0479 | -0.6032 | 0.305 | 0.919 | 2.237e-06 |
| 60% | 6 | `view -> view -> view -> view -> view -> view` | 0.0717 | 0.0603 | 0.0739 | +0.0367 | +0.0046 | 0.662 | 0.028 | 6.555e-06 |
| 80% | 8 | `view -> view -> view -> view -> view -> view -> view -> cart` | 0.3697 | 0.3689 | 0.3699 | +0.3633 | +1.7009 | 0.545 | 0.236 | 4.640e-06 |