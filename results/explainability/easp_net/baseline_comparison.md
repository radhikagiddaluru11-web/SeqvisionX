# Phase 2: Baseline Investigation & Selection (`opt_easp_net_v2`)

| Baseline | Mean Baseline Prob | Mean Completeness Error (50 steps) | Mean Completeness Error (100 steps) | Behaviour & Limitation |
|---|---:|---:|---:|---|
| `zero` | 5.51% | 4.218e-03 | 3.331e-03 | Sets embeddings=0 (`<PAD>`) and normalized tabular/cont=0; crosses `ReLU(num_proj)` kink near 0 causing ~50x larger quadrature error at 50 steps. |
| `padding_aware_median` | 5.45% | 4.221e-03 | 3.344e-03 | Uses `train` median tabular features and masks padding strictly at `~mask`; still compares real events against `<PAD>` embeddings. |
| `train_reference` | 4.89% | 1.828e-04 | 1.255e-04 | **Selected Primary Baseline:** Uses typical `view + unknown` embeddings, `train` median step kinematics at valid indices (`~mask=0`), and `train` mean tabular vector; avoids invalid `<PAD>` tokens and yields lowest completeness error. |
