# DMS single-point ddG benchmark — model comparison

Scored vs exp_ddg = −RT·ln(relative_affinity) (measured rows). Higher ρ = better.
leakfree_rho = pooled Spearman over rows the model is NOT leakage-flagged.

| model | n | pooled ρ | pooled r | mean per-ab ρ | leak-free ρ | leak cids | non-bind AUROC |
|---|---|---|---|---|---|---|---|
| esm_reg | 10719 | +0.525 | +0.500 | +0.506 (22) | +0.525 | 0 | +0.854 |
| ba_ddg | 10719 | +0.304 | +0.304 | +0.328 (22) | +0.307 | 4 | +0.708 |
| prompt_ddg | 10719 | +0.290 | +0.260 | +0.245 (22) | +0.284 | 4 | +0.686 |
| rde_network | 10719 | +0.224 | +0.208 | +0.228 (22) | +0.216 | 4 | +0.647 |
| foldx | 10719 | +0.185 | +0.179 | +0.176 (22) | +0.185 | 0 | +0.633 |
| ba_cycle | 10719 | +0.165 | +0.190 | +0.191 (22) | +0.165 | 0 | +0.638 |
| rde_linear | 10719 | +0.160 | +0.151 | +0.161 (22) | +0.160 | 0 | +0.627 |
| proteinmpnn | 10719 | +0.138 | +0.141 | +0.149 (22) | +0.138 | 0 | +0.603 |
