# Evaluation overview: custom_regression

Cells: **median [Q1–Q3] n** over the explained instances (local methods) or a single value (global methods, n = 1). IQR = Q1–Q3, the middle 50% of the instances. ↑ higher is better, ↓ lower is better, — descriptive. n/a: the metric is not defined for that method (reason in brackets). **Bold**: best median of the column, local methods compared with local and global with global; IG is not ranked in Infidelity, AOPCR and Neighbourhood Fidelity (measured on its own network).

## Ground truth

Local methods: per instance against the perturbation truth; global methods (and PDP / ALE slopes): once against the ablation truth (retraining). The two truths differ, so local and global values are not directly comparable.

| Method | NMAE ↓ | KRC ↑ |
|---|---|---|
| LIME | **0.098** [0.053–0.137] n=30 | **0.6** [0.333–0.733] n=30 |
| TreeSHAP | 0.12 [0.063–0.165] n=30 | 0.467 [0.333–0.6] n=30 |
| KernelSHAP | 0.117 [0.067–0.164] n=30 | 0.467 [0.333–0.6] n=30 |
| IG | 0.118 [0.082–0.171] n=30 | 0.333 [0.333–0.6] n=30 |
| TreeSHAP global | 0.065 | 0.333 |
| KernelSHAP global | 0.064 | 0.333 |
| IG global | 0.094 | 0.333 |
| PFI | **0.021** | 0.333 |
| PDP/ICE | 0.065 | 0.2 |
| ALE | 0.089 | **0.6** |


## Fidelity

AOPCR −: lower (more negative) is better. Infidelity, AOPCR and Neighbourhood Fidelity are in units of the explained output: IG is measured on the network it explained (in classification its logit, the other methods the probability), so its values are not on the same scale as the others'. Sensitivity-n is a correlation (scale-free). Surrogate R² / agreement: how closely the network IG explained follows the user's model (not a property of IG itself).

| Method | Infidelity ↓ | AOPCR + ↑ | AOPCR − ↓ | Sensitivity-n (mean) ↑ | Neighbourhood Fidelity ↓ | Surrogate R² ↑ |
|---|---|---|---|---|---|---|
| LIME | 164 [89.1–370] n=30 | 11.4 [-21.7–61.7] n=30 | -56.4 [-118–-15.8] n=30 | 0.974 [0.926–0.991] n=30 | 563 [300–1.67e+03] n=30 | n/a (IG only) |
| TreeSHAP | 45.8 [22.1–60.1] n=30 | **13.1** [-20.6–62.2] n=30 | **-57.7** [-118–-16.2] n=30 | 0.992 [0.99–0.996] n=30 | n/a (LIME only: needs its local model g) | n/a (IG only) |
| KernelSHAP | **37** [18.8–57.3] n=30 | **13.1** [-20.8–62.1] n=30 | -57.6 [-118–-16.1] n=30 | 0.995 [0.992–0.997] n=30 | n/a (LIME only: needs its local model g) | n/a (IG only) |
| IG | 22.8 [9.29–74.5] n=30 | 19.4 [-16.7–75.1] n=30 | -63.5 [-122–-16.4] n=30 | **0.997** [0.99–0.998] n=30 | n/a (LIME only: needs its local model g) | 0.971 |


## Robustness

VSI: agreement of the top-p features between runs with different seeds (stochastic methods only).

| Method | Max-Sensitivity ↓ | VSI top-3 (%) ↑ | VSI top-5 (%) ↑ |
|---|---|---|---|
| LIME | 0.258 [0.01–1.08] n=30 | 75.9 [74.1–79.8] n=30 | 85.3 [84.4–85.8] n=30 |
| TreeSHAP | 0.148 [0.108–0.218] n=30 | n/a (deterministic) | n/a (deterministic) |
| KernelSHAP | 0.149 [0.11–0.223] n=30 | n/a (exact KernelSHAP (few features): deterministic) | n/a (exact KernelSHAP (few features): deterministic) |
| IG | **0.115** [0.068–0.136] n=30 | n/a (deterministic) | n/a (deterministic) |
| PFI | n/a (needs local attributions) | 84.4 | 100 |


## Complexity

Sparsity: higher = importance on fewer features (simpler, not necessarily more correct).

| Method | Sparsity (Gini) ↑ | Effective Complexity (ε=5%) ↓ |
|---|---|---|
| LIME | 0.664 [0.62–0.699] n=30 | **2** [2–2] n=30 |
| TreeSHAP | **0.68** [0.668–0.733] n=30 | **2** [2–2] n=30 |
| KernelSHAP | 0.677 [0.664–0.732] n=30 | **2** [2–2] n=30 |
| IG | 0.657 [0.604–0.682] n=30 | **2** [2–2] n=30 |
| PFI | 0.746 | n/a (needs local attributions) |


## Counterfactuals

| Method | Validity ↑ | Proximity (continuous) ↑ | Proximity (categorical) ↑ | CF Sparsity (# changed) ↓ | Justification ↑ |
|---|---|---|---|---|---|
| DiCE | 1 [1–1] n=30 | -0.484 [-0.693–-0.267] n=30 | n=0 (30 of 30 NaN: no categorical features) | 1.67 [1.33–1.67] n=30 | 1 [1–1] n=30 |


## Heterogeneity

Descriptive (no better direction): lower = the ICE curves agree, so the PDP represents them well. Median over the features; see the per-feature figure.

| Method | ICE heterogeneity R_L2 — | ICE heterogeneity share — |
|---|---|---|
| PDP/ICE | 6.63 [5.98–63.6] n=6 | 0.555 [0.14–0.856] n=6 |


## Cost

Seconds per explanation (per instance for local methods, per run for global ones).

| Method | Runtime (s) ↓ |
|---|---|
| LIME | 0.089 [0.088–0.093] n=30 |
| TreeSHAP | **0.002** [0.002–0.002] n=30 |
| KernelSHAP | 0.043 [0.042–0.045] n=30 |
| IG | 0.012 [0.011–0.014] n=30 |
| TreeSHAP global | 0.745 |
| KernelSHAP global | 17.1 |
| IG global | **0.133** |
| PFI | 10.8 |
| PDP/ICE | 1.15 |
| ALE | 0.151 |
| DiCE | 0.294 [0.288–0.303] n=30 |

