# Evaluation overview: custom_nn_regression

Cells: **median [Q1–Q3] n** over the explained instances (local methods) or a single value (global methods, n = 1). IQR = Q1–Q3, the middle 50% of the instances. ↑ higher is better, ↓ lower is better, — descriptive. n/a: the metric is not defined for that method (reason in brackets). **Bold**: best median of the column, local methods compared with local and global with global; IG is not ranked in Infidelity, AOPCR and Neighbourhood Fidelity (measured on its own network).

## Ground truth

Local methods: per instance against the perturbation truth; global methods (and PDP / ALE slopes): once against the ablation truth (retraining). The two truths differ, so local and global values are not directly comparable.

| Method | NMAE ↓ | KRC ↑ |
|---|---|---|
| LIME | **0.07** [0.044–0.088] n=30 | **0.607** [0.5–0.75] n=30 |
| KernelSHAP | 0.075 [0.055–0.089] n=30 | 0.536 [0.375–0.714] n=30 |
| IG | 0.074 [0.056–0.089] n=30 | 0.571 [0.429–0.714] n=30 |


## Fidelity

AOPCR −: lower (more negative) is better. Infidelity, AOPCR and Neighbourhood Fidelity are in units of the explained output: IG is measured on the network it explained (in classification its logit, the other methods the probability), so its values are not on the same scale as the others'. Sensitivity-n is a correlation (scale-free). Surrogate R² / agreement: how closely the network IG explained follows the user's model (not a property of IG itself).

| Method | Infidelity ↓ | AOPCR + ↑ | AOPCR − ↓ | Sensitivity-n (mean) ↑ | Neighbourhood Fidelity ↓ |
|---|---|---|---|---|---|
| LIME | 266 [187–528] n=30 | 48.7 [19.1–110] n=30 | -80 [-128–-13.1] n=30 | 0.959 [0.923–0.98] n=30 | 1.32e+03 [845–2.98e+03] n=30 |
| KernelSHAP | **57.8** [44.7–85] n=30 | **49** [20.8–111] n=30 | **-80.9** [-134–-15.6] n=30 | 0.989 [0.978–0.996] n=30 | n/a (LIME only: needs its local model g) |
| IG | 20 [11.1–30.3] n=30 | 48.5 [19.8–112] n=30 | -83.1 [-134–-15.5] n=30 | **0.997** [0.996–0.998] n=30 | n/a (LIME only: needs its local model g) |


## Robustness

VSI: agreement of the top-p features between runs with different seeds (stochastic methods only).

| Method | Max-Sensitivity ↓ | VSI top-3 (%) ↑ | VSI top-5 (%) ↑ |
|---|---|---|---|
| LIME | 0.263 [0.146–0.625] n=30 | 100 [84.3–100] n=30 | 92.9 [88.9–100] n=30 |
| KernelSHAP | **0.099** [0.067–0.12] n=30 | n/a (exact KernelSHAP (few features): deterministic) | n/a (exact KernelSHAP (few features): deterministic) |
| IG | 0.112 [0.071–0.15] n=30 | n/a (deterministic) | n/a (deterministic) |
| PFI | n/a (needs local attributions) | 100 | 100 |


## Complexity

Sparsity: higher = importance on fewer features (simpler, not necessarily more correct).

| Method | Sparsity (Gini) ↑ | Effective Complexity (ε=5%) ↓ |
|---|---|---|
| LIME | 0.488 [0.435–0.559] n=30 | **4** [4–4.75] n=30 |
| KernelSHAP | **0.547** [0.481–0.574] n=30 | **4** [4–5] n=30 |
| IG | 0.527 [0.462–0.583] n=30 | **4** [4–5] n=30 |
| PFI | 0.636 | n/a (needs local attributions) |


## Counterfactuals

| Method | Validity ↑ | Proximity (continuous) ↑ | Proximity (categorical) ↑ | CF Sparsity (# changed) ↓ | Justification ↑ |
|---|---|---|---|---|---|
| DiCE | 1 [1–1] n=30 | -0.325 [-0.445–-0.239] n=30 | n=0 (30 of 30 NaN: no categorical features) | 1.33 [1–1.33] n=30 | 1 [1–1] n=30 |


## Heterogeneity

Descriptive (no better direction): lower = the ICE curves agree, so the PDP represents them well. Median over the features; see the per-feature figure.

| Method | ICE heterogeneity R_L2 — | ICE heterogeneity share — |
|---|---|---|
| PDP/ICE | 13.6 [11.2–14.8] n=8 | 0.014 [0.008–0.252] n=8 |


## Cost

Seconds per explanation (per instance for local methods, per run for global ones).

| Method | Runtime (s) ↓ |
|---|---|
| LIME | 0.026 [0.024–0.029] n=30 |
| KernelSHAP | 0.062 [0.056–0.069] n=30 |
| IG | **0.01** [0.01–0.011] n=30 |
| KernelSHAP global | 43.3 |
| IG global | 0.123 |
| PFI | 0.141 |
| PDP/ICE | 0.183 |
| ALE | **0.055** |
| DiCE | 0.21 [0.203–0.23] n=30 |

