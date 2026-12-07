# Evaluation overview: regression

Cells: **median [Q1–Q3] n** over the explained instances (local methods) or a single value (global methods, n = 1). IQR = Q1–Q3, the middle 50% of the instances. ↑ higher is better, ↓ lower is better, — descriptive. n/a: the metric is not defined for that method (reason in brackets). **Bold**: best median of the column, local methods compared with local and global with global; IG is not ranked in Infidelity, AOPCR and Neighbourhood Fidelity (measured on its own network).

## Ground truth

Local methods: per instance against the perturbation truth; global methods (and PDP / ALE slopes): once against the ablation truth (retraining). The two truths differ, so local and global values are not directly comparable.

| Method | NMAE ↓ | KRC ↑ |
|---|---|---|
| LIME | **0.111** [0.079–0.149] n=30 | **0.393** [0.143–0.571] n=30 |
| TreeSHAP | 0.12 [0.075–0.16] n=30 | 0.321 [0.089–0.5] n=30 |
| KernelSHAP | 0.12 [0.071–0.158] n=30 | 0.357 [0.089–0.429] n=30 |
| IG | 0.128 [0.093–0.151] n=30 | 0.179 [0–0.357] n=30 |
| TreeSHAP global | 0.048 | 0.857 |
| KernelSHAP global | 0.048 | 0.857 |
| IG global | 0.084 | 0.857 |
| PFI | **0.013** | 0.857 |
| PDP/ICE | 0.034 | **0.929** |
| ALE | 0.059 | **0.929** |


## Fidelity

AOPCR −: lower (more negative) is better. Infidelity, AOPCR and Neighbourhood Fidelity are in units of the explained output: IG is measured on the network it explained (in classification its logit, the other methods the probability), so its values are not on the same scale as the others'. Sensitivity-n is a correlation (scale-free). Surrogate R² / agreement: how closely the network IG explained follows the user's model (not a property of IG itself).

| Method | Infidelity ↓ | AOPCR + ↑ | AOPCR − ↓ | Sensitivity-n (mean) ↑ | Neighbourhood Fidelity ↓ | Surrogate R² ↑ |
|---|---|---|---|---|---|---|
| LIME | 382 [172–606] n=30 | 19 [-4–94.7] n=30 | **-65** [-114–-3.71] n=30 | 0.93 [0.88–0.961] n=30 | 1.45e+03 [460–3.13e+03] n=30 | n/a (IG only) |
| TreeSHAP | 120 [82.2–172] n=30 | **21.9** [-1.99–95] n=30 | -62.9 [-115–-7.29] n=30 | 0.966 [0.959–0.987] n=30 | n/a (LIME only: needs its local model g) | n/a (IG only) |
| KernelSHAP | **89.4** [53.1–135] n=30 | 19.8 [-2.07–94.8] n=30 | -64.1 [-116–-3.54] n=30 | 0.978 [0.953–0.989] n=30 | n/a (LIME only: needs its local model g) | n/a (IG only) |
| IG | 105 [72.7–201] n=30 | 42 [-1.79–112] n=30 | -85.3 [-132–-9.06] n=30 | **0.987** [0.969–0.991] n=30 | n/a (LIME only: needs its local model g) | 0.793 |


## Robustness

VSI: agreement of the top-p features between runs with different seeds (stochastic methods only).

| Method | Max-Sensitivity ↓ | VSI top-3 (%) ↑ | VSI top-5 (%) ↑ |
|---|---|---|---|
| LIME | 0.199 [0.034–0.642] n=30 | 100 [77–100] n=30 | 91.3 [86.1–100] n=30 |
| TreeSHAP | 0.142 [0.097–0.207] n=30 | n/a (deterministic) | n/a (deterministic) |
| KernelSHAP | **0.127** [0.097–0.257] n=30 | n/a (exact KernelSHAP (few features): deterministic) | n/a (exact KernelSHAP (few features): deterministic) |
| IG | 0.128 [0.099–0.141] n=30 | n/a (deterministic) | n/a (deterministic) |
| PFI | n/a (needs local attributions) | 100 | 100 |


## Complexity

Sparsity: higher = importance on fewer features (simpler, not necessarily more correct).

| Method | Sparsity (Gini) ↑ | Effective Complexity (ε=5%) ↓ |
|---|---|---|
| LIME | 0.57 [0.482–0.647] n=30 | 3 [2–3] n=30 |
| TreeSHAP | 0.581 [0.519–0.671] n=30 | **2** [2–3] n=30 |
| KernelSHAP | **0.594** [0.518–0.694] n=30 | 2.5 [2–3] n=30 |
| IG | 0.503 [0.436–0.561] n=30 | 5 [4–6] n=30 |
| PFI | 0.718 | n/a (needs local attributions) |


## Counterfactuals

| Method | Validity ↑ | Proximity (continuous) ↑ | Proximity (categorical) ↑ | CF Sparsity (# changed) ↓ | Justification ↑ |
|---|---|---|---|---|---|
| DiCE | 1 [1–1] n=30 | -0.42 [-0.493–-0.336] n=30 | n=0 (30 of 30 NaN: no categorical features) | 1.33 [1.33–1.33] n=30 | 1 [1–1] n=30 |


## Heterogeneity

Descriptive (no better direction): lower = the ICE curves agree, so the PDP represents them well. Median over the features; see the per-feature figure.

| Method | ICE heterogeneity R_L2 — | ICE heterogeneity share — |
|---|---|---|
| PDP/ICE | 65.7 [16.8–116] n=8 | 0.214 [0.107–0.484] n=8 |


## Cost

Seconds per explanation (per instance for local methods, per run for global ones).

| Method | Runtime (s) ↓ |
|---|---|
| LIME | 0.108 [0.084–0.121] n=30 |
| TreeSHAP | **0.007** [0.007–0.007] n=30 |
| KernelSHAP | 0.159 [0.155–0.165] n=30 |
| IG | 0.015 [0.013–0.017] n=30 |
| TreeSHAP global | 4.36 |
| KernelSHAP global | 122 |
| IG global | **0.25** |
| PFI | 17.2 |
| PDP/ICE | 4.74 |
| ALE | 0.676 |
| DiCE | 1.01 [0.744–1.13] n=30 |

