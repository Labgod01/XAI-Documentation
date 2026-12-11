# Evaluation overview: custom_nn_multitarget_regression

Cells: **median [Q1–Q3] n** over the explained instances (local methods) or a single value (global methods, n = 1). IQR = Q1–Q3, the middle 50% of the instances. ↑ higher is better, ↓ lower is better, — descriptive. n/a: the metric is not defined for that method (reason in brackets). **Bold**: best median of the column, local methods compared with local and global with global; IG is not ranked in Infidelity, AOPCR and Neighbourhood Fidelity (measured on its own network).

## Target `y1`

### Ground truth

Local methods: per instance against the perturbation truth; global methods (and PDP / ALE slopes): once against the ablation truth (retraining). The two truths differ, so local and global values are not directly comparable.

| Method | NMAE ↓ | KRC ↑ |
|---|---|---|
| LIME | **0.097** [0.058–0.133] n=30 | **0.8** [0.6–0.8] n=30 |
| KernelSHAP | 0.11 [0.056–0.161] n=30 | 0.6 [0.45–0.8] n=30 |
| IG | 0.112 [0.052–0.163] n=30 | 0.6 [0.4–0.8] n=30 |


### Fidelity

AOPCR −: lower (more negative) is better. Infidelity, AOPCR and Neighbourhood Fidelity are in units of the explained output: IG is measured on the network it explained (in classification its logit, the other methods the probability), so its values are not on the same scale as the others'. Sensitivity-n is a correlation (scale-free). Surrogate R² / agreement: how closely the network IG explained follows the user's model (not a property of IG itself).

| Method | Infidelity ↓ | AOPCR + ↑ | AOPCR − ↓ | Sensitivity-n (mean) ↑ | Neighbourhood Fidelity ↓ |
|---|---|---|---|---|---|
| LIME | 117 [71.1–181] n=30 | **55.6** [17.4–87.8] n=30 | -2.88 [-72–18.5] n=30 | 0.969 [0.924–0.988] n=30 | 705 [335–1.29e+03] n=30 |
| KernelSHAP | **59.4** [34.7–96.6] n=30 | 55.5 [17.9–88.7] n=30 | **-3.99** [-71.9–21.8] n=30 | 0.993 [0.982–0.996] n=30 | n/a (LIME only: needs its local model g) |
| IG | 15.5 [8.68–34.9] n=30 | 56.7 [17.4–87.7] n=30 | -2.88 [-72–16.7] n=30 | **0.997** [0.993–0.998] n=30 | n/a (LIME only: needs its local model g) |


### Robustness

VSI: agreement of the top-p features between runs with different seeds (stochastic methods only).

| Method | Max-Sensitivity ↓ | VSI top-3 (%) ↑ | VSI top-5 (%) ↑ |
|---|---|---|---|
| LIME | **0.098** [0.0003–0.81] n=30 | 100 [86.7–100] n=30 | n=0 (30 of 30 NaN: p ≥ number of features) |
| KernelSHAP | 0.113 [0.082–0.185] n=30 | n/a (exact KernelSHAP (few features): deterministic) | n/a (exact KernelSHAP (few features): deterministic) |
| IG | 0.106 [0.088–0.187] n=30 | n/a (deterministic) | n/a (deterministic) |
| PFI | n/a (needs local attributions) | 100 | n=0 (1 of 1 NaN: p ≥ number of features) |


### Complexity

Sparsity: higher = importance on fewer features (simpler, not necessarily more correct).

| Method | Sparsity (Gini) ↑ | Effective Complexity (ε=5%) ↓ |
|---|---|---|
| LIME | 0.498 [0.456–0.574] n=30 | **3** [2–3] n=30 |
| KernelSHAP | **0.54** [0.511–0.605] n=30 | **3** [3–3] n=30 |
| IG | 0.538 [0.489–0.603] n=30 | **3** [2.25–3] n=30 |
| PFI | 0.621 | n/a (needs local attributions) |


### Counterfactuals

| Method | Validity ↑ | Proximity (continuous) ↑ | Proximity (categorical) ↑ | CF Sparsity (# changed) ↓ | Justification ↑ |
|---|---|---|---|---|---|
| DiCE | 1 [1–1] n=30 | -0.476 [-0.647–-0.306] n=30 | n=0 (30 of 30 NaN: no categorical features) | 1.33 [1–1.67] n=30 | 1 [1–1] n=30 |


### Heterogeneity

Descriptive (no better direction): lower = the ICE curves agree, so the PDP represents them well. Median over the features; see the per-feature figure.

| Method | ICE heterogeneity R_L2 — | ICE heterogeneity share — |
|---|---|---|
| PDP/ICE | 18.1 [17.5–30.1] n=5 | 0.027 [0.01–0.26] n=5 |


### Cost

Seconds per explanation (per instance for local methods, per run for global ones).

| Method | Runtime (s) ↓ |
|---|---|
| LIME | 0.104 [0.087–0.116] n=30 |
| KernelSHAP | 0.022 [0.015–0.028] n=30 |
| IG | **0.01** [0.01–0.01] n=30 |
| KernelSHAP global | 5.25 |
| IG global | 0.119 |
| PFI | 0.067 |
| PDP/ICE | 0.084 |
| ALE | **0.028** |
| DiCE | 0.145 [0.143–0.152] n=30 |


## Target `y2`

### Ground truth

Local methods: per instance against the perturbation truth; global methods (and PDP / ALE slopes): once against the ablation truth (retraining). The two truths differ, so local and global values are not directly comparable.

| Method | NMAE ↓ | KRC ↑ |
|---|---|---|
| LIME | **0.103** [0.076–0.146] n=30 | **0.6** [0.45–0.8] n=30 |
| KernelSHAP | 0.117 [0.079–0.154] n=30 | **0.6** [0.4–0.8] n=30 |
| IG | 0.127 [0.07–0.147] n=30 | **0.6** [0.4–0.8] n=30 |


### Fidelity

AOPCR −: lower (more negative) is better. Infidelity, AOPCR and Neighbourhood Fidelity are in units of the explained output: IG is measured on the network it explained (in classification its logit, the other methods the probability), so its values are not on the same scale as the others'. Sensitivity-n is a correlation (scale-free). Surrogate R² / agreement: how closely the network IG explained follows the user's model (not a property of IG itself).

| Method | Infidelity ↓ | AOPCR + ↑ | AOPCR − ↓ | Sensitivity-n (mean) ↑ | Neighbourhood Fidelity ↓ |
|---|---|---|---|---|---|
| LIME | 140 [93.1–318] n=30 | 45.5 [21.7–85.9] n=30 | **-18** [-71.8–20.6] n=30 | 0.975 [0.936–0.989] n=30 | 735 [378–3.16e+03] n=30 |
| KernelSHAP | **38.5** [31.6–53.6] n=30 | **49.5** [23.5–90.7] n=30 | **-18** [-71.8–18.2] n=30 | 0.994 [0.989–0.997] n=30 | n/a (LIME only: needs its local model g) |
| IG | 25.6 [14.3–45.3] n=30 | 47 [23.2–89.3] n=30 | -18.4 [-71.8–18.4] n=30 | **0.996** [0.993–0.997] n=30 | n/a (LIME only: needs its local model g) |


### Robustness

VSI: agreement of the top-p features between runs with different seeds (stochastic methods only).

| Method | Max-Sensitivity ↓ | VSI top-3 (%) ↑ | VSI top-5 (%) ↑ |
|---|---|---|---|
| LIME | 0.195 [0.0006–0.622] n=30 | 100 [100–100] n=30 | n=0 (30 of 30 NaN: p ≥ number of features) |
| KernelSHAP | **0.105** [0.079–0.199] n=30 | n/a (exact KernelSHAP (few features): deterministic) | n/a (exact KernelSHAP (few features): deterministic) |
| IG | 0.112 [0.081–0.203] n=30 | n/a (deterministic) | n/a (deterministic) |
| PFI | n/a (needs local attributions) | 100 | n=0 (1 of 1 NaN: p ≥ number of features) |


### Complexity

Sparsity: higher = importance on fewer features (simpler, not necessarily more correct).

| Method | Sparsity (Gini) ↑ | Effective Complexity (ε=5%) ↓ |
|---|---|---|
| LIME | 0.488 [0.376–0.537] n=30 | **2** [2–3] n=30 |
| KernelSHAP | **0.538** [0.461–0.604] n=30 | 3 [2–3] n=30 |
| IG | 0.533 [0.466–0.592] n=30 | 2.5 [2–3] n=30 |
| PFI | 0.56 | n/a (needs local attributions) |


### Counterfactuals

| Method | Validity ↑ | Proximity (continuous) ↑ | Proximity (categorical) ↑ | CF Sparsity (# changed) ↓ | Justification ↑ |
|---|---|---|---|---|---|
| DiCE | 1 [1–1] n=30 | -0.327 [-0.465–-0.242] n=30 | n=0 (30 of 30 NaN: no categorical features) | 1.33 [1–1.33] n=30 | 1 [1–1] n=30 |


### Heterogeneity

Descriptive (no better direction): lower = the ICE curves agree, so the PDP represents them well. Median over the features; see the per-feature figure.

| Method | ICE heterogeneity R_L2 — | ICE heterogeneity share — |
|---|---|---|
| PDP/ICE | 25.1 [14.6–31] n=5 | 0.014 [0.007–0.165] n=5 |


### Cost

Seconds per explanation (per instance for local methods, per run for global ones).

| Method | Runtime (s) ↓ |
|---|---|
| LIME | 0.051 [0.047–0.056] n=30 |
| KernelSHAP | 0.014 [0.014–0.019] n=30 |
| IG | **0.01** [0.01–0.011] n=30 |
| KernelSHAP global | 5.53 |
| IG global | 0.241 |
| PFI | 0.069 |
| PDP/ICE | 0.089 |
| ALE | **0.033** |
| DiCE | 0.147 [0.136–0.175] n=30 |

