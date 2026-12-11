# Evaluation overview: custom_nn_multilabel

Cells: **median [Q1–Q3] n** over the explained instances (local methods) or a single value (global methods, n = 1). IQR = Q1–Q3, the middle 50% of the instances. ↑ higher is better, ↓ lower is better, — descriptive. n/a: the metric is not defined for that method (reason in brackets). **Bold**: best median of the column, local methods compared with local and global with global; IG is not ranked in Infidelity, AOPCR and Neighbourhood Fidelity (measured on its own network).

## Target `label_a`

### Ground truth

Local methods: per instance against the perturbation truth; global methods (and PDP / ALE slopes): once against the ablation truth (retraining). The two truths differ, so local and global values are not directly comparable.

| Method | NMAE ↓ | KRC ↑ |
|---|---|---|
| LIME | 0.206 [0.138–0.239] n=30 | **0.2** [-0.2–0.4] n=30 |
| KernelSHAP | 0.173 [0.143–0.232] n=30 | **0.2** [-0.2–0.4] n=30 |
| IG | **0.169** [0.122–0.213] n=30 | **0.2** [0–0.6] n=30 |


### Fidelity

AOPCR −: lower (more negative) is better. Infidelity, AOPCR and Neighbourhood Fidelity are in units of the explained output: IG is measured on the network it explained (in classification its logit, the other methods the probability), so its values are not on the same scale as the others'. Sensitivity-n is a correlation (scale-free). Surrogate R² / agreement: how closely the network IG explained follows the user's model (not a property of IG itself).

| Method | Infidelity ↓ | AOPCR + ↑ | AOPCR − ↓ | Sensitivity-n (mean) ↑ | Neighbourhood Fidelity ↓ |
|---|---|---|---|---|---|
| LIME | 0.047 [0.03–0.075] n=30 | 0.095 [-0.033–0.323] n=28 <sup>1</sup> | -0.34 [-0.501–0.018] n=28 <sup>2</sup> | 0.602 [0.407–0.748] n=30 | 0.035 [0.024–0.105] n=30 |
| KernelSHAP | **0.045** [0.024–0.059] n=30 | **0.162** [-0.001–0.365] n=27 <sup>3</sup> | **-0.416** [-0.523–-0.136] n=24 <sup>4</sup> | 0.642 [0.47–0.758] n=30 | n/a (LIME only: needs its local model g) |
| IG | 1.71 [0.878–4.25] n=30 | 0.719 [-0.209–2] n=24 <sup>5</sup> | -1.59 [-5.83–-0.879] n=30 | **0.826** [0.669–0.892] n=30 | n/a (LIME only: needs its local model g) |

<sup>1</sup> 2 of 30 NaN: no feature with a positive attribution (K = 0) (instance 25, 194)  
<sup>2</sup> 2 of 30 NaN: no feature with a negative attribution (K = 0) (instance 120, 297)  
<sup>3</sup> 3 of 30 NaN: no feature with a positive attribution (K = 0) (instance 25, 194, 205)  
<sup>4</sup> 6 of 30 NaN: no feature with a negative attribution (K = 0)  
<sup>5</sup> 6 of 30 NaN: no feature with a positive attribution (K = 0)  

### Robustness

VSI: agreement of the top-p features between runs with different seeds (stochastic methods only).

| Method | Max-Sensitivity ↓ | VSI top-3 (%) ↑ | VSI top-5 (%) ↑ |
|---|---|---|---|
| LIME | 0.406 [0.167–0.713] n=30 | 100 [93.3–100] n=30 | n=0 (30 of 30 NaN: p ≥ number of features) |
| KernelSHAP | **0.163** [0.114–0.271] n=30 | n/a (exact KernelSHAP (few features): deterministic) | n/a (exact KernelSHAP (few features): deterministic) |
| IG | 0.214 [0.177–0.298] n=30 | n/a (deterministic) | n/a (deterministic) |
| PFI | n/a (needs local attributions) | 81.5 | n=0 (1 of 1 NaN: p ≥ number of features) |


### Complexity

Sparsity: higher = importance on fewer features (simpler, not necessarily more correct).

| Method | Sparsity (Gini) ↑ | Effective Complexity (ε=5%) ↓ |
|---|---|---|
| LIME | 0.433 [0.388–0.472] n=30 | 5 [3–5] n=30 |
| KernelSHAP | 0.39 [0.359–0.465] n=30 | **4** [3–5] n=30 |
| IG | **0.441** [0.351–0.531] n=30 | **4** [4–5] n=30 |
| PFI | 0.147 | n/a (needs local attributions) |


### Counterfactuals

| Method | Validity ↑ | Proximity (continuous) ↑ | Proximity (categorical) ↑ | CF Sparsity (# changed) ↓ | Justification ↑ |
|---|---|---|---|---|---|
| DiCE | 1 [1–1] n=30 | -1.07 [-1.24–-0.726] n=30 | n=0 (30 of 30 NaN: no categorical features) | 1.67 [1.33–1.67] n=30 | 1 [1–1] n=30 |


### Anchors

Precision / coverage measured on the test set; 'own estimate' is what Anchors reports on its own samples (diagnostic).

| Method | Precision (test) ↑ | Coverage (test) ↑ | Rule length ↓ | Precision (own estimate) ↑ | Coverage (own estimate) ↑ |
|---|---|---|---|---|---|
| Anchors | 1 [1–1] n=30 | 0.058 [0.033–0.188] n=30 | 3 [2–3] n=30 | 0.977 [0.965–0.987] n=30 | 0.073 [0.043–0.128] n=30 |


### Heterogeneity

Descriptive (no better direction): lower = the ICE curves agree, so the PDP represents them well. Median over the features; see the per-feature figure.

| Method | ICE heterogeneity R_L2 — | ICE heterogeneity share — |
|---|---|---|
| PDP/ICE | 0.046 [0.046–0.049] n=5 | 0.778 [0.606–0.907] n=5 |


### Cost

Seconds per explanation (per instance for local methods, per run for global ones).

| Method | Runtime (s) ↓ |
|---|---|
| LIME | 0.064 [0.061–0.071] n=30 |
| KernelSHAP | 0.014 [0.013–0.017] n=30 |
| IG | **0.01** [0.01–0.01] n=30 |
| KernelSHAP global | 4.84 |
| IG global | 0.12 |
| PFI | 0.081 |
| PDP/ICE | 0.108 |
| ALE | **0.027** |
| Anchors | 0.174 [0.145–0.205] n=30 |
| DiCE | 0.139 [0.132–0.146] n=30 |


## Target `label_b`

### Ground truth

Local methods: per instance against the perturbation truth; global methods (and PDP / ALE slopes): once against the ablation truth (retraining). The two truths differ, so local and global values are not directly comparable.

| Method | NMAE ↓ | KRC ↑ |
|---|---|---|
| LIME | **0.147** [0.1–0.185] n=30 | 0.3 [0.2–0.6] n=30 |
| KernelSHAP | 0.158 [0.096–0.172] n=30 | **0.4** [0.05–0.6] n=30 |
| IG | 0.152 [0.116–0.185] n=30 | 0.2 [0–0.4] n=30 |


### Fidelity

AOPCR −: lower (more negative) is better. Infidelity, AOPCR and Neighbourhood Fidelity are in units of the explained output: IG is measured on the network it explained (in classification its logit, the other methods the probability), so its values are not on the same scale as the others'. Sensitivity-n is a correlation (scale-free). Surrogate R² / agreement: how closely the network IG explained follows the user's model (not a property of IG itself).

| Method | Infidelity ↓ | AOPCR + ↑ | AOPCR − ↓ | Sensitivity-n (mean) ↑ | Neighbourhood Fidelity ↓ |
|---|---|---|---|---|---|
| LIME | 0.045 [0.023–0.073] n=30 | 0.315 [0.056–0.362] n=30 | -1e-05 [-0.456–0.06] n=26 <sup>1</sup> | 0.564 [0.139–0.669] n=30 | 0.04 [0.005–0.065] n=30 |
| KernelSHAP | **0.036** [0.023–0.051] n=30 | **0.354** [0.168–0.419] n=29 <sup>2</sup> | **-0.005** [-0.507–-4e-07] n=22 <sup>3</sup> | 0.552 [0.405–0.754] n=30 | n/a (LIME only: needs its local model g) |
| IG | 1.35 [0.541–2.2] n=30 | 2.12 [0.816–6.05] n=30 | -0.196 [-3.09–1.03] n=28 <sup>4</sup> | **0.917** [0.74–0.972] n=30 | n/a (LIME only: needs its local model g) |

<sup>1</sup> 4 of 30 NaN: no feature with a negative attribution (K = 0)  
<sup>2</sup> 1 of 30 NaN: no feature with a positive attribution (K = 0) (instance 37)  
<sup>3</sup> 8 of 30 NaN: no feature with a negative attribution (K = 0)  
<sup>4</sup> 2 of 30 NaN: no feature with a negative attribution (K = 0) (instance 24, 211)  

### Robustness

VSI: agreement of the top-p features between runs with different seeds (stochastic methods only).

| Method | Max-Sensitivity ↓ | VSI top-3 (%) ↑ | VSI top-5 (%) ↑ |
|---|---|---|---|
| LIME | 0.175 [0.045–0.895] n=30 | 88.1 [79.4–98.3] n=30 | n=0 (30 of 30 NaN: p ≥ number of features) |
| KernelSHAP | **0.107** [0.08–0.157] n=30 | n/a (exact KernelSHAP (few features): deterministic) | n/a (exact KernelSHAP (few features): deterministic) |
| IG | 0.183 [0.112–0.23] n=30 | n/a (deterministic) | n/a (deterministic) |
| PFI | n/a (needs local attributions) | 100 | n=0 (1 of 1 NaN: p ≥ number of features) |


### Complexity

Sparsity: higher = importance on fewer features (simpler, not necessarily more correct).

| Method | Sparsity (Gini) ↑ | Effective Complexity (ε=5%) ↓ |
|---|---|---|
| LIME | 0.45 [0.33–0.528] n=30 | 4 [3–5] n=30 |
| KernelSHAP | 0.45 [0.392–0.55] n=30 | **3** [3–5] n=30 |
| IG | **0.456** [0.415–0.56] n=30 | 4 [4–5] n=30 |
| PFI | 0.227 | n/a (needs local attributions) |


### Counterfactuals

| Method | Validity ↑ | Proximity (continuous) ↑ | Proximity (categorical) ↑ | CF Sparsity (# changed) ↓ | Justification ↑ |
|---|---|---|---|---|---|
| DiCE | 1 [1–1] n=30 | -0.971 [-1.34–-0.838] n=30 | n=0 (30 of 30 NaN: no categorical features) | 1.33 [1.33–1.67] n=30 | 1 [1–1] n=30 |


### Anchors

Precision / coverage measured on the test set; 'own estimate' is what Anchors reports on its own samples (diagnostic).

| Method | Precision (test) ↑ | Coverage (test) ↑ | Rule length ↓ | Precision (own estimate) ↑ | Coverage (own estimate) ↑ |
|---|---|---|---|---|---|
| Anchors | 1 [1–1] n=28 <sup>1</sup> | 0.15 [0.083–0.283] n=30 | 3 [2–3] n=30 | 0.974 [0.956–0.992] n=30 | 0.117 [0.058–0.195] n=30 |

<sup>1</sup> 2 of 30 NaN: rule covers 0 test points → precision 0/0 (instance 146, 217)  

### Heterogeneity

Descriptive (no better direction): lower = the ICE curves agree, so the PDP represents them well. Median over the features; see the per-feature figure.

| Method | ICE heterogeneity R_L2 — | ICE heterogeneity share — |
|---|---|---|
| PDP/ICE | 0.033 [0.032–0.039] n=5 | 0.861 [0.775–0.896] n=5 |


### Cost

Seconds per explanation (per instance for local methods, per run for global ones).

| Method | Runtime (s) ↓ |
|---|---|
| LIME | 0.047 [0.046–0.05] n=30 |
| KernelSHAP | 0.039 [0.035–0.043] n=30 |
| IG | **0.01** [0.01–0.01] n=30 |
| KernelSHAP global | 12.4 |
| IG global | 0.141 |
| PFI | 0.083 |
| PDP/ICE | 0.11 |
| ALE | **0.026** |
| Anchors | 0.122 [0.108–0.162] n=30 |
| DiCE | 0.28 [0.169–0.294] n=30 |


## Target `label_c`

### Ground truth

Local methods: per instance against the perturbation truth; global methods (and PDP / ALE slopes): once against the ablation truth (retraining). The two truths differ, so local and global values are not directly comparable.

| Method | NMAE ↓ | KRC ↑ |
|---|---|---|
| LIME | **0.181** [0.155–0.307] n=30 | 0 [-0.35–0.2] n=30 |
| KernelSHAP | 0.192 [0.127–0.244] n=30 | 0 [-0.2–0.4] n=30 |
| IG | 0.189 [0.128–0.23] n=30 | **0.1** [-0.15–0.35] n=30 |


### Fidelity

AOPCR −: lower (more negative) is better. Infidelity, AOPCR and Neighbourhood Fidelity are in units of the explained output: IG is measured on the network it explained (in classification its logit, the other methods the probability), so its values are not on the same scale as the others'. Sensitivity-n is a correlation (scale-free). Surrogate R² / agreement: how closely the network IG explained follows the user's model (not a property of IG itself).

| Method | Infidelity ↓ | AOPCR + ↑ | AOPCR − ↓ | Sensitivity-n (mean) ↑ | Neighbourhood Fidelity ↓ |
|---|---|---|---|---|---|
| LIME | 0.033 [0.017–0.092] n=30 | 0.258 [0.052–0.334] n=28 <sup>1</sup> | -0.054 [-0.517–0.023] n=27 <sup>2</sup> | 0.727 [0.326–0.83] n=30 | 0.042 [0.015–0.127] n=30 |
| KernelSHAP | **0.029** [0.016–0.038] n=30 | **0.289** [0.164–0.345] n=27 <sup>3</sup> | **-0.217** [-0.569–-0.02] n=22 <sup>4</sup> | 0.794 [0.552–0.842] n=30 | n/a (LIME only: needs its local model g) |
| IG | 1.13 [0.535–2.21] n=30 | 2.62 [1.47–5.61] n=29 <sup>5</sup> | -2.88 [-4.9–-1.69] n=28 <sup>6</sup> | **0.912** [0.845–0.931] n=30 | n/a (LIME only: needs its local model g) |

<sup>1</sup> 2 of 30 NaN: no feature with a positive attribution (K = 0) (instance 146, 273)  
<sup>2</sup> 3 of 30 NaN: no feature with a negative attribution (K = 0) (instance 57, 179, 276)  
<sup>3</sup> 3 of 30 NaN: no feature with a positive attribution (K = 0) (instance 146, 217, 273)  
<sup>4</sup> 8 of 30 NaN: no feature with a negative attribution (K = 0)  
<sup>5</sup> 1 of 30 NaN: no feature with a positive attribution (K = 0) (instance 273)  
<sup>6</sup> 2 of 30 NaN: no feature with a negative attribution (K = 0) (instance 179, 211)  

### Robustness

VSI: agreement of the top-p features between runs with different seeds (stochastic methods only).

| Method | Max-Sensitivity ↓ | VSI top-3 (%) ↑ | VSI top-5 (%) ↑ |
|---|---|---|---|
| LIME | 0.514 [0.061–0.804] n=30 | 100 [86.7–100] n=30 | n=0 (30 of 30 NaN: p ≥ number of features) |
| KernelSHAP | **0.147** [0.112–0.205] n=30 | n/a (exact KernelSHAP (few features): deterministic) | n/a (exact KernelSHAP (few features): deterministic) |
| IG | 0.173 [0.132–0.28] n=30 | n/a (deterministic) | n/a (deterministic) |
| PFI | n/a (needs local attributions) | 100 | n=0 (1 of 1 NaN: p ≥ number of features) |


### Complexity

Sparsity: higher = importance on fewer features (simpler, not necessarily more correct).

| Method | Sparsity (Gini) ↑ | Effective Complexity (ε=5%) ↓ |
|---|---|---|
| LIME | **0.49** [0.409–0.568] n=30 | **4** [3.25–5] n=30 |
| KernelSHAP | 0.404 [0.229–0.509] n=30 | **4** [3–5] n=30 |
| IG | 0.389 [0.353–0.438] n=30 | **4** [4–5] n=30 |
| PFI | 0.261 | n/a (needs local attributions) |


### Counterfactuals

| Method | Validity ↑ | Proximity (continuous) ↑ | Proximity (categorical) ↑ | CF Sparsity (# changed) ↓ | Justification ↑ |
|---|---|---|---|---|---|
| DiCE | 1 [1–1] n=30 | -1.09 [-1.32–-0.817] n=30 | n=0 (30 of 30 NaN: no categorical features) | 1.67 [1.33–1.67] n=30 | 1 [1–1] n=30 |


### Anchors

Precision / coverage measured on the test set; 'own estimate' is what Anchors reports on its own samples (diagnostic).

| Method | Precision (test) ↑ | Coverage (test) ↑ | Rule length ↓ | Precision (own estimate) ↑ | Coverage (own estimate) ↑ |
|---|---|---|---|---|---|
| Anchors | 1 [1–1] n=29 <sup>1</sup> | 0.083 [0.067–0.129] n=30 | 3 [2–3] n=30 | 0.99 [0.96–1] n=30 | 0.077 [0.058–0.118] n=30 |

<sup>1</sup> 1 of 30 NaN: rule covers 0 test points → precision 0/0 (instance 217)  

### Heterogeneity

Descriptive (no better direction): lower = the ICE curves agree, so the PDP represents them well. Median over the features; see the per-feature figure.

| Method | ICE heterogeneity R_L2 — | ICE heterogeneity share — |
|---|---|---|
| PDP/ICE | 0.027 [0.026–0.035] n=5 | 0.643 [0.504–0.748] n=5 |


### Cost

Seconds per explanation (per instance for local methods, per run for global ones).

| Method | Runtime (s) ↓ |
|---|---|
| LIME | 0.049 [0.046–0.052] n=30 |
| KernelSHAP | 0.014 [0.013–0.016] n=30 |
| IG | **0.01** [0.01–0.01] n=30 |
| KernelSHAP global | 6.8 |
| IG global | 0.122 |
| PFI | 0.084 |
| PDP/ICE | 0.11 |
| ALE | **0.025** |
| Anchors | 0.154 [0.137–0.181] n=30 |
| DiCE | 0.138 [0.128–0.15] n=30 |

