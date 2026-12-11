# Evaluation overview: custom_nn_multiclass

Cells: **median [Q1–Q3] n** over the explained instances (local methods) or a single value (global methods, n = 1). IQR = Q1–Q3, the middle 50% of the instances. ↑ higher is better, ↓ lower is better, — descriptive. n/a: the metric is not defined for that method (reason in brackets). **Bold**: best median of the column, local methods compared with local and global with global; IG is not ranked in Infidelity, AOPCR and Neighbourhood Fidelity (measured on its own network).

## Ground truth

Local methods: per instance against the perturbation truth; global methods (and PDP / ALE slopes): once against the ablation truth (retraining). The two truths differ, so local and global values are not directly comparable.

| Method | NMAE ↓ | KRC ↑ |
|---|---|---|
| LIME | 0.176 [0.129–0.223] n=30 | 0.2 [0–0.55] n=30 |
| KernelSHAP | **0.143** [0.106–0.194] n=30 | **0.4** [0.05–0.6] n=30 |
| IG | 0.19 [0.115–0.235] n=30 | 0.2 [0–0.4] n=30 |


## Fidelity

AOPCR −: lower (more negative) is better. Infidelity, AOPCR and Neighbourhood Fidelity are in units of the explained output: IG is measured on the network it explained (in classification its logit, the other methods the probability), so its values are not on the same scale as the others'. Sensitivity-n is a correlation (scale-free). Surrogate R² / agreement: how closely the network IG explained follows the user's model (not a property of IG itself).

| Method | Infidelity ↓ | AOPCR + ↑ | AOPCR − ↓ | Sensitivity-n (mean) ↑ | Neighbourhood Fidelity ↓ |
|---|---|---|---|---|---|
| LIME | 0.131 [0.052–0.215] n=30 | -0.044 [-0.145–0.25] n=28 <sup>1</sup> | -0.286 [-0.338–0.107] n=30 | 0.483 [0.176–0.621] n=30 | 0.129 [0.061–0.341] n=30 |
| KernelSHAP | **0.074** [0.028–0.084] n=30 | **-9e-05** [-0.018–0.62] n=27 <sup>2</sup> | **-0.316** [-0.439–-0.015] n=29 <sup>3</sup> | 0.587 [0.479–0.669] n=30 | n/a (LIME only: needs its local model g) |
| IG | 4.56 [0.857–8.85] n=30 | 1.56 [-1.55–4.3] n=30 | -3.42 [-5.02–-1.08] n=29 <sup>4</sup> | **0.795** [0.685–0.912] n=30 | n/a (LIME only: needs its local model g) |

<sup>1</sup> 2 of 30 NaN: no feature with a positive attribution (K = 0) (instance 109, 120)  
<sup>2</sup> 3 of 30 NaN: no feature with a positive attribution (K = 0) (instance 54, 146, 179)  
<sup>3</sup> 1 of 30 NaN: no feature with a negative attribution (K = 0) (instance 231)  
<sup>4</sup> 1 of 30 NaN: no feature with a negative attribution (K = 0) (instance 131)  

## Robustness

VSI: agreement of the top-p features between runs with different seeds (stochastic methods only).

| Method | Max-Sensitivity ↓ | VSI top-3 (%) ↑ | VSI top-5 (%) ↑ |
|---|---|---|---|
| LIME | 0.293 [5e-05–0.684] n=30 | 93.3 [81.9–100] n=30 | n=0 (30 of 30 NaN: p ≥ number of features) |
| KernelSHAP | **0.161** [0.089–0.286] n=30 | n/a (exact KernelSHAP (few features): deterministic) | n/a (exact KernelSHAP (few features): deterministic) |
| IG | 0.215 [0.161–0.287] n=30 | n/a (deterministic) | n/a (deterministic) |
| PFI | n/a (needs local attributions) | 100 | n=0 (1 of 1 NaN: p ≥ number of features) |


## Complexity

Sparsity: higher = importance on fewer features (simpler, not necessarily more correct).

| Method | Sparsity (Gini) ↑ | Effective Complexity (ε=5%) ↓ |
|---|---|---|
| LIME | 0.404 [0.371–0.471] n=30 | **4** [4–5] n=30 |
| KernelSHAP | **0.462** [0.337–0.536] n=30 | **4** [3–5] n=30 |
| IG | 0.453 [0.378–0.554] n=30 | 5 [4–5] n=30 |
| PFI | 0.22 | n/a (needs local attributions) |


## Counterfactuals

| Method | Validity ↑ | Proximity (continuous) ↑ | Proximity (categorical) ↑ | CF Sparsity (# changed) ↓ | Justification ↑ |
|---|---|---|---|---|---|
| DiCE | 1 [1–1] n=60 | -1.01 [-1.14–-0.787] n=60 | n=0 (60 of 60 NaN: no categorical features) | 1.67 [1.33–1.67] n=60 | 1 [1–1] n=60 |


## Anchors

Precision / coverage measured on the test set; 'own estimate' is what Anchors reports on its own samples (diagnostic).

| Method | Precision (test) ↑ | Coverage (test) ↑ | Rule length ↓ | Precision (own estimate) ↑ | Coverage (own estimate) ↑ |
|---|---|---|---|---|---|
| Anchors | 1 [1–1] n=23 <sup>1</sup> | 0.025 [0.017–0.046] n=30 | 4 [3–4] n=30 | 0.964 [0.939–0.975] n=30 | 0.032 [0.021–0.042] n=30 |

<sup>1</sup> 7 of 30 NaN: rule covers 0 test points → precision 0/0  

## Heterogeneity

Descriptive (no better direction): lower = the ICE curves agree, so the PDP represents them well. Median over the features; see the per-feature figure.

| Method | ICE heterogeneity R_L2 — | ICE heterogeneity share — |
|---|---|---|
| PDP/ICE | 0.072 [0.071–0.104] n=5 | 0.907 [0.868–0.971] n=5 |


## Cost

Seconds per explanation (per instance for local methods, per run for global ones).

| Method | Runtime (s) ↓ |
|---|---|
| LIME | 0.114 [0.11–0.123] n=30 |
| KernelSHAP | 0.014 [0.014–0.015] n=30 |
| IG | **0.01** [0.01–0.01] n=30 |
| KernelSHAP global | 4.85 |
| IG global | 0.158 |
| PFI | 0.083 |
| PDP/ICE | 0.108 |
| ALE | **0.027** |
| Anchors | 0.196 [0.151–0.272] n=30 |
| DiCE | 0.301 [0.291–0.314] n=30 |

