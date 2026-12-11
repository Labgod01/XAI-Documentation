# Evaluation overview: custom_nn_classification

Cells: **median [Q1–Q3] n** over the explained instances (local methods) or a single value (global methods, n = 1). IQR = Q1–Q3, the middle 50% of the instances. ↑ higher is better, ↓ lower is better, — descriptive. n/a: the metric is not defined for that method (reason in brackets). **Bold**: best median of the column, local methods compared with local and global with global; IG is not ranked in Infidelity, AOPCR and Neighbourhood Fidelity (measured on its own network).

## Ground truth

Local methods: per instance against the perturbation truth; global methods (and PDP / ALE slopes): once against the ablation truth (retraining). The two truths differ, so local and global values are not directly comparable.

| Method | NMAE ↓ | KRC ↑ |
|---|---|---|
| LIME | 0.139 [0.123–0.185] n=30 | 0.107 [0–0.429] n=30 |
| KernelSHAP | **0.125** [0.112–0.147] n=30 | 0.25 [0.018–0.482] n=30 |
| IG | **0.125** [0.105–0.163] n=30 | **0.321** [0.036–0.5] n=30 |


## Fidelity

AOPCR −: lower (more negative) is better. Infidelity, AOPCR and Neighbourhood Fidelity are in units of the explained output: IG is measured on the network it explained (in classification its logit, the other methods the probability), so its values are not on the same scale as the others'. Sensitivity-n is a correlation (scale-free). Surrogate R² / agreement: how closely the network IG explained follows the user's model (not a property of IG itself).

| Method | Infidelity ↓ | AOPCR + ↑ | AOPCR − ↓ | Sensitivity-n (mean) ↑ | Neighbourhood Fidelity ↓ |
|---|---|---|---|---|---|
| LIME | 0.101 [0.08–0.197] n=30 | 0.392 [-0.044–0.562] n=29 <sup>1</sup> | **3e-15** [-0.536–0.011] n=30 | 0.546 [0.339–0.637] n=30 | 0.108 [0.024–0.224] n=30 |
| KernelSHAP | **0.083** [0.074–0.103] n=30 | **0.431** [-0.0009–0.6] n=30 | **3e-15** [-0.664–0.006] n=30 | 0.638 [0.56–0.736] n=30 | n/a (LIME only: needs its local model g) |
| IG | 21.4 [15.6–33.2] n=30 | 10.6 [2.23–23.7] n=30 | -9.31 [-15.4–-3.39] n=30 | **0.916** [0.856–0.933] n=30 | n/a (LIME only: needs its local model g) |

<sup>1</sup> 1 of 30 NaN: no feature with a positive attribution (K = 0) (instance 568)  

## Robustness

VSI: agreement of the top-p features between runs with different seeds (stochastic methods only).

| Method | Max-Sensitivity ↓ | VSI top-3 (%) ↑ | VSI top-5 (%) ↑ |
|---|---|---|---|
| LIME | 0.445 [0.161–0.616] n=30 | 100 [88.1–100] n=30 | 88 [86.2–92.4] n=30 |
| KernelSHAP | **0.148** [0.104–0.214] n=30 | n/a (exact KernelSHAP (few features): deterministic) | n/a (exact KernelSHAP (few features): deterministic) |
| IG | 0.194 [0.139–0.27] n=30 | n/a (deterministic) | n/a (deterministic) |
| PFI | n/a (needs local attributions) | 82.2 | 100 |


## Complexity

Sparsity: higher = importance on fewer features (simpler, not necessarily more correct).

| Method | Sparsity (Gini) ↑ | Effective Complexity (ε=5%) ↓ |
|---|---|---|
| LIME | 0.461 [0.42–0.486] n=30 | 7 [4–7] n=30 |
| KernelSHAP | 0.476 [0.44–0.548] n=30 | **5.5** [4–7] n=30 |
| IG | **0.518** [0.443–0.57] n=30 | 6 [5–6] n=30 |
| PFI | 0.241 | n/a (needs local attributions) |


## Counterfactuals

| Method | Validity ↑ | Proximity (continuous) ↑ | Proximity (categorical) ↑ | CF Sparsity (# changed) ↓ | Justification ↑ |
|---|---|---|---|---|---|
| DiCE | 1 [1–1] n=30 | -0.713 [-0.854–-0.509] n=30 | n=0 (30 of 30 NaN: no categorical features) | 1.67 [1.33–1.67] n=30 | 1 [1–1] n=30 |


## Anchors

Precision / coverage measured on the test set; 'own estimate' is what Anchors reports on its own samples (diagnostic).

| Method | Precision (test) ↑ | Coverage (test) ↑ | Rule length ↓ | Precision (own estimate) ↑ | Coverage (own estimate) ↑ |
|---|---|---|---|---|---|
| Anchors | 1 [1–1] n=29 <sup>1</sup> | 0.05 [0.017–0.081] n=30 | 3 [3–4] n=30 | 0.974 [0.957–0.996] n=30 | 0.051 [0.031–0.07] n=30 |

<sup>1</sup> 1 of 30 NaN: rule covers 0 test points → precision 0/0 (instance 296)  

## Heterogeneity

Descriptive (no better direction): lower = the ICE curves agree, so the PDP represents them well. Median over the features; see the per-feature figure.

| Method | ICE heterogeneity R_L2 — | ICE heterogeneity share — |
|---|---|---|
| PDP/ICE | 0.06 [0.042–0.066] n=8 | 0.856 [0.808–0.983] n=8 |


## Cost

Seconds per explanation (per instance for local methods, per run for global ones).

| Method | Runtime (s) ↓ |
|---|---|
| LIME | 0.025 [0.024–0.03] n=30 |
| KernelSHAP | 0.051 [0.047–0.056] n=30 |
| IG | **0.014** [0.012–0.015] n=30 |
| KernelSHAP global | 34 |
| IG global | 0.115 |
| PFI | 0.165 |
| PDP/ICE | 0.206 |
| ALE | **0.062** |
| Anchors | 0.309 [0.278–0.369] n=30 |
| DiCE | 0.206 [0.196–0.224] n=30 |

