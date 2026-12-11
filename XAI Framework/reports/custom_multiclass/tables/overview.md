# Evaluation overview: custom_multiclass

Cells: **median [Q1–Q3] n** over the explained instances (local methods) or a single value (global methods, n = 1). IQR = Q1–Q3, the middle 50% of the instances. ↑ higher is better, ↓ lower is better, — descriptive. n/a: the metric is not defined for that method (reason in brackets). **Bold**: best median of the column, local methods compared with local and global with global; IG is not ranked in Infidelity, AOPCR and Neighbourhood Fidelity (measured on its own network).

## Ground truth

Local methods: per instance against the perturbation truth; global methods (and PDP / ALE slopes): once against the ablation truth (retraining). The two truths differ, so local and global values are not directly comparable.

| Method | NMAE ↓ | KRC ↑ |
|---|---|---|
| LIME | **0.182** [0.137–0.245] n=30 | **0.15** [-0.2–0.35] n=30 |
| TreeSHAP | 0.212 [0.143–0.285] n=30 | -0.15 [-0.4–0.2] n=30 |
| KernelSHAP | 0.216 [0.141–0.248] n=30 | -0.2 [-0.275–0.2] n=30 |
| IG | 0.192 [0.154–0.23] n=30 | **0.15** [-0.2–0.375] n=30 |
| TreeSHAP global | 0.065 | 0.5 |
| KernelSHAP global | 0.081 | 0.5 |
| IG global | **0.036** | 0.5 |
| PFI | 0.078 | 0.3 |
| PDP/ICE | 0.087 | **0.7** |
| ALE | 0.087 | 0.5 |


## Fidelity

AOPCR −: lower (more negative) is better. Infidelity, AOPCR and Neighbourhood Fidelity are in units of the explained output: IG is measured on the network it explained (in classification its logit, the other methods the probability), so its values are not on the same scale as the others'. Sensitivity-n is a correlation (scale-free). Surrogate R² / agreement: how closely the network IG explained follows the user's model (not a property of IG itself).

| Method | Infidelity ↓ | AOPCR + ↑ | AOPCR − ↓ | Sensitivity-n (mean) ↑ | Neighbourhood Fidelity ↓ | Surrogate agreement ↑ |
|---|---|---|---|---|---|---|
| LIME | 0.031 [0.016–0.062] n=30 | -0.02 [-0.124–0.342] n=28 <sup>1</sup> | -0.226 [-0.277–0.104] n=30 | 0.646 [0.287–0.754] n=30 | 0.055 [0.019–0.081] n=30 | n/a (IG only) |
| TreeSHAP | **0.011** [0.006–0.014] n=30 | **0.061** [-0.021–0.489] n=23 <sup>2</sup> | **-0.301** [-0.349–-0.247] n=25 <sup>3</sup> | 0.791 [0.655–0.83] n=30 | n/a (LIME only: needs its local model g) | n/a (IG only) |
| KernelSHAP | **0.011** [0.005–0.014] n=30 | **0.061** [-0.015–0.507] n=21 <sup>4</sup> | -0.286 [-0.342–-0.214] n=26 <sup>5</sup> | 0.79 [0.683–0.858] n=30 | n/a (LIME only: needs its local model g) | n/a (IG only) |
| IG | 0.8 [0.202–1.61] n=30 | 0.58 [-0.405–2.34] n=30 | -1.53 [-2.64–-0.824] n=30 | **0.839** [0.766–0.92] n=30 | n/a (LIME only: needs its local model g) | 0.95 |

<sup>1</sup> 2 of 30 NaN: no feature with a positive attribution (K = 0) (instance 109, 120)  
<sup>2</sup> 7 of 30 NaN: no feature with a positive attribution (K = 0)  
<sup>3</sup> 5 of 30 NaN: no feature with a negative attribution (K = 0)  
<sup>4</sup> 9 of 30 NaN: no feature with a positive attribution (K = 0)  
<sup>5</sup> 4 of 30 NaN: no feature with a negative attribution (K = 0)  

## Robustness

VSI: agreement of the top-p features between runs with different seeds (stochastic methods only).

| Method | Max-Sensitivity ↓ | VSI top-3 (%) ↑ | VSI top-5 (%) ↑ |
|---|---|---|---|
| LIME | **0.179** [0.002–0.68] n=30 | 100 [87.6–100] n=30 | n=0 (30 of 30 NaN: p ≥ number of features) |
| TreeSHAP | 0.287 [0.201–0.441] n=30 | n/a (deterministic) | n/a (deterministic) |
| KernelSHAP | 0.258 [0.169–0.482] n=30 | n/a (exact KernelSHAP (few features): deterministic) | n/a (exact KernelSHAP (few features): deterministic) |
| IG | 0.22 [0.165–0.281] n=30 | n/a (deterministic) | n/a (deterministic) |
| PFI | n/a (needs local attributions) | 100 | n=0 (1 of 1 NaN: p ≥ number of features) |


## Complexity

Sparsity: higher = importance on fewer features (simpler, not necessarily more correct).

| Method | Sparsity (Gini) ↑ | Effective Complexity (ε=5%) ↓ |
|---|---|---|
| LIME | **0.495** [0.297–0.539] n=30 | **5** [4–5] n=30 |
| TreeSHAP | 0.443 [0.353–0.522] n=30 | **5** [4–5] n=30 |
| KernelSHAP | 0.414 [0.316–0.475] n=30 | **5** [4–5] n=30 |
| IG | 0.421 [0.358–0.502] n=30 | **5** [4–5] n=30 |
| PFI | 0.355 | n/a (needs local attributions) |


## Counterfactuals

| Method | Validity ↑ | Proximity (continuous) ↑ | Proximity (categorical) ↑ | CF Sparsity (# changed) ↓ | Justification ↑ |
|---|---|---|---|---|---|
| DiCE | 1 [1–1] n=60 | -0.937 [-1.19–-0.725] n=60 | n=0 (60 of 60 NaN: no categorical features) | 1.67 [1.33–1.67] n=60 | 1 [1–1] n=60 |


## Anchors

Precision / coverage measured on the test set; 'own estimate' is what Anchors reports on its own samples (diagnostic).

| Method | Precision (test) ↑ | Coverage (test) ↑ | Rule length ↓ | Precision (own estimate) ↑ | Coverage (own estimate) ↑ |
|---|---|---|---|---|---|
| Anchors | 0.929 [0.857–1] n=24 <sup>1</sup> | 0.058 [0.021–0.108] n=30 | 3 [3–4] n=30 | 0.954 [0.884–0.967] n=30 | 0.055 [0.028–0.103] n=30 |

<sup>1</sup> 6 of 30 NaN: rule covers 0 test points → precision 0/0  

## Heterogeneity

Descriptive (no better direction): lower = the ICE curves agree, so the PDP represents them well. Median over the features; see the per-feature figure.

| Method | ICE heterogeneity R_L2 — | ICE heterogeneity share — |
|---|---|---|
| PDP/ICE | 0.016 [0.016–0.018] n=5 | 0.864 [0.767–0.883] n=5 |


## Cost

Seconds per explanation (per instance for local methods, per run for global ones).

| Method | Runtime (s) ↓ |
|---|---|
| LIME | 0.117 [0.116–0.12] n=30 |
| TreeSHAP | **0.001** [0.001–0.001] n=30 |
| KernelSHAP | 0.029 [0.028–0.03] n=30 |
| IG | 0.023 [0.02–0.025] n=30 |
| TreeSHAP global | 0.131 |
| KernelSHAP global | 9.79 |
| IG global | 0.319 |
| PFI | 13.8 |
| PDP/ICE | 0.842 |
| ALE | **0.112** |
| Anchors | 0.75 [0.414–1.07] n=30 |
| DiCE | 0.517 [0.503–0.618] n=30 |

