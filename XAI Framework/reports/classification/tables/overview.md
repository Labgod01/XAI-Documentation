# Evaluation overview: classification

Cells: **median [Q1–Q3] n** over the explained instances (local methods) or a single value (global methods, n = 1). IQR = Q1–Q3, the middle 50% of the instances. ↑ higher is better, ↓ lower is better, — descriptive. n/a: the metric is not defined for that method (reason in brackets). **Bold**: best median of the column, local methods compared with local and global with global; IG is not ranked in Infidelity, AOPCR and Neighbourhood Fidelity (measured on its own network).

## Ground truth

Local methods: per instance against the perturbation truth; global methods (and PDP / ALE slopes): once against the ablation truth (retraining). The two truths differ, so local and global values are not directly comparable.

| Method | NMAE ↓ | KRC ↑ |
|---|---|---|
| LIME | 0.146 [0.103–0.181] n=30 | 0 [-0.196–0.214] n=30 |
| TreeSHAP | 0.146 [0.1–0.183] n=30 | **0.107** [-0.098–0.214] n=30 |
| KernelSHAP | **0.138** [0.102–0.178] n=30 | 0.071 [-0.071–0.214] n=30 |
| IG | 0.14 [0.127–0.18] n=30 | -0.018 [-0.134–0.196] n=30 |
| TreeSHAP global | 0.097 | 0.214 |
| KernelSHAP global | 0.099 | **0.286** |
| IG global | 0.102 | 0.071 |
| PFI | 0.1 | **0.286** |
| PDP/ICE | **0.089** | 0.143 |
| ALE | 0.098 | 0.071 |


## Fidelity

AOPCR −: lower (more negative) is better. Infidelity, AOPCR and Neighbourhood Fidelity are in units of the explained output: IG is measured on the network it explained (in classification its logit, the other methods the probability), so its values are not on the same scale as the others'. Sensitivity-n is a correlation (scale-free). Surrogate R² / agreement: how closely the network IG explained follows the user's model (not a property of IG itself).

| Method | Infidelity ↓ | AOPCR + ↑ | AOPCR − ↓ | Sensitivity-n (mean) ↑ | Neighbourhood Fidelity ↓ | Surrogate agreement ↑ |
|---|---|---|---|---|---|---|
| LIME | 0.038 [0.018–0.059] n=30 | 0.336 [-0.019–0.465] n=30 | -0.002 [-0.337–0.06] n=30 | 0.716 [0.436–0.792] n=30 | 0.065 [0.034–0.111] n=30 | n/a (IG only) |
| TreeSHAP | 0.015 [0.01–0.018] n=30 | 0.409 [-0.004–0.493] n=29 <sup>1</sup> | -0.009 [-0.371–0.024] n=29 <sup>2</sup> | 0.819 [0.492–0.892] n=30 | n/a (LIME only: needs its local model g) | n/a (IG only) |
| KernelSHAP | **0.012** [0.008–0.017] n=30 | **0.43** [-0.0003–0.498] n=29 <sup>3</sup> | **-0.036** [-0.399–0.018] n=28 <sup>4</sup> | 0.855 [0.558–0.901] n=30 | n/a (LIME only: needs its local model g) | n/a (IG only) |
| IG | 0.025 [0.012–0.048] n=30 | 1.25 [0.375–1.85] n=30 | -0.746 [-1.42–-0.42] n=30 | **0.981** [0.967–0.988] n=30 | n/a (LIME only: needs its local model g) | 0.942 |

<sup>1</sup> 1 of 30 NaN: no feature with a positive attribution (K = 0) (instance 306)  
<sup>2</sup> 1 of 30 NaN: no feature with a negative attribution (K = 0) (instance 376)  
<sup>3</sup> 1 of 30 NaN: no feature with a positive attribution (K = 0) (instance 443)  
<sup>4</sup> 2 of 30 NaN: no feature with a negative attribution (K = 0) (instance 266, 376)  

## Robustness

VSI: agreement of the top-p features between runs with different seeds (stochastic methods only).

| Method | Max-Sensitivity ↓ | VSI top-3 (%) ↑ | VSI top-5 (%) ↑ |
|---|---|---|---|
| LIME | 0.369 [0.149–0.654] n=30 | 100 [93.3–100] n=30 | 92.9 [87.1–100] n=30 |
| TreeSHAP | 0.24 [0.118–0.341] n=30 | n/a (deterministic) | n/a (deterministic) |
| KernelSHAP | 0.23 [0.126–0.313] n=30 | n/a (exact KernelSHAP (few features): deterministic) | n/a (exact KernelSHAP (few features): deterministic) |
| IG | **0.111** [0.082–0.143] n=30 | n/a (deterministic) | n/a (deterministic) |
| PFI | n/a (needs local attributions) | 100 | 100 |


## Complexity

Sparsity: higher = importance on fewer features (simpler, not necessarily more correct).

| Method | Sparsity (Gini) ↑ | Effective Complexity (ε=5%) ↓ |
|---|---|---|
| LIME | 0.436 [0.404–0.51] n=30 | 7 [6–8] n=30 |
| TreeSHAP | 0.487 [0.435–0.529] n=30 | **6** [6–7] n=30 |
| KernelSHAP | **0.492** [0.453–0.527] n=30 | **6** [6–7] n=30 |
| IG | 0.486 [0.444–0.566] n=30 | **6** [5–7] n=30 |
| PFI | 0.413 | n/a (needs local attributions) |


## Counterfactuals

| Method | Validity ↑ | Proximity (continuous) ↑ | Proximity (categorical) ↑ | CF Sparsity (# changed) ↓ | Justification ↑ |
|---|---|---|---|---|---|
| DiCE | 1 [1–1] n=30 | -0.803 [-0.906–-0.552] n=30 | n=0 (30 of 30 NaN: no categorical features) | 1.67 [1.42–2] n=30 | 1 [1–1] n=30 |


## Anchors

Precision / coverage measured on the test set; 'own estimate' is what Anchors reports on its own samples (diagnostic).

| Method | Precision (test) ↑ | Coverage (test) ↑ | Rule length ↓ | Precision (own estimate) ↑ | Coverage (own estimate) ↑ |
|---|---|---|---|---|---|
| Anchors | 1 [1–1] n=29 <sup>1</sup> | 0.058 [0.033–0.09] n=30 | 3 [3–4] n=30 | 0.989 [0.976–1] n=30 | 0.053 [0.034–0.095] n=30 |

<sup>1</sup> 1 of 30 NaN: rule covers 0 test points → precision 0/0 (instance 443)  

## Heterogeneity

Descriptive (no better direction): lower = the ICE curves agree, so the PDP represents them well. Median over the features; see the per-feature figure.

| Method | ICE heterogeneity R_L2 — | ICE heterogeneity share — |
|---|---|---|
| PDP/ICE | 0.008 [0.006–0.01] n=8 | 0.627 [0.544–0.795] n=8 |


## Cost

Seconds per explanation (per instance for local methods, per run for global ones).

| Method | Runtime (s) ↓ |
|---|---|
| LIME | 0.142 [0.138–0.145] n=30 |
| TreeSHAP | **0.002** [0.002–0.003] n=30 |
| KernelSHAP | 0.111 [0.109–0.116] n=30 |
| IG | 0.024 [0.022–0.026] n=30 |
| TreeSHAP global | 0.792 |
| KernelSHAP global | 66.2 |
| IG global | **0.28** |
| PFI | 11.6 |
| PDP/ICE | 2.77 |
| ALE | 0.322 |
| Anchors | 1.42 [1.24–1.75] n=30 |
| DiCE | 0.51 [0.497–0.519] n=30 |

