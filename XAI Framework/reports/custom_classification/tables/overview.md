# Evaluation overview: custom_classification

Cells: **median [Q1–Q3] n** over the explained instances (local methods) or a single value (global methods, n = 1). IQR = Q1–Q3, the middle 50% of the instances. ↑ higher is better, ↓ lower is better, — descriptive. n/a: the metric is not defined for that method (reason in brackets). **Bold**: best median of the column, local methods compared with local and global with global; IG is not ranked in Infidelity, AOPCR and Neighbourhood Fidelity (measured on its own network).

## Ground truth

Local methods: per instance against the perturbation truth; global methods (and PDP / ALE slopes): once against the ablation truth (retraining). The two truths differ, so local and global values are not directly comparable.

| Method | NMAE ↓ | KRC ↑ |
|---|---|---|
| LIME | 0.187 [0.147–0.231] n=30 | **0** [-0.2–0.35] n=30 |
| TreeSHAP | 0.17 [0.141–0.199] n=30 | **0** [-0.2–0.2] n=30 |
| KernelSHAP | **0.167** [0.125–0.199] n=30 | **0** [-0.2–0.4] n=30 |
| IG | 0.201 [0.16–0.263] n=30 | -0.1 [-0.4–0] n=30 |
| TreeSHAP global | 0.092 | 0 |
| KernelSHAP global | 0.094 | 0 |
| IG global | 0.082 | -0.2 |
| PFI | 0.081 | **0.2** |
| PDP/ICE | **0.068** | **0.2** |
| ALE | 0.078 | **0.2** |


## Fidelity

AOPCR −: lower (more negative) is better. Infidelity, AOPCR and Neighbourhood Fidelity are in units of the explained output: IG is measured on the network it explained (in classification its logit, the other methods the probability), so its values are not on the same scale as the others'. Sensitivity-n is a correlation (scale-free). Surrogate R² / agreement: how closely the network IG explained follows the user's model (not a property of IG itself).

| Method | Infidelity ↓ | AOPCR + ↑ | AOPCR − ↓ | Sensitivity-n (mean) ↑ | Neighbourhood Fidelity ↓ | Surrogate agreement ↑ |
|---|---|---|---|---|---|---|
| LIME | 0.009 [0.005–0.012] n=30 | 0.132 [0.085–0.233] n=28 <sup>1</sup> | -0.004 [-0.171–0.045] n=28 <sup>2</sup> | 0.702 [0.559–0.821] n=30 | 0.015 [0.007–0.034] n=30 | n/a (IG only) |
| TreeSHAP | **0.006** [0.004–0.008] n=30 | **0.211** [0.114–0.247] n=28 <sup>3</sup> | **-0.055** [-0.203–0.003] n=27 <sup>4</sup> | 0.763 [0.715–0.853] n=30 | n/a (LIME only: needs its local model g) | n/a (IG only) |
| KernelSHAP | 0.008 [0.004–0.009] n=30 | 0.208 [0.108–0.246] n=29 <sup>5</sup> | -0.027 [-0.203–-0.003] n=27 <sup>6</sup> | 0.755 [0.66–0.83] n=30 | n/a (LIME only: needs its local model g) | n/a (IG only) |
| IG | 0.285 [0.12–0.439] n=30 | 1.3 [0.403–2.23] n=30 | -0.862 [-1.56–-0.173] n=26 <sup>7</sup> | **0.91** [0.885–0.942] n=30 | n/a (LIME only: needs its local model g) | 0.875 |

<sup>1</sup> 2 of 30 NaN: no feature with a positive attribution (K = 0) (instance 220, 461)  
<sup>2</sup> 2 of 30 NaN: no feature with a negative attribution (K = 0) (instance 404, 429)  
<sup>3</sup> 2 of 30 NaN: no feature with a positive attribution (K = 0) (instance 76, 220)  
<sup>4</sup> 3 of 30 NaN: no feature with a negative attribution (K = 0) (instance 51, 241, 404)  
<sup>5</sup> 1 of 30 NaN: no feature with a positive attribution (K = 0) (instance 220)  
<sup>6</sup> 3 of 30 NaN: no feature with a negative attribution (K = 0) (instance 51, 241, 404)  
<sup>7</sup> 4 of 30 NaN: no feature with a negative attribution (K = 0)  

## Robustness

VSI: agreement of the top-p features between runs with different seeds (stochastic methods only).

| Method | Max-Sensitivity ↓ | VSI top-3 (%) ↑ | VSI top-5 (%) ↑ |
|---|---|---|---|
| LIME | 0.263 [0.003–0.616] n=30 | 100 [100–100] n=30 | n=0 (30 of 30 NaN: p ≥ number of features) |
| TreeSHAP | 0.415 [0.241–0.632] n=30 | n/a (deterministic) | n/a (deterministic) |
| KernelSHAP | 0.419 [0.24–0.611] n=30 | n/a (exact KernelSHAP (few features): deterministic) | n/a (exact KernelSHAP (few features): deterministic) |
| IG | **0.195** [0.134–0.253] n=30 | n/a (deterministic) | n/a (deterministic) |
| PFI | n/a (needs local attributions) | 100 | n=0 (1 of 1 NaN: p ≥ number of features) |


## Complexity

Sparsity: higher = importance on fewer features (simpler, not necessarily more correct).

| Method | Sparsity (Gini) ↑ | Effective Complexity (ε=5%) ↓ |
|---|---|---|
| LIME | 0.422 [0.358–0.512] n=30 | 5 [4.25–5] n=30 |
| TreeSHAP | 0.4 [0.321–0.483] n=30 | 5 [4–5] n=30 |
| KernelSHAP | 0.361 [0.319–0.465] n=30 | 5 [4–5] n=30 |
| IG | **0.474** [0.392–0.57] n=30 | **4** [4–5] n=30 |
| PFI | 0.218 | n/a (needs local attributions) |


## Counterfactuals

| Method | Validity ↑ | Proximity (continuous) ↑ | Proximity (categorical) ↑ | CF Sparsity (# changed) ↓ | Justification ↑ |
|---|---|---|---|---|---|
| DiCE | 1 [1–1] n=30 | -0.807 [-0.981–-0.633] n=30 | n=0 (30 of 30 NaN: no categorical features) | 1.67 [1.33–1.92] n=30 | 1 [1–1] n=30 |


## Anchors

Precision / coverage measured on the test set; 'own estimate' is what Anchors reports on its own samples (diagnostic).

| Method | Precision (test) ↑ | Coverage (test) ↑ | Rule length ↓ | Precision (own estimate) ↑ | Coverage (own estimate) ↑ |
|---|---|---|---|---|---|
| Anchors | 1 [0.899–1] n=28 <sup>1</sup> | 0.083 [0.04–0.131] n=30 | 3 [2.25–4] n=30 | 0.967 [0.887–0.991] n=30 | 0.097 [0.048–0.126] n=30 |

<sup>1</sup> 2 of 30 NaN: rule covers 0 test points → precision 0/0 (instance 76, 461)  

## Heterogeneity

Descriptive (no better direction): lower = the ICE curves agree, so the PDP represents them well. Median over the features; see the per-feature figure.

| Method | ICE heterogeneity R_L2 — | ICE heterogeneity share — |
|---|---|---|
| PDP/ICE | 0.004 [0.002–0.005] n=5 | 0.522 [0.374–0.611] n=5 |


## Cost

Seconds per explanation (per instance for local methods, per run for global ones).

| Method | Runtime (s) ↓ |
|---|---|
| LIME | 0.107 [0.106–0.11] n=30 |
| TreeSHAP | **0.002** [0.002–0.002] n=30 |
| KernelSHAP | 0.058 [0.057–0.061] n=30 |
| IG | 0.012 [0.011–0.015] n=30 |
| TreeSHAP global | 0.935 |
| KernelSHAP global | 35.3 |
| IG global | **0.123** |
| PFI | 10.8 |
| PDP/ICE | 2.78 |
| ALE | 0.398 |
| Anchors | 0.878 [0.75–1.66] n=30 |
| DiCE | 0.47 [0.451–0.513] n=30 |

