# Evaluation overview: custom_multitarget_regression

Cells: **median [Q1–Q3] n** over the explained instances (local methods) or a single value (global methods, n = 1). IQR = Q1–Q3, the middle 50% of the instances. ↑ higher is better, ↓ lower is better, — descriptive. n/a: the metric is not defined for that method (reason in brackets). **Bold**: best median of the column, local methods compared with local and global with global; IG is not ranked in Infidelity, AOPCR and Neighbourhood Fidelity (measured on its own network).

## Target `y1`

### Ground truth

Local methods: per instance against the perturbation truth; global methods (and PDP / ALE slopes): once against the ablation truth (retraining). The two truths differ, so local and global values are not directly comparable.

| Method | NMAE ↓ | KRC ↑ |
|---|---|---|
| LIME | **0.155** [0.099–0.217] n=30 | **0.6** [0.4–0.8] n=30 |
| TreeSHAP | 0.167 [0.104–0.231] n=30 | 0.4 [0.25–0.775] n=30 |
| KernelSHAP | 0.157 [0.096–0.235] n=30 | 0.5 [0.2–0.775] n=30 |
| IG | 0.169 [0.104–0.245] n=30 | 0.4 [0.2–0.6] n=30 |
| TreeSHAP global | 0.053 | **1** |
| KernelSHAP global | 0.05 | **1** |
| IG global | 0.058 | **1** |
| PFI | **0.043** | **1** |
| PDP/ICE | 0.046 | **1** |
| ALE | 0.083 | **1** |


### Fidelity

AOPCR −: lower (more negative) is better. Infidelity, AOPCR and Neighbourhood Fidelity are in units of the explained output: IG is measured on the network it explained (in classification its logit, the other methods the probability), so its values are not on the same scale as the others'. Sensitivity-n is a correlation (scale-free). Surrogate R² / agreement: how closely the network IG explained follows the user's model (not a property of IG itself).

| Method | Infidelity ↓ | AOPCR + ↑ | AOPCR − ↓ | Sensitivity-n (mean) ↑ | Neighbourhood Fidelity ↓ | Surrogate R² ↑ |
|---|---|---|---|---|---|---|
| LIME | 132 [54.1–318] n=30 | 38.6 [-0.658–77.7] n=30 | **-20.6** [-59.8–23.8] n=30 | 0.959 [0.936–0.985] n=30 | 481 [231–1.66e+03] n=30 | n/a (IG only) |
| TreeSHAP | **39.4** [28.2–69.7] n=30 | **39.4** [-1.63–77.7] n=30 | -20.4 [-59.8–20] n=30 | 0.981 [0.956–0.99] n=30 | n/a (LIME only: needs its local model g) | n/a (IG only) |
| KernelSHAP | 64.8 [39.5–87.1] n=30 | 36.5 [-0.582–77.7] n=30 | **-20.6** [-59.8–20.6] n=30 | 0.969 [0.932–0.99] n=30 | n/a (LIME only: needs its local model g) | n/a (IG only) |
| IG | 10.2 [4.21–36] n=30 | 44.1 [3.95–80] n=30 | -17.1 [-59.6–14.2] n=30 | **0.997** [0.995–0.999] n=30 | n/a (LIME only: needs its local model g) | 0.97 |


### Robustness

VSI: agreement of the top-p features between runs with different seeds (stochastic methods only).

| Method | Max-Sensitivity ↓ | VSI top-3 (%) ↑ | VSI top-5 (%) ↑ |
|---|---|---|---|
| LIME | 0.409 [0.012–0.716] n=30 | 100 [100–100] n=30 | n=0 (30 of 30 NaN: p ≥ number of features) |
| TreeSHAP | 0.177 [0.115–0.364] n=30 | n/a (deterministic) | n/a (deterministic) |
| KernelSHAP | 0.185 [0.114–0.319] n=30 | n/a (exact KernelSHAP (few features): deterministic) | n/a (exact KernelSHAP (few features): deterministic) |
| IG | **0.121** [0.084–0.162] n=30 | n/a (deterministic) | n/a (deterministic) |
| PFI | n/a (needs local attributions) | 100 | n=0 (1 of 1 NaN: p ≥ number of features) |


### Complexity

Sparsity: higher = importance on fewer features (simpler, not necessarily more correct).

| Method | Sparsity (Gini) ↑ | Effective Complexity (ε=5%) ↓ |
|---|---|---|
| LIME | 0.536 [0.461–0.586] n=30 | **2** [2–3] n=30 |
| TreeSHAP | 0.552 [0.488–0.623] n=30 | **2** [2–3] n=30 |
| KernelSHAP | **0.555** [0.496–0.601] n=30 | 2.5 [2–3] n=30 |
| IG | 0.533 [0.475–0.578] n=30 | 3 [2–3] n=30 |
| PFI | 0.623 | n/a (needs local attributions) |


### Counterfactuals

| Method | Validity ↑ | Proximity (continuous) ↑ | Proximity (categorical) ↑ | CF Sparsity (# changed) ↓ | Justification ↑ |
|---|---|---|---|---|---|
| DiCE | 1 [1–1] n=30 | -0.571 [-0.773–-0.362] n=30 | n=0 (30 of 30 NaN: no categorical features) | 1.67 [1.33–1.67] n=30 | 1 [1–1] n=30 |


### Heterogeneity

Descriptive (no better direction): lower = the ICE curves agree, so the PDP represents them well. Median over the features; see the per-feature figure.

| Method | ICE heterogeneity R_L2 — | ICE heterogeneity share — |
|---|---|---|
| PDP/ICE | 83.9 [20–95.4] n=5 | 0.134 [0.063–0.651] n=5 |


### Cost

Seconds per explanation (per instance for local methods, per run for global ones).

| Method | Runtime (s) ↓ |
|---|---|
| LIME | 0.069 [0.069–0.072] n=30 |
| TreeSHAP | **0.002** [0.002–0.002] n=30 |
| KernelSHAP | 0.031 [0.031–0.031] n=30 |
| IG | 0.013 [0.011–0.015] n=30 |
| TreeSHAP global | 0.464 |
| KernelSHAP global | 15 |
| IG global | **0.132** |
| PFI | 14.6 |
| PDP/ICE | 0.96 |
| ALE | 0.135 |
| DiCE | 0.28 [0.268–0.31] n=30 |


## Target `y2`

### Ground truth

Local methods: per instance against the perturbation truth; global methods (and PDP / ALE slopes): once against the ablation truth (retraining). The two truths differ, so local and global values are not directly comparable.

| Method | NMAE ↓ | KRC ↑ |
|---|---|---|
| LIME | **0.173** [0.118–0.214] n=30 | **0.6** [0.4–0.6] n=30 |
| TreeSHAP | 0.193 [0.112–0.236] n=30 | 0.4 [0.2–0.6] n=30 |
| KernelSHAP | 0.186 [0.112–0.244] n=30 | **0.6** [0.4–0.6] n=30 |
| IG | 0.192 [0.104–0.243] n=30 | 0.4 [0.2–0.6] n=30 |
| TreeSHAP global | 0.063 | **1** |
| KernelSHAP global | 0.061 | **1** |
| IG global | 0.07 | **1** |
| PFI | **0.048** | **1** |
| PDP/ICE | 0.069 | 0.8 |
| ALE | 0.097 | 0.8 |


### Fidelity

AOPCR −: lower (more negative) is better. Infidelity, AOPCR and Neighbourhood Fidelity are in units of the explained output: IG is measured on the network it explained (in classification its logit, the other methods the probability), so its values are not on the same scale as the others'. Sensitivity-n is a correlation (scale-free). Surrogate R² / agreement: how closely the network IG explained follows the user's model (not a property of IG itself).

| Method | Infidelity ↓ | AOPCR + ↑ | AOPCR − ↓ | Sensitivity-n (mean) ↑ | Neighbourhood Fidelity ↓ | Surrogate R² ↑ |
|---|---|---|---|---|---|---|
| LIME | 147 [77.2–291] n=30 | 39 [5.72–76.4] n=30 | -30.5 [-60.5–19.7] n=30 | 0.958 [0.902–0.987] n=30 | 1.52e+03 [470–2.21e+03] n=30 | n/a (IG only) |
| TreeSHAP | **65.2** [35.4–94.4] n=30 | 44 [8.68–76.8] n=30 | **-30.7** [-59.9–17.3] n=30 | 0.983 [0.971–0.99] n=30 | n/a (LIME only: needs its local model g) | n/a (IG only) |
| KernelSHAP | **65.2** [50.7–103] n=30 | **44.5** [8.48–76.8] n=30 | -30.5 [-60.3–17.9] n=30 | 0.972 [0.941–0.984] n=30 | n/a (LIME only: needs its local model g) | n/a (IG only) |
| IG | 33.4 [4.29–63.6] n=30 | 53 [5.65–84.7] n=30 | -27.3 [-62.2–19.7] n=30 | **0.995** [0.989–0.998] n=30 | n/a (LIME only: needs its local model g) | 0.974 |


### Robustness

VSI: agreement of the top-p features between runs with different seeds (stochastic methods only).

| Method | Max-Sensitivity ↓ | VSI top-3 (%) ↑ | VSI top-5 (%) ↑ |
|---|---|---|---|
| LIME | 0.383 [0.006–1.15] n=30 | 100 [100–100] n=30 | n=0 (30 of 30 NaN: p ≥ number of features) |
| TreeSHAP | 0.186 [0.129–0.421] n=30 | n/a (deterministic) | n/a (deterministic) |
| KernelSHAP | 0.207 [0.117–0.362] n=30 | n/a (exact KernelSHAP (few features): deterministic) | n/a (exact KernelSHAP (few features): deterministic) |
| IG | **0.142** [0.094–0.184] n=30 | n/a (deterministic) | n/a (deterministic) |
| PFI | n/a (needs local attributions) | 100 | n=0 (1 of 1 NaN: p ≥ number of features) |


### Complexity

Sparsity: higher = importance on fewer features (simpler, not necessarily more correct).

| Method | Sparsity (Gini) ↑ | Effective Complexity (ε=5%) ↓ |
|---|---|---|
| LIME | 0.508 [0.458–0.563] n=30 | **3** [2.25–3] n=30 |
| TreeSHAP | **0.561** [0.499–0.612] n=30 | **3** [2–3] n=30 |
| KernelSHAP | 0.556 [0.482–0.596] n=30 | **3** [2–3] n=30 |
| IG | 0.513 [0.483–0.57] n=30 | **3** [3–3] n=30 |
| PFI | 0.526 | n/a (needs local attributions) |


### Counterfactuals

| Method | Validity ↑ | Proximity (continuous) ↑ | Proximity (categorical) ↑ | CF Sparsity (# changed) ↓ | Justification ↑ |
|---|---|---|---|---|---|
| DiCE | 1 [1–1] n=30 | -0.398 [-0.616–-0.309] n=30 | n=0 (30 of 30 NaN: no categorical features) | 1.33 [1.33–1.67] n=30 | 1 [1–1] n=30 |


### Heterogeneity

Descriptive (no better direction): lower = the ICE curves agree, so the PDP represents them well. Median over the features; see the per-feature figure.

| Method | ICE heterogeneity R_L2 — | ICE heterogeneity share — |
|---|---|---|
| PDP/ICE | 107 [25.9–140] n=5 | 0.097 [0.04–0.826] n=5 |


### Cost

Seconds per explanation (per instance for local methods, per run for global ones).

| Method | Runtime (s) ↓ |
|---|---|
| LIME | 0.075 [0.073–0.078] n=30 |
| TreeSHAP | **0.002** [0.002–0.002] n=30 |
| KernelSHAP | 0.031 [0.031–0.032] n=30 |
| IG | 0.012 [0.011–0.015] n=30 |
| TreeSHAP global | 0.457 |
| KernelSHAP global | 9.58 |
| IG global | **0.129** |
| PFI | 1.84 |
| PDP/ICE | 0.881 |
| ALE | 0.14 |
| DiCE | 0.261 [0.255–0.312] n=30 |


## Target `y3`

### Ground truth

Local methods: per instance against the perturbation truth; global methods (and PDP / ALE slopes): once against the ablation truth (retraining). The two truths differ, so local and global values are not directly comparable.

| Method | NMAE ↓ | KRC ↑ |
|---|---|---|
| LIME | **0.159** [0.099–0.226] n=30 | **0.4** [0.2–0.6] n=30 |
| TreeSHAP | 0.176 [0.109–0.242] n=30 | **0.4** [0–0.6] n=30 |
| KernelSHAP | 0.172 [0.115–0.226] n=30 | **0.4** [0–0.6] n=30 |
| IG | 0.181 [0.125–0.239] n=30 | 0.2 [0–0.55] n=30 |
| TreeSHAP global | 0.048 | **1** |
| KernelSHAP global | 0.048 | **1** |
| IG global | 0.08 | **1** |
| PFI | **0.03** | **1** |
| PDP/ICE | 0.033 | **1** |
| ALE | 0.078 | 0.8 |


### Fidelity

AOPCR −: lower (more negative) is better. Infidelity, AOPCR and Neighbourhood Fidelity are in units of the explained output: IG is measured on the network it explained (in classification its logit, the other methods the probability), so its values are not on the same scale as the others'. Sensitivity-n is a correlation (scale-free). Surrogate R² / agreement: how closely the network IG explained follows the user's model (not a property of IG itself).

| Method | Infidelity ↓ | AOPCR + ↑ | AOPCR − ↓ | Sensitivity-n (mean) ↑ | Neighbourhood Fidelity ↓ | Surrogate R² ↑ |
|---|---|---|---|---|---|---|
| LIME | 115 [64.3–266] n=30 | 34.8 [2.62–81.6] n=30 | -13.6 [-54–26.1] n=30 | 0.956 [0.876–0.979] n=30 | 873 [410–1.37e+03] n=30 | n/a (IG only) |
| TreeSHAP | 77.8 [40.9–114] n=30 | **35.2** [3.94–81.4] n=30 | **-21.3** [-60.9–26.6] n=30 | 0.979 [0.952–0.988] n=30 | n/a (LIME only: needs its local model g) | n/a (IG only) |
| KernelSHAP | **59.1** [44.6–100] n=30 | 35 [0.312–81.4] n=30 | -18.9 [-59.1–26.1] n=30 | 0.968 [0.951–0.988] n=30 | n/a (LIME only: needs its local model g) | n/a (IG only) |
| IG | 12.8 [5.38–36.8] n=30 | 46.9 [9.37–79.8] n=30 | -20.5 [-55.4–18.6] n=30 | **0.997** [0.992–0.998] n=30 | n/a (LIME only: needs its local model g) | 0.938 |


### Robustness

VSI: agreement of the top-p features between runs with different seeds (stochastic methods only).

| Method | Max-Sensitivity ↓ | VSI top-3 (%) ↑ | VSI top-5 (%) ↑ |
|---|---|---|---|
| LIME | 0.294 [0.012–1.01] n=30 | 100 [100–100] n=30 | n=0 (30 of 30 NaN: p ≥ number of features) |
| TreeSHAP | 0.202 [0.128–0.281] n=30 | n/a (deterministic) | n/a (deterministic) |
| KernelSHAP | 0.21 [0.126–0.281] n=30 | n/a (exact KernelSHAP (few features): deterministic) | n/a (exact KernelSHAP (few features): deterministic) |
| IG | **0.149** [0.101–0.181] n=30 | n/a (deterministic) | n/a (deterministic) |
| PFI | n/a (needs local attributions) | 100 | n=0 (1 of 1 NaN: p ≥ number of features) |


### Complexity

Sparsity: higher = importance on fewer features (simpler, not necessarily more correct).

| Method | Sparsity (Gini) ↑ | Effective Complexity (ε=5%) ↓ |
|---|---|---|
| LIME | 0.447 [0.35–0.558] n=30 | **3** [2–3] n=30 |
| TreeSHAP | **0.511** [0.42–0.569] n=30 | **3** [2–3] n=30 |
| KernelSHAP | 0.503 [0.417–0.574] n=30 | **3** [2–3] n=30 |
| IG | 0.478 [0.438–0.526] n=30 | **3** [3–4] n=30 |
| PFI | 0.601 | n/a (needs local attributions) |


### Counterfactuals

| Method | Validity ↑ | Proximity (continuous) ↑ | Proximity (categorical) ↑ | CF Sparsity (# changed) ↓ | Justification ↑ |
|---|---|---|---|---|---|
| DiCE | 1 [1–1] n=30 | -0.484 [-0.605–-0.311] n=30 | n=0 (30 of 30 NaN: no categorical features) | 1.33 [1.33–1.33] n=30 | 1 [1–1] n=30 |


### Heterogeneity

Descriptive (no better direction): lower = the ICE curves agree, so the PDP represents them well. Median over the features; see the per-feature figure.

| Method | ICE heterogeneity R_L2 — | ICE heterogeneity share — |
|---|---|---|
| PDP/ICE | 78.2 [66.1–113] n=5 | 0.179 [0.061–0.378] n=5 |


### Cost

Seconds per explanation (per instance for local methods, per run for global ones).

| Method | Runtime (s) ↓ |
|---|---|
| LIME | 0.069 [0.069–0.072] n=30 |
| TreeSHAP | **0.002** [0.002–0.002] n=30 |
| KernelSHAP | 0.031 [0.031–0.032] n=30 |
| IG | 0.011 [0.01–0.015] n=30 |
| TreeSHAP global | 0.459 |
| KernelSHAP global | 9.66 |
| IG global | 0.196 |
| PFI | 0.353 |
| PDP/ICE | 0.853 |
| ALE | **0.12** |
| DiCE | 0.258 [0.254–0.262] n=30 |

