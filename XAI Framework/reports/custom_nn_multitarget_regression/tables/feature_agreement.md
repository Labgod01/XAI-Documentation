# Feature Agreement (top-3)

Share of the top-3 features two methods have in common ↑. Diagnostic: there is no ground truth, it shows whether the methods agree, not which one is right.

## Local methods

| Method A | Method B | Feature Agreement ↑ |
|---|---|---|
| IG | KernelSHAP | 1 [0.667–1] n=30 |
| IG | LIME | 1 [0.667–1] n=30 |
| KernelSHAP | LIME | 1 [1–1] n=30 |
| IG | KernelSHAP | 1 [0.667–1] n=30 |
| IG | LIME | 1 [0.667–1] n=30 |
| KernelSHAP | LIME | 1 [0.667–1] n=30 |

## Global methods

| Method A | Method B | Feature Agreement ↑ |
|---|---|---|
| ALE | IG global | 1 |
| ALE | KernelSHAP global | 1 |
| ALE | PDP/ICE | 1 |
| ALE | PFI | 1 |
| IG global | KernelSHAP global | 1 |
| IG global | PDP/ICE | 1 |
| IG global | PFI | 1 |
| KernelSHAP global | PDP/ICE | 1 |
| KernelSHAP global | PFI | 1 |
| PDP/ICE | PFI | 1 |
| ALE | IG global | 1 |
| ALE | KernelSHAP global | 1 |
| ALE | PDP/ICE | 1 |
| ALE | PFI | 1 |
| IG global | KernelSHAP global | 1 |
| IG global | PDP/ICE | 1 |
| IG global | PFI | 1 |
| KernelSHAP global | PDP/ICE | 1 |
| KernelSHAP global | PFI | 1 |
| PDP/ICE | PFI | 1 |
