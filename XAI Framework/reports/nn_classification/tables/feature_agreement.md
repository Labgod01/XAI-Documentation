# Feature Agreement (top-3)

Share of the top-3 features two methods have in common ↑. Diagnostic: there is no ground truth, it shows whether the methods agree, not which one is right.

## Local methods

| Method A | Method B | Feature Agreement ↑ |
|---|---|---|
| IG | KernelSHAP | 0.667 [0.667–0.917] n=30 |
| IG | LIME | 0.667 [0.333–0.667] n=30 |
| KernelSHAP | LIME | 0.667 [0.667–0.667] n=30 |

## Global methods

| Method A | Method B | Feature Agreement ↑ |
|---|---|---|
| ALE | IG global | 1 |
| ALE | KernelSHAP global | 1 |
| ALE | PDP/ICE | 0.667 |
| ALE | PFI | 0.667 |
| IG global | KernelSHAP global | 1 |
| IG global | PDP/ICE | 0.667 |
| IG global | PFI | 0.667 |
| KernelSHAP global | PDP/ICE | 0.667 |
| KernelSHAP global | PFI | 0.667 |
| PDP/ICE | PFI | 0.667 |
