# Feature Agreement (top-3)

Share of the top-3 features two methods have in common ↑. Diagnostic: there is no ground truth, it shows whether the methods agree, not which one is right.

## Local methods

| Method A | Method B | Feature Agreement ↑ |
|---|---|---|
| IG | KernelSHAP | 1 [0.667–1] n=30 |
| IG | LIME | 1 [0.667–1] n=30 |
| IG | TreeSHAP | 1 [0.667–1] n=30 |
| KernelSHAP | LIME | 1 [0.667–1] n=30 |
| KernelSHAP | TreeSHAP | 1 [0.75–1] n=30 |
| LIME | TreeSHAP | 1 [1–1] n=30 |
| IG | KernelSHAP | 1 [0.667–1] n=30 |
| IG | LIME | 1 [0.667–1] n=30 |
| IG | TreeSHAP | 1 [1–1] n=30 |
| KernelSHAP | LIME | 1 [1–1] n=30 |
| KernelSHAP | TreeSHAP | 1 [0.667–1] n=30 |
| LIME | TreeSHAP | 1 [0.75–1] n=30 |
| IG | KernelSHAP | 1 [0.75–1] n=30 |
| IG | LIME | 1 [0.667–1] n=30 |
| IG | TreeSHAP | 1 [0.667–1] n=30 |
| KernelSHAP | LIME | 1 [0.75–1] n=30 |
| KernelSHAP | TreeSHAP | 1 [0.75–1] n=30 |
| LIME | TreeSHAP | 1 [0.667–1] n=30 |

## Global methods

| Method A | Method B | Feature Agreement ↑ |
|---|---|---|
| ALE | IG global | 1 |
| ALE | KernelSHAP global | 1 |
| ALE | PDP/ICE | 1 |
| ALE | PFI | 1 |
| ALE | TreeSHAP global | 1 |
| IG global | KernelSHAP global | 1 |
| IG global | PDP/ICE | 1 |
| IG global | PFI | 1 |
| IG global | TreeSHAP global | 1 |
| KernelSHAP global | PDP/ICE | 1 |
| KernelSHAP global | PFI | 1 |
| KernelSHAP global | TreeSHAP global | 1 |
| PDP/ICE | PFI | 1 |
| PDP/ICE | TreeSHAP global | 1 |
| PFI | TreeSHAP global | 1 |
| ALE | IG global | 1 |
| ALE | KernelSHAP global | 1 |
| ALE | PDP/ICE | 1 |
| ALE | PFI | 1 |
| ALE | TreeSHAP global | 1 |
| IG global | KernelSHAP global | 1 |
| IG global | PDP/ICE | 1 |
| IG global | PFI | 1 |
| IG global | TreeSHAP global | 1 |
| KernelSHAP global | PDP/ICE | 1 |
| KernelSHAP global | PFI | 1 |
| KernelSHAP global | TreeSHAP global | 1 |
| PDP/ICE | PFI | 1 |
| PDP/ICE | TreeSHAP global | 1 |
| PFI | TreeSHAP global | 1 |
| ALE | IG global | 0.667 |
| ALE | KernelSHAP global | 0.667 |
| ALE | PDP/ICE | 0.667 |
| ALE | PFI | 0.667 |
| ALE | TreeSHAP global | 0.667 |
| IG global | KernelSHAP global | 1 |
| IG global | PDP/ICE | 1 |
| IG global | PFI | 1 |
| IG global | TreeSHAP global | 1 |
| KernelSHAP global | PDP/ICE | 1 |
| KernelSHAP global | PFI | 1 |
| KernelSHAP global | TreeSHAP global | 1 |
| PDP/ICE | PFI | 1 |
| PDP/ICE | TreeSHAP global | 1 |
| PFI | TreeSHAP global | 1 |
