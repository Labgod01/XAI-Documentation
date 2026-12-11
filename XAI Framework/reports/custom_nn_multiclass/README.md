# Αξιολόγηση μεθόδων XAI: `custom_nn_multiclass`

Αναφορά που παράγεται αυτόματα από τα αποτελέσματα του Stage 2 (`outputs/eval_cases/custom_nn_multiclass/evaluation_results/`) με `python make_report.py`. Οι αριθμοί στο κείμενο υπολογίζονται από τα αποτελέσματα, δεν γράφονται με το χέρι.

## Πώς διαβάζεται

- **Πίνακες:** `διάμεσος [Q1–Q3] n`. Το IQR (Q1–Q3) είναι το μεσαίο 50% των instances, άρα δείχνει πόσο ποικίλλει η μετρική από instance σε instance. Global μέθοδοι: μία τιμή (n = 1).
- **↑ / ↓**: προς τα πού είναι καλύτερα. **—**: περιγραφική μετρική.
- **Bold**: η καλύτερη διάμεσος της στήλης (local με local, global με global).
- **n/a (λόγος)**: η μετρική δεν ορίζεται για τη μέθοδο. Υποσημειώσεις: γιατί κάποια instances δεν έχουν τιμή (n < 30).
- **Figures:** μικρά ημιδιάφανα σημεία = instances, μεγάλο σημείο με λευκό περίγραμμα ή μαύρη γραμμή = διάμεσος. Κάθε μέθοδος έχει το ίδιο χρώμα και σχήμα σε όλα τα figures.

## Περιορισμοί αυτού του demo

- **24 από τα 30 instances που αξιολογούνται είναι γραμμές εκπαίδευσης** (test = γραμμές 240–299). Σε αυτές το μοντέλο έχει σχεδόν μηδενικό σφάλμα, οπότε το local ground truth (perturbation) μετράει την ευαισθησία γύρω από απομνημονευμένα σημεία. Μελλοντική επέκταση: επιλογή μόνο από το test set.
- Δεν υπάρχει **ablation truth**: το μοντέλο (PyTorch) δεν ξαναεκπαιδεύεται από το framework, οπότε οι global μέθοδοι δεν έχουν NMAE/KRC.
- Στο classification το IG μετριέται στο **logit** του δικτύου του, οι άλλες μέθοδοι στην πιθανότητα: Infidelity, AOPCR και NF του IG δεν είναι στην ίδια κλίμακα (δεν συμμετέχει στο bold αυτών των στηλών).

## Ομάδα A · Ανταγωνίζονται (trade-offs)

### A1 · Anchors: precision, coverage, μήκος κανόνα

![Anchors: precision, coverage, μήκος κανόνα](figures/A1_anchors.png)

**Τι δείχνει:** Ένας κανόνας με υψηλή precision αλλά μικρό coverage είναι σωστός, αλλά αφορά ελάχιστες περιπτώσεις. Συχνά πιο μακρύς κανόνας σημαίνει μεγαλύτερη precision και μικρότερο coverage.

**Σε αυτό το demo:** Διάμεσος precision 1, coverage 0.025, μήκος κανόνα 4: οι κανόνες είναι σωστοί αλλά ο καθένας αφορά λίγα σημεία του test. 7 κανόνας/ες δεν καλύπτουν κανένα σημείο του test (precision 0/0, δεν εμφανίζεται).

### A2 · DiCE: validity, proximity, sparsity, justification

![DiCE: validity, proximity, sparsity, justification](figures/A2_dice.png)

**Τι δείχνει:** Validity vs proximity: όσο πιο κοντά στο x ψάχνει, τόσο πιο δύσκολα φτάνει τον στόχο. Proximity: μεγαλύτερο = καλύτερο (αρνητική απόσταση). Sparsity: μικρότερο = καλύτερο. Justification: αν τα counterfactuals στηρίζονται σε πραγματικά δεδομένα.

**Σε αυτό το demo:** Διάμεσοι: validity 1, proximity -1.01, sparsity 1.67 features, justification 1.

### A3 · Infidelity vs Sparsity (Gini) / Effective Complexity

![Infidelity vs Sparsity (Gini) / Effective Complexity](figures/A3_fidelity_vs_simplicity.png)

**Τι δείχνει:** Πιστότητα vs απλότητα: μια εξήγηση με λίγα features είναι εύκολη, αλλά μπορεί να μην είναι πιστή στο μοντέλο. Αν το μοντέλο εξαρτάται πράγματι από λίγα features, μια εξήγηση μπορεί να είναι και συμπαγής και πιστή.

**Σε αυτό το demo:** Infidelity (διάμεσος): LIME 0.13, KernelSHAP 0.07, IG 4.56. Sparsity (Gini): LIME 0.40, KernelSHAP 0.46, IG 0.45. Effective Complexity: LIME 4, KernelSHAP 4, IG 5.

## Ομάδα B · Συμπληρώνουν η μία την άλλη

### B1 · Infidelity vs Max-Sensitivity

![Infidelity vs Max-Sensitivity](figures/B1_infidelity_vs_max_sensitivity.png)

**Τι δείχνει:** Πιστότητα vs σταθερότητα: μόνο η σταθερότητα δεν αρκεί (μια σταθερή εξήγηση είναι τέλεια σταθερή αλλά άχρηστη). Οι Yeh et al. δείχνουν ότι τα δύο μπορούν να βελτιωθούν μαζί.

**Σε αυτό το demo:** Max-Sensitivity (διάμεσος): LIME 0.29, KernelSHAP 0.16, IG 0.21.

### B2 · NMAE vs KRC

![NMAE vs KRC](figures/B2_nmae_vs_krc.png)

**Τι δείχνει:** Σωστές τιμές (NMAE) vs σωστή σειρά των features (KRC).

**Σε αυτό το demo:** Local KRC (διάμεσος): LIME 0.20, KernelSHAP 0.40, IG 0.20. Global: χωρίς ablation truth (το μοντέλο δεν ξαναεκπαιδεύεται).

### B3 · VSI vs Max-Sensitivity

![VSI vs Max-Sensitivity](figures/B3_vsi_vs_max_sensitivity.png)

**Τι δείχνει:** Σταθερότητα όταν ξανατρέχει η μέθοδος (VSI) vs σταθερότητα όταν αλλάζει λίγο το instance (Max-Sensitivity).

**Σε αυτό το demo:** VSI top-3 (%): LIME 93.33; Max-Sensitivity: LIME 0.29.

### B5 · R_L2 vs heterogeneity share

![R_L2 vs heterogeneity share](figures/B5_heterogeneity.png)

**Τι δείχνει:** Απόλυτη vs σχετική ετερογένεια: το R_L2 μεγαλώνει με το μέγεθος της επίδρασης του feature, το share όχι.

**Σε αυτό το demo:** Share: διάμεσος 0.907, μέσος 0.883. Features με share > 0.5 (σε παρένθεση το μέγεθος της επίδρασής τους, RMS των καμπυλών ως % του μεγαλύτερου): f2 1.00 (37%), f4 0.97 (98%), f3 0.91 (100%), f0 0.87 (84%), f1 0.67 (97%).

### B6 · Infidelity, Feature Deletion, Sensitivity-n, NF

![Infidelity, Feature Deletion, Sensitivity-n, NF](figures/B6_fidelity_four_views.png)

**Τι δείχνει:** Τέσσερις όψεις της πιστότητας: ποσοτική ακρίβεια των τιμών (Infidelity), σωστή σειρά των features (Feature Deletion), συσχέτιση αθροίσματος attributions με την πτώση της πρόβλεψης (Sensitivity-n), και για το LIME πόσο καλά μιμείται το τοπικό γραμμικό μοντέλο το πραγματικό (NF). Αν διαφωνούν, η μέθοδος είναι πιστή με έναν τρόπο αλλά όχι με άλλον.

**Σε αυτό το demo:** Sensitivity-n (μέσος πάνω στο n, διάμεσος): LIME 0.48, KernelSHAP 0.59, IG 0.79. AOPCR +: LIME -0.04, KernelSHAP -9e-05, IG 1.56. NF του LIME: 0.129.

## Ομάδα Γ · Η μία εξηγεί την άλλη

### C1 · Heterogeneity share vs Feature Agreement

![Heterogeneity share vs Feature Agreement](figures/C1_heterogeneity_vs_agreement.png)

**Τι δείχνει:** Χαμηλό share = λίγες αλληλεπιδράσεις, άρα οι μέθοδοι αναμένεται να συμφωνούν. Υψηλό share = η διαφωνία είναι αναμενόμενη, όχι λάθος μιας μεθόδου. Άλλες αιτίες διαφωνίας: διαφορετικό background ή baseline, συσχετισμένα features, και στο IG ένα άλλο μοντέλο.

**Σε αυτό το demo:** Διάμεσος ICE share 0.907. Feature Agreement των local μεθόδων: 0.67.

### C3 · Runtime vs ποιότητα

![Runtime vs ποιότητα](figures/C3_runtime_vs_quality.png)

**Τι δείχνει:** Το κόστος για κάθε επίπεδο ποιότητας. Local και global δεν συγκρίνονται άμεσα: διαφορετικό ground truth, και χρόνος ανά instance έναντι χρόνου ανά run.

**Σε αυτό το demo:** Ποιότητα: KRC. local (s ανά instance): ταχύτερη IG (0.010 s), πιο αργή LIME (0.114 s).

## Figures που δεν παράγονται εδώ

- Local vs global KRC: δεν υπάρχει global KRC (χωρίς ablation truth: το μοντέλο δεν ξαναεκπαιδεύεται)
- Surrogate fidelity vs οι μετρικές του IG: το IG εξηγεί το ίδιο το μοντέλο (δεν υπάρχει άλλο δίκτυο)

## Πίνακες

Ίδιοι αριθμοί σε CSV για έλεγχο: [tables/overview.csv](tables/overview.csv), [tables/feature_agreement.csv](tables/feature_agreement.csv); τιμές ανά instance: `outputs/eval_cases/custom_nn_multiclass/evaluation_results/metrics_per_instance.csv`.


Cells: **median [Q1–Q3] n** over the explained instances (local methods) or a single value (global methods, n = 1). IQR = Q1–Q3, the middle 50% of the instances. ↑ higher is better, ↓ lower is better, — descriptive. n/a: the metric is not defined for that method (reason in brackets). **Bold**: best median of the column, local methods compared with local and global with global; IG is not ranked in Infidelity, AOPCR and Neighbourhood Fidelity (measured on its own network).

### Ground truth

Local methods: per instance against the perturbation truth; global methods (and PDP / ALE slopes): once against the ablation truth (retraining). The two truths differ, so local and global values are not directly comparable.

| Method | NMAE ↓ | KRC ↑ |
|---|---|---|
| LIME | 0.176 [0.129–0.223] n=30 | 0.2 [0–0.55] n=30 |
| KernelSHAP | **0.143** [0.106–0.194] n=30 | **0.4** [0.05–0.6] n=30 |
| IG | 0.19 [0.115–0.235] n=30 | 0.2 [0–0.4] n=30 |


### Fidelity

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

### Robustness

VSI: agreement of the top-p features between runs with different seeds (stochastic methods only).

| Method | Max-Sensitivity ↓ | VSI top-3 (%) ↑ | VSI top-5 (%) ↑ |
|---|---|---|---|
| LIME | 0.293 [5e-05–0.684] n=30 | 93.3 [81.9–100] n=30 | n=0 (30 of 30 NaN: p ≥ number of features) |
| KernelSHAP | **0.161** [0.089–0.286] n=30 | n/a (exact KernelSHAP (few features): deterministic) | n/a (exact KernelSHAP (few features): deterministic) |
| IG | 0.215 [0.161–0.287] n=30 | n/a (deterministic) | n/a (deterministic) |
| PFI | n/a (needs local attributions) | 100 | n=0 (1 of 1 NaN: p ≥ number of features) |


### Complexity

Sparsity: higher = importance on fewer features (simpler, not necessarily more correct).

| Method | Sparsity (Gini) ↑ | Effective Complexity (ε=5%) ↓ |
|---|---|---|
| LIME | 0.404 [0.371–0.471] n=30 | **4** [4–5] n=30 |
| KernelSHAP | **0.462** [0.337–0.536] n=30 | **4** [3–5] n=30 |
| IG | 0.453 [0.378–0.554] n=30 | 5 [4–5] n=30 |
| PFI | 0.22 | n/a (needs local attributions) |


### Counterfactuals

| Method | Validity ↑ | Proximity (continuous) ↑ | Proximity (categorical) ↑ | CF Sparsity (# changed) ↓ | Justification ↑ |
|---|---|---|---|---|---|
| DiCE | 1 [1–1] n=60 | -1.01 [-1.14–-0.787] n=60 | n=0 (60 of 60 NaN: no categorical features) | 1.67 [1.33–1.67] n=60 | 1 [1–1] n=60 |


### Anchors

Precision / coverage measured on the test set; 'own estimate' is what Anchors reports on its own samples (diagnostic).

| Method | Precision (test) ↑ | Coverage (test) ↑ | Rule length ↓ | Precision (own estimate) ↑ | Coverage (own estimate) ↑ |
|---|---|---|---|---|---|
| Anchors | 1 [1–1] n=23 <sup>1</sup> | 0.025 [0.017–0.046] n=30 | 4 [3–4] n=30 | 0.964 [0.939–0.975] n=30 | 0.032 [0.021–0.042] n=30 |

<sup>1</sup> 7 of 30 NaN: rule covers 0 test points → precision 0/0  

### Heterogeneity

Descriptive (no better direction): lower = the ICE curves agree, so the PDP represents them well. Median over the features; see the per-feature figure.

| Method | ICE heterogeneity R_L2 — | ICE heterogeneity share — |
|---|---|---|
| PDP/ICE | 0.072 [0.071–0.104] n=5 | 0.907 [0.868–0.971] n=5 |


### Cost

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



Share of the top-3 features two methods have in common ↑. Diagnostic: there is no ground truth, it shows whether the methods agree, not which one is right.

### Local methods

| Method A | Method B | Feature Agreement ↑ |
|---|---|---|
| IG | KernelSHAP | 0.667 [0.667–0.917] n=30 |
| IG | LIME | 0.667 [0.667–1] n=30 |
| IG | KernelSHAP | 0.667 [0.667–0.667] n=30 |
| IG | LIME | 0.667 [0.667–0.917] n=30 |
| IG | KernelSHAP | 0.667 [0.667–0.667] n=30 |
| IG | LIME | 0.667 [0.667–0.667] n=30 |
| KernelSHAP | LIME | 0.667 [0.667–1] n=30 |
| KernelSHAP | LIME | 0.667 [0.667–0.917] n=30 |
| KernelSHAP | LIME | 0.667 [0.667–0.917] n=30 |

### Global methods

| Method A | Method B | Feature Agreement ↑ |
|---|---|---|
| ALE | IG global | 0.667 |
| ALE | IG global | 0.667 |
| ALE | IG global | 0.667 |
| ALE | KernelSHAP global | 1 |
| ALE | KernelSHAP global | 1 |
| ALE | KernelSHAP global | 1 |
| ALE | PDP/ICE | 1 |
| ALE | PDP/ICE | 1 |
| ALE | PDP/ICE | 1 |
| ALE | PFI | 1 |
| IG global | KernelSHAP global | 0.667 |
| IG global | PDP/ICE | 0.667 |
| IG global | PFI | 0.667 |
| IG global | KernelSHAP global | 0.667 |
| IG global | PDP/ICE | 0.667 |
| IG global | PFI | 0.667 |
| IG global | KernelSHAP global | 0.667 |
| IG global | PDP/ICE | 0.667 |
| IG global | PFI | 0.667 |
| KernelSHAP global | PDP/ICE | 1 |
| KernelSHAP global | PFI | 1 |
| KernelSHAP global | PDP/ICE | 1 |
| KernelSHAP global | PFI | 1 |
| KernelSHAP global | PDP/ICE | 1 |
| KernelSHAP global | PFI | 1 |
| PDP/ICE | PFI | 1 |
| PDP/ICE | PFI | 1 |
| PDP/ICE | PFI | 1 |
