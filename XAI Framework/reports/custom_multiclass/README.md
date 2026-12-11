# Αξιολόγηση μεθόδων XAI: `custom_multiclass`

Αναφορά που παράγεται αυτόματα από τα αποτελέσματα του Stage 2 (`outputs/eval_cases/custom_multiclass/evaluation_results/`) με `python make_report.py`. Οι αριθμοί στο κείμενο υπολογίζονται από τα αποτελέσματα, δεν γράφονται με το χέρι.

## Πώς διαβάζεται

- **Πίνακες:** `διάμεσος [Q1–Q3] n`. Το IQR (Q1–Q3) είναι το μεσαίο 50% των instances, άρα δείχνει πόσο ποικίλλει η μετρική από instance σε instance. Global μέθοδοι: μία τιμή (n = 1).
- **↑ / ↓**: προς τα πού είναι καλύτερα. **—**: περιγραφική μετρική.
- **Bold**: η καλύτερη διάμεσος της στήλης (local με local, global με global).
- **n/a (λόγος)**: η μετρική δεν ορίζεται για τη μέθοδο. Υποσημειώσεις: γιατί κάποια instances δεν έχουν τιμή (n < 30).
- **Figures:** μικρά ημιδιάφανα σημεία = instances, μεγάλο σημείο με λευκό περίγραμμα ή μαύρη γραμμή = διάμεσος. Κάθε μέθοδος έχει το ίδιο χρώμα και σχήμα σε όλα τα figures.

## Περιορισμοί αυτού του demo

- **24 από τα 30 instances που αξιολογούνται είναι γραμμές εκπαίδευσης** (test = γραμμές 240–299). Σε αυτές το μοντέλο έχει σχεδόν μηδενικό σφάλμα, οπότε το local ground truth (perturbation) μετράει την ευαισθησία γύρω από απομνημονευμένα σημεία. Μελλοντική επέκταση: επιλογή μόνο από το test set.
- Στο classification το **ablation truth** (επανεκπαίδευση, 1 − accuracy) είναι χοντροκομμένο: κάθε τιμή είναι πολλαπλάσιο του 1/(μέγεθος test) και πολλά features ισοπαλούν, οπότε το global KRC κρίνεται από διαφορές λίγων λαθών.
- Το **IG εξηγεί ένα άλλο δίκτυο**, όχι το μοντέλο: οι μετρικές του αφορούν εκείνο το δίκτυο (βλ. C2).
- Στο classification το IG μετριέται στο **logit** του δικτύου του, οι άλλες μέθοδοι στην πιθανότητα: Infidelity, AOPCR και NF του IG δεν είναι στην ίδια κλίμακα (δεν συμμετέχει στο bold αυτών των στηλών).

## Ομάδα A · Ανταγωνίζονται (trade-offs)

### A1 · Anchors: precision, coverage, μήκος κανόνα

![Anchors: precision, coverage, μήκος κανόνα](figures/A1_anchors.png)

**Τι δείχνει:** Ένας κανόνας με υψηλή precision αλλά μικρό coverage είναι σωστός, αλλά αφορά ελάχιστες περιπτώσεις. Συχνά πιο μακρύς κανόνας σημαίνει μεγαλύτερη precision και μικρότερο coverage.

**Σε αυτό το demo:** Διάμεσος precision 0.93, coverage 0.058, μήκος κανόνα 3: οι κανόνες είναι σωστοί αλλά ο καθένας αφορά λίγα σημεία του test. 6 κανόνας/ες δεν καλύπτουν κανένα σημείο του test (precision 0/0, δεν εμφανίζεται).

### A2 · DiCE: validity, proximity, sparsity, justification

![DiCE: validity, proximity, sparsity, justification](figures/A2_dice.png)

**Τι δείχνει:** Validity vs proximity: όσο πιο κοντά στο x ψάχνει, τόσο πιο δύσκολα φτάνει τον στόχο. Proximity: μεγαλύτερο = καλύτερο (αρνητική απόσταση). Sparsity: μικρότερο = καλύτερο. Justification: αν τα counterfactuals στηρίζονται σε πραγματικά δεδομένα.

**Σε αυτό το demo:** Διάμεσοι: validity 1, proximity -0.94, sparsity 1.67 features, justification 1.

### A3 · Infidelity vs Sparsity (Gini) / Effective Complexity

![Infidelity vs Sparsity (Gini) / Effective Complexity](figures/A3_fidelity_vs_simplicity.png)

**Τι δείχνει:** Πιστότητα vs απλότητα: μια εξήγηση με λίγα features είναι εύκολη, αλλά μπορεί να μην είναι πιστή στο μοντέλο. Αν το μοντέλο εξαρτάται πράγματι από λίγα features, μια εξήγηση μπορεί να είναι και συμπαγής και πιστή.

**Σε αυτό το demo:** Infidelity (διάμεσος): LIME 0.03, TreeSHAP 0.01, KernelSHAP 0.01, IG 0.80. Sparsity (Gini): LIME 0.49, TreeSHAP 0.44, KernelSHAP 0.41, IG 0.42. Effective Complexity: LIME 5, TreeSHAP 5, KernelSHAP 5, IG 5.

## Ομάδα B · Συμπληρώνουν η μία την άλλη

### B1 · Infidelity vs Max-Sensitivity

![Infidelity vs Max-Sensitivity](figures/B1_infidelity_vs_max_sensitivity.png)

**Τι δείχνει:** Πιστότητα vs σταθερότητα: μόνο η σταθερότητα δεν αρκεί (μια σταθερή εξήγηση είναι τέλεια σταθερή αλλά άχρηστη). Οι Yeh et al. δείχνουν ότι τα δύο μπορούν να βελτιωθούν μαζί.

**Σε αυτό το demo:** Max-Sensitivity (διάμεσος): LIME 0.18, TreeSHAP 0.29, KernelSHAP 0.26, IG 0.22.

### B2 · NMAE vs KRC

![NMAE vs KRC](figures/B2_nmae_vs_krc.png)

**Τι δείχνει:** Σωστές τιμές (NMAE) vs σωστή σειρά των features (KRC).

**Σε αυτό το demo:** Local KRC (διάμεσος): LIME 0.15, TreeSHAP -0.15, KernelSHAP -0.20, IG 0.15. Global KRC: TreeSHAP global 0.50, KernelSHAP global 0.50, IG global 0.50, PFI 0.30, PDP/ICE 0.70, ALE 0.50.

### B3 · VSI vs Max-Sensitivity

![VSI vs Max-Sensitivity](figures/B3_vsi_vs_max_sensitivity.png)

**Τι δείχνει:** Σταθερότητα όταν ξανατρέχει η μέθοδος (VSI) vs σταθερότητα όταν αλλάζει λίγο το instance (Max-Sensitivity).

**Σε αυτό το demo:** VSI top-3 (%): LIME 100; Max-Sensitivity: LIME 0.18.

### B4 · Local vs global KRC

![Local vs global KRC](figures/B4_local_vs_global_krc.png)

**Τι δείχνει:** Η μέθοδος μπορεί να βρίσκει τα σημαντικά features συνολικά αλλά όχι ανά instance. Το local ground truth είναι διαταραχή γύρω από το x, το global είναι ablation με επανεκπαίδευση: η διαφορά μπορεί να οφείλεται και στο ότι μετράμε απέναντι σε διαφορετικό «σωστό».

**Σε αυτό το demo:** Local → global KRC: TreeSHAP -0.15 → 0.50, KernelSHAP -0.20 → 0.50, IG 0.15 → 0.50.

### B5 · R_L2 vs heterogeneity share

![R_L2 vs heterogeneity share](figures/B5_heterogeneity.png)

**Τι δείχνει:** Απόλυτη vs σχετική ετερογένεια: το R_L2 μεγαλώνει με το μέγεθος της επίδρασης του feature, το share όχι.

**Σε αυτό το demo:** Share: διάμεσος 0.864, μέσος 0.749. Features με share > 0.5 (σε παρένθεση το μέγεθος της επίδρασής τους, RMS των καμπυλών ως % του μεγαλύτερου): f4 0.92 (74%), f0 0.88 (62%), f2 0.86 (24%), f3 0.77 (63%).

### B6 · Infidelity, Feature Deletion, Sensitivity-n, NF

![Infidelity, Feature Deletion, Sensitivity-n, NF](figures/B6_fidelity_four_views.png)

**Τι δείχνει:** Τέσσερις όψεις της πιστότητας: ποσοτική ακρίβεια των τιμών (Infidelity), σωστή σειρά των features (Feature Deletion), συσχέτιση αθροίσματος attributions με την πτώση της πρόβλεψης (Sensitivity-n), και για το LIME πόσο καλά μιμείται το τοπικό γραμμικό μοντέλο το πραγματικό (NF). Αν διαφωνούν, η μέθοδος είναι πιστή με έναν τρόπο αλλά όχι με άλλον.

**Σε αυτό το demo:** Sensitivity-n (μέσος πάνω στο n, διάμεσος): LIME 0.65, TreeSHAP 0.79, KernelSHAP 0.79, IG 0.84. AOPCR +: LIME -0.02, TreeSHAP 0.06, KernelSHAP 0.06, IG 0.58. NF του LIME: 0.055.

## Ομάδα Γ · Η μία εξηγεί την άλλη

### C1 · Heterogeneity share vs Feature Agreement

![Heterogeneity share vs Feature Agreement](figures/C1_heterogeneity_vs_agreement.png)

**Τι δείχνει:** Χαμηλό share = λίγες αλληλεπιδράσεις, άρα οι μέθοδοι αναμένεται να συμφωνούν. Υψηλό share = η διαφωνία είναι αναμενόμενη, όχι λάθος μιας μεθόδου. Άλλες αιτίες διαφωνίας: διαφορετικό background ή baseline, συσχετισμένα features, και στο IG ένα άλλο μοντέλο.

**Σε αυτό το demo:** Διάμεσος ICE share 0.864. Feature Agreement των local μεθόδων: 0.67–1.

### C2 · Surrogate fidelity vs οι μετρικές του IG

![Surrogate fidelity vs οι μετρικές του IG](figures/C2_surrogate_fidelity.png)

**Τι δείχνει:** Αν το δίκτυο που εξηγεί το IG δεν μιμείται καλά το μοντέλο, οι μετρικές του IG αφορούν άλλο μοντέλο.

**Σε αυτό το demo:** Το δίκτυο του IG συμφωνεί με το μοντέλο στο 95.0% των γραμμών του test, αλλά το local KRC του IG είναι 0.15 (LIME 0.15, TreeSHAP -0.15): ίδιες απαντήσεις δεν σημαίνει ίδιοι λόγοι.

### C3 · Runtime vs ποιότητα

![Runtime vs ποιότητα](figures/C3_runtime_vs_quality.png)

**Τι δείχνει:** Το κόστος για κάθε επίπεδο ποιότητας. Local και global δεν συγκρίνονται άμεσα: διαφορετικό ground truth, και χρόνος ανά instance έναντι χρόνου ανά run.

**Σε αυτό το demo:** Ποιότητα: KRC. local (s ανά instance): ταχύτερη TreeSHAP (0.001 s), πιο αργή LIME (0.117 s); global (s ανά run): ταχύτερη ALE (0.112 s), πιο αργή PFI (13.796 s).

## Πίνακες

Ίδιοι αριθμοί σε CSV για έλεγχο: [tables/overview.csv](tables/overview.csv), [tables/feature_agreement.csv](tables/feature_agreement.csv); τιμές ανά instance: `outputs/eval_cases/custom_multiclass/evaluation_results/metrics_per_instance.csv`.


Cells: **median [Q1–Q3] n** over the explained instances (local methods) or a single value (global methods, n = 1). IQR = Q1–Q3, the middle 50% of the instances. ↑ higher is better, ↓ lower is better, — descriptive. n/a: the metric is not defined for that method (reason in brackets). **Bold**: best median of the column, local methods compared with local and global with global; IG is not ranked in Infidelity, AOPCR and Neighbourhood Fidelity (measured on its own network).

### Ground truth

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


### Fidelity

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

### Robustness

VSI: agreement of the top-p features between runs with different seeds (stochastic methods only).

| Method | Max-Sensitivity ↓ | VSI top-3 (%) ↑ | VSI top-5 (%) ↑ |
|---|---|---|---|
| LIME | **0.179** [0.002–0.68] n=30 | 100 [87.6–100] n=30 | n=0 (30 of 30 NaN: p ≥ number of features) |
| TreeSHAP | 0.287 [0.201–0.441] n=30 | n/a (deterministic) | n/a (deterministic) |
| KernelSHAP | 0.258 [0.169–0.482] n=30 | n/a (exact KernelSHAP (few features): deterministic) | n/a (exact KernelSHAP (few features): deterministic) |
| IG | 0.22 [0.165–0.281] n=30 | n/a (deterministic) | n/a (deterministic) |
| PFI | n/a (needs local attributions) | 100 | n=0 (1 of 1 NaN: p ≥ number of features) |


### Complexity

Sparsity: higher = importance on fewer features (simpler, not necessarily more correct).

| Method | Sparsity (Gini) ↑ | Effective Complexity (ε=5%) ↓ |
|---|---|---|
| LIME | **0.495** [0.297–0.539] n=30 | **5** [4–5] n=30 |
| TreeSHAP | 0.443 [0.353–0.522] n=30 | **5** [4–5] n=30 |
| KernelSHAP | 0.414 [0.316–0.475] n=30 | **5** [4–5] n=30 |
| IG | 0.421 [0.358–0.502] n=30 | **5** [4–5] n=30 |
| PFI | 0.355 | n/a (needs local attributions) |


### Counterfactuals

| Method | Validity ↑ | Proximity (continuous) ↑ | Proximity (categorical) ↑ | CF Sparsity (# changed) ↓ | Justification ↑ |
|---|---|---|---|---|---|
| DiCE | 1 [1–1] n=60 | -0.937 [-1.19–-0.725] n=60 | n=0 (60 of 60 NaN: no categorical features) | 1.67 [1.33–1.67] n=60 | 1 [1–1] n=60 |


### Anchors

Precision / coverage measured on the test set; 'own estimate' is what Anchors reports on its own samples (diagnostic).

| Method | Precision (test) ↑ | Coverage (test) ↑ | Rule length ↓ | Precision (own estimate) ↑ | Coverage (own estimate) ↑ |
|---|---|---|---|---|---|
| Anchors | 0.929 [0.857–1] n=24 <sup>1</sup> | 0.058 [0.021–0.108] n=30 | 3 [3–4] n=30 | 0.954 [0.884–0.967] n=30 | 0.055 [0.028–0.103] n=30 |

<sup>1</sup> 6 of 30 NaN: rule covers 0 test points → precision 0/0  

### Heterogeneity

Descriptive (no better direction): lower = the ICE curves agree, so the PDP represents them well. Median over the features; see the per-feature figure.

| Method | ICE heterogeneity R_L2 — | ICE heterogeneity share — |
|---|---|---|
| PDP/ICE | 0.016 [0.016–0.018] n=5 | 0.864 [0.767–0.883] n=5 |


### Cost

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



Share of the top-3 features two methods have in common ↑. Diagnostic: there is no ground truth, it shows whether the methods agree, not which one is right.

### Local methods

| Method A | Method B | Feature Agreement ↑ |
|---|---|---|
| IG | KernelSHAP | 0.667 [0.667–1] n=30 |
| IG | LIME | 0.667 [0.667–0.667] n=30 |
| IG | TreeSHAP | 0.667 [0.667–1] n=30 |
| IG | KernelSHAP | 0.667 [0.667–0.917] n=30 |
| IG | LIME | 0.667 [0.667–0.667] n=30 |
| IG | TreeSHAP | 0.667 [0.667–0.917] n=30 |
| IG | KernelSHAP | 0.667 [0.667–0.667] n=30 |
| IG | LIME | 0.667 [0.667–0.667] n=30 |
| IG | TreeSHAP | 0.667 [0.667–0.667] n=30 |
| KernelSHAP | LIME | 0.667 [0.667–1] n=30 |
| KernelSHAP | TreeSHAP | 1 [0.667–1] n=30 |
| KernelSHAP | LIME | 0.667 [0.667–1] n=30 |
| KernelSHAP | TreeSHAP | 1 [0.667–1] n=30 |
| KernelSHAP | LIME | 0.667 [0.667–0.667] n=30 |
| KernelSHAP | TreeSHAP | 0.833 [0.667–1] n=30 |
| LIME | TreeSHAP | 0.667 [0.667–1] n=30 |
| LIME | TreeSHAP | 0.667 [0.667–0.917] n=30 |
| LIME | TreeSHAP | 0.667 [0.667–0.667] n=30 |

### Global methods

| Method A | Method B | Feature Agreement ↑ |
|---|---|---|
| ALE | IG global | 0.667 |
| ALE | IG global | 1 |
| ALE | IG global | 0.667 |
| ALE | KernelSHAP global | 1 |
| ALE | KernelSHAP global | 1 |
| ALE | KernelSHAP global | 1 |
| ALE | PDP/ICE | 1 |
| ALE | PDP/ICE | 0.667 |
| ALE | PDP/ICE | 0.667 |
| ALE | PFI | 1 |
| ALE | TreeSHAP global | 1 |
| ALE | TreeSHAP global | 1 |
| ALE | TreeSHAP global | 1 |
| IG global | KernelSHAP global | 0.667 |
| IG global | PDP/ICE | 0.667 |
| IG global | PFI | 0.667 |
| IG global | TreeSHAP global | 0.667 |
| IG global | KernelSHAP global | 1 |
| IG global | PDP/ICE | 0.667 |
| IG global | PFI | 1 |
| IG global | TreeSHAP global | 1 |
| IG global | KernelSHAP global | 0.667 |
| IG global | PDP/ICE | 0.667 |
| IG global | PFI | 0.667 |
| IG global | TreeSHAP global | 0.667 |
| KernelSHAP global | PDP/ICE | 1 |
| KernelSHAP global | PFI | 1 |
| KernelSHAP global | TreeSHAP global | 1 |
| KernelSHAP global | PDP/ICE | 0.667 |
| KernelSHAP global | PFI | 1 |
| KernelSHAP global | TreeSHAP global | 1 |
| KernelSHAP global | PDP/ICE | 0.667 |
| KernelSHAP global | PFI | 1 |
| KernelSHAP global | TreeSHAP global | 1 |
| PDP/ICE | PFI | 1 |
| PDP/ICE | TreeSHAP global | 1 |
| PDP/ICE | PFI | 0.667 |
| PDP/ICE | TreeSHAP global | 0.667 |
| PDP/ICE | PFI | 0.667 |
| PDP/ICE | TreeSHAP global | 0.667 |
| PFI | TreeSHAP global | 1 |
| PFI | TreeSHAP global | 1 |
| PFI | TreeSHAP global | 1 |
