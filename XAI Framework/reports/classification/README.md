# Αξιολόγηση μεθόδων XAI: `classification`

Αναφορά που παράγεται αυτόματα από τα αποτελέσματα του Stage 2 (`outputs/final_runs/classification/evaluation_results/`) με `python make_report.py`. Οι αριθμοί στο κείμενο υπολογίζονται από τα αποτελέσματα, δεν γράφονται με το χέρι.

## Πώς διαβάζεται

- **Πίνακες:** `διάμεσος [Q1–Q3] n`. Το IQR (Q1–Q3) είναι το μεσαίο 50% των instances, άρα δείχνει πόσο ποικίλλει η μετρική από instance σε instance. Global μέθοδοι: μία τιμή (n = 1).
- **↑ / ↓**: προς τα πού είναι καλύτερα. **—**: περιγραφική μετρική.
- **Bold**: η καλύτερη διάμεσος της στήλης (local με local, global με global).
- **n/a (λόγος)**: η μετρική δεν ορίζεται για τη μέθοδο. Υποσημειώσεις: γιατί κάποια instances δεν έχουν τιμή (n < 30).
- **Figures:** μικρά ημιδιάφανα σημεία = instances, μεγάλο σημείο με λευκό περίγραμμα ή μαύρη γραμμή = διάμεσος. Κάθε μέθοδος έχει το ίδιο χρώμα και σχήμα σε όλα τα figures.

## Περιορισμοί αυτού του demo

- **25 από τα 30 instances που αξιολογούνται είναι γραμμές εκπαίδευσης** (test = γραμμές 480–599). Σε αυτές το μοντέλο έχει σχεδόν μηδενικό σφάλμα, οπότε το local ground truth (perturbation) μετράει την ευαισθησία γύρω από απομνημονευμένα σημεία. Μελλοντική επέκταση: επιλογή μόνο από το test set.
- Στο classification το **ablation truth** (επανεκπαίδευση, 1 − accuracy) είναι χοντροκομμένο: κάθε τιμή είναι πολλαπλάσιο του 1/(μέγεθος test) και πολλά features ισοπαλούν, οπότε το global KRC κρίνεται από διαφορές λίγων λαθών.
- Το **IG εξηγεί ένα άλλο δίκτυο**, όχι το μοντέλο: οι μετρικές του αφορούν εκείνο το δίκτυο (βλ. C2).
- Στο classification το IG μετριέται στο **logit** του δικτύου του, οι άλλες μέθοδοι στην πιθανότητα: Infidelity, AOPCR και NF του IG δεν είναι στην ίδια κλίμακα (δεν συμμετέχει στο bold αυτών των στηλών).

## Ομάδα A · Ανταγωνίζονται (trade-offs)

### A1 · Anchors: precision, coverage, μήκος κανόνα

![Anchors: precision, coverage, μήκος κανόνα](figures/A1_anchors.png)

**Τι δείχνει:** Ένας κανόνας με υψηλή precision αλλά μικρό coverage είναι σωστός, αλλά αφορά ελάχιστες περιπτώσεις. Συχνά πιο μακρύς κανόνας σημαίνει μεγαλύτερη precision και μικρότερο coverage.

**Σε αυτό το demo:** Διάμεσος precision 1, coverage 0.058, μήκος κανόνα 3: οι κανόνες είναι σωστοί αλλά ο καθένας αφορά λίγα σημεία του test. 1 κανόνας/ες δεν καλύπτουν κανένα σημείο του test (precision 0/0, δεν εμφανίζεται).

### A2 · DiCE: validity, proximity, sparsity, justification

![DiCE: validity, proximity, sparsity, justification](figures/A2_dice.png)

**Τι δείχνει:** Validity vs proximity: όσο πιο κοντά στο x ψάχνει, τόσο πιο δύσκολα φτάνει τον στόχο. Proximity: μεγαλύτερο = καλύτερο (αρνητική απόσταση). Sparsity: μικρότερο = καλύτερο. Justification: αν τα counterfactuals στηρίζονται σε πραγματικά δεδομένα.

**Σε αυτό το demo:** Διάμεσοι: validity 1, proximity -0.80, sparsity 1.67 features, justification 1.

### A3 · Infidelity vs Sparsity (Gini) / Effective Complexity

![Infidelity vs Sparsity (Gini) / Effective Complexity](figures/A3_fidelity_vs_simplicity.png)

**Τι δείχνει:** Πιστότητα vs απλότητα: μια εξήγηση με λίγα features είναι εύκολη, αλλά μπορεί να μην είναι πιστή στο μοντέλο. Αν το μοντέλο εξαρτάται πράγματι από λίγα features, μια εξήγηση μπορεί να είναι και συμπαγής και πιστή.

**Σε αυτό το demo:** Infidelity (διάμεσος): LIME 0.04, TreeSHAP 0.01, KernelSHAP 0.01, IG 0.03. Sparsity (Gini): LIME 0.44, TreeSHAP 0.49, KernelSHAP 0.49, IG 0.49. Effective Complexity: LIME 7, TreeSHAP 6, KernelSHAP 6, IG 6.

## Ομάδα B · Συμπληρώνουν η μία την άλλη

### B1 · Infidelity vs Max-Sensitivity

![Infidelity vs Max-Sensitivity](figures/B1_infidelity_vs_max_sensitivity.png)

**Τι δείχνει:** Πιστότητα vs σταθερότητα: μόνο η σταθερότητα δεν αρκεί (μια σταθερή εξήγηση είναι τέλεια σταθερή αλλά άχρηστη). Οι Yeh et al. δείχνουν ότι τα δύο μπορούν να βελτιωθούν μαζί.

**Σε αυτό το demo:** Max-Sensitivity (διάμεσος): LIME 0.37, TreeSHAP 0.24, KernelSHAP 0.23, IG 0.11.

### B2 · NMAE vs KRC

![NMAE vs KRC](figures/B2_nmae_vs_krc.png)

**Τι δείχνει:** Σωστές τιμές (NMAE) vs σωστή σειρά των features (KRC).

**Σε αυτό το demo:** Local KRC (διάμεσος): LIME 0, TreeSHAP 0.11, KernelSHAP 0.07, IG -0.02. Global KRC: TreeSHAP global 0.21, KernelSHAP global 0.29, IG global 0.07, PFI 0.29, PDP/ICE 0.14, ALE 0.07.

### B3 · VSI vs Max-Sensitivity

![VSI vs Max-Sensitivity](figures/B3_vsi_vs_max_sensitivity.png)

**Τι δείχνει:** Σταθερότητα όταν ξανατρέχει η μέθοδος (VSI) vs σταθερότητα όταν αλλάζει λίγο το instance (Max-Sensitivity).

**Σε αυτό το demo:** VSI top-3 (%): LIME 100; Max-Sensitivity: LIME 0.37.

### B4 · Local vs global KRC

![Local vs global KRC](figures/B4_local_vs_global_krc.png)

**Τι δείχνει:** Η μέθοδος μπορεί να βρίσκει τα σημαντικά features συνολικά αλλά όχι ανά instance. Το local ground truth είναι διαταραχή γύρω από το x, το global είναι ablation με επανεκπαίδευση: η διαφορά μπορεί να οφείλεται και στο ότι μετράμε απέναντι σε διαφορετικό «σωστό».

**Σε αυτό το demo:** Local → global KRC: TreeSHAP 0.11 → 0.21, KernelSHAP 0.07 → 0.29, IG -0.02 → 0.07.

### B5 · R_L2 vs heterogeneity share

![R_L2 vs heterogeneity share](figures/B5_heterogeneity.png)

**Τι δείχνει:** Απόλυτη vs σχετική ετερογένεια: το R_L2 μεγαλώνει με το μέγεθος της επίδρασης του feature, το share όχι.

**Σε αυτό το demo:** Share: διάμεσος 0.627, μέσος 0.645. Features με share > 0.5 (σε παρένθεση το μέγεθος της επίδρασής τους, RMS των καμπυλών ως % του μεγαλύτερου): feature_1 0.83 (20%), feature_0 0.82 (63%), feature_5 0.79 (20%), feature_6 0.68 (87%), feature_4 0.57 (75%), feature_2 0.56 (100%), feature_7 0.51 (83%).

### B6 · Infidelity, Feature Deletion, Sensitivity-n, NF

![Infidelity, Feature Deletion, Sensitivity-n, NF](figures/B6_fidelity_four_views.png)

**Τι δείχνει:** Τέσσερις όψεις της πιστότητας: ποσοτική ακρίβεια των τιμών (Infidelity), σωστή σειρά των features (Feature Deletion), συσχέτιση αθροίσματος attributions με την πτώση της πρόβλεψης (Sensitivity-n), και για το LIME πόσο καλά μιμείται το τοπικό γραμμικό μοντέλο το πραγματικό (NF). Αν διαφωνούν, η μέθοδος είναι πιστή με έναν τρόπο αλλά όχι με άλλον.

**Σε αυτό το demo:** Sensitivity-n (μέσος πάνω στο n, διάμεσος): LIME 0.72, TreeSHAP 0.82, KernelSHAP 0.85, IG 0.98. AOPCR +: LIME 0.34, TreeSHAP 0.41, KernelSHAP 0.43, IG 1.25. NF του LIME: 0.065.

## Ομάδα Γ · Η μία εξηγεί την άλλη

### C1 · Heterogeneity share vs Feature Agreement

![Heterogeneity share vs Feature Agreement](figures/C1_heterogeneity_vs_agreement.png)

**Τι δείχνει:** Χαμηλό share = λίγες αλληλεπιδράσεις, άρα οι μέθοδοι αναμένεται να συμφωνούν. Υψηλό share = η διαφωνία είναι αναμενόμενη, όχι λάθος μιας μεθόδου. Άλλες αιτίες διαφωνίας: διαφορετικό background ή baseline, συσχετισμένα features, και στο IG ένα άλλο μοντέλο.

**Σε αυτό το demo:** Διάμεσος ICE share 0.627. Feature Agreement των local μεθόδων: 0.67–1.

### C2 · Surrogate fidelity vs οι μετρικές του IG

![Surrogate fidelity vs οι μετρικές του IG](figures/C2_surrogate_fidelity.png)

**Τι δείχνει:** Αν το δίκτυο που εξηγεί το IG δεν μιμείται καλά το μοντέλο, οι μετρικές του IG αφορούν άλλο μοντέλο.

**Σε αυτό το demo:** Το δίκτυο του IG συμφωνεί με το μοντέλο στο 94.2% των γραμμών του test, αλλά το local KRC του IG είναι -0.02 (LIME 0, TreeSHAP 0.11): ίδιες απαντήσεις δεν σημαίνει ίδιοι λόγοι.

### C3 · Runtime vs ποιότητα

![Runtime vs ποιότητα](figures/C3_runtime_vs_quality.png)

**Τι δείχνει:** Το κόστος για κάθε επίπεδο ποιότητας. Local και global δεν συγκρίνονται άμεσα: διαφορετικό ground truth, και χρόνος ανά instance έναντι χρόνου ανά run.

**Σε αυτό το demo:** Ποιότητα: KRC. local (s ανά instance): ταχύτερη TreeSHAP (0.002 s), πιο αργή LIME (0.142 s); global (s ανά run): ταχύτερη IG global (0.280 s), πιο αργή KernelSHAP global (66.192 s).

## Πίνακες

Ίδιοι αριθμοί σε CSV για έλεγχο: [tables/overview.csv](tables/overview.csv), [tables/feature_agreement.csv](tables/feature_agreement.csv); τιμές ανά instance: `outputs/final_runs/classification/evaluation_results/metrics_per_instance.csv`.


Cells: **median [Q1–Q3] n** over the explained instances (local methods) or a single value (global methods, n = 1). IQR = Q1–Q3, the middle 50% of the instances. ↑ higher is better, ↓ lower is better, — descriptive. n/a: the metric is not defined for that method (reason in brackets). **Bold**: best median of the column, local methods compared with local and global with global; IG is not ranked in Infidelity, AOPCR and Neighbourhood Fidelity (measured on its own network).

### Ground truth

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


### Fidelity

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

### Robustness

VSI: agreement of the top-p features between runs with different seeds (stochastic methods only).

| Method | Max-Sensitivity ↓ | VSI top-3 (%) ↑ | VSI top-5 (%) ↑ |
|---|---|---|---|
| LIME | 0.369 [0.149–0.654] n=30 | 100 [93.3–100] n=30 | 92.9 [87.1–100] n=30 |
| TreeSHAP | 0.24 [0.118–0.341] n=30 | n/a (deterministic) | n/a (deterministic) |
| KernelSHAP | 0.23 [0.126–0.313] n=30 | n/a (exact KernelSHAP (few features): deterministic) | n/a (exact KernelSHAP (few features): deterministic) |
| IG | **0.111** [0.082–0.143] n=30 | n/a (deterministic) | n/a (deterministic) |
| PFI | n/a (needs local attributions) | 100 | 100 |


### Complexity

Sparsity: higher = importance on fewer features (simpler, not necessarily more correct).

| Method | Sparsity (Gini) ↑ | Effective Complexity (ε=5%) ↓ |
|---|---|---|
| LIME | 0.436 [0.404–0.51] n=30 | 7 [6–8] n=30 |
| TreeSHAP | 0.487 [0.435–0.529] n=30 | **6** [6–7] n=30 |
| KernelSHAP | **0.492** [0.453–0.527] n=30 | **6** [6–7] n=30 |
| IG | 0.486 [0.444–0.566] n=30 | **6** [5–7] n=30 |
| PFI | 0.413 | n/a (needs local attributions) |


### Counterfactuals

| Method | Validity ↑ | Proximity (continuous) ↑ | Proximity (categorical) ↑ | CF Sparsity (# changed) ↓ | Justification ↑ |
|---|---|---|---|---|---|
| DiCE | 1 [1–1] n=30 | -0.803 [-0.906–-0.552] n=30 | n=0 (30 of 30 NaN: no categorical features) | 1.67 [1.42–2] n=30 | 1 [1–1] n=30 |


### Anchors

Precision / coverage measured on the test set; 'own estimate' is what Anchors reports on its own samples (diagnostic).

| Method | Precision (test) ↑ | Coverage (test) ↑ | Rule length ↓ | Precision (own estimate) ↑ | Coverage (own estimate) ↑ |
|---|---|---|---|---|---|
| Anchors | 1 [1–1] n=29 <sup>1</sup> | 0.058 [0.033–0.09] n=30 | 3 [3–4] n=30 | 0.989 [0.976–1] n=30 | 0.053 [0.034–0.095] n=30 |

<sup>1</sup> 1 of 30 NaN: rule covers 0 test points → precision 0/0 (instance 443)  

### Heterogeneity

Descriptive (no better direction): lower = the ICE curves agree, so the PDP represents them well. Median over the features; see the per-feature figure.

| Method | ICE heterogeneity R_L2 — | ICE heterogeneity share — |
|---|---|---|
| PDP/ICE | 0.008 [0.006–0.01] n=8 | 0.627 [0.544–0.795] n=8 |


### Cost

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



Share of the top-3 features two methods have in common ↑. Diagnostic: there is no ground truth, it shows whether the methods agree, not which one is right.

### Local methods

| Method A | Method B | Feature Agreement ↑ |
|---|---|---|
| IG | KernelSHAP | 0.667 [0.667–0.667] n=30 |
| IG | LIME | 0.667 [0.667–0.667] n=30 |
| IG | TreeSHAP | 0.667 [0.667–0.667] n=30 |
| KernelSHAP | LIME | 0.667 [0.667–0.667] n=30 |
| KernelSHAP | TreeSHAP | 1 [1–1] n=30 |
| LIME | TreeSHAP | 0.667 [0.667–0.667] n=30 |

### Global methods

| Method A | Method B | Feature Agreement ↑ |
|---|---|---|
| ALE | IG global | 0.333 |
| ALE | KernelSHAP global | 0.667 |
| ALE | PDP/ICE | 0.667 |
| ALE | PFI | 0.667 |
| ALE | TreeSHAP global | 0.667 |
| IG global | KernelSHAP global | 0.667 |
| IG global | PDP/ICE | 0.667 |
| IG global | PFI | 0.667 |
| IG global | TreeSHAP global | 0.667 |
| KernelSHAP global | PDP/ICE | 1 |
| KernelSHAP global | PFI | 1 |
| KernelSHAP global | TreeSHAP global | 0.667 |
| PDP/ICE | PFI | 1 |
| PDP/ICE | TreeSHAP global | 0.667 |
| PFI | TreeSHAP global | 0.667 |
