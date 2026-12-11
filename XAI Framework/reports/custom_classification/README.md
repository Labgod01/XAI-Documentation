# Αξιολόγηση μεθόδων XAI: `custom_classification`

Αναφορά που παράγεται αυτόματα από τα αποτελέσματα του Stage 2 (`outputs/eval_cases/custom_classification/evaluation_results/`) με `python make_report.py`. Οι αριθμοί στο κείμενο υπολογίζονται από τα αποτελέσματα, δεν γράφονται με το χέρι.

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

**Σε αυτό το demo:** Διάμεσος precision 1, coverage 0.083, μήκος κανόνα 3: οι κανόνες είναι σωστοί αλλά ο καθένας αφορά λίγα σημεία του test. 2 κανόνας/ες δεν καλύπτουν κανένα σημείο του test (precision 0/0, δεν εμφανίζεται).

### A2 · DiCE: validity, proximity, sparsity, justification

![DiCE: validity, proximity, sparsity, justification](figures/A2_dice.png)

**Τι δείχνει:** Validity vs proximity: όσο πιο κοντά στο x ψάχνει, τόσο πιο δύσκολα φτάνει τον στόχο. Proximity: μεγαλύτερο = καλύτερο (αρνητική απόσταση). Sparsity: μικρότερο = καλύτερο. Justification: αν τα counterfactuals στηρίζονται σε πραγματικά δεδομένα.

**Σε αυτό το demo:** Διάμεσοι: validity 1, proximity -0.81, sparsity 1.67 features, justification 1.

### A3 · Infidelity vs Sparsity (Gini) / Effective Complexity

![Infidelity vs Sparsity (Gini) / Effective Complexity](figures/A3_fidelity_vs_simplicity.png)

**Τι δείχνει:** Πιστότητα vs απλότητα: μια εξήγηση με λίγα features είναι εύκολη, αλλά μπορεί να μην είναι πιστή στο μοντέλο. Αν το μοντέλο εξαρτάται πράγματι από λίγα features, μια εξήγηση μπορεί να είναι και συμπαγής και πιστή.

**Σε αυτό το demo:** Infidelity (διάμεσος): LIME 0.009, TreeSHAP 0.006, KernelSHAP 0.008, IG 0.28. Sparsity (Gini): LIME 0.42, TreeSHAP 0.40, KernelSHAP 0.36, IG 0.47. Effective Complexity: LIME 5, TreeSHAP 5, KernelSHAP 5, IG 4.

## Ομάδα B · Συμπληρώνουν η μία την άλλη

### B1 · Infidelity vs Max-Sensitivity

![Infidelity vs Max-Sensitivity](figures/B1_infidelity_vs_max_sensitivity.png)

**Τι δείχνει:** Πιστότητα vs σταθερότητα: μόνο η σταθερότητα δεν αρκεί (μια σταθερή εξήγηση είναι τέλεια σταθερή αλλά άχρηστη). Οι Yeh et al. δείχνουν ότι τα δύο μπορούν να βελτιωθούν μαζί.

**Σε αυτό το demo:** Max-Sensitivity (διάμεσος): LIME 0.26, TreeSHAP 0.41, KernelSHAP 0.42, IG 0.20.

### B2 · NMAE vs KRC

![NMAE vs KRC](figures/B2_nmae_vs_krc.png)

**Τι δείχνει:** Σωστές τιμές (NMAE) vs σωστή σειρά των features (KRC).

**Σε αυτό το demo:** Local KRC (διάμεσος): LIME 0, TreeSHAP 0, KernelSHAP 0, IG -0.10. Global KRC: TreeSHAP global 0, KernelSHAP global 0, IG global -0.20, PFI 0.20, PDP/ICE 0.20, ALE 0.20.

### B3 · VSI vs Max-Sensitivity

![VSI vs Max-Sensitivity](figures/B3_vsi_vs_max_sensitivity.png)

**Τι δείχνει:** Σταθερότητα όταν ξανατρέχει η μέθοδος (VSI) vs σταθερότητα όταν αλλάζει λίγο το instance (Max-Sensitivity).

**Σε αυτό το demo:** VSI top-3 (%): LIME 100; Max-Sensitivity: LIME 0.26.

### B4 · Local vs global KRC

![Local vs global KRC](figures/B4_local_vs_global_krc.png)

**Τι δείχνει:** Η μέθοδος μπορεί να βρίσκει τα σημαντικά features συνολικά αλλά όχι ανά instance. Το local ground truth είναι διαταραχή γύρω από το x, το global είναι ablation με επανεκπαίδευση: η διαφορά μπορεί να οφείλεται και στο ότι μετράμε απέναντι σε διαφορετικό «σωστό».

**Σε αυτό το demo:** Local → global KRC: TreeSHAP 0 → 0, KernelSHAP 0 → 0, IG -0.10 → -0.20.

### B5 · R_L2 vs heterogeneity share

![R_L2 vs heterogeneity share](figures/B5_heterogeneity.png)

**Τι δείχνει:** Απόλυτη vs σχετική ετερογένεια: το R_L2 μεγαλώνει με το μέγεθος της επίδρασης του feature, το share όχι.

**Σε αυτό το demo:** Share: διάμεσος 0.522, μέσος 0.506. Features με share > 0.5 (σε παρένθεση το μέγεθος της επίδρασής τους, RMS των καμπυλών ως % του μεγαλύτερου): employment_years 0.78 (38%), age 0.61 (36%), debt_ratio 0.52 (58%).

### B6 · Infidelity, Feature Deletion, Sensitivity-n, NF

![Infidelity, Feature Deletion, Sensitivity-n, NF](figures/B6_fidelity_four_views.png)

**Τι δείχνει:** Τέσσερις όψεις της πιστότητας: ποσοτική ακρίβεια των τιμών (Infidelity), σωστή σειρά των features (Feature Deletion), συσχέτιση αθροίσματος attributions με την πτώση της πρόβλεψης (Sensitivity-n), και για το LIME πόσο καλά μιμείται το τοπικό γραμμικό μοντέλο το πραγματικό (NF). Αν διαφωνούν, η μέθοδος είναι πιστή με έναν τρόπο αλλά όχι με άλλον.

**Σε αυτό το demo:** Sensitivity-n (μέσος πάνω στο n, διάμεσος): LIME 0.70, TreeSHAP 0.76, KernelSHAP 0.76, IG 0.91. AOPCR +: LIME 0.13, TreeSHAP 0.21, KernelSHAP 0.21, IG 1.30. NF του LIME: 0.015.

## Ομάδα Γ · Η μία εξηγεί την άλλη

### C1 · Heterogeneity share vs Feature Agreement

![Heterogeneity share vs Feature Agreement](figures/C1_heterogeneity_vs_agreement.png)

**Τι δείχνει:** Χαμηλό share = λίγες αλληλεπιδράσεις, άρα οι μέθοδοι αναμένεται να συμφωνούν. Υψηλό share = η διαφωνία είναι αναμενόμενη, όχι λάθος μιας μεθόδου. Άλλες αιτίες διαφωνίας: διαφορετικό background ή baseline, συσχετισμένα features, και στο IG ένα άλλο μοντέλο.

**Σε αυτό το demo:** Διάμεσος ICE share 0.522. Feature Agreement των local μεθόδων: 0.67–1.

### C2 · Surrogate fidelity vs οι μετρικές του IG

![Surrogate fidelity vs οι μετρικές του IG](figures/C2_surrogate_fidelity.png)

**Τι δείχνει:** Αν το δίκτυο που εξηγεί το IG δεν μιμείται καλά το μοντέλο, οι μετρικές του IG αφορούν άλλο μοντέλο.

**Σε αυτό το demo:** Το δίκτυο του IG συμφωνεί με το μοντέλο στο 87.5% των γραμμών του test, αλλά το local KRC του IG είναι -0.10 (LIME 0, TreeSHAP 0): ίδιες απαντήσεις δεν σημαίνει ίδιοι λόγοι.

### C3 · Runtime vs ποιότητα

![Runtime vs ποιότητα](figures/C3_runtime_vs_quality.png)

**Τι δείχνει:** Το κόστος για κάθε επίπεδο ποιότητας. Local και global δεν συγκρίνονται άμεσα: διαφορετικό ground truth, και χρόνος ανά instance έναντι χρόνου ανά run.

**Σε αυτό το demo:** Ποιότητα: KRC. local (s ανά instance): ταχύτερη TreeSHAP (0.002 s), πιο αργή LIME (0.107 s); global (s ανά run): ταχύτερη IG global (0.123 s), πιο αργή KernelSHAP global (35.345 s).

## Πίνακες

Ίδιοι αριθμοί σε CSV για έλεγχο: [tables/overview.csv](tables/overview.csv), [tables/feature_agreement.csv](tables/feature_agreement.csv); τιμές ανά instance: `outputs/eval_cases/custom_classification/evaluation_results/metrics_per_instance.csv`.


Cells: **median [Q1–Q3] n** over the explained instances (local methods) or a single value (global methods, n = 1). IQR = Q1–Q3, the middle 50% of the instances. ↑ higher is better, ↓ lower is better, — descriptive. n/a: the metric is not defined for that method (reason in brackets). **Bold**: best median of the column, local methods compared with local and global with global; IG is not ranked in Infidelity, AOPCR and Neighbourhood Fidelity (measured on its own network).

### Ground truth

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


### Fidelity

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

### Robustness

VSI: agreement of the top-p features between runs with different seeds (stochastic methods only).

| Method | Max-Sensitivity ↓ | VSI top-3 (%) ↑ | VSI top-5 (%) ↑ |
|---|---|---|---|
| LIME | 0.263 [0.003–0.616] n=30 | 100 [100–100] n=30 | n=0 (30 of 30 NaN: p ≥ number of features) |
| TreeSHAP | 0.415 [0.241–0.632] n=30 | n/a (deterministic) | n/a (deterministic) |
| KernelSHAP | 0.419 [0.24–0.611] n=30 | n/a (exact KernelSHAP (few features): deterministic) | n/a (exact KernelSHAP (few features): deterministic) |
| IG | **0.195** [0.134–0.253] n=30 | n/a (deterministic) | n/a (deterministic) |
| PFI | n/a (needs local attributions) | 100 | n=0 (1 of 1 NaN: p ≥ number of features) |


### Complexity

Sparsity: higher = importance on fewer features (simpler, not necessarily more correct).

| Method | Sparsity (Gini) ↑ | Effective Complexity (ε=5%) ↓ |
|---|---|---|
| LIME | 0.422 [0.358–0.512] n=30 | 5 [4.25–5] n=30 |
| TreeSHAP | 0.4 [0.321–0.483] n=30 | 5 [4–5] n=30 |
| KernelSHAP | 0.361 [0.319–0.465] n=30 | 5 [4–5] n=30 |
| IG | **0.474** [0.392–0.57] n=30 | **4** [4–5] n=30 |
| PFI | 0.218 | n/a (needs local attributions) |


### Counterfactuals

| Method | Validity ↑ | Proximity (continuous) ↑ | Proximity (categorical) ↑ | CF Sparsity (# changed) ↓ | Justification ↑ |
|---|---|---|---|---|---|
| DiCE | 1 [1–1] n=30 | -0.807 [-0.981–-0.633] n=30 | n=0 (30 of 30 NaN: no categorical features) | 1.67 [1.33–1.92] n=30 | 1 [1–1] n=30 |


### Anchors

Precision / coverage measured on the test set; 'own estimate' is what Anchors reports on its own samples (diagnostic).

| Method | Precision (test) ↑ | Coverage (test) ↑ | Rule length ↓ | Precision (own estimate) ↑ | Coverage (own estimate) ↑ |
|---|---|---|---|---|---|
| Anchors | 1 [0.899–1] n=28 <sup>1</sup> | 0.083 [0.04–0.131] n=30 | 3 [2.25–4] n=30 | 0.967 [0.887–0.991] n=30 | 0.097 [0.048–0.126] n=30 |

<sup>1</sup> 2 of 30 NaN: rule covers 0 test points → precision 0/0 (instance 76, 461)  

### Heterogeneity

Descriptive (no better direction): lower = the ICE curves agree, so the PDP represents them well. Median over the features; see the per-feature figure.

| Method | ICE heterogeneity R_L2 — | ICE heterogeneity share — |
|---|---|---|
| PDP/ICE | 0.004 [0.002–0.005] n=5 | 0.522 [0.374–0.611] n=5 |


### Cost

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



Share of the top-3 features two methods have in common ↑. Diagnostic: there is no ground truth, it shows whether the methods agree, not which one is right.

### Local methods

| Method A | Method B | Feature Agreement ↑ |
|---|---|---|
| IG | KernelSHAP | 0.667 [0.417–0.667] n=30 |
| IG | LIME | 0.667 [0.667–0.667] n=30 |
| IG | TreeSHAP | 0.667 [0.667–0.667] n=30 |
| KernelSHAP | LIME | 0.667 [0.667–0.917] n=30 |
| KernelSHAP | TreeSHAP | 1 [0.667–1] n=30 |
| LIME | TreeSHAP | 0.667 [0.667–1] n=30 |

### Global methods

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
