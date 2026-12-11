# Αξιολόγηση μεθόδων XAI: `custom_nn_regression`

Αναφορά που παράγεται αυτόματα από τα αποτελέσματα του Stage 2 (`outputs/eval_cases/custom_nn_regression/evaluation_results/`) με `python make_report.py`. Οι αριθμοί στο κείμενο υπολογίζονται από τα αποτελέσματα, δεν γράφονται με το χέρι.

## Πώς διαβάζεται

- **Πίνακες:** `διάμεσος [Q1–Q3] n`. Το IQR (Q1–Q3) είναι το μεσαίο 50% των instances, άρα δείχνει πόσο ποικίλλει η μετρική από instance σε instance. Global μέθοδοι: μία τιμή (n = 1).
- **↑ / ↓**: προς τα πού είναι καλύτερα. **—**: περιγραφική μετρική.
- **Bold**: η καλύτερη διάμεσος της στήλης (local με local, global με global).
- **n/a (λόγος)**: η μετρική δεν ορίζεται για τη μέθοδο. Υποσημειώσεις: γιατί κάποια instances δεν έχουν τιμή (n < 30).
- **Figures:** μικρά ημιδιάφανα σημεία = instances, μεγάλο σημείο με λευκό περίγραμμα ή μαύρη γραμμή = διάμεσος. Κάθε μέθοδος έχει το ίδιο χρώμα και σχήμα σε όλα τα figures.

## Περιορισμοί αυτού του demo

- **25 από τα 30 instances που αξιολογούνται είναι γραμμές εκπαίδευσης** (test = γραμμές 480–599). Σε αυτές το μοντέλο έχει σχεδόν μηδενικό σφάλμα, οπότε το local ground truth (perturbation) μετράει την ευαισθησία γύρω από απομνημονευμένα σημεία. Μελλοντική επέκταση: επιλογή μόνο από το test set.
- Δεν υπάρχει **ablation truth**: το μοντέλο (PyTorch) δεν ξαναεκπαιδεύεται από το framework, οπότε οι global μέθοδοι δεν έχουν NMAE/KRC.

## Ομάδα A · Ανταγωνίζονται (trade-offs)

### A2 · DiCE: validity, proximity, sparsity, justification

![DiCE: validity, proximity, sparsity, justification](figures/A2_dice.png)

**Τι δείχνει:** Validity vs proximity: όσο πιο κοντά στο x ψάχνει, τόσο πιο δύσκολα φτάνει τον στόχο. Proximity: μεγαλύτερο = καλύτερο (αρνητική απόσταση). Sparsity: μικρότερο = καλύτερο. Justification: αν τα counterfactuals στηρίζονται σε πραγματικά δεδομένα.

**Σε αυτό το demo:** Διάμεσοι: validity 1, proximity -0.33, sparsity 1.33 features, justification 1.

### A3 · Infidelity vs Sparsity (Gini) / Effective Complexity

![Infidelity vs Sparsity (Gini) / Effective Complexity](figures/A3_fidelity_vs_simplicity.png)

**Τι δείχνει:** Πιστότητα vs απλότητα: μια εξήγηση με λίγα features είναι εύκολη, αλλά μπορεί να μην είναι πιστή στο μοντέλο. Αν το μοντέλο εξαρτάται πράγματι από λίγα features, μια εξήγηση μπορεί να είναι και συμπαγής και πιστή.

**Σε αυτό το demo:** Infidelity (διάμεσος): LIME 266, KernelSHAP 57.78, IG 19.96. Sparsity (Gini): LIME 0.49, KernelSHAP 0.55, IG 0.53. Effective Complexity: LIME 4, KernelSHAP 4, IG 4.

## Ομάδα B · Συμπληρώνουν η μία την άλλη

### B1 · Infidelity vs Max-Sensitivity

![Infidelity vs Max-Sensitivity](figures/B1_infidelity_vs_max_sensitivity.png)

**Τι δείχνει:** Πιστότητα vs σταθερότητα: μόνο η σταθερότητα δεν αρκεί (μια σταθερή εξήγηση είναι τέλεια σταθερή αλλά άχρηστη). Οι Yeh et al. δείχνουν ότι τα δύο μπορούν να βελτιωθούν μαζί.

**Σε αυτό το demo:** Max-Sensitivity (διάμεσος): LIME 0.26, KernelSHAP 0.10, IG 0.11.

### B2 · NMAE vs KRC

![NMAE vs KRC](figures/B2_nmae_vs_krc.png)

**Τι δείχνει:** Σωστές τιμές (NMAE) vs σωστή σειρά των features (KRC).

**Σε αυτό το demo:** Local KRC (διάμεσος): LIME 0.61, KernelSHAP 0.54, IG 0.57. Global: χωρίς ablation truth (το μοντέλο δεν ξαναεκπαιδεύεται).

### B3 · VSI vs Max-Sensitivity

![VSI vs Max-Sensitivity](figures/B3_vsi_vs_max_sensitivity.png)

**Τι δείχνει:** Σταθερότητα όταν ξανατρέχει η μέθοδος (VSI) vs σταθερότητα όταν αλλάζει λίγο το instance (Max-Sensitivity).

**Σε αυτό το demo:** VSI top-3 (%): LIME 100; Max-Sensitivity: LIME 0.26.

### B5 · R_L2 vs heterogeneity share

![R_L2 vs heterogeneity share](figures/B5_heterogeneity.png)

**Τι δείχνει:** Απόλυτη vs σχετική ετερογένεια: το R_L2 μεγαλώνει με το μέγεθος της επίδρασης του feature, το share όχι.

**Σε αυτό το demo:** Share: διάμεσος 0.014, μέσος 0.247. Ο μέσος είναι πολύ πάνω από τη διάμεσο: λίγα features έχουν μεγάλο share. Features με share > 0.5 (σε παρένθεση το μέγεθος της επίδρασής τους, RMS των καμπυλών ως % του μεγαλύτερου): feature_3 0.96 (3%), feature_6 0.95 (4%). Τα feature_3, feature_6 έχουν επίδραση < 10% του μεγαλύτερου: οι καμπύλες τους είναι σχεδόν επίπεδες και το share (λόγος) μεγαλώνει από μικρές αποκλίσεις, οπότε δεν δείχνει σημαντική αλληλεπίδραση.

### B6 · Infidelity, Feature Deletion, Sensitivity-n, NF

![Infidelity, Feature Deletion, Sensitivity-n, NF](figures/B6_fidelity_four_views.png)

**Τι δείχνει:** Τέσσερις όψεις της πιστότητας: ποσοτική ακρίβεια των τιμών (Infidelity), σωστή σειρά των features (Feature Deletion), συσχέτιση αθροίσματος attributions με την πτώση της πρόβλεψης (Sensitivity-n), και για το LIME πόσο καλά μιμείται το τοπικό γραμμικό μοντέλο το πραγματικό (NF). Αν διαφωνούν, η μέθοδος είναι πιστή με έναν τρόπο αλλά όχι με άλλον.

**Σε αυτό το demo:** Sensitivity-n (μέσος πάνω στο n, διάμεσος): LIME 0.96, KernelSHAP 0.99, IG 1.00. AOPCR +: LIME 48.69, KernelSHAP 49.05, IG 48.50. NF του LIME: 1324.

## Ομάδα Γ · Η μία εξηγεί την άλλη

### C1 · Heterogeneity share vs Feature Agreement

![Heterogeneity share vs Feature Agreement](figures/C1_heterogeneity_vs_agreement.png)

**Τι δείχνει:** Χαμηλό share = λίγες αλληλεπιδράσεις, άρα οι μέθοδοι αναμένεται να συμφωνούν. Υψηλό share = η διαφωνία είναι αναμενόμενη, όχι λάθος μιας μεθόδου. Άλλες αιτίες διαφωνίας: διαφορετικό background ή baseline, συσχετισμένα features, και στο IG ένα άλλο μοντέλο.

**Σε αυτό το demo:** Διάμεσος ICE share 0.014. Feature Agreement των local μεθόδων: 1.

### C3 · Runtime vs ποιότητα

![Runtime vs ποιότητα](figures/C3_runtime_vs_quality.png)

**Τι δείχνει:** Το κόστος για κάθε επίπεδο ποιότητας. Local και global δεν συγκρίνονται άμεσα: διαφορετικό ground truth, και χρόνος ανά instance έναντι χρόνου ανά run.

**Σε αυτό το demo:** Ποιότητα: KRC. local (s ανά instance): ταχύτερη IG (0.010 s), πιο αργή KernelSHAP (0.062 s).

## Figures που δεν παράγονται εδώ

- Anchors: precision, coverage, μήκος κανόνα: τα Anchors τρέχουν μόνο σε classification
- Local vs global KRC: δεν υπάρχει global KRC (χωρίς ablation truth: το μοντέλο δεν ξαναεκπαιδεύεται)
- Surrogate fidelity vs οι μετρικές του IG: το IG εξηγεί το ίδιο το μοντέλο (δεν υπάρχει άλλο δίκτυο)

## Πίνακες

Ίδιοι αριθμοί σε CSV για έλεγχο: [tables/overview.csv](tables/overview.csv), [tables/feature_agreement.csv](tables/feature_agreement.csv); τιμές ανά instance: `outputs/eval_cases/custom_nn_regression/evaluation_results/metrics_per_instance.csv`.


Cells: **median [Q1–Q3] n** over the explained instances (local methods) or a single value (global methods, n = 1). IQR = Q1–Q3, the middle 50% of the instances. ↑ higher is better, ↓ lower is better, — descriptive. n/a: the metric is not defined for that method (reason in brackets). **Bold**: best median of the column, local methods compared with local and global with global; IG is not ranked in Infidelity, AOPCR and Neighbourhood Fidelity (measured on its own network).

### Ground truth

Local methods: per instance against the perturbation truth; global methods (and PDP / ALE slopes): once against the ablation truth (retraining). The two truths differ, so local and global values are not directly comparable.

| Method | NMAE ↓ | KRC ↑ |
|---|---|---|
| LIME | **0.07** [0.044–0.088] n=30 | **0.607** [0.5–0.75] n=30 |
| KernelSHAP | 0.075 [0.055–0.089] n=30 | 0.536 [0.375–0.714] n=30 |
| IG | 0.074 [0.056–0.089] n=30 | 0.571 [0.429–0.714] n=30 |


### Fidelity

AOPCR −: lower (more negative) is better. Infidelity, AOPCR and Neighbourhood Fidelity are in units of the explained output: IG is measured on the network it explained (in classification its logit, the other methods the probability), so its values are not on the same scale as the others'. Sensitivity-n is a correlation (scale-free). Surrogate R² / agreement: how closely the network IG explained follows the user's model (not a property of IG itself).

| Method | Infidelity ↓ | AOPCR + ↑ | AOPCR − ↓ | Sensitivity-n (mean) ↑ | Neighbourhood Fidelity ↓ |
|---|---|---|---|---|---|
| LIME | 266 [187–528] n=30 | 48.7 [19.1–110] n=30 | -80 [-128–-13.1] n=30 | 0.959 [0.923–0.98] n=30 | 1.32e+03 [845–2.98e+03] n=30 |
| KernelSHAP | **57.8** [44.7–85] n=30 | **49** [20.8–111] n=30 | **-80.9** [-134–-15.6] n=30 | 0.989 [0.978–0.996] n=30 | n/a (LIME only: needs its local model g) |
| IG | 20 [11.1–30.3] n=30 | 48.5 [19.8–112] n=30 | -83.1 [-134–-15.5] n=30 | **0.997** [0.996–0.998] n=30 | n/a (LIME only: needs its local model g) |


### Robustness

VSI: agreement of the top-p features between runs with different seeds (stochastic methods only).

| Method | Max-Sensitivity ↓ | VSI top-3 (%) ↑ | VSI top-5 (%) ↑ |
|---|---|---|---|
| LIME | 0.263 [0.146–0.625] n=30 | 100 [84.3–100] n=30 | 92.9 [88.9–100] n=30 |
| KernelSHAP | **0.099** [0.067–0.12] n=30 | n/a (exact KernelSHAP (few features): deterministic) | n/a (exact KernelSHAP (few features): deterministic) |
| IG | 0.112 [0.071–0.15] n=30 | n/a (deterministic) | n/a (deterministic) |
| PFI | n/a (needs local attributions) | 100 | 100 |


### Complexity

Sparsity: higher = importance on fewer features (simpler, not necessarily more correct).

| Method | Sparsity (Gini) ↑ | Effective Complexity (ε=5%) ↓ |
|---|---|---|
| LIME | 0.488 [0.435–0.559] n=30 | **4** [4–4.75] n=30 |
| KernelSHAP | **0.547** [0.481–0.574] n=30 | **4** [4–5] n=30 |
| IG | 0.527 [0.462–0.583] n=30 | **4** [4–5] n=30 |
| PFI | 0.636 | n/a (needs local attributions) |


### Counterfactuals

| Method | Validity ↑ | Proximity (continuous) ↑ | Proximity (categorical) ↑ | CF Sparsity (# changed) ↓ | Justification ↑ |
|---|---|---|---|---|---|
| DiCE | 1 [1–1] n=30 | -0.325 [-0.445–-0.239] n=30 | n=0 (30 of 30 NaN: no categorical features) | 1.33 [1–1.33] n=30 | 1 [1–1] n=30 |


### Heterogeneity

Descriptive (no better direction): lower = the ICE curves agree, so the PDP represents them well. Median over the features; see the per-feature figure.

| Method | ICE heterogeneity R_L2 — | ICE heterogeneity share — |
|---|---|---|
| PDP/ICE | 13.6 [11.2–14.8] n=8 | 0.014 [0.008–0.252] n=8 |


### Cost

Seconds per explanation (per instance for local methods, per run for global ones).

| Method | Runtime (s) ↓ |
|---|---|
| LIME | 0.026 [0.024–0.029] n=30 |
| KernelSHAP | 0.062 [0.056–0.069] n=30 |
| IG | **0.01** [0.01–0.011] n=30 |
| KernelSHAP global | 43.3 |
| IG global | 0.123 |
| PFI | 0.141 |
| PDP/ICE | 0.183 |
| ALE | **0.055** |
| DiCE | 0.21 [0.203–0.23] n=30 |



Share of the top-3 features two methods have in common ↑. Diagnostic: there is no ground truth, it shows whether the methods agree, not which one is right.

### Local methods

| Method A | Method B | Feature Agreement ↑ |
|---|---|---|
| IG | KernelSHAP | 1 [1–1] n=30 |
| IG | LIME | 1 [0.667–1] n=30 |
| KernelSHAP | LIME | 1 [0.667–1] n=30 |

### Global methods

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
