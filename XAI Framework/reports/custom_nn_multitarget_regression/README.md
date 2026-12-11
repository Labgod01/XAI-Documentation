# Αξιολόγηση μεθόδων XAI: `custom_nn_multitarget_regression`

Αναφορά που παράγεται αυτόματα από τα αποτελέσματα του Stage 2 (`outputs/eval_cases/custom_nn_multitarget_regression/evaluation_results/`) με `python make_report.py`. Οι αριθμοί στο κείμενο υπολογίζονται από τα αποτελέσματα, δεν γράφονται με το χέρι.

## Πώς διαβάζεται

- **Πίνακες:** `διάμεσος [Q1–Q3] n`. Το IQR (Q1–Q3) είναι το μεσαίο 50% των instances, άρα δείχνει πόσο ποικίλλει η μετρική από instance σε instance. Global μέθοδοι: μία τιμή (n = 1).
- **↑ / ↓**: προς τα πού είναι καλύτερα. **—**: περιγραφική μετρική.
- **Bold**: η καλύτερη διάμεσος της στήλης (local με local, global με global).
- **n/a (λόγος)**: η μετρική δεν ορίζεται για τη μέθοδο. Υποσημειώσεις: γιατί κάποια instances δεν έχουν τιμή (n < 30).
- **Figures:** μικρά ημιδιάφανα σημεία = instances, μεγάλο σημείο με λευκό περίγραμμα ή μαύρη γραμμή = διάμεσος. Κάθε μέθοδος έχει το ίδιο χρώμα και σχήμα σε όλα τα figures.

## Target `y1`

### Περιορισμοί αυτού του demo

- **24 από τα 30 instances που αξιολογούνται είναι γραμμές εκπαίδευσης** (test = γραμμές 240–299). Σε αυτές το μοντέλο έχει σχεδόν μηδενικό σφάλμα, οπότε το local ground truth (perturbation) μετράει την ευαισθησία γύρω από απομνημονευμένα σημεία. Μελλοντική επέκταση: επιλογή μόνο από το test set.
- Δεν υπάρχει **ablation truth**: το μοντέλο (PyTorch) δεν ξαναεκπαιδεύεται από το framework, οπότε οι global μέθοδοι δεν έχουν NMAE/KRC.

### Ομάδα A · Ανταγωνίζονται (trade-offs)

#### A2 · DiCE: validity, proximity, sparsity, justification

![DiCE: validity, proximity, sparsity, justification](figures_y1/A2_dice.png)

**Τι δείχνει:** Validity vs proximity: όσο πιο κοντά στο x ψάχνει, τόσο πιο δύσκολα φτάνει τον στόχο. Proximity: μεγαλύτερο = καλύτερο (αρνητική απόσταση). Sparsity: μικρότερο = καλύτερο. Justification: αν τα counterfactuals στηρίζονται σε πραγματικά δεδομένα.

**Σε αυτό το demo:** Διάμεσοι: validity 1, proximity -0.48, sparsity 1.33 features, justification 1.

#### A3 · Infidelity vs Sparsity (Gini) / Effective Complexity

![Infidelity vs Sparsity (Gini) / Effective Complexity](figures_y1/A3_fidelity_vs_simplicity.png)

**Τι δείχνει:** Πιστότητα vs απλότητα: μια εξήγηση με λίγα features είναι εύκολη, αλλά μπορεί να μην είναι πιστή στο μοντέλο. Αν το μοντέλο εξαρτάται πράγματι από λίγα features, μια εξήγηση μπορεί να είναι και συμπαγής και πιστή.

**Σε αυτό το demo:** Infidelity (διάμεσος): LIME 117, KernelSHAP 59.40, IG 15.47. Sparsity (Gini): LIME 0.50, KernelSHAP 0.54, IG 0.54. Effective Complexity: LIME 3, KernelSHAP 3, IG 3.

### Ομάδα B · Συμπληρώνουν η μία την άλλη

#### B1 · Infidelity vs Max-Sensitivity

![Infidelity vs Max-Sensitivity](figures_y1/B1_infidelity_vs_max_sensitivity.png)

**Τι δείχνει:** Πιστότητα vs σταθερότητα: μόνο η σταθερότητα δεν αρκεί (μια σταθερή εξήγηση είναι τέλεια σταθερή αλλά άχρηστη). Οι Yeh et al. δείχνουν ότι τα δύο μπορούν να βελτιωθούν μαζί.

**Σε αυτό το demo:** Max-Sensitivity (διάμεσος): LIME 0.10, KernelSHAP 0.11, IG 0.11.

#### B2 · NMAE vs KRC

![NMAE vs KRC](figures_y1/B2_nmae_vs_krc.png)

**Τι δείχνει:** Σωστές τιμές (NMAE) vs σωστή σειρά των features (KRC).

**Σε αυτό το demo:** Local KRC (διάμεσος): LIME 0.80, KernelSHAP 0.60, IG 0.60. Global: χωρίς ablation truth (το μοντέλο δεν ξαναεκπαιδεύεται).

#### B3 · VSI vs Max-Sensitivity

![VSI vs Max-Sensitivity](figures_y1/B3_vsi_vs_max_sensitivity.png)

**Τι δείχνει:** Σταθερότητα όταν ξανατρέχει η μέθοδος (VSI) vs σταθερότητα όταν αλλάζει λίγο το instance (Max-Sensitivity).

**Σε αυτό το demo:** VSI top-3 (%): LIME 100; Max-Sensitivity: LIME 0.10.

#### B5 · R_L2 vs heterogeneity share

![R_L2 vs heterogeneity share](figures_y1/B5_heterogeneity.png)

**Τι δείχνει:** Απόλυτη vs σχετική ετερογένεια: το R_L2 μεγαλώνει με το μέγεθος της επίδρασης του feature, το share όχι.

**Σε αυτό το demo:** Share: διάμεσος 0.027, μέσος 0.259. Ο μέσος είναι πολύ πάνω από τη διάμεσο: λίγα features έχουν μεγάλο share. Features με share > 0.5 (σε παρένθεση το μέγεθος της επίδρασής τους, RMS των καμπυλών ως % του μεγαλύτερου): f0 0.99 (6%). Τα f0 έχουν επίδραση < 10% του μεγαλύτερου: οι καμπύλες τους είναι σχεδόν επίπεδες και το share (λόγος) μεγαλώνει από μικρές αποκλίσεις, οπότε δεν δείχνει σημαντική αλληλεπίδραση.

#### B6 · Infidelity, Feature Deletion, Sensitivity-n, NF

![Infidelity, Feature Deletion, Sensitivity-n, NF](figures_y1/B6_fidelity_four_views.png)

**Τι δείχνει:** Τέσσερις όψεις της πιστότητας: ποσοτική ακρίβεια των τιμών (Infidelity), σωστή σειρά των features (Feature Deletion), συσχέτιση αθροίσματος attributions με την πτώση της πρόβλεψης (Sensitivity-n), και για το LIME πόσο καλά μιμείται το τοπικό γραμμικό μοντέλο το πραγματικό (NF). Αν διαφωνούν, η μέθοδος είναι πιστή με έναν τρόπο αλλά όχι με άλλον.

**Σε αυτό το demo:** Sensitivity-n (μέσος πάνω στο n, διάμεσος): LIME 0.97, KernelSHAP 0.99, IG 1.00. AOPCR +: LIME 55.63, KernelSHAP 55.49, IG 56.75. NF του LIME: 705.

### Ομάδα Γ · Η μία εξηγεί την άλλη

#### C1 · Heterogeneity share vs Feature Agreement

![Heterogeneity share vs Feature Agreement](figures_y1/C1_heterogeneity_vs_agreement.png)

**Τι δείχνει:** Χαμηλό share = λίγες αλληλεπιδράσεις, άρα οι μέθοδοι αναμένεται να συμφωνούν. Υψηλό share = η διαφωνία είναι αναμενόμενη, όχι λάθος μιας μεθόδου. Άλλες αιτίες διαφωνίας: διαφορετικό background ή baseline, συσχετισμένα features, και στο IG ένα άλλο μοντέλο.

**Σε αυτό το demo:** Διάμεσος ICE share 0.027. Feature Agreement των local μεθόδων: 1.

#### C3 · Runtime vs ποιότητα

![Runtime vs ποιότητα](figures_y1/C3_runtime_vs_quality.png)

**Τι δείχνει:** Το κόστος για κάθε επίπεδο ποιότητας. Local και global δεν συγκρίνονται άμεσα: διαφορετικό ground truth, και χρόνος ανά instance έναντι χρόνου ανά run.

**Σε αυτό το demo:** Ποιότητα: KRC. local (s ανά instance): ταχύτερη IG (0.010 s), πιο αργή LIME (0.104 s).

### Figures που δεν παράγονται εδώ

- Anchors: precision, coverage, μήκος κανόνα: τα Anchors τρέχουν μόνο σε classification
- Local vs global KRC: δεν υπάρχει global KRC (χωρίς ablation truth: το μοντέλο δεν ξαναεκπαιδεύεται)
- Surrogate fidelity vs οι μετρικές του IG: το IG εξηγεί το ίδιο το μοντέλο (δεν υπάρχει άλλο δίκτυο)

## Target `y2`

### Περιορισμοί αυτού του demo

- **24 από τα 30 instances που αξιολογούνται είναι γραμμές εκπαίδευσης** (test = γραμμές 240–299). Σε αυτές το μοντέλο έχει σχεδόν μηδενικό σφάλμα, οπότε το local ground truth (perturbation) μετράει την ευαισθησία γύρω από απομνημονευμένα σημεία. Μελλοντική επέκταση: επιλογή μόνο από το test set.
- Δεν υπάρχει **ablation truth**: το μοντέλο (PyTorch) δεν ξαναεκπαιδεύεται από το framework, οπότε οι global μέθοδοι δεν έχουν NMAE/KRC.

### Ομάδα A · Ανταγωνίζονται (trade-offs)

#### A2 · DiCE: validity, proximity, sparsity, justification

![DiCE: validity, proximity, sparsity, justification](figures_y2/A2_dice.png)

**Τι δείχνει:** Validity vs proximity: όσο πιο κοντά στο x ψάχνει, τόσο πιο δύσκολα φτάνει τον στόχο. Proximity: μεγαλύτερο = καλύτερο (αρνητική απόσταση). Sparsity: μικρότερο = καλύτερο. Justification: αν τα counterfactuals στηρίζονται σε πραγματικά δεδομένα.

**Σε αυτό το demo:** Διάμεσοι: validity 1, proximity -0.33, sparsity 1.33 features, justification 1.

#### A3 · Infidelity vs Sparsity (Gini) / Effective Complexity

![Infidelity vs Sparsity (Gini) / Effective Complexity](figures_y2/A3_fidelity_vs_simplicity.png)

**Τι δείχνει:** Πιστότητα vs απλότητα: μια εξήγηση με λίγα features είναι εύκολη, αλλά μπορεί να μην είναι πιστή στο μοντέλο. Αν το μοντέλο εξαρτάται πράγματι από λίγα features, μια εξήγηση μπορεί να είναι και συμπαγής και πιστή.

**Σε αυτό το demo:** Infidelity (διάμεσος): LIME 140, KernelSHAP 38.53, IG 25.63. Sparsity (Gini): LIME 0.49, KernelSHAP 0.54, IG 0.53. Effective Complexity: LIME 2, KernelSHAP 3, IG 2.50.

### Ομάδα B · Συμπληρώνουν η μία την άλλη

#### B1 · Infidelity vs Max-Sensitivity

![Infidelity vs Max-Sensitivity](figures_y2/B1_infidelity_vs_max_sensitivity.png)

**Τι δείχνει:** Πιστότητα vs σταθερότητα: μόνο η σταθερότητα δεν αρκεί (μια σταθερή εξήγηση είναι τέλεια σταθερή αλλά άχρηστη). Οι Yeh et al. δείχνουν ότι τα δύο μπορούν να βελτιωθούν μαζί.

**Σε αυτό το demo:** Max-Sensitivity (διάμεσος): LIME 0.20, KernelSHAP 0.11, IG 0.11.

#### B2 · NMAE vs KRC

![NMAE vs KRC](figures_y2/B2_nmae_vs_krc.png)

**Τι δείχνει:** Σωστές τιμές (NMAE) vs σωστή σειρά των features (KRC).

**Σε αυτό το demo:** Local KRC (διάμεσος): LIME 0.60, KernelSHAP 0.60, IG 0.60. Global: χωρίς ablation truth (το μοντέλο δεν ξαναεκπαιδεύεται).

#### B3 · VSI vs Max-Sensitivity

![VSI vs Max-Sensitivity](figures_y2/B3_vsi_vs_max_sensitivity.png)

**Τι δείχνει:** Σταθερότητα όταν ξανατρέχει η μέθοδος (VSI) vs σταθερότητα όταν αλλάζει λίγο το instance (Max-Sensitivity).

**Σε αυτό το demo:** VSI top-3 (%): LIME 100; Max-Sensitivity: LIME 0.20.

#### B5 · R_L2 vs heterogeneity share

![R_L2 vs heterogeneity share](figures_y2/B5_heterogeneity.png)

**Τι δείχνει:** Απόλυτη vs σχετική ετερογένεια: το R_L2 μεγαλώνει με το μέγεθος της επίδρασης του feature, το share όχι.

**Σε αυτό το demo:** Share: διάμεσος 0.014, μέσος 0.234. Ο μέσος είναι πολύ πάνω από τη διάμεσο: λίγα features έχουν μεγάλο share. Features με share > 0.5 (σε παρένθεση το μέγεθος της επίδρασής τους, RMS των καμπυλών ως % του μεγαλύτερου): f0 0.98 (6%). Τα f0 έχουν επίδραση < 10% του μεγαλύτερου: οι καμπύλες τους είναι σχεδόν επίπεδες και το share (λόγος) μεγαλώνει από μικρές αποκλίσεις, οπότε δεν δείχνει σημαντική αλληλεπίδραση.

#### B6 · Infidelity, Feature Deletion, Sensitivity-n, NF

![Infidelity, Feature Deletion, Sensitivity-n, NF](figures_y2/B6_fidelity_four_views.png)

**Τι δείχνει:** Τέσσερις όψεις της πιστότητας: ποσοτική ακρίβεια των τιμών (Infidelity), σωστή σειρά των features (Feature Deletion), συσχέτιση αθροίσματος attributions με την πτώση της πρόβλεψης (Sensitivity-n), και για το LIME πόσο καλά μιμείται το τοπικό γραμμικό μοντέλο το πραγματικό (NF). Αν διαφωνούν, η μέθοδος είναι πιστή με έναν τρόπο αλλά όχι με άλλον.

**Σε αυτό το demo:** Sensitivity-n (μέσος πάνω στο n, διάμεσος): LIME 0.98, KernelSHAP 0.99, IG 1.00. AOPCR +: LIME 45.54, KernelSHAP 49.52, IG 47.00. NF του LIME: 735.

### Ομάδα Γ · Η μία εξηγεί την άλλη

#### C1 · Heterogeneity share vs Feature Agreement

![Heterogeneity share vs Feature Agreement](figures_y2/C1_heterogeneity_vs_agreement.png)

**Τι δείχνει:** Χαμηλό share = λίγες αλληλεπιδράσεις, άρα οι μέθοδοι αναμένεται να συμφωνούν. Υψηλό share = η διαφωνία είναι αναμενόμενη, όχι λάθος μιας μεθόδου. Άλλες αιτίες διαφωνίας: διαφορετικό background ή baseline, συσχετισμένα features, και στο IG ένα άλλο μοντέλο.

**Σε αυτό το demo:** Διάμεσος ICE share 0.014. Feature Agreement των local μεθόδων: 1.

#### C3 · Runtime vs ποιότητα

![Runtime vs ποιότητα](figures_y2/C3_runtime_vs_quality.png)

**Τι δείχνει:** Το κόστος για κάθε επίπεδο ποιότητας. Local και global δεν συγκρίνονται άμεσα: διαφορετικό ground truth, και χρόνος ανά instance έναντι χρόνου ανά run.

**Σε αυτό το demo:** Ποιότητα: KRC. local (s ανά instance): ταχύτερη IG (0.010 s), πιο αργή LIME (0.051 s).

### Figures που δεν παράγονται εδώ

- Anchors: precision, coverage, μήκος κανόνα: τα Anchors τρέχουν μόνο σε classification
- Local vs global KRC: δεν υπάρχει global KRC (χωρίς ablation truth: το μοντέλο δεν ξαναεκπαιδεύεται)
- Surrogate fidelity vs οι μετρικές του IG: το IG εξηγεί το ίδιο το μοντέλο (δεν υπάρχει άλλο δίκτυο)

## Πίνακες

Ίδιοι αριθμοί σε CSV για έλεγχο: [tables/overview.csv](tables/overview.csv), [tables/feature_agreement.csv](tables/feature_agreement.csv); τιμές ανά instance: `outputs/eval_cases/custom_nn_multitarget_regression/evaluation_results/metrics_per_instance.csv`.


Cells: **median [Q1–Q3] n** over the explained instances (local methods) or a single value (global methods, n = 1). IQR = Q1–Q3, the middle 50% of the instances. ↑ higher is better, ↓ lower is better, — descriptive. n/a: the metric is not defined for that method (reason in brackets). **Bold**: best median of the column, local methods compared with local and global with global; IG is not ranked in Infidelity, AOPCR and Neighbourhood Fidelity (measured on its own network).

### Target `y1`

#### Ground truth

Local methods: per instance against the perturbation truth; global methods (and PDP / ALE slopes): once against the ablation truth (retraining). The two truths differ, so local and global values are not directly comparable.

| Method | NMAE ↓ | KRC ↑ |
|---|---|---|
| LIME | **0.097** [0.058–0.133] n=30 | **0.8** [0.6–0.8] n=30 |
| KernelSHAP | 0.11 [0.056–0.161] n=30 | 0.6 [0.45–0.8] n=30 |
| IG | 0.112 [0.052–0.163] n=30 | 0.6 [0.4–0.8] n=30 |


#### Fidelity

AOPCR −: lower (more negative) is better. Infidelity, AOPCR and Neighbourhood Fidelity are in units of the explained output: IG is measured on the network it explained (in classification its logit, the other methods the probability), so its values are not on the same scale as the others'. Sensitivity-n is a correlation (scale-free). Surrogate R² / agreement: how closely the network IG explained follows the user's model (not a property of IG itself).

| Method | Infidelity ↓ | AOPCR + ↑ | AOPCR − ↓ | Sensitivity-n (mean) ↑ | Neighbourhood Fidelity ↓ |
|---|---|---|---|---|---|
| LIME | 117 [71.1–181] n=30 | **55.6** [17.4–87.8] n=30 | -2.88 [-72–18.5] n=30 | 0.969 [0.924–0.988] n=30 | 705 [335–1.29e+03] n=30 |
| KernelSHAP | **59.4** [34.7–96.6] n=30 | 55.5 [17.9–88.7] n=30 | **-3.99** [-71.9–21.8] n=30 | 0.993 [0.982–0.996] n=30 | n/a (LIME only: needs its local model g) |
| IG | 15.5 [8.68–34.9] n=30 | 56.7 [17.4–87.7] n=30 | -2.88 [-72–16.7] n=30 | **0.997** [0.993–0.998] n=30 | n/a (LIME only: needs its local model g) |


#### Robustness

VSI: agreement of the top-p features between runs with different seeds (stochastic methods only).

| Method | Max-Sensitivity ↓ | VSI top-3 (%) ↑ | VSI top-5 (%) ↑ |
|---|---|---|---|
| LIME | **0.098** [0.0003–0.81] n=30 | 100 [86.7–100] n=30 | n=0 (30 of 30 NaN: p ≥ number of features) |
| KernelSHAP | 0.113 [0.082–0.185] n=30 | n/a (exact KernelSHAP (few features): deterministic) | n/a (exact KernelSHAP (few features): deterministic) |
| IG | 0.106 [0.088–0.187] n=30 | n/a (deterministic) | n/a (deterministic) |
| PFI | n/a (needs local attributions) | 100 | n=0 (1 of 1 NaN: p ≥ number of features) |


#### Complexity

Sparsity: higher = importance on fewer features (simpler, not necessarily more correct).

| Method | Sparsity (Gini) ↑ | Effective Complexity (ε=5%) ↓ |
|---|---|---|
| LIME | 0.498 [0.456–0.574] n=30 | **3** [2–3] n=30 |
| KernelSHAP | **0.54** [0.511–0.605] n=30 | **3** [3–3] n=30 |
| IG | 0.538 [0.489–0.603] n=30 | **3** [2.25–3] n=30 |
| PFI | 0.621 | n/a (needs local attributions) |


#### Counterfactuals

| Method | Validity ↑ | Proximity (continuous) ↑ | Proximity (categorical) ↑ | CF Sparsity (# changed) ↓ | Justification ↑ |
|---|---|---|---|---|---|
| DiCE | 1 [1–1] n=30 | -0.476 [-0.647–-0.306] n=30 | n=0 (30 of 30 NaN: no categorical features) | 1.33 [1–1.67] n=30 | 1 [1–1] n=30 |


#### Heterogeneity

Descriptive (no better direction): lower = the ICE curves agree, so the PDP represents them well. Median over the features; see the per-feature figure.

| Method | ICE heterogeneity R_L2 — | ICE heterogeneity share — |
|---|---|---|
| PDP/ICE | 18.1 [17.5–30.1] n=5 | 0.027 [0.01–0.26] n=5 |


#### Cost

Seconds per explanation (per instance for local methods, per run for global ones).

| Method | Runtime (s) ↓ |
|---|---|
| LIME | 0.104 [0.087–0.116] n=30 |
| KernelSHAP | 0.022 [0.015–0.028] n=30 |
| IG | **0.01** [0.01–0.01] n=30 |
| KernelSHAP global | 5.25 |
| IG global | 0.119 |
| PFI | 0.067 |
| PDP/ICE | 0.084 |
| ALE | **0.028** |
| DiCE | 0.145 [0.143–0.152] n=30 |


### Target `y2`

#### Ground truth

Local methods: per instance against the perturbation truth; global methods (and PDP / ALE slopes): once against the ablation truth (retraining). The two truths differ, so local and global values are not directly comparable.

| Method | NMAE ↓ | KRC ↑ |
|---|---|---|
| LIME | **0.103** [0.076–0.146] n=30 | **0.6** [0.45–0.8] n=30 |
| KernelSHAP | 0.117 [0.079–0.154] n=30 | **0.6** [0.4–0.8] n=30 |
| IG | 0.127 [0.07–0.147] n=30 | **0.6** [0.4–0.8] n=30 |


#### Fidelity

AOPCR −: lower (more negative) is better. Infidelity, AOPCR and Neighbourhood Fidelity are in units of the explained output: IG is measured on the network it explained (in classification its logit, the other methods the probability), so its values are not on the same scale as the others'. Sensitivity-n is a correlation (scale-free). Surrogate R² / agreement: how closely the network IG explained follows the user's model (not a property of IG itself).

| Method | Infidelity ↓ | AOPCR + ↑ | AOPCR − ↓ | Sensitivity-n (mean) ↑ | Neighbourhood Fidelity ↓ |
|---|---|---|---|---|---|
| LIME | 140 [93.1–318] n=30 | 45.5 [21.7–85.9] n=30 | **-18** [-71.8–20.6] n=30 | 0.975 [0.936–0.989] n=30 | 735 [378–3.16e+03] n=30 |
| KernelSHAP | **38.5** [31.6–53.6] n=30 | **49.5** [23.5–90.7] n=30 | **-18** [-71.8–18.2] n=30 | 0.994 [0.989–0.997] n=30 | n/a (LIME only: needs its local model g) |
| IG | 25.6 [14.3–45.3] n=30 | 47 [23.2–89.3] n=30 | -18.4 [-71.8–18.4] n=30 | **0.996** [0.993–0.997] n=30 | n/a (LIME only: needs its local model g) |


#### Robustness

VSI: agreement of the top-p features between runs with different seeds (stochastic methods only).

| Method | Max-Sensitivity ↓ | VSI top-3 (%) ↑ | VSI top-5 (%) ↑ |
|---|---|---|---|
| LIME | 0.195 [0.0006–0.622] n=30 | 100 [100–100] n=30 | n=0 (30 of 30 NaN: p ≥ number of features) |
| KernelSHAP | **0.105** [0.079–0.199] n=30 | n/a (exact KernelSHAP (few features): deterministic) | n/a (exact KernelSHAP (few features): deterministic) |
| IG | 0.112 [0.081–0.203] n=30 | n/a (deterministic) | n/a (deterministic) |
| PFI | n/a (needs local attributions) | 100 | n=0 (1 of 1 NaN: p ≥ number of features) |


#### Complexity

Sparsity: higher = importance on fewer features (simpler, not necessarily more correct).

| Method | Sparsity (Gini) ↑ | Effective Complexity (ε=5%) ↓ |
|---|---|---|
| LIME | 0.488 [0.376–0.537] n=30 | **2** [2–3] n=30 |
| KernelSHAP | **0.538** [0.461–0.604] n=30 | 3 [2–3] n=30 |
| IG | 0.533 [0.466–0.592] n=30 | 2.5 [2–3] n=30 |
| PFI | 0.56 | n/a (needs local attributions) |


#### Counterfactuals

| Method | Validity ↑ | Proximity (continuous) ↑ | Proximity (categorical) ↑ | CF Sparsity (# changed) ↓ | Justification ↑ |
|---|---|---|---|---|---|
| DiCE | 1 [1–1] n=30 | -0.327 [-0.465–-0.242] n=30 | n=0 (30 of 30 NaN: no categorical features) | 1.33 [1–1.33] n=30 | 1 [1–1] n=30 |


#### Heterogeneity

Descriptive (no better direction): lower = the ICE curves agree, so the PDP represents them well. Median over the features; see the per-feature figure.

| Method | ICE heterogeneity R_L2 — | ICE heterogeneity share — |
|---|---|---|
| PDP/ICE | 25.1 [14.6–31] n=5 | 0.014 [0.007–0.165] n=5 |


#### Cost

Seconds per explanation (per instance for local methods, per run for global ones).

| Method | Runtime (s) ↓ |
|---|---|
| LIME | 0.051 [0.047–0.056] n=30 |
| KernelSHAP | 0.014 [0.014–0.019] n=30 |
| IG | **0.01** [0.01–0.011] n=30 |
| KernelSHAP global | 5.53 |
| IG global | 0.241 |
| PFI | 0.069 |
| PDP/ICE | 0.089 |
| ALE | **0.033** |
| DiCE | 0.147 [0.136–0.175] n=30 |



Share of the top-3 features two methods have in common ↑. Diagnostic: there is no ground truth, it shows whether the methods agree, not which one is right.

### Local methods

| Method A | Method B | Feature Agreement ↑ |
|---|---|---|
| IG | KernelSHAP | 1 [0.667–1] n=30 |
| IG | LIME | 1 [0.667–1] n=30 |
| KernelSHAP | LIME | 1 [1–1] n=30 |
| IG | KernelSHAP | 1 [0.667–1] n=30 |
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
