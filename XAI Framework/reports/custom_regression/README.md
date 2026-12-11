# Αξιολόγηση μεθόδων XAI: `custom_regression`

Αναφορά που παράγεται αυτόματα από τα αποτελέσματα του Stage 2 (`outputs/eval_cases/custom_regression/evaluation_results/`) με `python make_report.py`. Οι αριθμοί στο κείμενο υπολογίζονται από τα αποτελέσματα, δεν γράφονται με το χέρι.

## Πώς διαβάζεται

- **Πίνακες:** `διάμεσος [Q1–Q3] n`. Το IQR (Q1–Q3) είναι το μεσαίο 50% των instances, άρα δείχνει πόσο ποικίλλει η μετρική από instance σε instance. Global μέθοδοι: μία τιμή (n = 1).
- **↑ / ↓**: προς τα πού είναι καλύτερα. **—**: περιγραφική μετρική.
- **Bold**: η καλύτερη διάμεσος της στήλης (local με local, global με global).
- **n/a (λόγος)**: η μετρική δεν ορίζεται για τη μέθοδο. Υποσημειώσεις: γιατί κάποια instances δεν έχουν τιμή (n < 30).
- **Figures:** μικρά ημιδιάφανα σημεία = instances, μεγάλο σημείο με λευκό περίγραμμα ή μαύρη γραμμή = διάμεσος. Κάθε μέθοδος έχει το ίδιο χρώμα και σχήμα σε όλα τα figures.

## Περιορισμοί αυτού του demo

- **25 από τα 30 instances που αξιολογούνται είναι γραμμές εκπαίδευσης** (test = γραμμές 320–399). Σε αυτές το μοντέλο έχει σχεδόν μηδενικό σφάλμα, οπότε το local ground truth (perturbation) μετράει την ευαισθησία γύρω από απομνημονευμένα σημεία. Μελλοντική επέκταση: επιλογή μόνο από το test set.
- Το **IG εξηγεί ένα άλλο δίκτυο**, όχι το μοντέλο: οι μετρικές του αφορούν εκείνο το δίκτυο (βλ. C2).

## Ομάδα A · Ανταγωνίζονται (trade-offs)

### A2 · DiCE: validity, proximity, sparsity, justification

![DiCE: validity, proximity, sparsity, justification](figures/A2_dice.png)

**Τι δείχνει:** Validity vs proximity: όσο πιο κοντά στο x ψάχνει, τόσο πιο δύσκολα φτάνει τον στόχο. Proximity: μεγαλύτερο = καλύτερο (αρνητική απόσταση). Sparsity: μικρότερο = καλύτερο. Justification: αν τα counterfactuals στηρίζονται σε πραγματικά δεδομένα.

**Σε αυτό το demo:** Διάμεσοι: validity 1, proximity -0.48, sparsity 1.67 features, justification 1.

### A3 · Infidelity vs Sparsity (Gini) / Effective Complexity

![Infidelity vs Sparsity (Gini) / Effective Complexity](figures/A3_fidelity_vs_simplicity.png)

**Τι δείχνει:** Πιστότητα vs απλότητα: μια εξήγηση με λίγα features είναι εύκολη, αλλά μπορεί να μην είναι πιστή στο μοντέλο. Αν το μοντέλο εξαρτάται πράγματι από λίγα features, μια εξήγηση μπορεί να είναι και συμπαγής και πιστή.

**Σε αυτό το demo:** Infidelity (διάμεσος): LIME 164, TreeSHAP 45.80, KernelSHAP 37.00, IG 22.83. Sparsity (Gini): LIME 0.66, TreeSHAP 0.68, KernelSHAP 0.68, IG 0.66. Effective Complexity: LIME 2, TreeSHAP 2, KernelSHAP 2, IG 2.

## Ομάδα B · Συμπληρώνουν η μία την άλλη

### B1 · Infidelity vs Max-Sensitivity

![Infidelity vs Max-Sensitivity](figures/B1_infidelity_vs_max_sensitivity.png)

**Τι δείχνει:** Πιστότητα vs σταθερότητα: μόνο η σταθερότητα δεν αρκεί (μια σταθερή εξήγηση είναι τέλεια σταθερή αλλά άχρηστη). Οι Yeh et al. δείχνουν ότι τα δύο μπορούν να βελτιωθούν μαζί.

**Σε αυτό το demo:** Max-Sensitivity (διάμεσος): LIME 0.26, TreeSHAP 0.15, KernelSHAP 0.15, IG 0.12.

### B2 · NMAE vs KRC

![NMAE vs KRC](figures/B2_nmae_vs_krc.png)

**Τι δείχνει:** Σωστές τιμές (NMAE) vs σωστή σειρά των features (KRC).

**Σε αυτό το demo:** Local KRC (διάμεσος): LIME 0.60, TreeSHAP 0.47, KernelSHAP 0.47, IG 0.33. Global KRC: TreeSHAP global 0.33, KernelSHAP global 0.33, IG global 0.33, PFI 0.33, PDP/ICE 0.20, ALE 0.60.

### B3 · VSI vs Max-Sensitivity

![VSI vs Max-Sensitivity](figures/B3_vsi_vs_max_sensitivity.png)

**Τι δείχνει:** Σταθερότητα όταν ξανατρέχει η μέθοδος (VSI) vs σταθερότητα όταν αλλάζει λίγο το instance (Max-Sensitivity).

**Σε αυτό το demo:** VSI top-3 (%): LIME 75.93; Max-Sensitivity: LIME 0.26.

### B4 · Local vs global KRC

![Local vs global KRC](figures/B4_local_vs_global_krc.png)

**Τι δείχνει:** Η μέθοδος μπορεί να βρίσκει τα σημαντικά features συνολικά αλλά όχι ανά instance. Το local ground truth είναι διαταραχή γύρω από το x, το global είναι ablation με επανεκπαίδευση: η διαφορά μπορεί να οφείλεται και στο ότι μετράμε απέναντι σε διαφορετικό «σωστό».

**Σε αυτό το demo:** Local → global KRC: TreeSHAP 0.47 → 0.33, KernelSHAP 0.47 → 0.33, IG 0.33 → 0.33.

### B5 · R_L2 vs heterogeneity share

![R_L2 vs heterogeneity share](figures/B5_heterogeneity.png)

**Τι δείχνει:** Απόλυτη vs σχετική ετερογένεια: το R_L2 μεγαλώνει με το μέγεθος της επίδρασης του feature, το share όχι.

**Σε αυτό το demo:** Share: διάμεσος 0.555, μέσος 0.508. Features με share > 0.5 (σε παρένθεση το μέγεθος της επίδρασής τους, RMS των καμπυλών ως % του μεγαλύτερου): f3 0.97 (3%), f4 0.93 (2%), f0 0.64 (3%). Τα f3, f4, f0 έχουν επίδραση < 10% του μεγαλύτερου: οι καμπύλες τους είναι σχεδόν επίπεδες και το share (λόγος) μεγαλώνει από μικρές αποκλίσεις, οπότε δεν δείχνει σημαντική αλληλεπίδραση.

### B6 · Infidelity, Feature Deletion, Sensitivity-n, NF

![Infidelity, Feature Deletion, Sensitivity-n, NF](figures/B6_fidelity_four_views.png)

**Τι δείχνει:** Τέσσερις όψεις της πιστότητας: ποσοτική ακρίβεια των τιμών (Infidelity), σωστή σειρά των features (Feature Deletion), συσχέτιση αθροίσματος attributions με την πτώση της πρόβλεψης (Sensitivity-n), και για το LIME πόσο καλά μιμείται το τοπικό γραμμικό μοντέλο το πραγματικό (NF). Αν διαφωνούν, η μέθοδος είναι πιστή με έναν τρόπο αλλά όχι με άλλον.

**Σε αυτό το demo:** Sensitivity-n (μέσος πάνω στο n, διάμεσος): LIME 0.97, TreeSHAP 0.99, KernelSHAP 0.99, IG 1.00. AOPCR +: LIME 11.39, TreeSHAP 13.12, KernelSHAP 13.09, IG 19.40. NF του LIME: 563.

## Ομάδα Γ · Η μία εξηγεί την άλλη

### C1 · Heterogeneity share vs Feature Agreement

![Heterogeneity share vs Feature Agreement](figures/C1_heterogeneity_vs_agreement.png)

**Τι δείχνει:** Χαμηλό share = λίγες αλληλεπιδράσεις, άρα οι μέθοδοι αναμένεται να συμφωνούν. Υψηλό share = η διαφωνία είναι αναμενόμενη, όχι λάθος μιας μεθόδου. Άλλες αιτίες διαφωνίας: διαφορετικό background ή baseline, συσχετισμένα features, και στο IG ένα άλλο μοντέλο.

**Σε αυτό το demo:** Διάμεσος ICE share 0.555. Feature Agreement των local μεθόδων: 0.67–1.

### C2 · Surrogate fidelity vs οι μετρικές του IG

![Surrogate fidelity vs οι μετρικές του IG](figures/C2_surrogate_fidelity.png)

**Τι δείχνει:** Αν το δίκτυο που εξηγεί το IG δεν μιμείται καλά το μοντέλο, οι μετρικές του IG αφορούν άλλο μοντέλο.

**Σε αυτό το demo:** Το δίκτυο του IG εξηγεί R² = 0.97 των προβλέψεων του μοντέλου, αλλά το local KRC του IG είναι 0.33 (LIME 0.60, TreeSHAP 0.47): ίδιες απαντήσεις δεν σημαίνει ίδιοι λόγοι.

### C3 · Runtime vs ποιότητα

![Runtime vs ποιότητα](figures/C3_runtime_vs_quality.png)

**Τι δείχνει:** Το κόστος για κάθε επίπεδο ποιότητας. Local και global δεν συγκρίνονται άμεσα: διαφορετικό ground truth, και χρόνος ανά instance έναντι χρόνου ανά run.

**Σε αυτό το demo:** Ποιότητα: KRC. local (s ανά instance): ταχύτερη TreeSHAP (0.002 s), πιο αργή LIME (0.089 s); global (s ανά run): ταχύτερη IG global (0.133 s), πιο αργή KernelSHAP global (17.080 s).

## Figures που δεν παράγονται εδώ

- Anchors: precision, coverage, μήκος κανόνα: τα Anchors τρέχουν μόνο σε classification

## Πίνακες

Ίδιοι αριθμοί σε CSV για έλεγχο: [tables/overview.csv](tables/overview.csv), [tables/feature_agreement.csv](tables/feature_agreement.csv); τιμές ανά instance: `outputs/eval_cases/custom_regression/evaluation_results/metrics_per_instance.csv`.


Cells: **median [Q1–Q3] n** over the explained instances (local methods) or a single value (global methods, n = 1). IQR = Q1–Q3, the middle 50% of the instances. ↑ higher is better, ↓ lower is better, — descriptive. n/a: the metric is not defined for that method (reason in brackets). **Bold**: best median of the column, local methods compared with local and global with global; IG is not ranked in Infidelity, AOPCR and Neighbourhood Fidelity (measured on its own network).

### Ground truth

Local methods: per instance against the perturbation truth; global methods (and PDP / ALE slopes): once against the ablation truth (retraining). The two truths differ, so local and global values are not directly comparable.

| Method | NMAE ↓ | KRC ↑ |
|---|---|---|
| LIME | **0.098** [0.053–0.137] n=30 | **0.6** [0.333–0.733] n=30 |
| TreeSHAP | 0.12 [0.063–0.165] n=30 | 0.467 [0.333–0.6] n=30 |
| KernelSHAP | 0.117 [0.067–0.164] n=30 | 0.467 [0.333–0.6] n=30 |
| IG | 0.118 [0.082–0.171] n=30 | 0.333 [0.333–0.6] n=30 |
| TreeSHAP global | 0.065 | 0.333 |
| KernelSHAP global | 0.064 | 0.333 |
| IG global | 0.094 | 0.333 |
| PFI | **0.021** | 0.333 |
| PDP/ICE | 0.065 | 0.2 |
| ALE | 0.089 | **0.6** |


### Fidelity

AOPCR −: lower (more negative) is better. Infidelity, AOPCR and Neighbourhood Fidelity are in units of the explained output: IG is measured on the network it explained (in classification its logit, the other methods the probability), so its values are not on the same scale as the others'. Sensitivity-n is a correlation (scale-free). Surrogate R² / agreement: how closely the network IG explained follows the user's model (not a property of IG itself).

| Method | Infidelity ↓ | AOPCR + ↑ | AOPCR − ↓ | Sensitivity-n (mean) ↑ | Neighbourhood Fidelity ↓ | Surrogate R² ↑ |
|---|---|---|---|---|---|---|
| LIME | 164 [89.1–370] n=30 | 11.4 [-21.7–61.7] n=30 | -56.4 [-118–-15.8] n=30 | 0.974 [0.926–0.991] n=30 | 563 [300–1.67e+03] n=30 | n/a (IG only) |
| TreeSHAP | 45.8 [22.1–60.1] n=30 | **13.1** [-20.6–62.2] n=30 | **-57.7** [-118–-16.2] n=30 | 0.992 [0.99–0.996] n=30 | n/a (LIME only: needs its local model g) | n/a (IG only) |
| KernelSHAP | **37** [18.8–57.3] n=30 | **13.1** [-20.8–62.1] n=30 | -57.6 [-118–-16.1] n=30 | 0.995 [0.992–0.997] n=30 | n/a (LIME only: needs its local model g) | n/a (IG only) |
| IG | 22.8 [9.29–74.5] n=30 | 19.4 [-16.7–75.1] n=30 | -63.5 [-122–-16.4] n=30 | **0.997** [0.99–0.998] n=30 | n/a (LIME only: needs its local model g) | 0.971 |


### Robustness

VSI: agreement of the top-p features between runs with different seeds (stochastic methods only).

| Method | Max-Sensitivity ↓ | VSI top-3 (%) ↑ | VSI top-5 (%) ↑ |
|---|---|---|---|
| LIME | 0.258 [0.01–1.08] n=30 | 75.9 [74.1–79.8] n=30 | 85.3 [84.4–85.8] n=30 |
| TreeSHAP | 0.148 [0.108–0.218] n=30 | n/a (deterministic) | n/a (deterministic) |
| KernelSHAP | 0.149 [0.11–0.223] n=30 | n/a (exact KernelSHAP (few features): deterministic) | n/a (exact KernelSHAP (few features): deterministic) |
| IG | **0.115** [0.068–0.136] n=30 | n/a (deterministic) | n/a (deterministic) |
| PFI | n/a (needs local attributions) | 84.4 | 100 |


### Complexity

Sparsity: higher = importance on fewer features (simpler, not necessarily more correct).

| Method | Sparsity (Gini) ↑ | Effective Complexity (ε=5%) ↓ |
|---|---|---|
| LIME | 0.664 [0.62–0.699] n=30 | **2** [2–2] n=30 |
| TreeSHAP | **0.68** [0.668–0.733] n=30 | **2** [2–2] n=30 |
| KernelSHAP | 0.677 [0.664–0.732] n=30 | **2** [2–2] n=30 |
| IG | 0.657 [0.604–0.682] n=30 | **2** [2–2] n=30 |
| PFI | 0.746 | n/a (needs local attributions) |


### Counterfactuals

| Method | Validity ↑ | Proximity (continuous) ↑ | Proximity (categorical) ↑ | CF Sparsity (# changed) ↓ | Justification ↑ |
|---|---|---|---|---|---|
| DiCE | 1 [1–1] n=30 | -0.484 [-0.693–-0.267] n=30 | n=0 (30 of 30 NaN: no categorical features) | 1.67 [1.33–1.67] n=30 | 1 [1–1] n=30 |


### Heterogeneity

Descriptive (no better direction): lower = the ICE curves agree, so the PDP represents them well. Median over the features; see the per-feature figure.

| Method | ICE heterogeneity R_L2 — | ICE heterogeneity share — |
|---|---|---|
| PDP/ICE | 6.63 [5.98–63.6] n=6 | 0.555 [0.14–0.856] n=6 |


### Cost

Seconds per explanation (per instance for local methods, per run for global ones).

| Method | Runtime (s) ↓ |
|---|---|
| LIME | 0.089 [0.088–0.093] n=30 |
| TreeSHAP | **0.002** [0.002–0.002] n=30 |
| KernelSHAP | 0.043 [0.042–0.045] n=30 |
| IG | 0.012 [0.011–0.014] n=30 |
| TreeSHAP global | 0.745 |
| KernelSHAP global | 17.1 |
| IG global | **0.133** |
| PFI | 10.8 |
| PDP/ICE | 1.15 |
| ALE | 0.151 |
| DiCE | 0.294 [0.288–0.303] n=30 |



Share of the top-3 features two methods have in common ↑. Diagnostic: there is no ground truth, it shows whether the methods agree, not which one is right.

### Local methods

| Method A | Method B | Feature Agreement ↑ |
|---|---|---|
| IG | KernelSHAP | 0.667 [0.667–1] n=30 |
| IG | LIME | 0.667 [0.667–0.917] n=30 |
| IG | TreeSHAP | 0.667 [0.667–1] n=30 |
| KernelSHAP | LIME | 0.667 [0.667–1] n=30 |
| KernelSHAP | TreeSHAP | 1 [1–1] n=30 |
| LIME | TreeSHAP | 0.667 [0.667–1] n=30 |

### Global methods

| Method A | Method B | Feature Agreement ↑ |
|---|---|---|
| ALE | IG global | 0.667 |
| ALE | KernelSHAP global | 0.667 |
| ALE | PDP/ICE | 0.667 |
| ALE | PFI | 0.667 |
| ALE | TreeSHAP global | 0.667 |
| IG global | KernelSHAP global | 1 |
| IG global | PDP/ICE | 0.667 |
| IG global | PFI | 1 |
| IG global | TreeSHAP global | 1 |
| KernelSHAP global | PDP/ICE | 0.667 |
| KernelSHAP global | PFI | 1 |
| KernelSHAP global | TreeSHAP global | 1 |
| PDP/ICE | PFI | 0.667 |
| PDP/ICE | TreeSHAP global | 0.667 |
| PFI | TreeSHAP global | 1 |
