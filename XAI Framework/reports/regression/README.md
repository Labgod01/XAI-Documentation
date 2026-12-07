# Αξιολόγηση μεθόδων XAI: `regression`

Αναφορά που παράγεται αυτόματα από τα αποτελέσματα του Stage 2 (`outputs/final_runs/regression/evaluation_results/`) με `python make_report.py`. Οι αριθμοί στο κείμενο υπολογίζονται από τα αποτελέσματα, δεν γράφονται με το χέρι.

## Πώς διαβάζεται

- **Πίνακες:** `διάμεσος [Q1–Q3] n`. Το IQR (Q1–Q3) είναι το μεσαίο 50% των instances, άρα δείχνει πόσο ποικίλλει η μετρική από instance σε instance. Global μέθοδοι: μία τιμή (n = 1).
- **↑ / ↓**: προς τα πού είναι καλύτερα. **—**: περιγραφική μετρική.
- **Bold**: η καλύτερη διάμεσος της στήλης (local με local, global με global).
- **n/a (λόγος)**: η μετρική δεν ορίζεται για τη μέθοδο. Υποσημειώσεις: γιατί κάποια instances δεν έχουν τιμή (n < 30).
- **Figures:** μικρά ημιδιάφανα σημεία = instances, μεγάλο σημείο με λευκό περίγραμμα ή μαύρη γραμμή = διάμεσος. Κάθε μέθοδος έχει το ίδιο χρώμα και σχήμα σε όλα τα figures.

## Περιορισμοί αυτού του demo

- **25 από τα 30 instances που αξιολογούνται είναι γραμμές εκπαίδευσης** (test = γραμμές 480–599). Σε αυτές το μοντέλο έχει σχεδόν μηδενικό σφάλμα, οπότε το local ground truth (perturbation) μετράει την ευαισθησία γύρω από απομνημονευμένα σημεία. Μελλοντική επέκταση: επιλογή μόνο από το test set.
- Το **IG εξηγεί ένα άλλο δίκτυο**, όχι το μοντέλο: οι μετρικές του αφορούν εκείνο το δίκτυο (βλ. C2).

## Ομάδα A · Ανταγωνίζονται (trade-offs)

### A2 · DiCE: validity, proximity, sparsity, justification

![DiCE: validity, proximity, sparsity, justification](figures/A2_dice.png)

**Τι δείχνει:** Validity vs proximity: όσο πιο κοντά στο x ψάχνει, τόσο πιο δύσκολα φτάνει τον στόχο. Proximity: μεγαλύτερο = καλύτερο (αρνητική απόσταση). Sparsity: μικρότερο = καλύτερο. Justification: αν τα counterfactuals στηρίζονται σε πραγματικά δεδομένα.

**Σε αυτό το demo:** Διάμεσοι: validity 1, proximity -0.42, sparsity 1.33 features, justification 1.

### A3 · Infidelity vs Sparsity (Gini) / Effective Complexity

![Infidelity vs Sparsity (Gini) / Effective Complexity](figures/A3_fidelity_vs_simplicity.png)

**Τι δείχνει:** Πιστότητα vs απλότητα: μια εξήγηση με λίγα features είναι εύκολη, αλλά μπορεί να μην είναι πιστή στο μοντέλο. Αν το μοντέλο εξαρτάται πράγματι από λίγα features, μια εξήγηση μπορεί να είναι και συμπαγής και πιστή.

**Σε αυτό το demo:** Infidelity (διάμεσος): LIME 382, TreeSHAP 120, KernelSHAP 89.36, IG 105. Sparsity (Gini): LIME 0.57, TreeSHAP 0.58, KernelSHAP 0.59, IG 0.50. Effective Complexity: LIME 3, TreeSHAP 2, KernelSHAP 2.50, IG 5.

## Ομάδα B · Συμπληρώνουν η μία την άλλη

### B1 · Infidelity vs Max-Sensitivity

![Infidelity vs Max-Sensitivity](figures/B1_infidelity_vs_max_sensitivity.png)

**Τι δείχνει:** Πιστότητα vs σταθερότητα: μόνο η σταθερότητα δεν αρκεί (μια σταθερή εξήγηση είναι τέλεια σταθερή αλλά άχρηστη). Οι Yeh et al. δείχνουν ότι τα δύο μπορούν να βελτιωθούν μαζί.

**Σε αυτό το demo:** Max-Sensitivity (διάμεσος): LIME 0.20, TreeSHAP 0.14, KernelSHAP 0.13, IG 0.13.

### B2 · NMAE vs KRC

![NMAE vs KRC](figures/B2_nmae_vs_krc.png)

**Τι δείχνει:** Σωστές τιμές (NMAE) vs σωστή σειρά των features (KRC).

**Σε αυτό το demo:** Local KRC (διάμεσος): LIME 0.39, TreeSHAP 0.32, KernelSHAP 0.36, IG 0.18. Global KRC: TreeSHAP global 0.86, KernelSHAP global 0.86, IG global 0.86, PFI 0.86, PDP/ICE 0.93, ALE 0.93.

### B3 · VSI vs Max-Sensitivity

![VSI vs Max-Sensitivity](figures/B3_vsi_vs_max_sensitivity.png)

**Τι δείχνει:** Σταθερότητα όταν ξανατρέχει η μέθοδος (VSI) vs σταθερότητα όταν αλλάζει λίγο το instance (Max-Sensitivity).

**Σε αυτό το demo:** VSI top-3 (%): LIME 100; Max-Sensitivity: LIME 0.20.

### B4 · Local vs global KRC

![Local vs global KRC](figures/B4_local_vs_global_krc.png)

**Τι δείχνει:** Η μέθοδος μπορεί να βρίσκει τα σημαντικά features συνολικά αλλά όχι ανά instance. Το local ground truth είναι διαταραχή γύρω από το x, το global είναι ablation με επανεκπαίδευση: η διαφορά μπορεί να οφείλεται και στο ότι μετράμε απέναντι σε διαφορετικό «σωστό».

**Σε αυτό το demo:** Local → global KRC: TreeSHAP 0.32 → 0.86, KernelSHAP 0.36 → 0.86, IG 0.18 → 0.86.

### B5 · R_L2 vs heterogeneity share

![R_L2 vs heterogeneity share](figures/B5_heterogeneity.png)

**Τι δείχνει:** Απόλυτη vs σχετική ετερογένεια: το R_L2 μεγαλώνει με το μέγεθος της επίδρασης του feature, το share όχι.

**Σε αυτό το demo:** Share: διάμεσος 0.214, μέσος 0.366. Features με share > 0.5 (σε παρένθεση το μέγεθος της επίδρασής τους, RMS των καμπυλών ως % του μεγαλύτερου): feature_3 0.98 (3%), feature_6 0.97 (3%). Τα feature_3, feature_6 έχουν επίδραση < 10% του μεγαλύτερου: οι καμπύλες τους είναι σχεδόν επίπεδες και το share (λόγος) μεγαλώνει από μικρές αποκλίσεις, οπότε δεν δείχνει σημαντική αλληλεπίδραση.

### B6 · Infidelity, Feature Deletion, Sensitivity-n, NF

![Infidelity, Feature Deletion, Sensitivity-n, NF](figures/B6_fidelity_four_views.png)

**Τι δείχνει:** Τέσσερις όψεις της πιστότητας: ποσοτική ακρίβεια των τιμών (Infidelity), σωστή σειρά των features (Feature Deletion), συσχέτιση αθροίσματος attributions με την πτώση της πρόβλεψης (Sensitivity-n), και για το LIME πόσο καλά μιμείται το τοπικό γραμμικό μοντέλο το πραγματικό (NF). Αν διαφωνούν, η μέθοδος είναι πιστή με έναν τρόπο αλλά όχι με άλλον.

**Σε αυτό το demo:** Sensitivity-n (μέσος πάνω στο n, διάμεσος): LIME 0.93, TreeSHAP 0.97, KernelSHAP 0.98, IG 0.99. AOPCR +: LIME 19.04, TreeSHAP 21.90, KernelSHAP 19.85, IG 41.98. NF του LIME: 1450.

## Ομάδα Γ · Η μία εξηγεί την άλλη

### C1 · Heterogeneity share vs Feature Agreement

![Heterogeneity share vs Feature Agreement](figures/C1_heterogeneity_vs_agreement.png)

**Τι δείχνει:** Χαμηλό share = λίγες αλληλεπιδράσεις, άρα οι μέθοδοι αναμένεται να συμφωνούν. Υψηλό share = η διαφωνία είναι αναμενόμενη, όχι λάθος μιας μεθόδου. Άλλες αιτίες διαφωνίας: διαφορετικό background ή baseline, συσχετισμένα features, και στο IG ένα άλλο μοντέλο.

**Σε αυτό το demo:** Διάμεσος ICE share 0.214. Feature Agreement των local μεθόδων: 0.67–1.

### C2 · Surrogate fidelity vs οι μετρικές του IG

![Surrogate fidelity vs οι μετρικές του IG](figures/C2_surrogate_fidelity.png)

**Τι δείχνει:** Αν το δίκτυο που εξηγεί το IG δεν μιμείται καλά το μοντέλο, οι μετρικές του IG αφορούν άλλο μοντέλο.

**Σε αυτό το demo:** Το δίκτυο του IG εξηγεί R² = 0.79 των προβλέψεων του μοντέλου, αλλά το local KRC του IG είναι 0.18 (LIME 0.39, TreeSHAP 0.32): ίδιες απαντήσεις δεν σημαίνει ίδιοι λόγοι.

### C3 · Runtime vs ποιότητα

![Runtime vs ποιότητα](figures/C3_runtime_vs_quality.png)

**Τι δείχνει:** Το κόστος για κάθε επίπεδο ποιότητας. Local και global δεν συγκρίνονται άμεσα: διαφορετικό ground truth, και χρόνος ανά instance έναντι χρόνου ανά run.

**Σε αυτό το demo:** Ποιότητα: KRC. local (s ανά instance): ταχύτερη TreeSHAP (0.007 s), πιο αργή KernelSHAP (0.159 s); global (s ανά run): ταχύτερη IG global (0.250 s), πιο αργή KernelSHAP global (122 s).

## Figures που δεν παράγονται εδώ

- Anchors: precision, coverage, μήκος κανόνα: τα Anchors τρέχουν μόνο σε classification

## Πίνακες

Ίδιοι αριθμοί σε CSV για έλεγχο: [tables/overview.csv](tables/overview.csv), [tables/feature_agreement.csv](tables/feature_agreement.csv); τιμές ανά instance: `outputs/final_runs/regression/evaluation_results/metrics_per_instance.csv`.


Cells: **median [Q1–Q3] n** over the explained instances (local methods) or a single value (global methods, n = 1). IQR = Q1–Q3, the middle 50% of the instances. ↑ higher is better, ↓ lower is better, — descriptive. n/a: the metric is not defined for that method (reason in brackets). **Bold**: best median of the column, local methods compared with local and global with global; IG is not ranked in Infidelity, AOPCR and Neighbourhood Fidelity (measured on its own network).

### Ground truth

Local methods: per instance against the perturbation truth; global methods (and PDP / ALE slopes): once against the ablation truth (retraining). The two truths differ, so local and global values are not directly comparable.

| Method | NMAE ↓ | KRC ↑ |
|---|---|---|
| LIME | **0.111** [0.079–0.149] n=30 | **0.393** [0.143–0.571] n=30 |
| TreeSHAP | 0.12 [0.075–0.16] n=30 | 0.321 [0.089–0.5] n=30 |
| KernelSHAP | 0.12 [0.071–0.158] n=30 | 0.357 [0.089–0.429] n=30 |
| IG | 0.128 [0.093–0.151] n=30 | 0.179 [0–0.357] n=30 |
| TreeSHAP global | 0.048 | 0.857 |
| KernelSHAP global | 0.048 | 0.857 |
| IG global | 0.084 | 0.857 |
| PFI | **0.013** | 0.857 |
| PDP/ICE | 0.034 | **0.929** |
| ALE | 0.059 | **0.929** |


### Fidelity

AOPCR −: lower (more negative) is better. Infidelity, AOPCR and Neighbourhood Fidelity are in units of the explained output: IG is measured on the network it explained (in classification its logit, the other methods the probability), so its values are not on the same scale as the others'. Sensitivity-n is a correlation (scale-free). Surrogate R² / agreement: how closely the network IG explained follows the user's model (not a property of IG itself).

| Method | Infidelity ↓ | AOPCR + ↑ | AOPCR − ↓ | Sensitivity-n (mean) ↑ | Neighbourhood Fidelity ↓ | Surrogate R² ↑ |
|---|---|---|---|---|---|---|
| LIME | 382 [172–606] n=30 | 19 [-4–94.7] n=30 | **-65** [-114–-3.71] n=30 | 0.93 [0.88–0.961] n=30 | 1.45e+03 [460–3.13e+03] n=30 | n/a (IG only) |
| TreeSHAP | 120 [82.2–172] n=30 | **21.9** [-1.99–95] n=30 | -62.9 [-115–-7.29] n=30 | 0.966 [0.959–0.987] n=30 | n/a (LIME only: needs its local model g) | n/a (IG only) |
| KernelSHAP | **89.4** [53.1–135] n=30 | 19.8 [-2.07–94.8] n=30 | -64.1 [-116–-3.54] n=30 | 0.978 [0.953–0.989] n=30 | n/a (LIME only: needs its local model g) | n/a (IG only) |
| IG | 105 [72.7–201] n=30 | 42 [-1.79–112] n=30 | -85.3 [-132–-9.06] n=30 | **0.987** [0.969–0.991] n=30 | n/a (LIME only: needs its local model g) | 0.793 |


### Robustness

VSI: agreement of the top-p features between runs with different seeds (stochastic methods only).

| Method | Max-Sensitivity ↓ | VSI top-3 (%) ↑ | VSI top-5 (%) ↑ |
|---|---|---|---|
| LIME | 0.199 [0.034–0.642] n=30 | 100 [77–100] n=30 | 91.3 [86.1–100] n=30 |
| TreeSHAP | 0.142 [0.097–0.207] n=30 | n/a (deterministic) | n/a (deterministic) |
| KernelSHAP | **0.127** [0.097–0.257] n=30 | n/a (exact KernelSHAP (few features): deterministic) | n/a (exact KernelSHAP (few features): deterministic) |
| IG | 0.128 [0.099–0.141] n=30 | n/a (deterministic) | n/a (deterministic) |
| PFI | n/a (needs local attributions) | 100 | 100 |


### Complexity

Sparsity: higher = importance on fewer features (simpler, not necessarily more correct).

| Method | Sparsity (Gini) ↑ | Effective Complexity (ε=5%) ↓ |
|---|---|---|
| LIME | 0.57 [0.482–0.647] n=30 | 3 [2–3] n=30 |
| TreeSHAP | 0.581 [0.519–0.671] n=30 | **2** [2–3] n=30 |
| KernelSHAP | **0.594** [0.518–0.694] n=30 | 2.5 [2–3] n=30 |
| IG | 0.503 [0.436–0.561] n=30 | 5 [4–6] n=30 |
| PFI | 0.718 | n/a (needs local attributions) |


### Counterfactuals

| Method | Validity ↑ | Proximity (continuous) ↑ | Proximity (categorical) ↑ | CF Sparsity (# changed) ↓ | Justification ↑ |
|---|---|---|---|---|---|
| DiCE | 1 [1–1] n=30 | -0.42 [-0.493–-0.336] n=30 | n=0 (30 of 30 NaN: no categorical features) | 1.33 [1.33–1.33] n=30 | 1 [1–1] n=30 |


### Heterogeneity

Descriptive (no better direction): lower = the ICE curves agree, so the PDP represents them well. Median over the features; see the per-feature figure.

| Method | ICE heterogeneity R_L2 — | ICE heterogeneity share — |
|---|---|---|
| PDP/ICE | 65.7 [16.8–116] n=8 | 0.214 [0.107–0.484] n=8 |


### Cost

Seconds per explanation (per instance for local methods, per run for global ones).

| Method | Runtime (s) ↓ |
|---|---|
| LIME | 0.108 [0.084–0.121] n=30 |
| TreeSHAP | **0.007** [0.007–0.007] n=30 |
| KernelSHAP | 0.159 [0.155–0.165] n=30 |
| IG | 0.015 [0.013–0.017] n=30 |
| TreeSHAP global | 4.36 |
| KernelSHAP global | 122 |
| IG global | **0.25** |
| PFI | 17.2 |
| PDP/ICE | 4.74 |
| ALE | 0.676 |
| DiCE | 1.01 [0.744–1.13] n=30 |



Share of the top-3 features two methods have in common ↑. Diagnostic: there is no ground truth, it shows whether the methods agree, not which one is right.

### Local methods

| Method A | Method B | Feature Agreement ↑ |
|---|---|---|
| IG | KernelSHAP | 0.833 [0.667–1] n=30 |
| IG | LIME | 0.667 [0.667–1] n=30 |
| IG | TreeSHAP | 1 [0.667–1] n=30 |
| KernelSHAP | LIME | 1 [0.667–1] n=30 |
| KernelSHAP | TreeSHAP | 1 [1–1] n=30 |
| LIME | TreeSHAP | 1 [0.667–1] n=30 |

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
