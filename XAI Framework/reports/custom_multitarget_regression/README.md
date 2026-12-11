# Αξιολόγηση μεθόδων XAI: `custom_multitarget_regression`

Αναφορά που παράγεται αυτόματα από τα αποτελέσματα του Stage 2 (`outputs/eval_cases/custom_multitarget_regression/evaluation_results/`) με `python make_report.py`. Οι αριθμοί στο κείμενο υπολογίζονται από τα αποτελέσματα, δεν γράφονται με το χέρι.

## Πώς διαβάζεται

- **Πίνακες:** `διάμεσος [Q1–Q3] n`. Το IQR (Q1–Q3) είναι το μεσαίο 50% των instances, άρα δείχνει πόσο ποικίλλει η μετρική από instance σε instance. Global μέθοδοι: μία τιμή (n = 1).
- **↑ / ↓**: προς τα πού είναι καλύτερα. **—**: περιγραφική μετρική.
- **Bold**: η καλύτερη διάμεσος της στήλης (local με local, global με global).
- **n/a (λόγος)**: η μετρική δεν ορίζεται για τη μέθοδο. Υποσημειώσεις: γιατί κάποια instances δεν έχουν τιμή (n < 30).
- **Figures:** μικρά ημιδιάφανα σημεία = instances, μεγάλο σημείο με λευκό περίγραμμα ή μαύρη γραμμή = διάμεσος. Κάθε μέθοδος έχει το ίδιο χρώμα και σχήμα σε όλα τα figures.

## Target `y1`

### Περιορισμοί αυτού του demo

- **24 από τα 30 instances που αξιολογούνται είναι γραμμές εκπαίδευσης** (test = γραμμές 240–299). Σε αυτές το μοντέλο έχει σχεδόν μηδενικό σφάλμα, οπότε το local ground truth (perturbation) μετράει την ευαισθησία γύρω από απομνημονευμένα σημεία. Μελλοντική επέκταση: επιλογή μόνο από το test set.
- Το **IG εξηγεί ένα άλλο δίκτυο**, όχι το μοντέλο: οι μετρικές του αφορούν εκείνο το δίκτυο (βλ. C2).

### Ομάδα A · Ανταγωνίζονται (trade-offs)

#### A2 · DiCE: validity, proximity, sparsity, justification

![DiCE: validity, proximity, sparsity, justification](figures_y1/A2_dice.png)

**Τι δείχνει:** Validity vs proximity: όσο πιο κοντά στο x ψάχνει, τόσο πιο δύσκολα φτάνει τον στόχο. Proximity: μεγαλύτερο = καλύτερο (αρνητική απόσταση). Sparsity: μικρότερο = καλύτερο. Justification: αν τα counterfactuals στηρίζονται σε πραγματικά δεδομένα.

**Σε αυτό το demo:** Διάμεσοι: validity 1, proximity -0.57, sparsity 1.67 features, justification 1.

#### A3 · Infidelity vs Sparsity (Gini) / Effective Complexity

![Infidelity vs Sparsity (Gini) / Effective Complexity](figures_y1/A3_fidelity_vs_simplicity.png)

**Τι δείχνει:** Πιστότητα vs απλότητα: μια εξήγηση με λίγα features είναι εύκολη, αλλά μπορεί να μην είναι πιστή στο μοντέλο. Αν το μοντέλο εξαρτάται πράγματι από λίγα features, μια εξήγηση μπορεί να είναι και συμπαγής και πιστή.

**Σε αυτό το demo:** Infidelity (διάμεσος): LIME 132, TreeSHAP 39.40, KernelSHAP 64.79, IG 10.23. Sparsity (Gini): LIME 0.54, TreeSHAP 0.55, KernelSHAP 0.56, IG 0.53. Effective Complexity: LIME 2, TreeSHAP 2, KernelSHAP 2.50, IG 3.

### Ομάδα B · Συμπληρώνουν η μία την άλλη

#### B1 · Infidelity vs Max-Sensitivity

![Infidelity vs Max-Sensitivity](figures_y1/B1_infidelity_vs_max_sensitivity.png)

**Τι δείχνει:** Πιστότητα vs σταθερότητα: μόνο η σταθερότητα δεν αρκεί (μια σταθερή εξήγηση είναι τέλεια σταθερή αλλά άχρηστη). Οι Yeh et al. δείχνουν ότι τα δύο μπορούν να βελτιωθούν μαζί.

**Σε αυτό το demo:** Max-Sensitivity (διάμεσος): LIME 0.41, TreeSHAP 0.18, KernelSHAP 0.19, IG 0.12.

#### B2 · NMAE vs KRC

![NMAE vs KRC](figures_y1/B2_nmae_vs_krc.png)

**Τι δείχνει:** Σωστές τιμές (NMAE) vs σωστή σειρά των features (KRC).

**Σε αυτό το demo:** Local KRC (διάμεσος): LIME 0.60, TreeSHAP 0.40, KernelSHAP 0.50, IG 0.40. Global KRC: TreeSHAP global 1, KernelSHAP global 1, IG global 1, PFI 1, PDP/ICE 1, ALE 1.

#### B3 · VSI vs Max-Sensitivity

![VSI vs Max-Sensitivity](figures_y1/B3_vsi_vs_max_sensitivity.png)

**Τι δείχνει:** Σταθερότητα όταν ξανατρέχει η μέθοδος (VSI) vs σταθερότητα όταν αλλάζει λίγο το instance (Max-Sensitivity).

**Σε αυτό το demo:** VSI top-3 (%): LIME 100; Max-Sensitivity: LIME 0.41.

#### B4 · Local vs global KRC

![Local vs global KRC](figures_y1/B4_local_vs_global_krc.png)

**Τι δείχνει:** Η μέθοδος μπορεί να βρίσκει τα σημαντικά features συνολικά αλλά όχι ανά instance. Το local ground truth είναι διαταραχή γύρω από το x, το global είναι ablation με επανεκπαίδευση: η διαφορά μπορεί να οφείλεται και στο ότι μετράμε απέναντι σε διαφορετικό «σωστό».

**Σε αυτό το demo:** Local → global KRC: TreeSHAP 0.40 → 1, KernelSHAP 0.50 → 1, IG 0.40 → 1.

#### B5 · R_L2 vs heterogeneity share

![R_L2 vs heterogeneity share](figures_y1/B5_heterogeneity.png)

**Τι δείχνει:** Απόλυτη vs σχετική ετερογένεια: το R_L2 μεγαλώνει με το μέγεθος της επίδρασης του feature, το share όχι.

**Σε αυτό το demo:** Share: διάμεσος 0.134, μέσος 0.366. Ο μέσος είναι πολύ πάνω από τη διάμεσο: λίγα features έχουν μεγάλο share. Features με share > 0.5 (σε παρένθεση το μέγεθος της επίδρασής τους, RMS των καμπυλών ως % του μεγαλύτερου): f2 0.96 (3%), f4 0.65 (8%). Τα f2, f4 έχουν επίδραση < 10% του μεγαλύτερου: οι καμπύλες τους είναι σχεδόν επίπεδες και το share (λόγος) μεγαλώνει από μικρές αποκλίσεις, οπότε δεν δείχνει σημαντική αλληλεπίδραση.

#### B6 · Infidelity, Feature Deletion, Sensitivity-n, NF

![Infidelity, Feature Deletion, Sensitivity-n, NF](figures_y1/B6_fidelity_four_views.png)

**Τι δείχνει:** Τέσσερις όψεις της πιστότητας: ποσοτική ακρίβεια των τιμών (Infidelity), σωστή σειρά των features (Feature Deletion), συσχέτιση αθροίσματος attributions με την πτώση της πρόβλεψης (Sensitivity-n), και για το LIME πόσο καλά μιμείται το τοπικό γραμμικό μοντέλο το πραγματικό (NF). Αν διαφωνούν, η μέθοδος είναι πιστή με έναν τρόπο αλλά όχι με άλλον.

**Σε αυτό το demo:** Sensitivity-n (μέσος πάνω στο n, διάμεσος): LIME 0.96, TreeSHAP 0.98, KernelSHAP 0.97, IG 1.00. AOPCR +: LIME 38.61, TreeSHAP 39.38, KernelSHAP 36.48, IG 44.06. NF του LIME: 481.

### Ομάδα Γ · Η μία εξηγεί την άλλη

#### C1 · Heterogeneity share vs Feature Agreement

![Heterogeneity share vs Feature Agreement](figures_y1/C1_heterogeneity_vs_agreement.png)

**Τι δείχνει:** Χαμηλό share = λίγες αλληλεπιδράσεις, άρα οι μέθοδοι αναμένεται να συμφωνούν. Υψηλό share = η διαφωνία είναι αναμενόμενη, όχι λάθος μιας μεθόδου. Άλλες αιτίες διαφωνίας: διαφορετικό background ή baseline, συσχετισμένα features, και στο IG ένα άλλο μοντέλο.

**Σε αυτό το demo:** Διάμεσος ICE share 0.134. Feature Agreement των local μεθόδων: 1.

#### C2 · Surrogate fidelity vs οι μετρικές του IG

![Surrogate fidelity vs οι μετρικές του IG](figures_y1/C2_surrogate_fidelity.png)

**Τι δείχνει:** Αν το δίκτυο που εξηγεί το IG δεν μιμείται καλά το μοντέλο, οι μετρικές του IG αφορούν άλλο μοντέλο.

**Σε αυτό το demo:** Το δίκτυο του IG εξηγεί R² = 0.97 των προβλέψεων του μοντέλου, αλλά το local KRC του IG είναι 0.40 (LIME 0.60, TreeSHAP 0.40): ίδιες απαντήσεις δεν σημαίνει ίδιοι λόγοι.

#### C3 · Runtime vs ποιότητα

![Runtime vs ποιότητα](figures_y1/C3_runtime_vs_quality.png)

**Τι δείχνει:** Το κόστος για κάθε επίπεδο ποιότητας. Local και global δεν συγκρίνονται άμεσα: διαφορετικό ground truth, και χρόνος ανά instance έναντι χρόνου ανά run.

**Σε αυτό το demo:** Ποιότητα: KRC. local (s ανά instance): ταχύτερη TreeSHAP (0.002 s), πιο αργή LIME (0.069 s); global (s ανά run): ταχύτερη IG global (0.132 s), πιο αργή KernelSHAP global (15.009 s).

### Figures που δεν παράγονται εδώ

- Anchors: precision, coverage, μήκος κανόνα: τα Anchors τρέχουν μόνο σε classification

## Target `y2`

### Περιορισμοί αυτού του demo

- **24 από τα 30 instances που αξιολογούνται είναι γραμμές εκπαίδευσης** (test = γραμμές 240–299). Σε αυτές το μοντέλο έχει σχεδόν μηδενικό σφάλμα, οπότε το local ground truth (perturbation) μετράει την ευαισθησία γύρω από απομνημονευμένα σημεία. Μελλοντική επέκταση: επιλογή μόνο από το test set.
- Το **IG εξηγεί ένα άλλο δίκτυο**, όχι το μοντέλο: οι μετρικές του αφορούν εκείνο το δίκτυο (βλ. C2).

### Ομάδα A · Ανταγωνίζονται (trade-offs)

#### A2 · DiCE: validity, proximity, sparsity, justification

![DiCE: validity, proximity, sparsity, justification](figures_y2/A2_dice.png)

**Τι δείχνει:** Validity vs proximity: όσο πιο κοντά στο x ψάχνει, τόσο πιο δύσκολα φτάνει τον στόχο. Proximity: μεγαλύτερο = καλύτερο (αρνητική απόσταση). Sparsity: μικρότερο = καλύτερο. Justification: αν τα counterfactuals στηρίζονται σε πραγματικά δεδομένα.

**Σε αυτό το demo:** Διάμεσοι: validity 1, proximity -0.40, sparsity 1.33 features, justification 1.

#### A3 · Infidelity vs Sparsity (Gini) / Effective Complexity

![Infidelity vs Sparsity (Gini) / Effective Complexity](figures_y2/A3_fidelity_vs_simplicity.png)

**Τι δείχνει:** Πιστότητα vs απλότητα: μια εξήγηση με λίγα features είναι εύκολη, αλλά μπορεί να μην είναι πιστή στο μοντέλο. Αν το μοντέλο εξαρτάται πράγματι από λίγα features, μια εξήγηση μπορεί να είναι και συμπαγής και πιστή.

**Σε αυτό το demo:** Infidelity (διάμεσος): LIME 147, TreeSHAP 65.22, KernelSHAP 65.17, IG 33.43. Sparsity (Gini): LIME 0.51, TreeSHAP 0.56, KernelSHAP 0.56, IG 0.51. Effective Complexity: LIME 3, TreeSHAP 3, KernelSHAP 3, IG 3.

### Ομάδα B · Συμπληρώνουν η μία την άλλη

#### B1 · Infidelity vs Max-Sensitivity

![Infidelity vs Max-Sensitivity](figures_y2/B1_infidelity_vs_max_sensitivity.png)

**Τι δείχνει:** Πιστότητα vs σταθερότητα: μόνο η σταθερότητα δεν αρκεί (μια σταθερή εξήγηση είναι τέλεια σταθερή αλλά άχρηστη). Οι Yeh et al. δείχνουν ότι τα δύο μπορούν να βελτιωθούν μαζί.

**Σε αυτό το demo:** Max-Sensitivity (διάμεσος): LIME 0.38, TreeSHAP 0.19, KernelSHAP 0.21, IG 0.14.

#### B2 · NMAE vs KRC

![NMAE vs KRC](figures_y2/B2_nmae_vs_krc.png)

**Τι δείχνει:** Σωστές τιμές (NMAE) vs σωστή σειρά των features (KRC).

**Σε αυτό το demo:** Local KRC (διάμεσος): LIME 0.60, TreeSHAP 0.40, KernelSHAP 0.60, IG 0.40. Global KRC: TreeSHAP global 1, KernelSHAP global 1, IG global 1, PFI 1, PDP/ICE 0.80, ALE 0.80.

#### B3 · VSI vs Max-Sensitivity

![VSI vs Max-Sensitivity](figures_y2/B3_vsi_vs_max_sensitivity.png)

**Τι δείχνει:** Σταθερότητα όταν ξανατρέχει η μέθοδος (VSI) vs σταθερότητα όταν αλλάζει λίγο το instance (Max-Sensitivity).

**Σε αυτό το demo:** VSI top-3 (%): LIME 100; Max-Sensitivity: LIME 0.38.

#### B4 · Local vs global KRC

![Local vs global KRC](figures_y2/B4_local_vs_global_krc.png)

**Τι δείχνει:** Η μέθοδος μπορεί να βρίσκει τα σημαντικά features συνολικά αλλά όχι ανά instance. Το local ground truth είναι διαταραχή γύρω από το x, το global είναι ablation με επανεκπαίδευση: η διαφορά μπορεί να οφείλεται και στο ότι μετράμε απέναντι σε διαφορετικό «σωστό».

**Σε αυτό το demo:** Local → global KRC: TreeSHAP 0.40 → 1, KernelSHAP 0.60 → 1, IG 0.40 → 1.

#### B5 · R_L2 vs heterogeneity share

![R_L2 vs heterogeneity share](figures_y2/B5_heterogeneity.png)

**Τι δείχνει:** Απόλυτη vs σχετική ετερογένεια: το R_L2 μεγαλώνει με το μέγεθος της επίδρασης του feature, το share όχι.

**Σε αυτό το demo:** Share: διάμεσος 0.097, μέσος 0.377. Ο μέσος είναι πολύ πάνω από τη διάμεσο: λίγα features έχουν μεγάλο share. Features με share > 0.5 (σε παρένθεση το μέγεθος της επίδρασής τους, RMS των καμπυλών ως % του μεγαλύτερου): f2 0.90 (4%), f4 0.83 (8%). Τα f2, f4 έχουν επίδραση < 10% του μεγαλύτερου: οι καμπύλες τους είναι σχεδόν επίπεδες και το share (λόγος) μεγαλώνει από μικρές αποκλίσεις, οπότε δεν δείχνει σημαντική αλληλεπίδραση.

#### B6 · Infidelity, Feature Deletion, Sensitivity-n, NF

![Infidelity, Feature Deletion, Sensitivity-n, NF](figures_y2/B6_fidelity_four_views.png)

**Τι δείχνει:** Τέσσερις όψεις της πιστότητας: ποσοτική ακρίβεια των τιμών (Infidelity), σωστή σειρά των features (Feature Deletion), συσχέτιση αθροίσματος attributions με την πτώση της πρόβλεψης (Sensitivity-n), και για το LIME πόσο καλά μιμείται το τοπικό γραμμικό μοντέλο το πραγματικό (NF). Αν διαφωνούν, η μέθοδος είναι πιστή με έναν τρόπο αλλά όχι με άλλον.

**Σε αυτό το demo:** Sensitivity-n (μέσος πάνω στο n, διάμεσος): LIME 0.96, TreeSHAP 0.98, KernelSHAP 0.97, IG 0.99. AOPCR +: LIME 38.98, TreeSHAP 44.02, KernelSHAP 44.50, IG 52.97. NF του LIME: 1520.

### Ομάδα Γ · Η μία εξηγεί την άλλη

#### C1 · Heterogeneity share vs Feature Agreement

![Heterogeneity share vs Feature Agreement](figures_y2/C1_heterogeneity_vs_agreement.png)

**Τι δείχνει:** Χαμηλό share = λίγες αλληλεπιδράσεις, άρα οι μέθοδοι αναμένεται να συμφωνούν. Υψηλό share = η διαφωνία είναι αναμενόμενη, όχι λάθος μιας μεθόδου. Άλλες αιτίες διαφωνίας: διαφορετικό background ή baseline, συσχετισμένα features, και στο IG ένα άλλο μοντέλο.

**Σε αυτό το demo:** Διάμεσος ICE share 0.097. Feature Agreement των local μεθόδων: 1.

#### C2 · Surrogate fidelity vs οι μετρικές του IG

![Surrogate fidelity vs οι μετρικές του IG](figures_y2/C2_surrogate_fidelity.png)

**Τι δείχνει:** Αν το δίκτυο που εξηγεί το IG δεν μιμείται καλά το μοντέλο, οι μετρικές του IG αφορούν άλλο μοντέλο.

**Σε αυτό το demo:** Το δίκτυο του IG εξηγεί R² = 0.97 των προβλέψεων του μοντέλου, αλλά το local KRC του IG είναι 0.40 (LIME 0.60, TreeSHAP 0.40): ίδιες απαντήσεις δεν σημαίνει ίδιοι λόγοι.

#### C3 · Runtime vs ποιότητα

![Runtime vs ποιότητα](figures_y2/C3_runtime_vs_quality.png)

**Τι δείχνει:** Το κόστος για κάθε επίπεδο ποιότητας. Local και global δεν συγκρίνονται άμεσα: διαφορετικό ground truth, και χρόνος ανά instance έναντι χρόνου ανά run.

**Σε αυτό το demo:** Ποιότητα: KRC. local (s ανά instance): ταχύτερη TreeSHAP (0.002 s), πιο αργή LIME (0.075 s); global (s ανά run): ταχύτερη IG global (0.129 s), πιο αργή KernelSHAP global (9.576 s).

### Figures που δεν παράγονται εδώ

- Anchors: precision, coverage, μήκος κανόνα: τα Anchors τρέχουν μόνο σε classification

## Target `y3`

### Περιορισμοί αυτού του demo

- **24 από τα 30 instances που αξιολογούνται είναι γραμμές εκπαίδευσης** (test = γραμμές 240–299). Σε αυτές το μοντέλο έχει σχεδόν μηδενικό σφάλμα, οπότε το local ground truth (perturbation) μετράει την ευαισθησία γύρω από απομνημονευμένα σημεία. Μελλοντική επέκταση: επιλογή μόνο από το test set.
- Το **IG εξηγεί ένα άλλο δίκτυο**, όχι το μοντέλο: οι μετρικές του αφορούν εκείνο το δίκτυο (βλ. C2).

### Ομάδα A · Ανταγωνίζονται (trade-offs)

#### A2 · DiCE: validity, proximity, sparsity, justification

![DiCE: validity, proximity, sparsity, justification](figures_y3/A2_dice.png)

**Τι δείχνει:** Validity vs proximity: όσο πιο κοντά στο x ψάχνει, τόσο πιο δύσκολα φτάνει τον στόχο. Proximity: μεγαλύτερο = καλύτερο (αρνητική απόσταση). Sparsity: μικρότερο = καλύτερο. Justification: αν τα counterfactuals στηρίζονται σε πραγματικά δεδομένα.

**Σε αυτό το demo:** Διάμεσοι: validity 1, proximity -0.48, sparsity 1.33 features, justification 1.

#### A3 · Infidelity vs Sparsity (Gini) / Effective Complexity

![Infidelity vs Sparsity (Gini) / Effective Complexity](figures_y3/A3_fidelity_vs_simplicity.png)

**Τι δείχνει:** Πιστότητα vs απλότητα: μια εξήγηση με λίγα features είναι εύκολη, αλλά μπορεί να μην είναι πιστή στο μοντέλο. Αν το μοντέλο εξαρτάται πράγματι από λίγα features, μια εξήγηση μπορεί να είναι και συμπαγής και πιστή.

**Σε αυτό το demo:** Infidelity (διάμεσος): LIME 115, TreeSHAP 77.80, KernelSHAP 59.11, IG 12.82. Sparsity (Gini): LIME 0.45, TreeSHAP 0.51, KernelSHAP 0.50, IG 0.48. Effective Complexity: LIME 3, TreeSHAP 3, KernelSHAP 3, IG 3.

### Ομάδα B · Συμπληρώνουν η μία την άλλη

#### B1 · Infidelity vs Max-Sensitivity

![Infidelity vs Max-Sensitivity](figures_y3/B1_infidelity_vs_max_sensitivity.png)

**Τι δείχνει:** Πιστότητα vs σταθερότητα: μόνο η σταθερότητα δεν αρκεί (μια σταθερή εξήγηση είναι τέλεια σταθερή αλλά άχρηστη). Οι Yeh et al. δείχνουν ότι τα δύο μπορούν να βελτιωθούν μαζί.

**Σε αυτό το demo:** Max-Sensitivity (διάμεσος): LIME 0.29, TreeSHAP 0.20, KernelSHAP 0.21, IG 0.15.

#### B2 · NMAE vs KRC

![NMAE vs KRC](figures_y3/B2_nmae_vs_krc.png)

**Τι δείχνει:** Σωστές τιμές (NMAE) vs σωστή σειρά των features (KRC).

**Σε αυτό το demo:** Local KRC (διάμεσος): LIME 0.40, TreeSHAP 0.40, KernelSHAP 0.40, IG 0.20. Global KRC: TreeSHAP global 1, KernelSHAP global 1, IG global 1, PFI 1, PDP/ICE 1, ALE 0.80.

#### B3 · VSI vs Max-Sensitivity

![VSI vs Max-Sensitivity](figures_y3/B3_vsi_vs_max_sensitivity.png)

**Τι δείχνει:** Σταθερότητα όταν ξανατρέχει η μέθοδος (VSI) vs σταθερότητα όταν αλλάζει λίγο το instance (Max-Sensitivity).

**Σε αυτό το demo:** VSI top-3 (%): LIME 100; Max-Sensitivity: LIME 0.29.

#### B4 · Local vs global KRC

![Local vs global KRC](figures_y3/B4_local_vs_global_krc.png)

**Τι δείχνει:** Η μέθοδος μπορεί να βρίσκει τα σημαντικά features συνολικά αλλά όχι ανά instance. Το local ground truth είναι διαταραχή γύρω από το x, το global είναι ablation με επανεκπαίδευση: η διαφορά μπορεί να οφείλεται και στο ότι μετράμε απέναντι σε διαφορετικό «σωστό».

**Σε αυτό το demo:** Local → global KRC: TreeSHAP 0.40 → 1, KernelSHAP 0.40 → 1, IG 0.20 → 1.

#### B5 · R_L2 vs heterogeneity share

![R_L2 vs heterogeneity share](figures_y3/B5_heterogeneity.png)

**Τι δείχνει:** Απόλυτη vs σχετική ετερογένεια: το R_L2 μεγαλώνει με το μέγεθος της επίδρασης του feature, το share όχι.

**Σε αυτό το demo:** Share: διάμεσος 0.179, μέσος 0.296. Features με share > 0.5 (σε παρένθεση το μέγεθος της επίδρασής τους, RMS των καμπυλών ως % του μεγαλύτερου): f2 0.83 (4%). Τα f2 έχουν επίδραση < 10% του μεγαλύτερου: οι καμπύλες τους είναι σχεδόν επίπεδες και το share (λόγος) μεγαλώνει από μικρές αποκλίσεις, οπότε δεν δείχνει σημαντική αλληλεπίδραση.

#### B6 · Infidelity, Feature Deletion, Sensitivity-n, NF

![Infidelity, Feature Deletion, Sensitivity-n, NF](figures_y3/B6_fidelity_four_views.png)

**Τι δείχνει:** Τέσσερις όψεις της πιστότητας: ποσοτική ακρίβεια των τιμών (Infidelity), σωστή σειρά των features (Feature Deletion), συσχέτιση αθροίσματος attributions με την πτώση της πρόβλεψης (Sensitivity-n), και για το LIME πόσο καλά μιμείται το τοπικό γραμμικό μοντέλο το πραγματικό (NF). Αν διαφωνούν, η μέθοδος είναι πιστή με έναν τρόπο αλλά όχι με άλλον.

**Σε αυτό το demo:** Sensitivity-n (μέσος πάνω στο n, διάμεσος): LIME 0.96, TreeSHAP 0.98, KernelSHAP 0.97, IG 1.00. AOPCR +: LIME 34.80, TreeSHAP 35.17, KernelSHAP 35.04, IG 46.90. NF του LIME: 873.

### Ομάδα Γ · Η μία εξηγεί την άλλη

#### C1 · Heterogeneity share vs Feature Agreement

![Heterogeneity share vs Feature Agreement](figures_y3/C1_heterogeneity_vs_agreement.png)

**Τι δείχνει:** Χαμηλό share = λίγες αλληλεπιδράσεις, άρα οι μέθοδοι αναμένεται να συμφωνούν. Υψηλό share = η διαφωνία είναι αναμενόμενη, όχι λάθος μιας μεθόδου. Άλλες αιτίες διαφωνίας: διαφορετικό background ή baseline, συσχετισμένα features, και στο IG ένα άλλο μοντέλο.

**Σε αυτό το demo:** Διάμεσος ICE share 0.179. Feature Agreement των local μεθόδων: 1.

#### C2 · Surrogate fidelity vs οι μετρικές του IG

![Surrogate fidelity vs οι μετρικές του IG](figures_y3/C2_surrogate_fidelity.png)

**Τι δείχνει:** Αν το δίκτυο που εξηγεί το IG δεν μιμείται καλά το μοντέλο, οι μετρικές του IG αφορούν άλλο μοντέλο.

**Σε αυτό το demo:** Το δίκτυο του IG εξηγεί R² = 0.94 των προβλέψεων του μοντέλου, αλλά το local KRC του IG είναι 0.20 (LIME 0.40, TreeSHAP 0.40): ίδιες απαντήσεις δεν σημαίνει ίδιοι λόγοι.

#### C3 · Runtime vs ποιότητα

![Runtime vs ποιότητα](figures_y3/C3_runtime_vs_quality.png)

**Τι δείχνει:** Το κόστος για κάθε επίπεδο ποιότητας. Local και global δεν συγκρίνονται άμεσα: διαφορετικό ground truth, και χρόνος ανά instance έναντι χρόνου ανά run.

**Σε αυτό το demo:** Ποιότητα: KRC. local (s ανά instance): ταχύτερη TreeSHAP (0.002 s), πιο αργή LIME (0.069 s); global (s ανά run): ταχύτερη ALE (0.120 s), πιο αργή KernelSHAP global (9.655 s).

### Figures που δεν παράγονται εδώ

- Anchors: precision, coverage, μήκος κανόνα: τα Anchors τρέχουν μόνο σε classification

## Πίνακες

Ίδιοι αριθμοί σε CSV για έλεγχο: [tables/overview.csv](tables/overview.csv), [tables/feature_agreement.csv](tables/feature_agreement.csv); τιμές ανά instance: `outputs/eval_cases/custom_multitarget_regression/evaluation_results/metrics_per_instance.csv`.


Cells: **median [Q1–Q3] n** over the explained instances (local methods) or a single value (global methods, n = 1). IQR = Q1–Q3, the middle 50% of the instances. ↑ higher is better, ↓ lower is better, — descriptive. n/a: the metric is not defined for that method (reason in brackets). **Bold**: best median of the column, local methods compared with local and global with global; IG is not ranked in Infidelity, AOPCR and Neighbourhood Fidelity (measured on its own network).

### Target `y1`

#### Ground truth

Local methods: per instance against the perturbation truth; global methods (and PDP / ALE slopes): once against the ablation truth (retraining). The two truths differ, so local and global values are not directly comparable.

| Method | NMAE ↓ | KRC ↑ |
|---|---|---|
| LIME | **0.155** [0.099–0.217] n=30 | **0.6** [0.4–0.8] n=30 |
| TreeSHAP | 0.167 [0.104–0.231] n=30 | 0.4 [0.25–0.775] n=30 |
| KernelSHAP | 0.157 [0.096–0.235] n=30 | 0.5 [0.2–0.775] n=30 |
| IG | 0.169 [0.104–0.245] n=30 | 0.4 [0.2–0.6] n=30 |
| TreeSHAP global | 0.053 | **1** |
| KernelSHAP global | 0.05 | **1** |
| IG global | 0.058 | **1** |
| PFI | **0.043** | **1** |
| PDP/ICE | 0.046 | **1** |
| ALE | 0.083 | **1** |


#### Fidelity

AOPCR −: lower (more negative) is better. Infidelity, AOPCR and Neighbourhood Fidelity are in units of the explained output: IG is measured on the network it explained (in classification its logit, the other methods the probability), so its values are not on the same scale as the others'. Sensitivity-n is a correlation (scale-free). Surrogate R² / agreement: how closely the network IG explained follows the user's model (not a property of IG itself).

| Method | Infidelity ↓ | AOPCR + ↑ | AOPCR − ↓ | Sensitivity-n (mean) ↑ | Neighbourhood Fidelity ↓ | Surrogate R² ↑ |
|---|---|---|---|---|---|---|
| LIME | 132 [54.1–318] n=30 | 38.6 [-0.658–77.7] n=30 | **-20.6** [-59.8–23.8] n=30 | 0.959 [0.936–0.985] n=30 | 481 [231–1.66e+03] n=30 | n/a (IG only) |
| TreeSHAP | **39.4** [28.2–69.7] n=30 | **39.4** [-1.63–77.7] n=30 | -20.4 [-59.8–20] n=30 | 0.981 [0.956–0.99] n=30 | n/a (LIME only: needs its local model g) | n/a (IG only) |
| KernelSHAP | 64.8 [39.5–87.1] n=30 | 36.5 [-0.582–77.7] n=30 | **-20.6** [-59.8–20.6] n=30 | 0.969 [0.932–0.99] n=30 | n/a (LIME only: needs its local model g) | n/a (IG only) |
| IG | 10.2 [4.21–36] n=30 | 44.1 [3.95–80] n=30 | -17.1 [-59.6–14.2] n=30 | **0.997** [0.995–0.999] n=30 | n/a (LIME only: needs its local model g) | 0.97 |


#### Robustness

VSI: agreement of the top-p features between runs with different seeds (stochastic methods only).

| Method | Max-Sensitivity ↓ | VSI top-3 (%) ↑ | VSI top-5 (%) ↑ |
|---|---|---|---|
| LIME | 0.409 [0.012–0.716] n=30 | 100 [100–100] n=30 | n=0 (30 of 30 NaN: p ≥ number of features) |
| TreeSHAP | 0.177 [0.115–0.364] n=30 | n/a (deterministic) | n/a (deterministic) |
| KernelSHAP | 0.185 [0.114–0.319] n=30 | n/a (exact KernelSHAP (few features): deterministic) | n/a (exact KernelSHAP (few features): deterministic) |
| IG | **0.121** [0.084–0.162] n=30 | n/a (deterministic) | n/a (deterministic) |
| PFI | n/a (needs local attributions) | 100 | n=0 (1 of 1 NaN: p ≥ number of features) |


#### Complexity

Sparsity: higher = importance on fewer features (simpler, not necessarily more correct).

| Method | Sparsity (Gini) ↑ | Effective Complexity (ε=5%) ↓ |
|---|---|---|
| LIME | 0.536 [0.461–0.586] n=30 | **2** [2–3] n=30 |
| TreeSHAP | 0.552 [0.488–0.623] n=30 | **2** [2–3] n=30 |
| KernelSHAP | **0.555** [0.496–0.601] n=30 | 2.5 [2–3] n=30 |
| IG | 0.533 [0.475–0.578] n=30 | 3 [2–3] n=30 |
| PFI | 0.623 | n/a (needs local attributions) |


#### Counterfactuals

| Method | Validity ↑ | Proximity (continuous) ↑ | Proximity (categorical) ↑ | CF Sparsity (# changed) ↓ | Justification ↑ |
|---|---|---|---|---|---|
| DiCE | 1 [1–1] n=30 | -0.571 [-0.773–-0.362] n=30 | n=0 (30 of 30 NaN: no categorical features) | 1.67 [1.33–1.67] n=30 | 1 [1–1] n=30 |


#### Heterogeneity

Descriptive (no better direction): lower = the ICE curves agree, so the PDP represents them well. Median over the features; see the per-feature figure.

| Method | ICE heterogeneity R_L2 — | ICE heterogeneity share — |
|---|---|---|
| PDP/ICE | 83.9 [20–95.4] n=5 | 0.134 [0.063–0.651] n=5 |


#### Cost

Seconds per explanation (per instance for local methods, per run for global ones).

| Method | Runtime (s) ↓ |
|---|---|
| LIME | 0.069 [0.069–0.072] n=30 |
| TreeSHAP | **0.002** [0.002–0.002] n=30 |
| KernelSHAP | 0.031 [0.031–0.031] n=30 |
| IG | 0.013 [0.011–0.015] n=30 |
| TreeSHAP global | 0.464 |
| KernelSHAP global | 15 |
| IG global | **0.132** |
| PFI | 14.6 |
| PDP/ICE | 0.96 |
| ALE | 0.135 |
| DiCE | 0.28 [0.268–0.31] n=30 |


### Target `y2`

#### Ground truth

Local methods: per instance against the perturbation truth; global methods (and PDP / ALE slopes): once against the ablation truth (retraining). The two truths differ, so local and global values are not directly comparable.

| Method | NMAE ↓ | KRC ↑ |
|---|---|---|
| LIME | **0.173** [0.118–0.214] n=30 | **0.6** [0.4–0.6] n=30 |
| TreeSHAP | 0.193 [0.112–0.236] n=30 | 0.4 [0.2–0.6] n=30 |
| KernelSHAP | 0.186 [0.112–0.244] n=30 | **0.6** [0.4–0.6] n=30 |
| IG | 0.192 [0.104–0.243] n=30 | 0.4 [0.2–0.6] n=30 |
| TreeSHAP global | 0.063 | **1** |
| KernelSHAP global | 0.061 | **1** |
| IG global | 0.07 | **1** |
| PFI | **0.048** | **1** |
| PDP/ICE | 0.069 | 0.8 |
| ALE | 0.097 | 0.8 |


#### Fidelity

AOPCR −: lower (more negative) is better. Infidelity, AOPCR and Neighbourhood Fidelity are in units of the explained output: IG is measured on the network it explained (in classification its logit, the other methods the probability), so its values are not on the same scale as the others'. Sensitivity-n is a correlation (scale-free). Surrogate R² / agreement: how closely the network IG explained follows the user's model (not a property of IG itself).

| Method | Infidelity ↓ | AOPCR + ↑ | AOPCR − ↓ | Sensitivity-n (mean) ↑ | Neighbourhood Fidelity ↓ | Surrogate R² ↑ |
|---|---|---|---|---|---|---|
| LIME | 147 [77.2–291] n=30 | 39 [5.72–76.4] n=30 | -30.5 [-60.5–19.7] n=30 | 0.958 [0.902–0.987] n=30 | 1.52e+03 [470–2.21e+03] n=30 | n/a (IG only) |
| TreeSHAP | **65.2** [35.4–94.4] n=30 | 44 [8.68–76.8] n=30 | **-30.7** [-59.9–17.3] n=30 | 0.983 [0.971–0.99] n=30 | n/a (LIME only: needs its local model g) | n/a (IG only) |
| KernelSHAP | **65.2** [50.7–103] n=30 | **44.5** [8.48–76.8] n=30 | -30.5 [-60.3–17.9] n=30 | 0.972 [0.941–0.984] n=30 | n/a (LIME only: needs its local model g) | n/a (IG only) |
| IG | 33.4 [4.29–63.6] n=30 | 53 [5.65–84.7] n=30 | -27.3 [-62.2–19.7] n=30 | **0.995** [0.989–0.998] n=30 | n/a (LIME only: needs its local model g) | 0.974 |


#### Robustness

VSI: agreement of the top-p features between runs with different seeds (stochastic methods only).

| Method | Max-Sensitivity ↓ | VSI top-3 (%) ↑ | VSI top-5 (%) ↑ |
|---|---|---|---|
| LIME | 0.383 [0.006–1.15] n=30 | 100 [100–100] n=30 | n=0 (30 of 30 NaN: p ≥ number of features) |
| TreeSHAP | 0.186 [0.129–0.421] n=30 | n/a (deterministic) | n/a (deterministic) |
| KernelSHAP | 0.207 [0.117–0.362] n=30 | n/a (exact KernelSHAP (few features): deterministic) | n/a (exact KernelSHAP (few features): deterministic) |
| IG | **0.142** [0.094–0.184] n=30 | n/a (deterministic) | n/a (deterministic) |
| PFI | n/a (needs local attributions) | 100 | n=0 (1 of 1 NaN: p ≥ number of features) |


#### Complexity

Sparsity: higher = importance on fewer features (simpler, not necessarily more correct).

| Method | Sparsity (Gini) ↑ | Effective Complexity (ε=5%) ↓ |
|---|---|---|
| LIME | 0.508 [0.458–0.563] n=30 | **3** [2.25–3] n=30 |
| TreeSHAP | **0.561** [0.499–0.612] n=30 | **3** [2–3] n=30 |
| KernelSHAP | 0.556 [0.482–0.596] n=30 | **3** [2–3] n=30 |
| IG | 0.513 [0.483–0.57] n=30 | **3** [3–3] n=30 |
| PFI | 0.526 | n/a (needs local attributions) |


#### Counterfactuals

| Method | Validity ↑ | Proximity (continuous) ↑ | Proximity (categorical) ↑ | CF Sparsity (# changed) ↓ | Justification ↑ |
|---|---|---|---|---|---|
| DiCE | 1 [1–1] n=30 | -0.398 [-0.616–-0.309] n=30 | n=0 (30 of 30 NaN: no categorical features) | 1.33 [1.33–1.67] n=30 | 1 [1–1] n=30 |


#### Heterogeneity

Descriptive (no better direction): lower = the ICE curves agree, so the PDP represents them well. Median over the features; see the per-feature figure.

| Method | ICE heterogeneity R_L2 — | ICE heterogeneity share — |
|---|---|---|
| PDP/ICE | 107 [25.9–140] n=5 | 0.097 [0.04–0.826] n=5 |


#### Cost

Seconds per explanation (per instance for local methods, per run for global ones).

| Method | Runtime (s) ↓ |
|---|---|
| LIME | 0.075 [0.073–0.078] n=30 |
| TreeSHAP | **0.002** [0.002–0.002] n=30 |
| KernelSHAP | 0.031 [0.031–0.032] n=30 |
| IG | 0.012 [0.011–0.015] n=30 |
| TreeSHAP global | 0.457 |
| KernelSHAP global | 9.58 |
| IG global | **0.129** |
| PFI | 1.84 |
| PDP/ICE | 0.881 |
| ALE | 0.14 |
| DiCE | 0.261 [0.255–0.312] n=30 |


### Target `y3`

#### Ground truth

Local methods: per instance against the perturbation truth; global methods (and PDP / ALE slopes): once against the ablation truth (retraining). The two truths differ, so local and global values are not directly comparable.

| Method | NMAE ↓ | KRC ↑ |
|---|---|---|
| LIME | **0.159** [0.099–0.226] n=30 | **0.4** [0.2–0.6] n=30 |
| TreeSHAP | 0.176 [0.109–0.242] n=30 | **0.4** [0–0.6] n=30 |
| KernelSHAP | 0.172 [0.115–0.226] n=30 | **0.4** [0–0.6] n=30 |
| IG | 0.181 [0.125–0.239] n=30 | 0.2 [0–0.55] n=30 |
| TreeSHAP global | 0.048 | **1** |
| KernelSHAP global | 0.048 | **1** |
| IG global | 0.08 | **1** |
| PFI | **0.03** | **1** |
| PDP/ICE | 0.033 | **1** |
| ALE | 0.078 | 0.8 |


#### Fidelity

AOPCR −: lower (more negative) is better. Infidelity, AOPCR and Neighbourhood Fidelity are in units of the explained output: IG is measured on the network it explained (in classification its logit, the other methods the probability), so its values are not on the same scale as the others'. Sensitivity-n is a correlation (scale-free). Surrogate R² / agreement: how closely the network IG explained follows the user's model (not a property of IG itself).

| Method | Infidelity ↓ | AOPCR + ↑ | AOPCR − ↓ | Sensitivity-n (mean) ↑ | Neighbourhood Fidelity ↓ | Surrogate R² ↑ |
|---|---|---|---|---|---|---|
| LIME | 115 [64.3–266] n=30 | 34.8 [2.62–81.6] n=30 | -13.6 [-54–26.1] n=30 | 0.956 [0.876–0.979] n=30 | 873 [410–1.37e+03] n=30 | n/a (IG only) |
| TreeSHAP | 77.8 [40.9–114] n=30 | **35.2** [3.94–81.4] n=30 | **-21.3** [-60.9–26.6] n=30 | 0.979 [0.952–0.988] n=30 | n/a (LIME only: needs its local model g) | n/a (IG only) |
| KernelSHAP | **59.1** [44.6–100] n=30 | 35 [0.312–81.4] n=30 | -18.9 [-59.1–26.1] n=30 | 0.968 [0.951–0.988] n=30 | n/a (LIME only: needs its local model g) | n/a (IG only) |
| IG | 12.8 [5.38–36.8] n=30 | 46.9 [9.37–79.8] n=30 | -20.5 [-55.4–18.6] n=30 | **0.997** [0.992–0.998] n=30 | n/a (LIME only: needs its local model g) | 0.938 |


#### Robustness

VSI: agreement of the top-p features between runs with different seeds (stochastic methods only).

| Method | Max-Sensitivity ↓ | VSI top-3 (%) ↑ | VSI top-5 (%) ↑ |
|---|---|---|---|
| LIME | 0.294 [0.012–1.01] n=30 | 100 [100–100] n=30 | n=0 (30 of 30 NaN: p ≥ number of features) |
| TreeSHAP | 0.202 [0.128–0.281] n=30 | n/a (deterministic) | n/a (deterministic) |
| KernelSHAP | 0.21 [0.126–0.281] n=30 | n/a (exact KernelSHAP (few features): deterministic) | n/a (exact KernelSHAP (few features): deterministic) |
| IG | **0.149** [0.101–0.181] n=30 | n/a (deterministic) | n/a (deterministic) |
| PFI | n/a (needs local attributions) | 100 | n=0 (1 of 1 NaN: p ≥ number of features) |


#### Complexity

Sparsity: higher = importance on fewer features (simpler, not necessarily more correct).

| Method | Sparsity (Gini) ↑ | Effective Complexity (ε=5%) ↓ |
|---|---|---|
| LIME | 0.447 [0.35–0.558] n=30 | **3** [2–3] n=30 |
| TreeSHAP | **0.511** [0.42–0.569] n=30 | **3** [2–3] n=30 |
| KernelSHAP | 0.503 [0.417–0.574] n=30 | **3** [2–3] n=30 |
| IG | 0.478 [0.438–0.526] n=30 | **3** [3–4] n=30 |
| PFI | 0.601 | n/a (needs local attributions) |


#### Counterfactuals

| Method | Validity ↑ | Proximity (continuous) ↑ | Proximity (categorical) ↑ | CF Sparsity (# changed) ↓ | Justification ↑ |
|---|---|---|---|---|---|
| DiCE | 1 [1–1] n=30 | -0.484 [-0.605–-0.311] n=30 | n=0 (30 of 30 NaN: no categorical features) | 1.33 [1.33–1.33] n=30 | 1 [1–1] n=30 |


#### Heterogeneity

Descriptive (no better direction): lower = the ICE curves agree, so the PDP represents them well. Median over the features; see the per-feature figure.

| Method | ICE heterogeneity R_L2 — | ICE heterogeneity share — |
|---|---|---|
| PDP/ICE | 78.2 [66.1–113] n=5 | 0.179 [0.061–0.378] n=5 |


#### Cost

Seconds per explanation (per instance for local methods, per run for global ones).

| Method | Runtime (s) ↓ |
|---|---|
| LIME | 0.069 [0.069–0.072] n=30 |
| TreeSHAP | **0.002** [0.002–0.002] n=30 |
| KernelSHAP | 0.031 [0.031–0.032] n=30 |
| IG | 0.011 [0.01–0.015] n=30 |
| TreeSHAP global | 0.459 |
| KernelSHAP global | 9.66 |
| IG global | 0.196 |
| PFI | 0.353 |
| PDP/ICE | 0.853 |
| ALE | **0.12** |
| DiCE | 0.258 [0.254–0.262] n=30 |



Share of the top-3 features two methods have in common ↑. Diagnostic: there is no ground truth, it shows whether the methods agree, not which one is right.

### Local methods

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
