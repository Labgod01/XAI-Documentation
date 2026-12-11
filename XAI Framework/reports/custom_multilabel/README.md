# Αξιολόγηση μεθόδων XAI: `custom_multilabel`

Αναφορά που παράγεται αυτόματα από τα αποτελέσματα του Stage 2 (`outputs/eval_cases/custom_multilabel/evaluation_results/`) με `python make_report.py`. Οι αριθμοί στο κείμενο υπολογίζονται από τα αποτελέσματα, δεν γράφονται με το χέρι.

## Πώς διαβάζεται

- **Πίνακες:** `διάμεσος [Q1–Q3] n`. Το IQR (Q1–Q3) είναι το μεσαίο 50% των instances, άρα δείχνει πόσο ποικίλλει η μετρική από instance σε instance. Global μέθοδοι: μία τιμή (n = 1).
- **↑ / ↓**: προς τα πού είναι καλύτερα. **—**: περιγραφική μετρική.
- **Bold**: η καλύτερη διάμεσος της στήλης (local με local, global με global).
- **n/a (λόγος)**: η μετρική δεν ορίζεται για τη μέθοδο. Υποσημειώσεις: γιατί κάποια instances δεν έχουν τιμή (n < 30).
- **Figures:** μικρά ημιδιάφανα σημεία = instances, μεγάλο σημείο με λευκό περίγραμμα ή μαύρη γραμμή = διάμεσος. Κάθε μέθοδος έχει το ίδιο χρώμα και σχήμα σε όλα τα figures.

## Target `label_a`

### Περιορισμοί αυτού του demo

- **24 από τα 30 instances που αξιολογούνται είναι γραμμές εκπαίδευσης** (test = γραμμές 240–299). Σε αυτές το μοντέλο έχει σχεδόν μηδενικό σφάλμα, οπότε το local ground truth (perturbation) μετράει την ευαισθησία γύρω από απομνημονευμένα σημεία. Μελλοντική επέκταση: επιλογή μόνο από το test set.
- Στο classification το **ablation truth** (επανεκπαίδευση, 1 − accuracy) είναι χοντροκομμένο: κάθε τιμή είναι πολλαπλάσιο του 1/(μέγεθος test) και πολλά features ισοπαλούν, οπότε το global KRC κρίνεται από διαφορές λίγων λαθών.
- Το **IG εξηγεί ένα άλλο δίκτυο**, όχι το μοντέλο: οι μετρικές του αφορούν εκείνο το δίκτυο (βλ. C2).
- Στο classification το IG μετριέται στο **logit** του δικτύου του, οι άλλες μέθοδοι στην πιθανότητα: Infidelity, AOPCR και NF του IG δεν είναι στην ίδια κλίμακα (δεν συμμετέχει στο bold αυτών των στηλών).

### Ομάδα A · Ανταγωνίζονται (trade-offs)

#### A1 · Anchors: precision, coverage, μήκος κανόνα

![Anchors: precision, coverage, μήκος κανόνα](figures_label_a/A1_anchors.png)

**Τι δείχνει:** Ένας κανόνας με υψηλή precision αλλά μικρό coverage είναι σωστός, αλλά αφορά ελάχιστες περιπτώσεις. Συχνά πιο μακρύς κανόνας σημαίνει μεγαλύτερη precision και μικρότερο coverage.

**Σε αυτό το demo:** Διάμεσος precision 1, coverage 0.092, μήκος κανόνα 3: οι κανόνες είναι σωστοί αλλά ο καθένας αφορά λίγα σημεία του test. 3 κανόνας/ες δεν καλύπτουν κανένα σημείο του test (precision 0/0, δεν εμφανίζεται).

#### A2 · DiCE: validity, proximity, sparsity, justification

![DiCE: validity, proximity, sparsity, justification](figures_label_a/A2_dice.png)

**Τι δείχνει:** Validity vs proximity: όσο πιο κοντά στο x ψάχνει, τόσο πιο δύσκολα φτάνει τον στόχο. Proximity: μεγαλύτερο = καλύτερο (αρνητική απόσταση). Sparsity: μικρότερο = καλύτερο. Justification: αν τα counterfactuals στηρίζονται σε πραγματικά δεδομένα.

**Σε αυτό το demo:** Διάμεσοι: validity 1, proximity -0.96, sparsity 1.67 features, justification 1.

#### A3 · Infidelity vs Sparsity (Gini) / Effective Complexity

![Infidelity vs Sparsity (Gini) / Effective Complexity](figures_label_a/A3_fidelity_vs_simplicity.png)

**Τι δείχνει:** Πιστότητα vs απλότητα: μια εξήγηση με λίγα features είναι εύκολη, αλλά μπορεί να μην είναι πιστή στο μοντέλο. Αν το μοντέλο εξαρτάται πράγματι από λίγα features, μια εξήγηση μπορεί να είναι και συμπαγής και πιστή.

**Σε αυτό το demo:** Infidelity (διάμεσος): LIME 0.02, KernelSHAP 0.02, IG 0.41. Sparsity (Gini): LIME 0.41, KernelSHAP 0.36, IG 0.37. Effective Complexity: LIME 5, KernelSHAP 5, IG 4.

### Ομάδα B · Συμπληρώνουν η μία την άλλη

#### B1 · Infidelity vs Max-Sensitivity

![Infidelity vs Max-Sensitivity](figures_label_a/B1_infidelity_vs_max_sensitivity.png)

**Τι δείχνει:** Πιστότητα vs σταθερότητα: μόνο η σταθερότητα δεν αρκεί (μια σταθερή εξήγηση είναι τέλεια σταθερή αλλά άχρηστη). Οι Yeh et al. δείχνουν ότι τα δύο μπορούν να βελτιωθούν μαζί.

**Σε αυτό το demo:** Max-Sensitivity (διάμεσος): LIME 0.40, KernelSHAP 0.21, IG 0.19.

#### B2 · NMAE vs KRC

![NMAE vs KRC](figures_label_a/B2_nmae_vs_krc.png)

**Τι δείχνει:** Σωστές τιμές (NMAE) vs σωστή σειρά των features (KRC).

**Σε αυτό το demo:** Local KRC (διάμεσος): LIME -0.20, KernelSHAP -0.25, IG 0. Global KRC: KernelSHAP global 0, IG global 0, PFI -0.40, PDP/ICE -1, ALE -0.80.

#### B3 · VSI vs Max-Sensitivity

![VSI vs Max-Sensitivity](figures_label_a/B3_vsi_vs_max_sensitivity.png)

**Τι δείχνει:** Σταθερότητα όταν ξανατρέχει η μέθοδος (VSI) vs σταθερότητα όταν αλλάζει λίγο το instance (Max-Sensitivity).

**Σε αυτό το demo:** VSI top-3 (%): LIME 100; Max-Sensitivity: LIME 0.40.

#### B4 · Local vs global KRC

![Local vs global KRC](figures_label_a/B4_local_vs_global_krc.png)

**Τι δείχνει:** Η μέθοδος μπορεί να βρίσκει τα σημαντικά features συνολικά αλλά όχι ανά instance. Το local ground truth είναι διαταραχή γύρω από το x, το global είναι ablation με επανεκπαίδευση: η διαφορά μπορεί να οφείλεται και στο ότι μετράμε απέναντι σε διαφορετικό «σωστό».

**Σε αυτό το demo:** Local → global KRC: KernelSHAP -0.25 → 0, IG 0 → 0.

#### B5 · R_L2 vs heterogeneity share

![R_L2 vs heterogeneity share](figures_label_a/B5_heterogeneity.png)

**Τι δείχνει:** Απόλυτη vs σχετική ετερογένεια: το R_L2 μεγαλώνει με το μέγεθος της επίδρασης του feature, το share όχι.

**Σε αυτό το demo:** Share: διάμεσος 0.662, μέσος 0.642. Features με share > 0.5 (σε παρένθεση το μέγεθος της επίδρασής τους, RMS των καμπυλών ως % του μεγαλύτερου): f1 0.85 (62%), f0 0.84 (73%), f2 0.66 (80%).

#### B6 · Infidelity, Feature Deletion, Sensitivity-n, NF

![Infidelity, Feature Deletion, Sensitivity-n, NF](figures_label_a/B6_fidelity_four_views.png)

**Τι δείχνει:** Τέσσερις όψεις της πιστότητας: ποσοτική ακρίβεια των τιμών (Infidelity), σωστή σειρά των features (Feature Deletion), συσχέτιση αθροίσματος attributions με την πτώση της πρόβλεψης (Sensitivity-n), και για το LIME πόσο καλά μιμείται το τοπικό γραμμικό μοντέλο το πραγματικό (NF). Αν διαφωνούν, η μέθοδος είναι πιστή με έναν τρόπο αλλά όχι με άλλον.

**Σε αυτό το demo:** Sensitivity-n (μέσος πάνω στο n, διάμεσος): LIME 0.57, KernelSHAP 0.65, IG 0.94. AOPCR +: LIME -0.02, KernelSHAP 0.05, IG 1.23. NF του LIME: 0.042.

### Ομάδα Γ · Η μία εξηγεί την άλλη

#### C1 · Heterogeneity share vs Feature Agreement

![Heterogeneity share vs Feature Agreement](figures_label_a/C1_heterogeneity_vs_agreement.png)

**Τι δείχνει:** Χαμηλό share = λίγες αλληλεπιδράσεις, άρα οι μέθοδοι αναμένεται να συμφωνούν. Υψηλό share = η διαφωνία είναι αναμενόμενη, όχι λάθος μιας μεθόδου. Άλλες αιτίες διαφωνίας: διαφορετικό background ή baseline, συσχετισμένα features, και στο IG ένα άλλο μοντέλο.

**Σε αυτό το demo:** Διάμεσος ICE share 0.662. Feature Agreement των local μεθόδων: 0.67.

#### C2 · Surrogate fidelity vs οι μετρικές του IG

![Surrogate fidelity vs οι μετρικές του IG](figures_label_a/C2_surrogate_fidelity.png)

**Τι δείχνει:** Αν το δίκτυο που εξηγεί το IG δεν μιμείται καλά το μοντέλο, οι μετρικές του IG αφορούν άλλο μοντέλο.

**Σε αυτό το demo:** Το δίκτυο του IG συμφωνεί με το μοντέλο στο 93.3% των γραμμών του test, αλλά το local KRC του IG είναι 0 (LIME -0.20, TreeSHAP –): ίδιες απαντήσεις δεν σημαίνει ίδιοι λόγοι.

#### C3 · Runtime vs ποιότητα

![Runtime vs ποιότητα](figures_label_a/C3_runtime_vs_quality.png)

**Τι δείχνει:** Το κόστος για κάθε επίπεδο ποιότητας. Local και global δεν συγκρίνονται άμεσα: διαφορετικό ground truth, και χρόνος ανά instance έναντι χρόνου ανά run.

**Σε αυτό το demo:** Ποιότητα: KRC. local (s ανά instance): ταχύτερη IG (0.015 s), πιο αργή LIME (0.078 s); global (s ανά run): ταχύτερη ALE (0.121 s), πιο αργή PFI (10.014 s).

## Target `label_b`

### Περιορισμοί αυτού του demo

- **24 από τα 30 instances που αξιολογούνται είναι γραμμές εκπαίδευσης** (test = γραμμές 240–299). Σε αυτές το μοντέλο έχει σχεδόν μηδενικό σφάλμα, οπότε το local ground truth (perturbation) μετράει την ευαισθησία γύρω από απομνημονευμένα σημεία. Μελλοντική επέκταση: επιλογή μόνο από το test set.
- Στο classification το **ablation truth** (επανεκπαίδευση, 1 − accuracy) είναι χοντροκομμένο: κάθε τιμή είναι πολλαπλάσιο του 1/(μέγεθος test) και πολλά features ισοπαλούν, οπότε το global KRC κρίνεται από διαφορές λίγων λαθών.
- Το **IG εξηγεί ένα άλλο δίκτυο**, όχι το μοντέλο: οι μετρικές του αφορούν εκείνο το δίκτυο (βλ. C2).
- Στο classification το IG μετριέται στο **logit** του δικτύου του, οι άλλες μέθοδοι στην πιθανότητα: Infidelity, AOPCR και NF του IG δεν είναι στην ίδια κλίμακα (δεν συμμετέχει στο bold αυτών των στηλών).

### Ομάδα A · Ανταγωνίζονται (trade-offs)

#### A1 · Anchors: precision, coverage, μήκος κανόνα

![Anchors: precision, coverage, μήκος κανόνα](figures_label_b/A1_anchors.png)

**Τι δείχνει:** Ένας κανόνας με υψηλή precision αλλά μικρό coverage είναι σωστός, αλλά αφορά ελάχιστες περιπτώσεις. Συχνά πιο μακρύς κανόνας σημαίνει μεγαλύτερη precision και μικρότερο coverage.

**Σε αυτό το demo:** Διάμεσος precision 1, coverage 0.158, μήκος κανόνα 3: οι κανόνες είναι σωστοί αλλά ο καθένας αφορά λίγα σημεία του test. 2 κανόνας/ες δεν καλύπτουν κανένα σημείο του test (precision 0/0, δεν εμφανίζεται).

#### A2 · DiCE: validity, proximity, sparsity, justification

![DiCE: validity, proximity, sparsity, justification](figures_label_b/A2_dice.png)

**Τι δείχνει:** Validity vs proximity: όσο πιο κοντά στο x ψάχνει, τόσο πιο δύσκολα φτάνει τον στόχο. Proximity: μεγαλύτερο = καλύτερο (αρνητική απόσταση). Sparsity: μικρότερο = καλύτερο. Justification: αν τα counterfactuals στηρίζονται σε πραγματικά δεδομένα.

**Σε αυτό το demo:** Διάμεσοι: validity 1, proximity -0.89, sparsity 1.33 features, justification 1.

#### A3 · Infidelity vs Sparsity (Gini) / Effective Complexity

![Infidelity vs Sparsity (Gini) / Effective Complexity](figures_label_b/A3_fidelity_vs_simplicity.png)

**Τι δείχνει:** Πιστότητα vs απλότητα: μια εξήγηση με λίγα features είναι εύκολη, αλλά μπορεί να μην είναι πιστή στο μοντέλο. Αν το μοντέλο εξαρτάται πράγματι από λίγα features, μια εξήγηση μπορεί να είναι και συμπαγής και πιστή.

**Σε αυτό το demo:** Infidelity (διάμεσος): LIME 0.02, KernelSHAP 0.02, IG 0.32. Sparsity (Gini): LIME 0.46, KernelSHAP 0.42, IG 0.50. Effective Complexity: LIME 5, KernelSHAP 4.50, IG 4.

### Ομάδα B · Συμπληρώνουν η μία την άλλη

#### B1 · Infidelity vs Max-Sensitivity

![Infidelity vs Max-Sensitivity](figures_label_b/B1_infidelity_vs_max_sensitivity.png)

**Τι δείχνει:** Πιστότητα vs σταθερότητα: μόνο η σταθερότητα δεν αρκεί (μια σταθερή εξήγηση είναι τέλεια σταθερή αλλά άχρηστη). Οι Yeh et al. δείχνουν ότι τα δύο μπορούν να βελτιωθούν μαζί.

**Σε αυτό το demo:** Max-Sensitivity (διάμεσος): LIME 0.17, KernelSHAP 0.23, IG 0.14.

#### B2 · NMAE vs KRC

![NMAE vs KRC](figures_label_b/B2_nmae_vs_krc.png)

**Τι δείχνει:** Σωστές τιμές (NMAE) vs σωστή σειρά των features (KRC).

**Σε αυτό το demo:** Local KRC (διάμεσος): LIME 0.20, KernelSHAP 0, IG -0.05. Global KRC: KernelSHAP global 0.50, IG global 0.30, PFI 0.50, PDP/ICE 0.70, ALE 0.70.

#### B3 · VSI vs Max-Sensitivity

![VSI vs Max-Sensitivity](figures_label_b/B3_vsi_vs_max_sensitivity.png)

**Τι δείχνει:** Σταθερότητα όταν ξανατρέχει η μέθοδος (VSI) vs σταθερότητα όταν αλλάζει λίγο το instance (Max-Sensitivity).

**Σε αυτό το demo:** VSI top-3 (%): LIME 100; Max-Sensitivity: LIME 0.17.

#### B4 · Local vs global KRC

![Local vs global KRC](figures_label_b/B4_local_vs_global_krc.png)

**Τι δείχνει:** Η μέθοδος μπορεί να βρίσκει τα σημαντικά features συνολικά αλλά όχι ανά instance. Το local ground truth είναι διαταραχή γύρω από το x, το global είναι ablation με επανεκπαίδευση: η διαφορά μπορεί να οφείλεται και στο ότι μετράμε απέναντι σε διαφορετικό «σωστό».

**Σε αυτό το demo:** Local → global KRC: KernelSHAP 0 → 0.50, IG -0.05 → 0.30.

#### B5 · R_L2 vs heterogeneity share

![R_L2 vs heterogeneity share](figures_label_b/B5_heterogeneity.png)

**Τι δείχνει:** Απόλυτη vs σχετική ετερογένεια: το R_L2 μεγαλώνει με το μέγεθος της επίδρασης του feature, το share όχι.

**Σε αυτό το demo:** Share: διάμεσος 0.725, μέσος 0.592. Features με share > 0.5 (σε παρένθεση το μέγεθος της επίδρασής τους, RMS των καμπυλών ως % του μεγαλύτερου): f3 0.85 (44%), f0 0.77 (50%), f4 0.73 (40%).

#### B6 · Infidelity, Feature Deletion, Sensitivity-n, NF

![Infidelity, Feature Deletion, Sensitivity-n, NF](figures_label_b/B6_fidelity_four_views.png)

**Τι δείχνει:** Τέσσερις όψεις της πιστότητας: ποσοτική ακρίβεια των τιμών (Infidelity), σωστή σειρά των features (Feature Deletion), συσχέτιση αθροίσματος attributions με την πτώση της πρόβλεψης (Sensitivity-n), και για το LIME πόσο καλά μιμείται το τοπικό γραμμικό μοντέλο το πραγματικό (NF). Αν διαφωνούν, η μέθοδος είναι πιστή με έναν τρόπο αλλά όχι με άλλον.

**Σε αυτό το demo:** Sensitivity-n (μέσος πάνω στο n, διάμεσος): LIME 0.56, KernelSHAP 0.63, IG 0.95. AOPCR +: LIME 0.28, KernelSHAP 0.32, IG 1.48. NF του LIME: 0.022.

### Ομάδα Γ · Η μία εξηγεί την άλλη

#### C1 · Heterogeneity share vs Feature Agreement

![Heterogeneity share vs Feature Agreement](figures_label_b/C1_heterogeneity_vs_agreement.png)

**Τι δείχνει:** Χαμηλό share = λίγες αλληλεπιδράσεις, άρα οι μέθοδοι αναμένεται να συμφωνούν. Υψηλό share = η διαφωνία είναι αναμενόμενη, όχι λάθος μιας μεθόδου. Άλλες αιτίες διαφωνίας: διαφορετικό background ή baseline, συσχετισμένα features, και στο IG ένα άλλο μοντέλο.

**Σε αυτό το demo:** Διάμεσος ICE share 0.725. Feature Agreement των local μεθόδων: 0.67.

#### C2 · Surrogate fidelity vs οι μετρικές του IG

![Surrogate fidelity vs οι μετρικές του IG](figures_label_b/C2_surrogate_fidelity.png)

**Τι δείχνει:** Αν το δίκτυο που εξηγεί το IG δεν μιμείται καλά το μοντέλο, οι μετρικές του IG αφορούν άλλο μοντέλο.

**Σε αυτό το demo:** Το δίκτυο του IG συμφωνεί με το μοντέλο στο 98.3% των γραμμών του test, αλλά το local KRC του IG είναι -0.05 (LIME 0.20, TreeSHAP –): ίδιες απαντήσεις δεν σημαίνει ίδιοι λόγοι.

#### C3 · Runtime vs ποιότητα

![Runtime vs ποιότητα](figures_label_b/C3_runtime_vs_quality.png)

**Τι δείχνει:** Το κόστος για κάθε επίπεδο ποιότητας. Local και global δεν συγκρίνονται άμεσα: διαφορετικό ground truth, και χρόνος ανά instance έναντι χρόνου ανά run.

**Σε αυτό το demo:** Ποιότητα: KRC. local (s ανά instance): ταχύτερη IG (0.012 s), πιο αργή LIME (0.069 s); global (s ανά run): ταχύτερη ALE (0.126 s), πιο αργή KernelSHAP global (9.632 s).

## Target `label_c`

### Περιορισμοί αυτού του demo

- **24 από τα 30 instances που αξιολογούνται είναι γραμμές εκπαίδευσης** (test = γραμμές 240–299). Σε αυτές το μοντέλο έχει σχεδόν μηδενικό σφάλμα, οπότε το local ground truth (perturbation) μετράει την ευαισθησία γύρω από απομνημονευμένα σημεία. Μελλοντική επέκταση: επιλογή μόνο από το test set.
- Στο classification το **ablation truth** (επανεκπαίδευση, 1 − accuracy) είναι χοντροκομμένο: κάθε τιμή είναι πολλαπλάσιο του 1/(μέγεθος test) και πολλά features ισοπαλούν, οπότε το global KRC κρίνεται από διαφορές λίγων λαθών.
- Το **IG εξηγεί ένα άλλο δίκτυο**, όχι το μοντέλο: οι μετρικές του αφορούν εκείνο το δίκτυο (βλ. C2).
- Στο classification το IG μετριέται στο **logit** του δικτύου του, οι άλλες μέθοδοι στην πιθανότητα: Infidelity, AOPCR και NF του IG δεν είναι στην ίδια κλίμακα (δεν συμμετέχει στο bold αυτών των στηλών).

### Ομάδα A · Ανταγωνίζονται (trade-offs)

#### A1 · Anchors: precision, coverage, μήκος κανόνα

![Anchors: precision, coverage, μήκος κανόνα](figures_label_c/A1_anchors.png)

**Τι δείχνει:** Ένας κανόνας με υψηλή precision αλλά μικρό coverage είναι σωστός, αλλά αφορά ελάχιστες περιπτώσεις. Συχνά πιο μακρύς κανόνας σημαίνει μεγαλύτερη precision και μικρότερο coverage.

**Σε αυτό το demo:** Διάμεσος precision 1, coverage 0.133, μήκος κανόνα 3: οι κανόνες είναι σωστοί αλλά ο καθένας αφορά λίγα σημεία του test. 1 κανόνας/ες δεν καλύπτουν κανένα σημείο του test (precision 0/0, δεν εμφανίζεται).

#### A2 · DiCE: validity, proximity, sparsity, justification

![DiCE: validity, proximity, sparsity, justification](figures_label_c/A2_dice.png)

**Τι δείχνει:** Validity vs proximity: όσο πιο κοντά στο x ψάχνει, τόσο πιο δύσκολα φτάνει τον στόχο. Proximity: μεγαλύτερο = καλύτερο (αρνητική απόσταση). Sparsity: μικρότερο = καλύτερο. Justification: αν τα counterfactuals στηρίζονται σε πραγματικά δεδομένα.

**Σε αυτό το demo:** Διάμεσοι: validity 1, proximity -1.08, sparsity 1.67 features, justification 1.

#### A3 · Infidelity vs Sparsity (Gini) / Effective Complexity

![Infidelity vs Sparsity (Gini) / Effective Complexity](figures_label_c/A3_fidelity_vs_simplicity.png)

**Τι δείχνει:** Πιστότητα vs απλότητα: μια εξήγηση με λίγα features είναι εύκολη, αλλά μπορεί να μην είναι πιστή στο μοντέλο. Αν το μοντέλο εξαρτάται πράγματι από λίγα features, μια εξήγηση μπορεί να είναι και συμπαγής και πιστή.

**Σε αυτό το demo:** Infidelity (διάμεσος): LIME 0.01, KernelSHAP 0.01, IG 0.18. Sparsity (Gini): LIME 0.42, KernelSHAP 0.35, IG 0.43. Effective Complexity: LIME 5, KernelSHAP 4.50, IG 4.

### Ομάδα B · Συμπληρώνουν η μία την άλλη

#### B1 · Infidelity vs Max-Sensitivity

![Infidelity vs Max-Sensitivity](figures_label_c/B1_infidelity_vs_max_sensitivity.png)

**Τι δείχνει:** Πιστότητα vs σταθερότητα: μόνο η σταθερότητα δεν αρκεί (μια σταθερή εξήγηση είναι τέλεια σταθερή αλλά άχρηστη). Οι Yeh et al. δείχνουν ότι τα δύο μπορούν να βελτιωθούν μαζί.

**Σε αυτό το demo:** Max-Sensitivity (διάμεσος): LIME 0.53, KernelSHAP 0.17, IG 0.15.

#### B2 · NMAE vs KRC

![NMAE vs KRC](figures_label_c/B2_nmae_vs_krc.png)

**Τι δείχνει:** Σωστές τιμές (NMAE) vs σωστή σειρά των features (KRC).

**Σε αυτό το demo:** Local KRC (διάμεσος): LIME 0, KernelSHAP 0.20, IG -0.05. Global KRC: KernelSHAP global 0.30, IG global 0.10, PFI 0.50, PDP/ICE 0.10, ALE -0.10.

#### B3 · VSI vs Max-Sensitivity

![VSI vs Max-Sensitivity](figures_label_c/B3_vsi_vs_max_sensitivity.png)

**Τι δείχνει:** Σταθερότητα όταν ξανατρέχει η μέθοδος (VSI) vs σταθερότητα όταν αλλάζει λίγο το instance (Max-Sensitivity).

**Σε αυτό το demo:** VSI top-3 (%): LIME 100; Max-Sensitivity: LIME 0.53.

#### B4 · Local vs global KRC

![Local vs global KRC](figures_label_c/B4_local_vs_global_krc.png)

**Τι δείχνει:** Η μέθοδος μπορεί να βρίσκει τα σημαντικά features συνολικά αλλά όχι ανά instance. Το local ground truth είναι διαταραχή γύρω από το x, το global είναι ablation με επανεκπαίδευση: η διαφορά μπορεί να οφείλεται και στο ότι μετράμε απέναντι σε διαφορετικό «σωστό».

**Σε αυτό το demo:** Local → global KRC: KernelSHAP 0.20 → 0.30, IG -0.05 → 0.10.

#### B5 · R_L2 vs heterogeneity share

![R_L2 vs heterogeneity share](figures_label_c/B5_heterogeneity.png)

**Τι δείχνει:** Απόλυτη vs σχετική ετερογένεια: το R_L2 μεγαλώνει με το μέγεθος της επίδρασης του feature, το share όχι.

**Σε αυτό το demo:** Share: διάμεσος 0.429, μέσος 0.560. Features με share > 0.5 (σε παρένθεση το μέγεθος της επίδρασής τους, RMS των καμπυλών ως % του μεγαλύτερου): f4 0.96 (36%), f1 0.68 (60%).

#### B6 · Infidelity, Feature Deletion, Sensitivity-n, NF

![Infidelity, Feature Deletion, Sensitivity-n, NF](figures_label_c/B6_fidelity_four_views.png)

**Τι δείχνει:** Τέσσερις όψεις της πιστότητας: ποσοτική ακρίβεια των τιμών (Infidelity), σωστή σειρά των features (Feature Deletion), συσχέτιση αθροίσματος attributions με την πτώση της πρόβλεψης (Sensitivity-n), και για το LIME πόσο καλά μιμείται το τοπικό γραμμικό μοντέλο το πραγματικό (NF). Αν διαφωνούν, η μέθοδος είναι πιστή με έναν τρόπο αλλά όχι με άλλον.

**Σε αυτό το demo:** Sensitivity-n (μέσος πάνω στο n, διάμεσος): LIME 0.71, KernelSHAP 0.80, IG 0.96. AOPCR +: LIME 0.27, KernelSHAP 0.30, IG 2.45. NF του LIME: 0.043.

### Ομάδα Γ · Η μία εξηγεί την άλλη

#### C1 · Heterogeneity share vs Feature Agreement

![Heterogeneity share vs Feature Agreement](figures_label_c/C1_heterogeneity_vs_agreement.png)

**Τι δείχνει:** Χαμηλό share = λίγες αλληλεπιδράσεις, άρα οι μέθοδοι αναμένεται να συμφωνούν. Υψηλό share = η διαφωνία είναι αναμενόμενη, όχι λάθος μιας μεθόδου. Άλλες αιτίες διαφωνίας: διαφορετικό background ή baseline, συσχετισμένα features, και στο IG ένα άλλο μοντέλο.

**Σε αυτό το demo:** Διάμεσος ICE share 0.429. Feature Agreement των local μεθόδων: 0.67.

#### C2 · Surrogate fidelity vs οι μετρικές του IG

![Surrogate fidelity vs οι μετρικές του IG](figures_label_c/C2_surrogate_fidelity.png)

**Τι δείχνει:** Αν το δίκτυο που εξηγεί το IG δεν μιμείται καλά το μοντέλο, οι μετρικές του IG αφορούν άλλο μοντέλο.

**Σε αυτό το demo:** Το δίκτυο του IG συμφωνεί με το μοντέλο στο 93.3% των γραμμών του test, αλλά το local KRC του IG είναι -0.05 (LIME 0, TreeSHAP –): ίδιες απαντήσεις δεν σημαίνει ίδιοι λόγοι.

#### C3 · Runtime vs ποιότητα

![Runtime vs ποιότητα](figures_label_c/C3_runtime_vs_quality.png)

**Τι δείχνει:** Το κόστος για κάθε επίπεδο ποιότητας. Local και global δεν συγκρίνονται άμεσα: διαφορετικό ground truth, και χρόνος ανά instance έναντι χρόνου ανά run.

**Σε αυτό το demo:** Ποιότητα: KRC. local (s ανά instance): ταχύτερη IG (0.012 s), πιο αργή LIME (0.069 s); global (s ανά run): ταχύτερη IG global (0.117 s), πιο αργή KernelSHAP global (9.457 s).

## Πίνακες

Ίδιοι αριθμοί σε CSV για έλεγχο: [tables/overview.csv](tables/overview.csv), [tables/feature_agreement.csv](tables/feature_agreement.csv); τιμές ανά instance: `outputs/eval_cases/custom_multilabel/evaluation_results/metrics_per_instance.csv`.


Cells: **median [Q1–Q3] n** over the explained instances (local methods) or a single value (global methods, n = 1). IQR = Q1–Q3, the middle 50% of the instances. ↑ higher is better, ↓ lower is better, — descriptive. n/a: the metric is not defined for that method (reason in brackets). **Bold**: best median of the column, local methods compared with local and global with global; IG is not ranked in Infidelity, AOPCR and Neighbourhood Fidelity (measured on its own network).

### Target `label_a`

#### Ground truth

Local methods: per instance against the perturbation truth; global methods (and PDP / ALE slopes): once against the ablation truth (retraining). The two truths differ, so local and global values are not directly comparable.

| Method | NMAE ↓ | KRC ↑ |
|---|---|---|
| LIME | **0.245** [0.203–0.308] n=30 | -0.2 [-0.475–0] n=30 |
| KernelSHAP | 0.25 [0.176–0.313] n=30 | -0.25 [-0.475–0.075] n=30 |
| IG | 0.247 [0.183–0.29] n=30 | **0** [-0.4–0.2] n=30 |
| KernelSHAP global | **0.147** | **0** |
| IG global | 0.166 | **0** |
| PFI | 0.158 | -0.4 |
| PDP/ICE | 0.18 | -1 |
| ALE | 0.182 | -0.8 |


#### Fidelity

AOPCR −: lower (more negative) is better. Infidelity, AOPCR and Neighbourhood Fidelity are in units of the explained output: IG is measured on the network it explained (in classification its logit, the other methods the probability), so its values are not on the same scale as the others'. Sensitivity-n is a correlation (scale-free). Surrogate R² / agreement: how closely the network IG explained follows the user's model (not a property of IG itself).

| Method | Infidelity ↓ | AOPCR + ↑ | AOPCR − ↓ | Sensitivity-n (mean) ↑ | Neighbourhood Fidelity ↓ | Surrogate agreement ↑ |
|---|---|---|---|---|---|---|
| LIME | 0.022 [0.014–0.044] n=30 | -0.023 [-0.121–0.355] n=29 <sup>1</sup> | -0.337 [-0.378–0.012] n=24 <sup>2</sup> | 0.57 [0.351–0.742] n=30 | 0.042 [0.017–0.079] n=30 | n/a (IG only) |
| KernelSHAP | **0.021** [0.015–0.029] n=30 | **0.045** [-0.029–0.373] n=25 <sup>3</sup> | **-0.38** [-0.403–-0.01] n=25 <sup>4</sup> | 0.654 [0.535–0.767] n=30 | n/a (LIME only: needs its local model g) | n/a (IG only) |
| IG | 0.414 [0.113–1.12] n=30 | 1.23 [0.305–1.65] n=22 <sup>5</sup> | -1.71 [-4.78–-0.794] n=30 | **0.937** [0.828–0.967] n=30 | n/a (LIME only: needs its local model g) | 0.933 |

<sup>1</sup> 1 of 30 NaN: no feature with a positive attribution (K = 0) (instance 194)  
<sup>2</sup> 6 of 30 NaN: no feature with a negative attribution (K = 0)  
<sup>3</sup> 5 of 30 NaN: no feature with a positive attribution (K = 0)  
<sup>4</sup> 5 of 30 NaN: no feature with a negative attribution (K = 0)  
<sup>5</sup> 8 of 30 NaN: no feature with a positive attribution (K = 0)  

#### Robustness

VSI: agreement of the top-p features between runs with different seeds (stochastic methods only).

| Method | Max-Sensitivity ↓ | VSI top-3 (%) ↑ | VSI top-5 (%) ↑ |
|---|---|---|---|
| LIME | 0.396 [0.206–0.64] n=30 | 100 [88.1–100] n=30 | n=0 (30 of 30 NaN: p ≥ number of features) |
| KernelSHAP | 0.206 [0.144–0.371] n=30 | n/a (exact KernelSHAP (few features): deterministic) | n/a (exact KernelSHAP (few features): deterministic) |
| IG | **0.186** [0.129–0.232] n=30 | n/a (deterministic) | n/a (deterministic) |
| PFI | n/a (needs local attributions) | 100 | n=0 (1 of 1 NaN: p ≥ number of features) |


#### Complexity

Sparsity: higher = importance on fewer features (simpler, not necessarily more correct).

| Method | Sparsity (Gini) ↑ | Effective Complexity (ε=5%) ↓ |
|---|---|---|
| LIME | **0.408** [0.354–0.48] n=30 | 5 [4–5] n=30 |
| KernelSHAP | 0.358 [0.305–0.446] n=30 | 5 [4–5] n=30 |
| IG | 0.373 [0.333–0.518] n=30 | **4** [3.25–5] n=30 |
| PFI | 0.151 | n/a (needs local attributions) |


#### Counterfactuals

| Method | Validity ↑ | Proximity (continuous) ↑ | Proximity (categorical) ↑ | CF Sparsity (# changed) ↓ | Justification ↑ |
|---|---|---|---|---|---|
| DiCE | 1 [1–1] n=30 | -0.957 [-1.32–-0.848] n=30 | n=0 (30 of 30 NaN: no categorical features) | 1.67 [1.33–1.67] n=30 | 1 [1–1] n=30 |


#### Anchors

Precision / coverage measured on the test set; 'own estimate' is what Anchors reports on its own samples (diagnostic).

| Method | Precision (test) ↑ | Coverage (test) ↑ | Rule length ↓ | Precision (own estimate) ↑ | Coverage (own estimate) ↑ |
|---|---|---|---|---|---|
| Anchors | 1 [0.923–1] n=27 <sup>1</sup> | 0.092 [0.033–0.217] n=30 | 3 [2–4] n=30 | 0.965 [0.957–0.982] n=30 | 0.085 [0.033–0.141] n=30 |

<sup>1</sup> 3 of 30 NaN: rule covers 0 test points → precision 0/0 (instance 24, 146, 231)  

#### Heterogeneity

Descriptive (no better direction): lower = the ICE curves agree, so the PDP represents them well. Median over the features; see the per-feature figure.

| Method | ICE heterogeneity R_L2 — | ICE heterogeneity share — |
|---|---|---|
| PDP/ICE | 0.014 [0.01–0.014] n=5 | 0.662 [0.492–0.84] n=5 |


#### Cost

Seconds per explanation (per instance for local methods, per run for global ones).

| Method | Runtime (s) ↓ |
|---|---|
| LIME | 0.078 [0.071–0.089] n=30 |
| KernelSHAP | 0.031 [0.031–0.032] n=30 |
| IG | **0.015** [0.013–0.017] n=30 |
| KernelSHAP global | 9.43 |
| IG global | 0.123 |
| PFI | 10 |
| PDP/ICE | 0.907 |
| ALE | **0.121** |
| Anchors | 0.596 [0.453–0.698] n=30 |
| DiCE | 0.245 [0.239–0.251] n=30 |


### Target `label_b`

#### Ground truth

Local methods: per instance against the perturbation truth; global methods (and PDP / ALE slopes): once against the ablation truth (retraining). The two truths differ, so local and global values are not directly comparable.

| Method | NMAE ↓ | KRC ↑ |
|---|---|---|
| LIME | 0.228 [0.156–0.31] n=30 | **0.2** [-0.275–0.4] n=30 |
| KernelSHAP | **0.214** [0.188–0.282] n=30 | 0 [-0.2–0.2] n=30 |
| IG | 0.242 [0.191–0.324] n=30 | -0.05 [-0.4–0.2] n=30 |
| KernelSHAP global | 0.106 | 0.5 |
| IG global | 0.121 | 0.3 |
| PFI | 0.11 | 0.5 |
| PDP/ICE | **0.097** | **0.7** |
| ALE | 0.11 | **0.7** |


#### Fidelity

AOPCR −: lower (more negative) is better. Infidelity, AOPCR and Neighbourhood Fidelity are in units of the explained output: IG is measured on the network it explained (in classification its logit, the other methods the probability), so its values are not on the same scale as the others'. Sensitivity-n is a correlation (scale-free). Surrogate R² / agreement: how closely the network IG explained follows the user's model (not a property of IG itself).

| Method | Infidelity ↓ | AOPCR + ↑ | AOPCR − ↓ | Sensitivity-n (mean) ↑ | Neighbourhood Fidelity ↓ | Surrogate agreement ↑ |
|---|---|---|---|---|---|---|
| LIME | 0.023 [0.005–0.036] n=30 | 0.283 [0.04–0.345] n=30 | **-0.001** [-0.387–0.041] n=24 <sup>1</sup> | 0.559 [0.07–0.766] n=30 | 0.022 [0.013–0.048] n=30 | n/a (IG only) |
| KernelSHAP | **0.015** [0.005–0.022] n=30 | **0.321** [0.277–0.375] n=28 <sup>2</sup> | -0.0008 [-0.438–0.004] n=26 <sup>3</sup> | 0.63 [0.426–0.81] n=30 | n/a (LIME only: needs its local model g) | n/a (IG only) |
| IG | 0.316 [0.127–0.594] n=30 | 1.48 [0.717–3.64] n=28 <sup>4</sup> | -0.526 [-2.07–0.738] n=29 <sup>5</sup> | **0.947** [0.872–0.97] n=30 | n/a (LIME only: needs its local model g) | 0.983 |

<sup>1</sup> 6 of 30 NaN: no feature with a negative attribution (K = 0)  
<sup>2</sup> 2 of 30 NaN: no feature with a positive attribution (K = 0) (instance 37, 246)  
<sup>3</sup> 4 of 30 NaN: no feature with a negative attribution (K = 0)  
<sup>4</sup> 2 of 30 NaN: no feature with a positive attribution (K = 0) (instance 37, 146)  
<sup>5</sup> 1 of 30 NaN: no feature with a negative attribution (K = 0) (instance 24)  

#### Robustness

VSI: agreement of the top-p features between runs with different seeds (stochastic methods only).

| Method | Max-Sensitivity ↓ | VSI top-3 (%) ↑ | VSI top-5 (%) ↑ |
|---|---|---|---|
| LIME | 0.175 [0.099–0.716] n=30 | 100 [93.3–100] n=30 | n=0 (30 of 30 NaN: p ≥ number of features) |
| KernelSHAP | 0.231 [0.07–0.314] n=30 | n/a (exact KernelSHAP (few features): deterministic) | n/a (exact KernelSHAP (few features): deterministic) |
| IG | **0.144** [0.107–0.201] n=30 | n/a (deterministic) | n/a (deterministic) |
| PFI | n/a (needs local attributions) | 93.3 | n=0 (1 of 1 NaN: p ≥ number of features) |


#### Complexity

Sparsity: higher = importance on fewer features (simpler, not necessarily more correct).

| Method | Sparsity (Gini) ↑ | Effective Complexity (ε=5%) ↓ |
|---|---|---|
| LIME | 0.462 [0.354–0.53] n=30 | 5 [4–5] n=30 |
| KernelSHAP | 0.419 [0.319–0.491] n=30 | 4.5 [3.25–5] n=30 |
| IG | **0.501** [0.393–0.559] n=30 | **4** [3–4.75] n=30 |
| PFI | 0.297 | n/a (needs local attributions) |


#### Counterfactuals

| Method | Validity ↑ | Proximity (continuous) ↑ | Proximity (categorical) ↑ | CF Sparsity (# changed) ↓ | Justification ↑ |
|---|---|---|---|---|---|
| DiCE | 1 [1–1] n=30 | -0.889 [-1.17–-0.623] n=30 | n=0 (30 of 30 NaN: no categorical features) | 1.33 [1.33–1.67] n=30 | 1 [1–1] n=30 |


#### Anchors

Precision / coverage measured on the test set; 'own estimate' is what Anchors reports on its own samples (diagnostic).

| Method | Precision (test) ↑ | Coverage (test) ↑ | Rule length ↓ | Precision (own estimate) ↑ | Coverage (own estimate) ↑ |
|---|---|---|---|---|---|
| Anchors | 1 [1–1] n=28 <sup>1</sup> | 0.158 [0.083–0.333] n=30 | 3 [1.25–3.75] n=30 | 0.965 [0.954–0.984] n=30 | 0.119 [0.065–0.226] n=30 |

<sup>1</sup> 2 of 30 NaN: rule covers 0 test points → precision 0/0 (instance 146, 217)  

#### Heterogeneity

Descriptive (no better direction): lower = the ICE curves agree, so the PDP represents them well. Median over the features; see the per-feature figure.

| Method | ICE heterogeneity R_L2 — | ICE heterogeneity share — |
|---|---|---|
| PDP/ICE | 0.01 [0.008–0.012] n=5 | 0.725 [0.492–0.766] n=5 |


#### Cost

Seconds per explanation (per instance for local methods, per run for global ones).

| Method | Runtime (s) ↓ |
|---|---|
| LIME | 0.069 [0.068–0.071] n=30 |
| KernelSHAP | 0.031 [0.031–0.032] n=30 |
| IG | **0.012** [0.011–0.014] n=30 |
| KernelSHAP global | 9.63 |
| IG global | 0.144 |
| PFI | 1.88 |
| PDP/ICE | 0.96 |
| ALE | **0.126** |
| Anchors | 0.362 [0.176–0.436] n=30 |
| DiCE | 0.249 [0.244–0.258] n=30 |


### Target `label_c`

#### Ground truth

Local methods: per instance against the perturbation truth; global methods (and PDP / ALE slopes): once against the ablation truth (retraining). The two truths differ, so local and global values are not directly comparable.

| Method | NMAE ↓ | KRC ↑ |
|---|---|---|
| LIME | 0.212 [0.152–0.281] n=30 | 0 [-0.2–0.2] n=30 |
| KernelSHAP | **0.186** [0.158–0.266] n=30 | **0.2** [-0.2–0.4] n=30 |
| IG | 0.223 [0.184–0.277] n=30 | -0.05 [-0.2–0.2] n=30 |
| KernelSHAP global | 0.143 | 0.3 |
| IG global | 0.14 | 0.1 |
| PFI | **0.105** | **0.5** |
| PDP/ICE | 0.14 | 0.1 |
| ALE | 0.155 | -0.1 |


#### Fidelity

AOPCR −: lower (more negative) is better. Infidelity, AOPCR and Neighbourhood Fidelity are in units of the explained output: IG is measured on the network it explained (in classification its logit, the other methods the probability), so its values are not on the same scale as the others'. Sensitivity-n is a correlation (scale-free). Surrogate R² / agreement: how closely the network IG explained follows the user's model (not a property of IG itself).

| Method | Infidelity ↓ | AOPCR + ↑ | AOPCR − ↓ | Sensitivity-n (mean) ↑ | Neighbourhood Fidelity ↓ | Surrogate agreement ↑ |
|---|---|---|---|---|---|---|
| LIME | 0.015 [0.007–0.051] n=30 | 0.271 [-0.014–0.309] n=28 <sup>1</sup> | 0.008 [-0.471–0.065] n=29 <sup>2</sup> | 0.707 [0.555–0.816] n=30 | 0.043 [0.025–0.098] n=30 | n/a (IG only) |
| KernelSHAP | **0.013** [0.007–0.02] n=30 | **0.299** [-0.013–0.357] n=27 <sup>3</sup> | **-0.065** [-0.51–0.021] n=23 <sup>4</sup> | 0.801 [0.658–0.879] n=30 | n/a (LIME only: needs its local model g) | n/a (IG only) |
| IG | 0.179 [0.109–0.289] n=30 | 2.45 [1.17–3.59] n=28 <sup>5</sup> | -1.19 [-3.65–-0.639] n=28 <sup>6</sup> | **0.962** [0.92–0.978] n=30 | n/a (LIME only: needs its local model g) | 0.933 |

<sup>1</sup> 2 of 30 NaN: no feature with a positive attribution (K = 0) (instance 146, 273)  
<sup>2</sup> 1 of 30 NaN: no feature with a negative attribution (K = 0) (instance 179)  
<sup>3</sup> 3 of 30 NaN: no feature with a positive attribution (K = 0) (instance 146, 217, 273)  
<sup>4</sup> 7 of 30 NaN: no feature with a negative attribution (K = 0)  
<sup>5</sup> 2 of 30 NaN: no feature with a positive attribution (K = 0) (instance 146, 273)  
<sup>6</sup> 2 of 30 NaN: no feature with a negative attribution (K = 0) (instance 179, 211)  

#### Robustness

VSI: agreement of the top-p features between runs with different seeds (stochastic methods only).

| Method | Max-Sensitivity ↓ | VSI top-3 (%) ↑ | VSI top-5 (%) ↑ |
|---|---|---|---|
| LIME | 0.531 [0.077–0.738] n=30 | 100 [93.3–100] n=30 | n=0 (30 of 30 NaN: p ≥ number of features) |
| KernelSHAP | 0.17 [0.129–0.28] n=30 | n/a (exact KernelSHAP (few features): deterministic) | n/a (exact KernelSHAP (few features): deterministic) |
| IG | **0.15** [0.104–0.199] n=30 | n/a (deterministic) | n/a (deterministic) |
| PFI | n/a (needs local attributions) | 82.2 | n=0 (1 of 1 NaN: p ≥ number of features) |


#### Complexity

Sparsity: higher = importance on fewer features (simpler, not necessarily more correct).

| Method | Sparsity (Gini) ↑ | Effective Complexity (ε=5%) ↓ |
|---|---|---|
| LIME | 0.417 [0.321–0.452] n=30 | 5 [4–5] n=30 |
| KernelSHAP | 0.355 [0.277–0.446] n=30 | 4.5 [4–5] n=30 |
| IG | **0.429** [0.339–0.479] n=30 | **4** [4–4] n=30 |
| PFI | 0.28 | n/a (needs local attributions) |


#### Counterfactuals

| Method | Validity ↑ | Proximity (continuous) ↑ | Proximity (categorical) ↑ | CF Sparsity (# changed) ↓ | Justification ↑ |
|---|---|---|---|---|---|
| DiCE | 1 [1–1] n=30 | -1.08 [-1.25–-0.68] n=30 | n=0 (30 of 30 NaN: no categorical features) | 1.67 [1.33–2] n=30 | 1 [1–1] n=30 |


#### Anchors

Precision / coverage measured on the test set; 'own estimate' is what Anchors reports on its own samples (diagnostic).

| Method | Precision (test) ↑ | Coverage (test) ↑ | Rule length ↓ | Precision (own estimate) ↑ | Coverage (own estimate) ↑ |
|---|---|---|---|---|---|
| Anchors | 1 [0.9–1] n=29 <sup>1</sup> | 0.133 [0.067–0.179] n=30 | 3 [3–3] n=30 | 0.984 [0.955–1] n=30 | 0.104 [0.053–0.146] n=30 |

<sup>1</sup> 1 of 30 NaN: rule covers 0 test points → precision 0/0 (instance 217)  

#### Heterogeneity

Descriptive (no better direction): lower = the ICE curves agree, so the PDP represents them well. Median over the features; see the per-feature figure.

| Method | ICE heterogeneity R_L2 — | ICE heterogeneity share — |
|---|---|---|
| PDP/ICE | 0.011 [0.009–0.013] n=5 | 0.429 [0.395–0.675] n=5 |


#### Cost

Seconds per explanation (per instance for local methods, per run for global ones).

| Method | Runtime (s) ↓ |
|---|---|
| LIME | 0.069 [0.068–0.069] n=30 |
| KernelSHAP | 0.031 [0.031–0.032] n=30 |
| IG | **0.012** [0.011–0.014] n=30 |
| KernelSHAP global | 9.46 |
| IG global | **0.117** |
| PFI | 0.467 |
| PDP/ICE | 0.898 |
| ALE | 0.124 |
| Anchors | 0.567 [0.447–0.711] n=30 |
| DiCE | 0.249 [0.241–0.258] n=30 |



Share of the top-3 features two methods have in common ↑. Diagnostic: there is no ground truth, it shows whether the methods agree, not which one is right.

### Local methods

| Method A | Method B | Feature Agreement ↑ |
|---|---|---|
| IG | KernelSHAP | 0.667 [0.667–0.667] n=30 |
| IG | LIME | 0.667 [0.667–1] n=30 |
| KernelSHAP | LIME | 0.667 [0.667–1] n=30 |
| IG | KernelSHAP | 0.667 [0.667–1] n=30 |
| IG | LIME | 0.667 [0.667–1] n=30 |
| KernelSHAP | LIME | 0.667 [0.667–1] n=30 |
| IG | KernelSHAP | 0.667 [0.667–0.667] n=30 |
| IG | LIME | 0.667 [0.667–0.667] n=30 |
| KernelSHAP | LIME | 0.667 [0.667–0.917] n=30 |

### Global methods

| Method A | Method B | Feature Agreement ↑ |
|---|---|---|
| ALE | IG global | 0.667 |
| ALE | KernelSHAP global | 0.667 |
| ALE | PDP/ICE | 1 |
| ALE | PFI | 0.667 |
| IG global | KernelSHAP global | 0.667 |
| IG global | PDP/ICE | 0.667 |
| IG global | PFI | 1 |
| KernelSHAP global | PDP/ICE | 0.667 |
| KernelSHAP global | PFI | 0.667 |
| PDP/ICE | PFI | 0.667 |
| ALE | IG global | 0.667 |
| ALE | KernelSHAP global | 0.667 |
| ALE | PDP/ICE | 1 |
| ALE | PFI | 0.667 |
| IG global | KernelSHAP global | 1 |
| IG global | PDP/ICE | 0.667 |
| IG global | PFI | 1 |
| KernelSHAP global | PDP/ICE | 0.667 |
| KernelSHAP global | PFI | 1 |
| PDP/ICE | PFI | 0.667 |
| ALE | IG global | 1 |
| ALE | KernelSHAP global | 0.667 |
| ALE | PDP/ICE | 0.667 |
| ALE | PFI | 0.667 |
| IG global | KernelSHAP global | 0.667 |
| IG global | PDP/ICE | 0.667 |
| IG global | PFI | 0.667 |
| KernelSHAP global | PDP/ICE | 0.667 |
| KernelSHAP global | PFI | 1 |
| PDP/ICE | PFI | 0.667 |
