"""
README.md of the evaluation report: reports/<demo>/README.md shows the
tables and figures of one run with a short interpretation of each, and
reports/README.md lists the runs. GitHub renders Markdown and images, so the
reader needs no code. Called by make_report.py.

Every figure has two texts:
  - what it shows (fixed: the "what they show together" column of the
    metric-grouping table);
  - "in this demo": one sentence with the run's own numbers, computed from
    the results, so the text cannot go out of date when Stage 2 is rerun.
"""
import json
from pathlib import Path

import numpy as np

import config
from report_figures import GLOBAL_METHODS, LOCAL_METHODS, RunData, heterogeneity


def f(value, digits=2):
    """Number for the text ('–' when missing)."""
    if value is None or not np.isfinite(value):
        return "–"
    if float(value).is_integer():
        return str(int(value))
    if abs(value) >= 100:
        return f"{value:.0f}"
    return f"{value:.{digits}f}" if abs(value) >= 10 ** -digits else f"{value:.1g}"


def medians(run, metric, methods):
    """'A 0.12, B 0.34' for the methods that have the metric."""
    return ", ".join(f"{m} {f(run.median(m, metric))}" for m in methods if run.has(m, metric))


# --------------------------------------------------------------------------- #
#  Figures: title, what the figure shows, and the numbers of this run
# --------------------------------------------------------------------------- #

def in_demo_a1(run):
    undefined = int(run.values("Anchors", "anchors_precision").isna().sum())
    text = (f"Διάμεσος precision {f(run.median('Anchors', 'anchors_precision'))}, "
            f"coverage {f(run.median('Anchors', 'anchors_coverage'), 3)}, "
            f"μήκος κανόνα {f(run.median('Anchors', 'average_rule_length'), 0)}: οι κανόνες "
            f"είναι σωστοί αλλά ο καθένας αφορά λίγα σημεία του test.")
    if undefined:
        text += (f" {undefined} κανόνας/ες δεν καλύπτουν κανένα σημείο του test "
                 f"(precision 0/0, δεν εμφανίζεται).")
    return text


def in_demo_a2(run):
    return (f"Διάμεσοι: validity {f(run.median('DiCE', 'validity'))}, proximity "
            f"{f(run.median('DiCE', 'proximity_continuous'))}, sparsity "
            f"{f(run.median('DiCE', 'cf_sparsity'))} features, justification "
            f"{f(run.median('DiCE', 'justification'))}.")


def in_demo_a3(run):
    m = run.methods_with("infidelity", among=LOCAL_METHODS)
    return (f"Infidelity (διάμεσος): {medians(run, 'infidelity', m)}. Sparsity (Gini): "
            f"{medians(run, 'sparsity_gini', m)}. Effective Complexity: "
            f"{medians(run, 'effective_complexity_eps5', m)}.")


def in_demo_b1(run):
    m = run.methods_with("max_sensitivity", among=LOCAL_METHODS)
    return f"Max-Sensitivity (διάμεσος): {medians(run, 'max_sensitivity', m)}."


def in_demo_b2(run):
    loc = run.methods_with("krc", among=LOCAL_METHODS)
    glo = run.methods_with("krc", among=GLOBAL_METHODS)
    text = f"Local KRC (διάμεσος): {medians(run, 'krc', loc)}."
    if glo:
        text += f" Global KRC: {medians(run, 'krc', glo)}."
    else:
        text += " Global: χωρίς ablation truth (το μοντέλο δεν ξαναεκπαιδεύεται)."
    return text


def in_demo_b3(run):
    m = run.methods_with("vsi_top3", "max_sensitivity", among=LOCAL_METHODS)
    return (f"VSI top-3 (%): {medians(run, 'vsi_top3', m)}; Max-Sensitivity: "
            f"{medians(run, 'max_sensitivity', m)}.")


def in_demo_b4(run):
    pairs = [m for m in ("TreeSHAP", "KernelSHAP", "IG")
             if run.has(m, "krc") and run.has(f"{m} global", "krc")]
    return "Local → global KRC: " + ", ".join(
        f"{m} {f(run.median(m, 'krc'))} → {f(run.median(f'{m} global', 'krc'))}" for m in pairs) + "."


def in_demo_b5(run):
    h = heterogeneity(run)
    share = h["share"]
    text = f"Share: διάμεσος {f(share.median(), 3)}, μέσος {f(share.mean(), 3)}."
    if share.mean() > 2 * share.median():
        text += " Ο μέσος είναι πολύ πάνω από τη διάμεσο: λίγα features έχουν μεγάλο share."
    # The share is a ratio: a feature with almost no effect has nearly flat
    # ICE curves, and their small wiggles give a share near 1. The size of the
    # effect: RMS of the centered curves, sqrt(R_L2 / share) (PDP part + R_L2,
    # back in output units), as % of the largest. No threshold picks a
    # "winner": the features with a high share are listed with their effect
    rms = np.sqrt(h["r_l2"] / h["share"])
    effect = 100 * rms / rms.max()
    high = h[h["share"] > 0.5].sort_values("share", ascending=False)
    if len(high):
        text += (" Features με share > 0.5 (σε παρένθεση το μέγεθος της επίδρασής τους, RMS "
                 "των καμπυλών ως % του μεγαλύτερου): "
                 + ", ".join(f"{i} {f(r['share'])} ({effect[i]:.0f}%)" for i, r in high.iterrows())
                 + ".")
    flat = high[effect[high.index] < 10].index
    if len(flat):
        text += (f" Τα {', '.join(flat)} έχουν επίδραση < 10% του μεγαλύτερου: οι καμπύλες "
                 f"τους είναι σχεδόν επίπεδες και το share (λόγος) μεγαλώνει από μικρές "
                 f"αποκλίσεις, οπότε δεν δείχνει σημαντική αλληλεπίδραση.")
    return text


def in_demo_b6(run):
    m = run.methods_with("sensitivity_n_mean", among=LOCAL_METHODS)
    text = (f"Sensitivity-n (μέσος πάνω στο n, διάμεσος): {medians(run, 'sensitivity_n_mean', m)}. "
            f"AOPCR +: {medians(run, 'aopcr_positive', m)}.")
    if run.has("LIME", "neighbourhood_fidelity"):
        text += f" NF του LIME: {f(run.median('LIME', 'neighbourhood_fidelity'), 3)}."
    return text


def in_demo_c1(run):
    h = heterogeneity(run)
    pairs = run.summary[run.summary["record"].str.contains(" vs ", regex=False)
                        & run.summary["method"].apply(
                            lambda p: all(x in LOCAL_METHODS for x in p.split(" vs ")))]
    lo, hi = (pairs["median"].min(), pairs["median"].max()) if len(pairs) else (None, None)
    fa = ("" if lo is None else
          f"Feature Agreement των local μεθόδων: {f(lo)}." if f(lo) == f(hi) else
          f"Feature Agreement των local μεθόδων: {f(lo)}–{f(hi)}.")
    return f"Διάμεσος ICE share {f(h['share'].median(), 3)}. {fa}"


def in_demo_c2(run):
    if run.has("IG", "surrogate_agreement"):
        fid = f"συμφωνεί με το μοντέλο στο {run.median('IG', 'surrogate_agreement'):.1%} των γραμμών του test"
    else:
        fid = f"εξηγεί R² = {f(run.median('IG', 'surrogate_r2'))} των προβλέψεων του μοντέλου"
    return (f"Το δίκτυο του IG {fid}, αλλά το local KRC του IG είναι "
            f"{f(run.median('IG', 'krc'))} (LIME {f(run.median('LIME', 'krc'))}, "
            f"TreeSHAP {f(run.median('TreeSHAP', 'krc'))}): ίδιες απαντήσεις δεν σημαίνει ίδιοι λόγοι.")


def in_demo_c3(run):
    quality = "krc" if run.methods_with("krc") else "sensitivity_n_mean"
    timed = [m for m in run.record if run.has(m, "runtime_seconds") and run.has(m, quality)]
    loc = [m for m in timed if m in LOCAL_METHODS]
    glo = [m for m in timed if m not in LOCAL_METHODS]
    parts = []
    for name, group in (("local (s ανά instance)", loc), ("global (s ανά run)", glo)):
        if group:
            fastest = min(group, key=lambda m: run.median(m, "runtime_seconds"))
            slowest = max(group, key=lambda m: run.median(m, "runtime_seconds"))
            parts.append(f"{name}: ταχύτερη {fastest} ({f(run.median(fastest, 'runtime_seconds'), 3)} s), "
                         f"πιο αργή {slowest} ({f(run.median(slowest, 'runtime_seconds'), 3)} s)")
    label = "KRC" if quality == "krc" else "Sensitivity-n (χωρίς ground truth στο demo)"
    return f"Ποιότητα: {label}. " + "; ".join(parts) + "."


# figure function name -> (group, title, what it shows, in-demo sentence)
FIGURE_TEXT = {
    "fig_a1_anchors": ("A", "Anchors: precision, coverage, μήκος κανόνα",
        "Ένας κανόνας με υψηλή precision αλλά μικρό coverage είναι σωστός, αλλά αφορά "
        "ελάχιστες περιπτώσεις. Συχνά πιο μακρύς κανόνας σημαίνει μεγαλύτερη precision "
        "και μικρότερο coverage.", in_demo_a1),
    "fig_a2_dice": ("A", "DiCE: validity, proximity, sparsity, justification",
        "Validity vs proximity: όσο πιο κοντά στο x ψάχνει, τόσο πιο δύσκολα φτάνει τον "
        "στόχο. Proximity: μεγαλύτερο = καλύτερο (αρνητική απόσταση). Sparsity: μικρότερο "
        "= καλύτερο. Justification: αν τα counterfactuals στηρίζονται σε πραγματικά δεδομένα.",
        in_demo_a2),
    "fig_a3_fidelity_simplicity": ("A", "Infidelity vs Sparsity (Gini) / Effective Complexity",
        "Πιστότητα vs απλότητα: μια εξήγηση με λίγα features είναι εύκολη, αλλά μπορεί να "
        "μην είναι πιστή στο μοντέλο. Αν το μοντέλο εξαρτάται πράγματι από λίγα features, "
        "μια εξήγηση μπορεί να είναι και συμπαγής και πιστή.", in_demo_a3),
    "fig_b1_infidelity_maxsens": ("B", "Infidelity vs Max-Sensitivity",
        "Πιστότητα vs σταθερότητα: μόνο η σταθερότητα δεν αρκεί (μια σταθερή εξήγηση είναι "
        "τέλεια σταθερή αλλά άχρηστη). Οι Yeh et al. δείχνουν ότι τα δύο μπορούν να "
        "βελτιωθούν μαζί.", in_demo_b1),
    "fig_b2_nmae_krc": ("B", "NMAE vs KRC",
        "Σωστές τιμές (NMAE) vs σωστή σειρά των features (KRC).", in_demo_b2),
    "fig_b3_vsi_maxsens": ("B", "VSI vs Max-Sensitivity",
        "Σταθερότητα όταν ξανατρέχει η μέθοδος (VSI) vs σταθερότητα όταν αλλάζει λίγο το "
        "instance (Max-Sensitivity).", in_demo_b3),
    "fig_b4_local_global_krc": ("B", "Local vs global KRC",
        "Η μέθοδος μπορεί να βρίσκει τα σημαντικά features συνολικά αλλά όχι ανά instance. "
        "Το local ground truth είναι διαταραχή γύρω από το x, το global είναι ablation με "
        "επανεκπαίδευση: η διαφορά μπορεί να οφείλεται και στο ότι μετράμε απέναντι σε "
        "διαφορετικό «σωστό».", in_demo_b4),
    "fig_b5_heterogeneity": ("B", "R_L2 vs heterogeneity share",
        "Απόλυτη vs σχετική ετερογένεια: το R_L2 μεγαλώνει με το μέγεθος της επίδρασης "
        "του feature, το share όχι.", in_demo_b5),
    "fig_b6_fidelity_views": ("B", "Infidelity, Feature Deletion, Sensitivity-n, NF",
        "Τέσσερις όψεις της πιστότητας: ποσοτική ακρίβεια των τιμών (Infidelity), σωστή "
        "σειρά των features (Feature Deletion), συσχέτιση αθροίσματος attributions με την "
        "πτώση της πρόβλεψης (Sensitivity-n), και για το LIME πόσο καλά μιμείται το τοπικό "
        "γραμμικό μοντέλο το πραγματικό (NF). Αν διαφωνούν, η μέθοδος είναι πιστή με έναν "
        "τρόπο αλλά όχι με άλλον.", in_demo_b6),
    "fig_c1_heterogeneity_agreement": ("C", "Heterogeneity share vs Feature Agreement",
        "Χαμηλό share = λίγες αλληλεπιδράσεις, άρα οι μέθοδοι αναμένεται να συμφωνούν. "
        "Υψηλό share = η διαφωνία είναι αναμενόμενη, όχι λάθος μιας μεθόδου. Άλλες αιτίες "
        "διαφωνίας: διαφορετικό background ή baseline, συσχετισμένα features, και στο IG "
        "ένα άλλο μοντέλο.", in_demo_c1),
    "fig_c2_surrogate": ("C", "Surrogate fidelity vs οι μετρικές του IG",
        "Αν το δίκτυο που εξηγεί το IG δεν μιμείται καλά το μοντέλο, οι μετρικές του IG "
        "αφορούν άλλο μοντέλο.", in_demo_c2),
    "fig_c3_runtime_quality": ("C", "Runtime vs ποιότητα",
        "Το κόστος για κάθε επίπεδο ποιότητας. Local και global δεν συγκρίνονται άμεσα: "
        "διαφορετικό ground truth, και χρόνος ανά instance έναντι χρόνου ανά run.",
        in_demo_c3),
}

GROUPS = {"A": "Ομάδα A · Ανταγωνίζονται (trade-offs)",
          "B": "Ομάδα B · Συμπληρώνουν η μία την άλλη",
          "C": "Ομάδα Γ · Η μία εξηγεί την άλλη"}

MISSING_REASON = {
    "fig_a1_anchors": "τα Anchors τρέχουν μόνο σε classification",
    "fig_a2_dice": "δεν υπάρχουν αποτελέσματα DiCE",
    "fig_b3_vsi_maxsens": "καμία στοχαστική local μέθοδος με VSI",
    "fig_b4_local_global_krc": "δεν υπάρχει global KRC (χωρίς ablation truth: το μοντέλο "
                               "δεν ξαναεκπαιδεύεται)",
    "fig_c2_surrogate": "το IG εξηγεί το ίδιο το μοντέλο (δεν υπάρχει άλλο δίκτυο)",
}


# --------------------------------------------------------------------------- #
#  Limitations of the run, computed from its files
# --------------------------------------------------------------------------- #

def task_type(results_dir, run):
    """The target's task type, saved by Stage 2 (run_info.json). Results of an
    older Stage 2 without that file: classification if Anchors ran (Anchors
    runs only for classification)."""
    info = Path(results_dir) / "evaluation_results" / "run_info.json"
    if info.exists():
        with open(info, encoding="utf-8") as fh:
            saved = json.load(fh).get("task_type", {})
        if run.target in saved:
            return saved[run.target]
    return "classification" if run.has("Anchors", "anchors_precision") else "regression"


def limitations(results_dir, run):
    notes = []
    classification = task_type(results_dir, run) == "classification"
    settings = Path(results_dir) / "evaluation_inputs" / "run_settings.json"
    if settings.exists():
        with open(settings, encoding="utf-8") as fh:
            s = json.load(fh)
        idx = np.asarray(s.get("eval_instance_idx", {}).get(run.target, []))
        n_rows = s.get("n_rows")
        if len(idx) and n_rows:
            # Same split as evaluation.prepare_eval_data
            split = (int(config.eval_test_start) if config.eval_test_start is not None
                     else n_rows - max(1, int(round(0.2 * n_rows))))
            n_train = int((idx < split).sum())
            if n_train:
                notes.append(
                    f"**{n_train} από τα {len(idx)} instances που αξιολογούνται είναι γραμμές "
                    f"εκπαίδευσης** (test = γραμμές {split}–{n_rows - 1}). Σε αυτές το μοντέλο "
                    f"έχει σχεδόν μηδενικό σφάλμα, οπότε το local ground truth (perturbation) "
                    f"μετράει την ευαισθησία γύρω από απομνημονευμένα σημεία. Μελλοντική "
                    f"επέκταση: επιλογή μόνο από το test set.")
    if not run.methods_with("krc", among=GLOBAL_METHODS):
        notes.append("Δεν υπάρχει **ablation truth**: το μοντέλο (PyTorch) δεν "
                     "ξαναεκπαιδεύεται από το framework, οπότε οι global μέθοδοι δεν έχουν NMAE/KRC.")
    elif classification:
        notes.append("Στο classification το **ablation truth** (επανεκπαίδευση, 1 − accuracy) "
                     "είναι χοντροκομμένο: κάθε τιμή είναι πολλαπλάσιο του 1/(μέγεθος test) και "
                     "πολλά features ισοπαλούν, οπότε το global KRC κρίνεται από διαφορές λίγων λαθών.")
    if run.has("IG", "surrogate_agreement") or run.has("IG", "surrogate_r2"):
        notes.append("Το **IG εξηγεί ένα άλλο δίκτυο**, όχι το μοντέλο: οι μετρικές του αφορούν "
                     "εκείνο το δίκτυο (βλ. C2).")
    if run.has("IG", "infidelity") and classification:
        notes.append("Στο classification το IG μετριέται στο **logit** του δικτύου του, οι άλλες "
                     "μέθοδοι στην πιθανότητα: Infidelity, AOPCR και NF του IG δεν είναι στην ίδια "
                     "κλίμακα (δεν συμμετέχει στο bold αυτών των στηλών).")
    return notes


# --------------------------------------------------------------------------- #

def embed(md_text, level_shift=1):
    """A Markdown file inside the README: drop its H1, shift its headings."""
    lines = md_text.splitlines()
    if lines and lines[0].startswith("# "):
        lines = lines[1:]
    return "\n".join(("#" * level_shift + l) if l.startswith("#") else l for l in lines)


def write_readme(results_dir, out_dir, summary, per_instance, figures):
    """reports/<demo>/README.md"""
    demo = Path(results_dir).name
    out = Path(out_dir) / demo
    tables = out / "tables"
    text = [f"# Αξιολόγηση μεθόδων XAI: `{demo}`", "",
            "Αναφορά που παράγεται αυτόματα από τα αποτελέσματα του Stage 2 "
            f"(`{Path(results_dir).as_posix()}/evaluation_results/`) με `python make_report.py`. "
            "Οι αριθμοί στο κείμενο υπολογίζονται από τα αποτελέσματα, δεν γράφονται με το χέρι.", "",
            "## Πώς διαβάζεται", "",
            "- **Πίνακες:** `διάμεσος [Q1–Q3] n`. Το IQR (Q1–Q3) είναι το μεσαίο 50% των "
            "instances, άρα δείχνει πόσο ποικίλλει η μετρική από instance σε instance. Global "
            "μέθοδοι: μία τιμή (n = 1).",
            "- **↑ / ↓**: προς τα πού είναι καλύτερα. **—**: περιγραφική μετρική.",
            "- **Bold**: η καλύτερη διάμεσος της στήλης (local με local, global με global).",
            "- **n/a (λόγος)**: η μετρική δεν ορίζεται για τη μέθοδο. Υποσημειώσεις: γιατί "
            "κάποια instances δεν έχουν τιμή (n < 30).",
            "- **Figures:** μικρά ημιδιάφανα σημεία = instances, μεγάλο σημείο με λευκό "
            "περίγραμμα ή μαύρη γραμμή = διάμεσος. Κάθε μέθοδος έχει το ίδιο χρώμα και σχήμα "
            "σε όλα τα figures.", ""]

    multi = len(figures) > 1
    for target, made in figures.items():
        run = RunData(summary, per_instance, target)
        if multi:
            text += [f"## Target `{target}`", ""]
        h = "###" if multi else "##"
        notes = limitations(results_dir, run)
        if notes:
            text += [f"{h} Περιορισμοί αυτού του demo", ""] + [f"- {n}" for n in notes] + [""]

        for group, title in GROUPS.items():
            items = [(name, path) for name, path in made.items()
                     if path is not None and FIGURE_TEXT[name][0] == group]
            if not items:
                continue
            text += [f"{h} {title}", ""]
            for name, path in items:
                _, fig_title, shows, in_demo = FIGURE_TEXT[name]
                rel = Path(path).relative_to(out).as_posix()
                try:
                    numbers = in_demo(run)
                except Exception as exc:          # the text must not stop the report
                    numbers = f"(δεν υπολογίστηκε: {type(exc).__name__})"
                code = Path(path).stem.split("_")[0]          # A1, B4, ... as in the figure
                text += [f"{h}# {code} · {fig_title}", "", f"![{fig_title}]({rel})", "",
                         f"**Τι δείχνει:** {shows}", "", f"**Σε αυτό το demo:** {numbers}", ""]
        missing = [name for name, path in made.items() if path is None]
        if missing:
            text += [f"{h} Figures που δεν παράγονται εδώ", ""]
            text += [f"- {FIGURE_TEXT[n][1]}: {MISSING_REASON.get(n, 'δεν υπάρχουν δεδομένα')}"
                     for n in missing] + [""]

    text += ["## Πίνακες", "",
             "Ίδιοι αριθμοί σε CSV για έλεγχο: [tables/overview.csv](tables/overview.csv), "
             "[tables/feature_agreement.csv](tables/feature_agreement.csv); τιμές ανά instance: "
             f"`{Path(results_dir).as_posix()}/evaluation_results/metrics_per_instance.csv`.", ""]
    text += [embed((tables / "overview.md").read_text(encoding="utf-8"), 1), ""]
    fa = tables / "feature_agreement.md"
    if fa.exists() and fa.read_text(encoding="utf-8").strip():
        text += [embed(fa.read_text(encoding="utf-8"), 1)]
    (out / "README.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    return out / "README.md"


def write_index(out_dir, demos):
    """reports/README.md: one line per run."""
    lines = ["# Αναφορές αξιολόγησης", "",
             "Μία αναφορά ανά demo (πίνακες, figures και ερμηνεία). Παράγονται με "
             "`python make_report.py` από τα αποτελέσματα του Stage 2.", ""]
    lines += [f"- [{d}]({d}/README.md)" for d in sorted(demos)]
    (Path(out_dir) / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
