"""
Report of the evaluation results (Stage 2 output) as tables, for readers who
do not run the code.

    python make_report.py                          # every run in outputs/final_runs
    python make_report.py --results outputs/final_runs --out reports

For every run folder <results>/<demo>/evaluation_results/ it writes
reports/<demo>/README.md (tables + figures + interpretation, rendered by
GitHub), reports/<demo>/figures/*.png, reports/README.md (index) and
reports/<demo>/tables/:
    overview.csv           every method x metric: median, Q1, Q3, n (or why
                           the metric does not apply): for checking
    overview.md            the same, one Markdown table per metric category,
                           median [IQR] n and an arrow for the better direction
    feature_agreement.csv / .md   Feature Agreement of every pair of methods
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from report_figures import make_figures
from report_readme import write_index, write_readme

# --------------------------------------------------------------------------- #
#  What every metric is: label, better direction, category
#  (directions as stated in the docstrings of xai_assessment/)
# --------------------------------------------------------------------------- #

UP, DOWN, NONE = "↑", "↓", "—"

# metric -> (label, direction, category); the order is the order of the tables
METRICS = {
    "nmae":                       ("NMAE", DOWN, "Ground truth"),
    "krc":                        ("KRC", UP, "Ground truth"),
    "infidelity":                 ("Infidelity", DOWN, "Fidelity"),
    "aopcr_positive":             ("AOPCR +", UP, "Fidelity"),
    "aopcr_negative":             ("AOPCR −", DOWN, "Fidelity"),
    "sensitivity_n_mean":         ("Sensitivity-n (mean)", UP, "Fidelity"),
    "neighbourhood_fidelity":     ("Neighbourhood Fidelity", DOWN, "Fidelity"),
    "surrogate_r2":               ("Surrogate R²", UP, "Fidelity"),
    "surrogate_agreement":        ("Surrogate agreement", UP, "Fidelity"),
    "max_sensitivity":            ("Max-Sensitivity", DOWN, "Robustness"),
    "vsi_top3":                   ("VSI top-3 (%)", UP, "Robustness"),
    "vsi_top5":                   ("VSI top-5 (%)", UP, "Robustness"),
    "sparsity_gini":              ("Sparsity (Gini)", UP, "Complexity"),
    "effective_complexity_eps5":  ("Effective Complexity (ε=5%)", DOWN, "Complexity"),
    "validity":                   ("Validity", UP, "Counterfactuals"),
    "proximity_continuous":       ("Proximity (continuous)", UP, "Counterfactuals"),
    "proximity_categorical":      ("Proximity (categorical)", UP, "Counterfactuals"),
    "cf_sparsity":                ("CF Sparsity (# changed)", DOWN, "Counterfactuals"),
    "justification":              ("Justification", UP, "Counterfactuals"),
    "anchors_precision":          ("Precision (test)", UP, "Anchors"),
    "anchors_coverage":           ("Coverage (test)", UP, "Anchors"),
    "average_rule_length":        ("Rule length", DOWN, "Anchors"),
    "anchors_own_precision":      ("Precision (own estimate)", UP, "Anchors"),
    "anchors_own_coverage":       ("Coverage (own estimate)", UP, "Anchors"),
    "ice_heterogeneity":          ("ICE heterogeneity R_L2", NONE, "Heterogeneity"),
    "ice_heterogeneity_share":    ("ICE heterogeneity share", NONE, "Heterogeneity"),
    "runtime_seconds":            ("Runtime (s)", DOWN, "Cost"),
}

CATEGORY_NOTES = {
    "Ground truth": "Local methods: per instance against the perturbation truth; "
                    "global methods (and PDP / ALE slopes): once against the "
                    "ablation truth (retraining). The two truths differ, so local "
                    "and global values are not directly comparable.",
    "Fidelity": "AOPCR −: lower (more negative) is better. Infidelity, AOPCR and "
                "Neighbourhood Fidelity are in units of the explained output: IG "
                "is measured on the network it explained (in classification its "
                "logit, the other methods the probability), so its values are not "
                "on the same scale as the others'. Sensitivity-n is a correlation "
                "(scale-free). Surrogate R² / agreement: how closely the network IG "
                "explained follows the user's model (not a property of IG itself).",
    "Robustness": "VSI: agreement of the top-p features between runs with "
                  "different seeds (stochastic methods only).",
    "Complexity": "Sparsity: higher = importance on fewer features (simpler, "
                  "not necessarily more correct).",
    "Anchors": "Precision / coverage measured on the test set; 'own estimate' "
               "is what Anchors reports on its own samples (diagnostic).",
    "Heterogeneity": "Descriptive (no better direction): lower = the ICE curves "
                     "agree, so the PDP represents them well. Median over the "
                     "features; see the per-feature figure.",
    "Cost": "Seconds per explanation (per instance for local methods, per run "
            "for global ones).",
}

METHOD_ORDER = ["LIME", "TreeSHAP", "KernelSHAP", "IG", "TreeSHAP global",
                "KernelSHAP global", "IG global", "PFI", "PDP/ICE", "ALE",
                "Anchors", "DiCE"]

LOCAL = {"LIME", "TreeSHAP", "KernelSHAP", "IG"}
GLOBAL_IMPORTANCE = {"TreeSHAP global", "KernelSHAP global", "IG global", "PFI",
                     "PDP/ICE", "ALE"}
LOCAL_ONLY = {"infidelity", "aopcr_positive", "aopcr_negative", "sensitivity_n_mean",
              "max_sensitivity", "effective_complexity_eps5"}
COUNTERFACTUAL = {"validity", "proximity_continuous", "proximity_categorical",
                  "cf_sparsity", "justification"}


def not_applicable_reason(method, metric):
    """Why a metric is not computed for a method (None = it applies)."""
    if metric == "runtime_seconds":
        return None
    if metric in ("nmae", "krc"):
        return None if method in LOCAL | GLOBAL_IMPORTANCE else "no feature importance"
    if metric in LOCAL_ONLY:
        return None if method in LOCAL else "needs local attributions"
    if metric == "sparsity_gini":
        if method in LOCAL or method == "PFI":
            return None
        if method.endswith(" global"):
            return "see the local version"
        return "no attribution vector"
    if metric == "neighbourhood_fidelity":
        return None if method == "LIME" else "LIME only: needs its local model g"
    if metric.startswith("surrogate_"):
        return None if method == "IG" else "IG only"
    if metric.startswith("vsi_"):
        return None if method in ("LIME", "KernelSHAP", "PFI") else "deterministic"
    if metric in COUNTERFACTUAL:
        return None if method == "DiCE" else "DiCE only"
    if metric.startswith("anchors_") or metric == "average_rule_length":
        return None if method == "Anchors" else "Anchors only"
    if metric.startswith("ice_"):
        return None if method == "PDP/ICE" else "needs ICE curves"
    return None


def missing_reason(method, metric, record_metrics):
    """Why a metric that applies to the method has no result in this run
    (record_metrics: the metrics the record does have)."""
    if metric in ("nmae", "krc") and method not in LOCAL:
        return "no ablation truth (model cannot be retrained)"
    if metric.startswith("vsi_") and method == "KernelSHAP":
        return "exact KernelSHAP (few features): deterministic"
    if metric.startswith("surrogate_"):
        if {"surrogate_r2", "surrogate_agreement"} & set(record_metrics):
            return "other task type"
        return "IG explains the model itself"
    return "not in the results"


# Why single values of a metric can be NaN (for the footnotes)
NAN_REASONS = {
    "anchors_precision": "rule covers 0 test points → precision 0/0",
    "aopcr_positive": "no feature with a positive attribution (K = 0)",
    "aopcr_negative": "no feature with a negative attribution (K = 0)",
    "max_sensitivity": "all-zero explanation",
    "vsi_top3": "p ≥ number of features",
    "vsi_top5": "p ≥ number of features",
    "proximity_categorical": "no categorical features",
    "nmae": "instance without a true target value",
    "krc": "instance without a true target value",
}


# --------------------------------------------------------------------------- #
#  Reading the results and computing the cells
# --------------------------------------------------------------------------- #

def load_run(results_dir):
    """metrics.csv, metrics_per_instance.csv and the metric errors of metrics.json."""
    folder = Path(results_dir) / "evaluation_results"
    summary = pd.read_csv(folder / "metrics.csv")
    per_instance = pd.read_csv(folder / "metrics_per_instance.csv")
    with open(folder / "metrics.json", encoding="utf-8") as f:
        raw = json.load(f)
    errors = {}
    for target, records in raw.items():
        for record, results in records.items():
            for name, value in results.items():
                if isinstance(value, dict) and "error" in value:
                    errors[(target, record, name)] = value["error"]
    return summary, per_instance, errors


def cell_stats(values):
    """median, Q1, Q3, n (non-NaN) and the number of items (incl. NaN)."""
    values = np.asarray(values, dtype=float)
    kept = values[~np.isnan(values)]
    if kept.size == 0:
        return {"median": np.nan, "q1": np.nan, "q3": np.nan, "n": 0, "n_items": values.size}
    q1, median, q3 = np.percentile(kept, [25, 50, 75])
    return {"median": median, "q1": q1, "q3": q3, "n": int(kept.size), "n_items": int(values.size)}


def nan_note(metric, rows, per_instance_target):
    """Footnote for the NaN values of one cell (rows: its per-instance rows)."""
    n_nan = int(rows["value"].isna().sum())
    if n_nan == 0:
        return ""
    reason = NAN_REASONS.get(metric, "metric undefined")
    if metric == "anchors_precision":
        # Check the explanation: the coverage of the same instances is 0
        cov = per_instance_target[(per_instance_target["record"] == rows["record"].iloc[0])
                                  & (per_instance_target["metric"] == "anchors_coverage")]
        nan_idx = rows.loc[rows["value"].isna(), "instance_idx"]
        zero_cov = cov[cov["instance_idx"].isin(nan_idx) & (cov["value"] == 0)]
        if len(zero_cov) != n_nan:
            reason = "precision undefined"
    which = rows.loc[rows["value"].isna(), "instance_idx"].dropna().astype(int).tolist()
    where = f" (instance {', '.join(map(str, which))})" if which and len(which) <= 3 else ""
    return f"{n_nan} of {len(rows)} NaN: {reason}{where}"


def overview(summary, per_instance, errors):
    """One row per (target, method, metric of METRICS): status, numbers, note."""
    rows = []
    single = summary[~summary["record"].str.contains(" vs ", regex=False)]
    for target, records in single.groupby("target", sort=False):
        target = str(target)
        pi_target = per_instance[per_instance["target"].astype(str) == target]
        record_of = dict(zip(records["method"], records["record"]))
        methods = sorted(record_of, key=lambda m: (METHOD_ORDER.index(m)
                                                   if m in METHOD_ORDER else 99, m))
        for method in methods:
            record = record_of[method]
            for metric, (label, direction, category) in METRICS.items():
                row = {"target": target, "method": method, "record": record,
                       "category": category, "metric": metric, "label": label,
                       "direction": direction}
                reason = not_applicable_reason(method, metric)
                cell = pi_target[(pi_target["record"] == record) & (pi_target["metric"] == metric)]
                error = next((e for (t, r, _), e in errors.items()
                              if t == target and r == record), None)
                if reason is not None:
                    row.update(status="n/a", note=reason)
                elif len(cell):
                    stats = cell_stats(cell["value"])
                    row.update(status="ok" if stats["n"] else "all NaN", **stats,
                               note=nan_note(metric, cell, pi_target))
                elif error is not None:
                    row.update(status="error", note=error)
                else:
                    record_metrics = pi_target.loc[pi_target["record"] == record, "metric"]
                    row.update(status="n/a",
                               note=missing_reason(method, metric, record_metrics.unique()))
                rows.append(row)
    columns = ["target", "category", "method", "record", "metric", "label", "direction",
               "status", "median", "q1", "q3", "n", "n_items", "note"]
    return pd.DataFrame(rows).reindex(columns=columns)


# --------------------------------------------------------------------------- #
#  Formatting
# --------------------------------------------------------------------------- #

def fmt(value):
    """3 significant digits, no scientific notation for ordinary values."""
    if value is None or np.isnan(value):
        return ""
    if value == 0:
        return "0"
    if abs(value) >= 1e5:
        return f"{value:.2e}"
    if abs(value) >= 1:
        return f"{value:.3g}"
    if abs(value) >= 1e-3:
        return f"{value:.3f}".rstrip("0").rstrip(".")
    return f"{value:.1g}"            # e.g. -0.0003


# Metrics in units of the explained output: IG is measured on its own network
# (logit in classification), so it is not ranked against the other methods
UNIT_DEPENDENT = {"infidelity", "aopcr_positive", "aopcr_negative", "neighbourhood_fidelity"}


def best_methods(c_table, metric):
    """The methods whose median is the best of the column, compared only
    within comparable groups: local methods with local, global with global
    (different n and ground truth), IG left out of UNIT_DEPENDENT metrics.
    Ties (same shown value) are all best; a group of one has no best."""
    direction = METRICS[metric][1]
    if direction == NONE:
        return set()
    cells = c_table[(c_table["metric"] == metric) & (c_table["status"] == "ok")]
    if metric in UNIT_DEPENDENT:
        cells = cells[cells["method"] != "IG"]
    best = set()
    for _, group in cells.groupby(cells["method"].isin(LOCAL | {"Anchors", "DiCE"})):
        if len(group) < 2:
            continue
        target = group["median"].max() if direction == UP else group["median"].min()
        best |= set(group.loc[group["median"].map(fmt) == fmt(target), "method"])
    return best


def format_cell(row, footnotes, bold=False):
    """median [Q1–Q3] n=…, or the status with its reason; the median in bold
    when it is the best of its column (best_methods)."""
    if row["status"] == "n/a":
        return f"n/a ({row['note']})"
    if row["status"] == "error":
        return "error"
    if row["status"] == "all NaN":
        return f"n=0 ({row['note']})"
    median = f"**{fmt(row['median'])}**" if bold else fmt(row["median"])
    if row["n_items"] == 1:
        text = median
    else:
        text = f"{median} [{fmt(row['q1'])}–{fmt(row['q3'])}] n={int(row['n'])}"
    if isinstance(row["note"], str) and row["note"]:
        footnotes.append(row["note"])
        text += f" <sup>{len(footnotes)}</sup>"
    return text


def markdown_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c).replace("|", "\\|") for c in r) + " |" for r in rows]
    return "\n".join(lines)


def overview_markdown(table, demo):
    """One Markdown table per category: rows = methods with at least one
    applicable metric of that category, columns = its metrics."""
    out = [f"# Evaluation overview: {demo}", "",
           "Cells: **median [Q1–Q3] n** over the explained instances (local "
           "methods) or a single value (global methods, n = 1). IQR = Q1–Q3, "
           "the middle 50% of the instances. "
           f"{UP} higher is better, {DOWN} lower is better, {NONE} descriptive. "
           "n/a: the metric is not defined for that method (reason in brackets). "
           "**Bold**: best median of the column, local methods compared with "
           "local and global with global; IG is not ranked in Infidelity, AOPCR "
           "and Neighbourhood Fidelity (measured on its own network).", ""]
    multi_target = table["target"].nunique() > 1
    for target, t_table in table.groupby("target", sort=False):
        if multi_target:
            out += [f"## Target `{target}`", ""]
        for category in dict.fromkeys(c for _, _, c in METRICS.values()):
            c_table = t_table[t_table["category"] == category]
            applicable = c_table[c_table["status"] != "n/a"]["method"].unique()
            if len(applicable) == 0:
                continue
            c_table = c_table[c_table["method"].isin(applicable)]
            # Drop metrics that apply to no method of this run
            metrics = [m for m in dict.fromkeys(c_table["metric"])
                       if (c_table[c_table["metric"] == m]["status"] != "n/a").any()]
            footnotes = []
            header = ["Method"] + [f"{METRICS[m][0]} {METRICS[m][1]}" for m in metrics]
            best = {m: best_methods(c_table, m) for m in metrics}
            body = []
            for method in dict.fromkeys(c_table["method"]):
                cells = c_table[c_table["method"] == method].set_index("metric")
                body.append([method] + [format_cell(cells.loc[m], footnotes, method in best[m])
                                        for m in metrics])
            level = "###" if multi_target else "##"
            out += [f"{level} {category}", ""]
            if category in CATEGORY_NOTES:
                out += [CATEGORY_NOTES[category], ""]
            out += [markdown_table(header, body), ""]
            out += [f"<sup>{i}</sup> {note}  " for i, note in enumerate(footnotes, 1)]
            out += [""]
    return "\n".join(out)


def feature_agreement(summary, per_instance):
    """Feature Agreement of every pair of records: one row per pair."""
    pairs = summary[summary["record"].str.contains(" vs ", regex=False)]
    rows = []
    for _, p in pairs.iterrows():
        cell = per_instance[(per_instance["target"].astype(str) == str(p["target"]))
                            & (per_instance["record"] == p["record"])
                            & (per_instance["metric"] == p["metric"])]
        stats = cell_stats(cell["value"]) if len(cell) else cell_stats([p["median"]])
        a, b = p["method"].split(" vs ")
        rows.append({"target": p["target"], "method_a": a, "method_b": b,
                     "scope": "local" if stats["n_items"] > 1 else "global",
                     "metric": p["metric"], **stats})
    return pd.DataFrame(rows)


def feature_agreement_markdown(fa):
    if fa.empty:
        return ""
    k = fa["metric"].iloc[0].replace("feature_agreement_top", "")
    out = [f"# Feature Agreement (top-{k})", "",
           f"Share of the top-{k} features two methods have in common {UP}. "
           "Diagnostic: there is no ground truth, it shows whether the methods "
           "agree, not which one is right.", ""]
    for scope, group in fa.groupby("scope", sort=False):
        body = [[r["method_a"], r["method_b"],
                 fmt(r["median"]) if r["n_items"] == 1 else
                 f"{fmt(r['median'])} [{fmt(r['q1'])}–{fmt(r['q3'])}] n={r['n']}"]
                for _, r in group.iterrows()]
        out += [f"## {scope.capitalize()} methods", "",
                markdown_table(["Method A", "Method B", f"Feature Agreement {UP}"], body), ""]
    return "\n".join(out)


# --------------------------------------------------------------------------- #

def report_tables(results_dir, out_dir):
    """Write the tables of one run; returns the overview table."""
    demo = Path(results_dir).name
    summary, per_instance, errors = load_run(results_dir)
    folder = Path(out_dir) / demo / "tables"
    folder.mkdir(parents=True, exist_ok=True)

    table = overview(summary, per_instance, errors)
    table.to_csv(folder / "overview.csv", index=False)
    (folder / "overview.md").write_text(overview_markdown(table, demo), encoding="utf-8")

    fa = feature_agreement(summary, per_instance)
    fa.to_csv(folder / "feature_agreement.csv", index=False)
    (folder / "feature_agreement.md").write_text(feature_agreement_markdown(fa), encoding="utf-8")

    figures = make_figures(summary, per_instance, Path(out_dir) / demo)
    write_readme(results_dir, out_dir, summary, per_instance, figures)
    return table, figures


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=Path("outputs/final_runs"),
                        help="folder with one run folder per demo (default: %(default)s)")
    parser.add_argument("--out", type=Path, default=Path("reports"),
                        help="report folder (default: %(default)s)")
    args = parser.parse_args()

    runs = sorted(p.parent.parent for p in args.results.glob("*/evaluation_results/metrics.csv"))
    if not runs:
        raise SystemExit(f"No evaluation results in {args.results}")
    done = []
    for run in runs:
        if not (run / "evaluation_results" / "metrics_per_instance.csv").exists():
            print(f"[SKIP] {run.name}: no metrics_per_instance.csv (rerun Stage 2)")
            continue
        table, figures = report_tables(run, args.out)
        counts = table["status"].value_counts().to_dict()
        n_figures = sum(p is not None for f in figures.values() for p in f.values())
        print(f"{run.name}: {counts}, {n_figures} figures -> {(args.out / run.name).resolve()}")
        done.append(run.name)
    write_index(args.out, done)


if __name__ == "__main__":
    main()
