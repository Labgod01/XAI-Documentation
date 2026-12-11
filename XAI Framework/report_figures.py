"""
Figures of the evaluation report: one figure per row of the metric-grouping
table (A: trade-offs, B: complementary metrics, C: one explains the other).
Called by make_report.py; every function takes a RunData and the output
folder and returns the PNG path, or None when the run has no data for it.

Conventions (the same in every figure):
  - one fixed colour and marker per method family (TreeSHAP and TreeSHAP
    global share the colour, the global one has its own marker), so a method
    is recognised across figures; identity never relies on colour alone
    (marker + legend or direct label)
  - small translucent points = explained instances; large point with a white
    ring = the method's median
  - one scale per axis: metrics with different units go to separate panels
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

# Reference categorical palette (light mode); colour follows the method
COLORS = {
    "LIME": "#257de0", "TreeSHAP": "#f47230", "KernelSHAP": "#00b894",
    "IG": "#6a4ce2", "PFI": "#008a17", "PDP/ICE": "#ee7fac", "ALE": "#ec4647",
    "Anchors": "#257de0", "DiCE": "#257de0",
}
MARKERS = {
    "LIME": "o", "TreeSHAP": "s", "KernelSHAP": "^", "IG": "v",
    "TreeSHAP global": "D", "KernelSHAP global": "D", "IG global": "D",
    "PFI": "P", "PDP/ICE": "X", "ALE": "*", "Anchors": "o", "DiCE": "o",
}
LOCAL_METHODS = ["LIME", "TreeSHAP", "KernelSHAP", "IG"]
GLOBAL_METHODS = ["TreeSHAP global", "KernelSHAP global", "IG global", "PFI", "PDP/ICE", "ALE"]

TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
SEQ_BLUE = "Blues"           # sequential: one hue, light -> dark


def msize(method, size):
    """Marker area; the star needs more area to look as big as the others."""
    return size * 1.8 if MARKERS.get(method) == "*" else size


def color(method):
    return COLORS.get(method.replace(" global", ""), "#666666")


def style():
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 150, "font.size": 9,
        "axes.edgecolor": TEXT_2, "axes.labelcolor": TEXT, "axes.titlesize": 10,
        "axes.titleweight": "bold", "axes.titlecolor": TEXT,
        "xtick.color": TEXT_2, "ytick.color": TEXT_2,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.axisbelow": True, "legend.frameon": False,
        "lines.linewidth": 2,
    })


class RunData:
    """The results of one run (one target), shaped for plotting."""

    def __init__(self, summary, per_instance, target):
        self.target = str(target)
        self.summary = summary[summary["target"].astype(str) == self.target]
        self.pi = per_instance[per_instance["target"].astype(str) == self.target]
        single = self.summary[~self.summary["record"].str.contains(" vs ", regex=False)]
        self.record = dict(zip(single["method"], single["record"]))

    def values(self, method, metric):
        """Per-instance values of one method and metric: Series indexed by
        instance_idx (a running number for global metrics), NaN kept."""
        if method not in self.record:
            return pd.Series(dtype=float)
        rows = self.pi[(self.pi["record"] == self.record[method]) & (self.pi["metric"] == metric)]
        index = rows["instance_idx"] if rows["instance_idx"].notna().all() else range(len(rows))
        return pd.Series(rows["value"].to_numpy(dtype=float), index=index)

    def has(self, method, metric):
        return self.values(method, metric).notna().any()

    def methods_with(self, *metrics, among=None):
        among = among or list(self.record)
        return [m for m in among if all(self.has(m, x) for x in metrics)]

    def median(self, method, metric):
        v = self.values(method, metric).dropna()
        return float(v.median()) if len(v) else np.nan


# --------------------------------------------------------------------------- #
#  Building blocks
# --------------------------------------------------------------------------- #

def paired(run, method, metric_x, metric_y):
    """x and y of the instances that have both values."""
    both = pd.concat([run.values(method, metric_x), run.values(method, metric_y)],
                     axis=1, join="inner").dropna()
    return both.iloc[:, 0].to_numpy(), both.iloc[:, 1].to_numpy()


def scatter_methods(ax, run, methods, metric_x, metric_y, hollow=()):
    """One point per instance and a median marker per method."""
    for m in methods:
        x, y = paired(run, m, metric_x, metric_y)
        if len(x) == 0:
            continue
        face = "none" if m in hollow else color(m)
        ax.scatter(x, y, s=22, marker=MARKERS[m], facecolors=face, edgecolors=color(m),
                   alpha=0.55, linewidths=1)
        ax.scatter(np.median(x), np.median(y), s=130, marker=MARKERS[m], color=color(m),
                   edgecolors="white", linewidths=1.8, zorder=5,
                   label=m + (" (own network)" if m in hollow else ""))


def strip(ax, run, methods, metric, log=False):
    """Per-instance values per method (x = method), median as a short bar."""
    rng = np.random.default_rng(0)            # fixed jitter: reproducible figures
    for i, m in enumerate(methods):
        v = run.values(m, metric).dropna().to_numpy()
        if len(v) == 0:
            continue
        x = i + rng.uniform(-0.15, 0.15, len(v))
        ax.scatter(x, v, s=18, marker=MARKERS[m], color=color(m), alpha=0.55, linewidths=0)
        ax.hlines(np.median(v), i - 0.3, i + 0.3, color=TEXT, linewidth=2, zorder=5)
    ax.set_xticks(range(len(methods)), methods)
    ax.set_xlim(-0.6, max(len(methods), 2) - 0.4)
    ax.grid(axis="x", visible=False)
    if log:
        ax.set_yscale("log")


def legend_below(fig, axes, ncol=4):
    handles, labels = {}, {}
    for ax in np.atleast_1d(axes):
        for h, l in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(l, h)
    if handles:
        fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=ncol,
                   bbox_to_anchor=(0.5, -0.02), labelcolor=TEXT)


def save(fig, out, name, title, note=None):
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, fontweight="bold", color=TEXT)
    if note:
        fig.text(0.01, 0.925, note, ha="left", va="top", fontsize=8, color=TEXT_2)
    fig.tight_layout(rect=(0, 0.06, 1, 0.9 if note else 0.94))
    fig.canvas.draw()
    for args in getattr(fig, "pending_labels", []):
        place_labels(*args)
    path = Path(out) / f"{name}.png"
    fig.savefig(path, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return path


# Candidate label positions around a point (offset in points, alignment)
LABEL_OFFSETS = [((7, 3), "left"), ((7, -11), "left"), ((-7, 3), "right"),
                 ((-7, -11), "right"), ((0, 9), "center"), ((0, -17), "center"),
                 ((7, 14), "left"), ((-7, 14), "right"), ((7, -22), "left"),
                 ((-7, -22), "right")]


def label_points(ax, xs, ys, labels):
    """Direct labels, placed by save() once the layout is final (positions
    checked before tight_layout would move)."""
    if not hasattr(ax.figure, "pending_labels"):
        ax.figure.pending_labels = []
    ax.figure.pending_labels.append((ax, list(xs), list(ys), list(labels)))


def place_labels(ax, xs, ys, labels):
    """Labels that do not overlap each other or the points: each label takes
    the first candidate position whose box is free (with a leader line when
    it had to move far)."""
    fig = ax.figure
    renderer = fig.canvas.get_renderer()
    taken = []
    for x, y in zip(xs, ys):                 # the points themselves are obstacles
        px, py = ax.transData.transform((x, y))
        taken.append((px - 7, py - 7, px + 7, py + 7))
    for x, y, t in zip(xs, ys, labels):
        for k, ((dx, dy), ha) in enumerate(LABEL_OFFSETS):
            text = ax.annotate(t, (x, y), xytext=(dx, dy), textcoords="offset points",
                               ha=ha, fontsize=8, color=TEXT)
            box = text.get_window_extent(renderer)
            rect = (box.x0 - 2, box.y0 - 1, box.x1 + 2, box.y1 + 1)
            free = all(rect[2] < r[0] or rect[0] > r[2] or rect[3] < r[1] or rect[1] > r[3]
                       for r in taken)
            if free or k == len(LABEL_OFFSETS) - 1:
                if k >= 6:                   # moved far: same label, with a leader line
                    text.remove()
                    ax.annotate(t, (x, y), xytext=(dx, dy), textcoords="offset points",
                                ha=ha, fontsize=8, color=TEXT,
                                arrowprops=dict(arrowstyle="-", color=TEXT_2, linewidth=0.8))
                taken.append(rect)
                break
            text.remove()


# --------------------------------------------------------------------------- #
#  Group A: trade-offs
# --------------------------------------------------------------------------- #

def fig_a1_anchors(run, out):
    if not run.has("Anchors", "anchors_coverage"):
        return None
    cov = run.values("Anchors", "anchors_coverage")
    prec = run.values("Anchors", "anchors_precision")
    length = run.values("Anchors", "average_rule_length")
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.8))
    ok = prec.notna()
    sc = a.scatter(cov[ok], prec[ok], c=length[ok], cmap=SEQ_BLUE, vmin=0,
                   s=40, edgecolors=TEXT_2, linewidths=0.5)
    fig.colorbar(sc, ax=a, label="rule length")
    a.set(xlabel="Coverage on test ↑", ylabel="Precision on test ↑", ylim=(-0.03, 1.05),
          title="Precision vs coverage (one point per rule)")
    n_undefined = int((~ok).sum())
    if n_undefined:
        a.text(0.98, 0.04, f"{n_undefined} rule(s) cover 0 test points:\nprecision 0/0, not shown",
               transform=a.transAxes, ha="right", fontsize=8, color=TEXT_2)
    b.scatter(length, cov, s=40, color=COLORS["Anchors"], alpha=0.6, linewidths=0)
    b.set(xlabel="Rule length (conditions) ↓", ylabel="Coverage on test ↑",
          title="Coverage by rule length")
    b.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    return save(fig, out, "A1_anchors", "A1 · Anchors: precision, coverage, rule length")


def fig_a2_dice(run, out):
    if not run.has("DiCE", "proximity_continuous"):
        return None
    prox = run.values("DiCE", "proximity_continuous").to_numpy()
    spars = run.values("DiCE", "cf_sparsity").to_numpy()
    valid = run.values("DiCE", "validity").to_numpy()
    fig, ax = plt.subplots(figsize=(6, 4))
    full = valid == 1
    ax.scatter(prox[full], spars[full], s=40, color=COLORS["DiCE"], alpha=0.6,
               linewidths=0, label="all counterfactuals valid")
    if (~full).any():
        ax.scatter(prox[~full], spars[~full], s=40, marker="x", color=TEXT,
                   label="some counterfactuals invalid")
    ax.set(xlabel="Proximity (continuous) ↑  (negative distance: closer to 0 = closer to x)",
           ylabel="Sparsity: # features changed ↓", title="One point per DiCE run")
    if (~full).any():                       # one series needs no legend
        ax.legend(loc="best", labelcolor=TEXT)
    note = (f"Medians: validity {np.nanmedian(valid):.2f}, "
            f"justification {run.median('DiCE', 'justification'):.2f}")
    return save(fig, out, "A2_dice", "A2 · DiCE: proximity vs sparsity", note)


def fig_a3_fidelity_simplicity(run, out):
    methods = run.methods_with("infidelity", "sparsity_gini", among=LOCAL_METHODS)
    if not methods:
        return None
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.5, 4), sharey=True)
    scatter_methods(a, run, methods, "sparsity_gini", "infidelity", hollow=("IG",))
    scatter_methods(b, run, methods, "effective_complexity_eps5", "infidelity", hollow=("IG",))
    a.set(xlabel="Sparsity (Gini) ↑", ylabel="Infidelity ↓ (log)", yscale="log",
          title="Infidelity vs sparsity")
    b.set(xlabel="Effective Complexity (ε = 5%) ↓", title="Infidelity vs effective complexity")
    legend_below(fig, (a, b))
    return save(fig, out, "A3_fidelity_vs_simplicity",
                "A3 · Fidelity vs simplicity (local methods)",
                "IG (hollow) is measured on the network it explained: its Infidelity is on another scale.")


# --------------------------------------------------------------------------- #
#  Group B: complementary metrics
# --------------------------------------------------------------------------- #

def fig_b1_infidelity_maxsens(run, out):
    methods = run.methods_with("infidelity", "max_sensitivity", among=LOCAL_METHODS)
    if not methods:
        return None
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    scatter_methods(ax, run, methods, "max_sensitivity", "infidelity", hollow=("IG",))
    ax.set(xlabel="Max-Sensitivity ↓", ylabel="Infidelity ↓ (log)", yscale="log")
    legend_below(fig, ax)
    return save(fig, out, "B1_infidelity_vs_max_sensitivity",
                "B1 · Faithful and stable? Infidelity vs Max-Sensitivity",
                "Best corner: bottom left. IG (hollow) is measured on its own network.")


def fig_b2_nmae_krc(run, out):
    local = run.methods_with("nmae", "krc", among=LOCAL_METHODS)
    glob = run.methods_with("nmae", "krc", among=GLOBAL_METHODS)
    if not local and not glob:
        return None
    panels = [p for p in (("local", local), ("global", glob)) if p[1]]
    fig, axes = plt.subplots(1, len(panels), figsize=(4.8 * len(panels), 4.2), squeeze=False)
    for ax, (scope, methods) in zip(axes[0], panels):
        if scope == "local":
            scatter_methods(ax, run, methods, "nmae", "krc")
            ax.set_title("Local: per instance vs perturbation truth")
        else:
            xs = [run.median(m, "nmae") for m in methods]
            ys = [run.median(m, "krc") for m in methods]
            for m, x, y in zip(methods, xs, ys):
                ax.scatter(x, y, s=msize(m, 110), marker=MARKERS[m], color=color(m),
                           edgecolors="white", linewidths=1.5,
                           zorder=6 if MARKERS.get(m) == "*" else 5)
            ax.set_title("Global: once vs ablation truth")
            ax.margins(x=0.25, y=0.1)
            ax.set(ylim=(-1.05, 1.05))
            label_points(ax, xs, ys, methods)
        ax.axhline(0, color=TEXT_2, linewidth=1)
        ax.set(xlabel="NMAE ↓ (values)", ylabel="KRC ↑ (order)", ylim=(-1.05, 1.05))
    legend_below(fig, axes[0])
    return save(fig, out, "B2_nmae_vs_krc", "B2 · Right values (NMAE) vs right order (KRC)",
                "Best corner: top left. Local and global use different ground truths.")


def fig_b3_vsi_maxsens(run, out):
    methods = run.methods_with("vsi_top3", "max_sensitivity", among=LOCAL_METHODS)
    if not methods:
        return None
    fig, ax = plt.subplots(figsize=(6, 4))
    scatter_methods(ax, run, methods, "max_sensitivity", "vsi_top3")
    ax.set(xlabel="Max-Sensitivity ↓ (instance changes slightly)",
           ylabel="VSI top-3 (%) ↑ (method re-run)")
    legend_below(fig, ax)
    return save(fig, out, "B3_vsi_vs_max_sensitivity",
                "B3 · Stability when re-run (VSI) vs when the instance moves (Max-Sens.)")


def fig_b4_local_global_krc(run, out):
    pairs = [(m, f"{m} global") for m in ("TreeSHAP", "KernelSHAP", "IG")
             if run.has(m, "krc") and run.has(f"{m} global", "krc")]
    if not pairs:
        return None
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    rng = np.random.default_rng(0)
    for i, (loc, glo) in enumerate(pairs):
        v = run.values(loc, "krc").dropna().to_numpy()
        ax.scatter(i - 0.18 + rng.uniform(-0.08, 0.08, len(v)), v, s=18,
                   marker=MARKERS[loc], color=color(loc), alpha=0.5, linewidths=0)
        med, g = np.median(v), run.median(glo, "krc")
        ax.plot([i - 0.18, i + 0.18], [med, g], color=TEXT_2, linewidth=1.5, zorder=4)
        ax.scatter(i - 0.18, med, s=120, marker=MARKERS[loc], color=color(loc),
                   edgecolors="white", linewidths=1.8, zorder=5)
        ax.scatter(i + 0.18, g, s=120, marker="D", color=color(loc),
                   edgecolors="white", linewidths=1.8, zorder=5)
        ax.annotate(f"{med:.2f} → {g:.2f}", (i, max(med, g)), xytext=(0, 10),
                    textcoords="offset points", ha="center", fontsize=8, color=TEXT)
    ax.set_xticks(range(len(pairs)), [p[0] for p in pairs])
    ax.grid(axis="x", visible=False)
    ax.axhline(0, color=TEXT_2, linewidth=1)
    ax.set(ylabel="KRC ↑", ylim=(-1.05, 1.15))
    ax.text(0.01, 0.02, "left: local, per instance (points) and median\nright (◆): global",
            transform=ax.transAxes, fontsize=8, color=TEXT_2)
    return save(fig, out, "B4_local_vs_global_krc", "B4 · Local vs global KRC of the same method",
                "Local is scored against the perturbation truth, global against the ablation truth.")


def heterogeneity(run):
    """Per-feature R_L2 and share of PDP/ICE: DataFrame indexed by feature."""
    rows = run.summary[(run.summary["method"] == "PDP/ICE")
                       & run.summary["metric"].str.startswith("ice_heterogeneity_")]
    data = {}
    for _, r in rows.iterrows():
        rest = r["metric"][len("ice_heterogeneity_"):]
        if rest.startswith("share_"):
            data.setdefault(rest[len("share_"):], {})["share"] = r["median"]
        elif rest != "share":
            data.setdefault(rest, {})["r_l2"] = r["median"]
    return pd.DataFrame(data).T


def fig_b5_heterogeneity(run, out):
    h = heterogeneity(run)
    if h.empty:
        return None
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 0.35 * len(h) + 1.8), sharey=True)
    y = np.arange(len(h))
    a.barh(y, h["r_l2"], color=COLORS["PDP/ICE"], height=0.7)
    b.barh(y, h["share"], color=COLORS["PDP/ICE"], height=0.7)
    a.set_yticks(y, h.index)
    a.invert_yaxis()
    a.set(xlabel="R_L2 (squared output units)", title="Absolute heterogeneity")
    b.set(xlabel="Share of the curves' variation", xlim=(0, 1), title="Relative heterogeneity")
    for ax in (a, b):
        ax.grid(axis="y", visible=False)
    return save(fig, out, "B5_heterogeneity", "B5 · ICE heterogeneity per feature",
                "Descriptive: high share = the ICE curves disagree (interactions), the PDP hides them.")


def fig_b6_fidelity_views(run, out):
    methods = run.methods_with("infidelity", among=LOCAL_METHODS)
    if not methods:
        return None
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 7))
    strip(axes[0, 0], run, methods, "infidelity", log=True)
    axes[0, 0].set(ylabel="Infidelity ↓ (log)", title="Infidelity: exact values")
    strip(axes[0, 1], run, methods, "aopcr_positive")
    axes[0, 1].set(ylabel="AOPCR + ↑", title="Feature Deletion: right order")
    ax = axes[1, 0]
    for m in methods:
        ns, meds = [], []
        for metric in sorted({x for x in run.pi["metric"] if x.startswith("sensitivity_n_")
                              and x[len("sensitivity_n_"):].isdigit()},
                             key=lambda x: int(x.rsplit("_", 1)[1])):
            if run.has(m, metric):
                ns.append(int(metric.rsplit("_", 1)[1]))
                meds.append(run.median(m, metric))
        ax.plot(ns, meds, marker=MARKERS[m], color=color(m), markersize=6, label=m)
    ax.set(xlabel="subset size n", ylabel="Sensitivity-n (median) ↑", ylim=(-0.05, 1.05),
           title="Sensitivity-n: sums of attributions vs output drop")
    ax.legend(labelcolor=TEXT, fontsize=8)
    if run.has("LIME", "neighbourhood_fidelity"):
        strip(axes[1, 1], run, ["LIME"], "neighbourhood_fidelity", log=True)
        axes[1, 1].set(ylabel="Neighbourhood Fidelity ↓ (log)",
                       title="NF: LIME's local model vs the model")
    else:
        axes[1, 1].set_axis_off()
    return save(fig, out, "B6_fidelity_four_views", "B6 · Four views of fidelity",
                "Points: instances; bar: median. IG is measured on its own network "
                "(Infidelity / AOPCR on another scale).")


# --------------------------------------------------------------------------- #
#  Group C: one explains the other
# --------------------------------------------------------------------------- #

def fa_matrix(run, methods):
    """Median Feature Agreement of every pair of local methods."""
    m = pd.DataFrame(np.eye(len(methods)), index=methods, columns=methods)
    pairs = run.summary[run.summary["record"].str.contains(" vs ", regex=False)]
    for _, r in pairs.iterrows():
        a, b = r["method"].split(" vs ")
        if a in methods and b in methods:
            m.loc[a, b] = m.loc[b, a] = r["median"]
    return m


def fig_c1_heterogeneity_agreement(run, out):
    h = heterogeneity(run)
    methods = [m for m in LOCAL_METHODS if m in run.record]
    if h.empty or len(methods) < 2:
        return None
    fa = fa_matrix(run, methods)
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4), gridspec_kw={"width_ratios": [1, 1.1]})
    y = np.arange(len(h))
    a.barh(y, h["share"], color=COLORS["PDP/ICE"], height=0.7)
    a.set_yticks(y, h.index)
    a.invert_yaxis()
    a.grid(axis="y", visible=False)
    a.set(xlabel="ICE heterogeneity share", xlim=(0, 1),
          title=f"Interactions (median share {h['share'].median():.3f})")
    im = b.imshow(fa.to_numpy(dtype=float), cmap=SEQ_BLUE, vmin=0, vmax=1)
    b.set_xticks(range(len(methods)), methods, rotation=30, ha="right")
    b.set_yticks(range(len(methods)), methods)
    b.grid(False)
    for i in range(len(methods)):
        for j in range(len(methods)):
            v = fa.iloc[i, j]
            b.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                   color="white" if v > 0.6 else TEXT)
    fig.colorbar(im, ax=b, label="Feature Agreement (median)")
    b.set_title("Do the local methods agree?")
    return save(fig, out, "C1_heterogeneity_vs_agreement",
                "C1 · Interactions (ICE share) vs agreement of the methods (FA)",
                "Low share → methods expected to agree; disagreement with high share is expected.")


def fig_c2_surrogate(run, out):
    fidelity = next((m for m in ("surrogate_agreement", "surrogate_r2") if run.has("IG", m)), None)
    methods = run.methods_with("krc", among=LOCAL_METHODS)
    if fidelity is None or "IG" not in methods:
        return None
    value = run.median("IG", fidelity)
    label = (f"IG's network agrees with the model on {value:.1%} of the test rows"
             if fidelity == "surrogate_agreement"
             else f"IG's network explains R² = {value:.2f} of the model's predictions")
    fig, ax = plt.subplots(figsize=(6.5, 4))
    strip(ax, run, methods, "krc")
    ax.axhline(0, color=TEXT_2, linewidth=1)
    ax.set(ylabel="Local KRC ↑", ylim=(-1.05, 1.05))
    return save(fig, out, "C2_surrogate_fidelity", "C2 · IG explains another model",
                label + ": its local KRC is scored against the user's model.")


def fig_c3_runtime_quality(run, out):
    quality = "krc" if run.methods_with("krc") else "sensitivity_n_mean"
    methods = [m for m in run.record if run.has(m, quality) and run.has(m, "runtime_seconds")]
    if not methods:
        return None
    fig, ax = plt.subplots(figsize=(7, 4.5))
    xs = [run.median(m, "runtime_seconds") for m in methods]
    ys = [run.median(m, quality) for m in methods]
    for m, x, y in zip(methods, xs, ys):
        ax.scatter(x, y, s=msize(m, 110), marker=MARKERS.get(m, "o"), color=color(m),
                   edgecolors="white", linewidths=1.5,
                           zorder=6 if MARKERS.get(m) == "*" else 5)
    ylabel = "KRC ↑ (median)" if quality == "krc" else "Sensitivity-n (mean, median) ↑"
    ax.set(xscale="log", xlabel="Runtime per explanation (s, log) ↓", ylabel=ylabel)
    ax.margins(x=0.15, y=0.12)
    label_points(ax, xs, ys, methods)
    return save(fig, out, "C3_runtime_vs_quality", "C3 · Cost vs quality",
                "Local methods: seconds per instance; global: seconds per run. Best corner: top left.")


FIGURES = [fig_a1_anchors, fig_a2_dice, fig_a3_fidelity_simplicity,
           fig_b1_infidelity_maxsens, fig_b2_nmae_krc, fig_b3_vsi_maxsens,
           fig_b4_local_global_krc, fig_b5_heterogeneity, fig_b6_fidelity_views,
           fig_c1_heterogeneity_agreement, fig_c2_surrogate, fig_c3_runtime_quality]


def make_figures(summary, per_instance, out_dir):
    """Every figure of every target; returns {target: {figure function name: path or None}}."""
    style()
    made = {}
    for target in summary["target"].astype(str).unique():
        run = RunData(summary, per_instance, target)
        folder = Path(out_dir) / ("figures" if summary["target"].nunique() == 1
                                  else f"figures_{target}")
        folder.mkdir(parents=True, exist_ok=True)
        made[target] = {}
        for fn in FIGURES:
            try:
                made[target][fn.__name__] = fn(run, folder)
            except Exception as exc:          # one failing figure does not stop the report
                plt.close("all")
                print(f"[ERROR] {fn.__name__} ({target}): {type(exc).__name__}: {exc}")
                made[target][fn.__name__] = None
    return made
