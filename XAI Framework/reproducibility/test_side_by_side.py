"""
Side-by-side comparison of the framework and the adapters.

For every method it prints one row per run; for every feature the
framework's value (fw) next to the adapter's value (ad). Below the table:
  max spread   largest max - min of a value over the runs (0 = never changes)
  max |fw - ad| largest difference between framework and adapter

Local methods (LIME, TreeSHAP, KernelSHAP, IG, DiCE): N_INSTANCES instances.
The framework explains only its query instance, so the payload is rebuilt
with query_index = each instance (scope "local": no global parts).
Global methods (PFI, TreeSHAP global, PDP, ALE): no instances, N_RUNS runs.
Anchors: classification demo, N_INSTANCES instances.

Run from the framework folder (next to main.py):
    python reproducibility/test_side_by_side.py
"""
import sys
from pathlib import Path
# The framework folder (one level up) and this folder (method_adapters.py),
# so their modules can be imported
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import contextlib
import io
import json
import os
import re
import shutil
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
# Also silence warnings in the worker processes that joblib starts
# (e.g. a random forest with n_jobs=-1): they inherit this variable.
os.environ["PYTHONWARNINGS"] = "ignore"

import matplotlib
matplotlib.use("Agg")                       # no plot windows
import numpy as np
import pandas as pd

import config
from demo_models import create_demo
from framework_adapter import fill_unknown_targets, prepare_xai_inputs
from pipeline import build_unified_payload
from method_adapters import (make_ale_explain_fn, make_anchors_explain_fn,
                             make_dice_explain_fn, make_ig_explain_fn,
                             make_kernel_shap_explain_fn, make_lime_explain_fn,
                             make_pdp_explain_fn, make_pfi_explain_fn,
                             make_tree_shap_explain_fn,
                             make_tree_shap_global_explain_fn, pdp_grid)
from xai_assessment.nmae_krc import pdp_slope_importance
from xai_methods.ale import run_ale
from xai_methods.anchors import run_anchors
from xai_methods.counterfactuals import run_counterfactuals
from xai_methods.ig import run_ig
from xai_methods.kernel_shap import run_kernel_shap
from xai_methods.lime import run_lime
from xai_methods.pdp_ice import run_pdp_ice
from xai_methods.pfi import run_pfi
from xai_methods.tree_shap import run_tree_shap

N_INSTANCES = 5
N_RUNS = 5
RUN_ANCHORS = True                           # classification demo, takes longer
OUT = Path(__file__).resolve().parent / "outputs_side_by_side_test"

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)
pd.set_option("display.float_format", lambda v: f"{v:.6g}")


# --------------------------------------------------------------------------- #
#  Helpers
# --------------------------------------------------------------------------- #

def quiet(fn, *args, **kwargs):
    """Run a framework function without its prints and progress bars."""
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return fn(*args, **kwargs)


def load_demo(demo_name):
    task = demo_name                         # "regression" or "classification"
    config.run_mode = "demo"
    demo = create_demo(demo_name, task, random_state=config.random_state)
    model = demo["model"]
    if demo.get("preprocessing") is not None:
        model = {"model": model, "scaler": demo["preprocessing"]}
    df = demo["X"].copy()
    df[demo["target_col"]] = demo["y"]
    target = demo["target_col"]
    df, known = fill_unknown_targets(model, df, [target], task)
    return model, df, target, task, known


def make_payload(model, df, target, task, known, scope, query_index):
    """The framework's payload and prepared inputs, as main.py builds them."""
    payload = build_unified_payload(
        model=model, df=df, target_col=target, task_type=task, scope=scope,
        active_target=target, query_index=query_index,
        class_names=config.class_names, class_to_explain=config.class_to_explain,
        categorical_number_features=config.categorical_number_features,
        immutable_features=config.immutable_features,
        scoring_metric=config.scoring_metric, features_to_plot=config.features_to_plot,
        random_state=config.random_state, feature_metadata=config.feature_metadata,
        target_known=known)
    return payload, prepare_xai_inputs(payload)


def raw(name):
    with open(OUT / "raw_results" / name, encoding="utf-8") as f:
        return json.load(f)


def by_feature(items, key):
    """List of {"feature": ..., key: ...} -> vector in the order of features (NaN if missing)."""
    values = {d["feature"]: d[key] for d in items}
    return np.array([values.get(f, np.nan) for f in features], dtype=float)


def side_by_side(title, fw_runs, ad_runs):
    """
    Print one row per run: for every feature the framework's value (fw)
    next to the adapter's value (ad). Below it, a one-line summary.
    """
    fw_runs = np.asarray(fw_runs, dtype=float)       # (runs, features)
    ad_runs = np.asarray(ad_runs, dtype=float)
    columns = pd.MultiIndex.from_product([features, ["fw", "ad"]])
    values = np.stack([fw_runs, ad_runs], axis=2).reshape(len(fw_runs), -1)
    table = pd.DataFrame(values, columns=columns,
                         index=[f"run {r + 1}" for r in range(len(fw_runs))])
    print(f"\n--- {title} ---")
    print(table.to_string(na_rep="-"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # all-NaN columns: features the framework does not save
        fw_spread = np.nanmax(np.nanmax(fw_runs, axis=0) - np.nanmin(fw_runs, axis=0))
        ad_spread = np.nanmax(np.nanmax(ad_runs, axis=0) - np.nanmin(ad_runs, axis=0))
        diff = np.nanmax(np.abs(fw_runs - ad_runs))
    print(f"max spread over the runs: framework {fw_spread:.3g}, adapter {ad_spread:.3g}"
          f" | max |fw - ad|: {diff:.3g}")


def cf_text(cfs, x):
    """Counterfactuals -> short text with the changed features only."""
    parts = []
    for cf in cfs:
        changed = [f"{f}={v:.3g}" for f, v, v0 in zip(features, cf, x) if not np.isclose(v, v0)]
        parts.append(", ".join(changed) or "(no change)")
    return " | ".join(parts) or "(none found)"


# --------------------------------------------------------------------------- #
#  Framework explanation of one instance, as a vector
# --------------------------------------------------------------------------- #

def lime_vector(rules):
    """LIME rules ("feature_0 > 0.70": weight) -> vector; features not shown -> NaN."""
    vector = np.full(len(features), np.nan)
    for rule, weight in rules.items():
        j = [k for k, f in enumerate(features)
             if re.search(rf"(?<![\w]){re.escape(f)}(?![\w])", rule)]
        if len(j) == 1:
            vector[j[0]] = weight
    return vector


def framework_local(method, payload, prep):
    kw = {"unified_payload": payload, "prepared_inputs": prep, "output_dir": OUT}
    if method == "LIME":
        quiet(run_lime, **kw)
        return lime_vector(raw(f"lime_{target}.json")["rules"])
    if method == "TreeSHAP":
        quiet(run_tree_shap, **kw)
        return by_feature(raw(f"treeshap_local_{target}.json")[target]["feature_contributions"],
                          "shap_value")
    if method == "KernelSHAP":
        quiet(run_kernel_shap, **kw)
        return by_feature(raw(f"kernel_shap_local_{target}.json")[target]["feature_contributions"],
                          "shap_value")
    if method == "IG":
        quiet(run_ig, **kw, df=df)
        return by_feature(raw(f"integrated_gradients_{target}.json")["feature_attributions"],
                          "attribution")
    if method == "DiCE":
        quiet(run_counterfactuals, **kw, df=df)
        cfs = raw(f"counterfactuals_{target}.json")["counterfactuals"]
        return np.array([[cf["full_features"][f] for f in features] for cf in cfs], dtype=float)


def framework_global(method, payload, prep):
    kw = {"unified_payload": payload, "prepared_inputs": prep, "output_dir": OUT}
    if method == "PFI":
        quiet(run_pfi, **kw, df=df)
        return by_feature(raw(f"pfi_{target}.json")["features"], "importance_mean")
    if method == "TreeSHAP global":
        quiet(run_tree_shap, **kw)
        return by_feature(raw(f"treeshap_global_{target}.json")[target]["feature_importance"],
                          "mean_abs_shap")
    if method == "PDP":
        # slope importance of the framework's saved curves (its selected features only)
        quiet(run_pdp_ice, **kw, df=df)
        vector = np.full(len(features), np.nan)
        for f, curve in raw(f"pdp_ice_{target}.json")["pdp"].items():
            j = features.index(f)
            vector[j] = pdp_slope_importance(np.asarray(curve["grid_values"]),
                                             np.asarray(curve["average_predictions"])[0],
                                             feature_range[j])
        return vector
    if method == "ALE":
        # slope importance of the framework's saved curves, on the PDP grid (as the adapter)
        quiet(run_ale, **kw, df=df)
        vector = np.full(len(features), np.nan)
        for f, curve in raw(f"ale_{target}.json")["features"].items():
            j = features.index(f)
            grid = pdp_grid(X[:, j])
            ale = np.interp(grid, curve["feature_grid"], curve["ale_values"])
            vector[j] = pdp_slope_importance(grid, ale, feature_range[j])
        return vector


# --------------------------------------------------------------------------- #
#  Regression demo
# --------------------------------------------------------------------------- #
shutil.rmtree(OUT, ignore_errors=True)
model, df, target, task, known = load_demo("regression")
payload, prep = make_payload(model, df, target, task, known, "local", config.query_index)
features = prep["feature_names"]
X = prep["X_np"].astype(float)
feature_range = np.ptp(prep["reference_dataset"].to_numpy(dtype=float), axis=0)
instances = np.linspace(0, len(X) - 1, N_INSTANCES).astype(int)
print(f"Regression demo: {len(X)} rows, {len(features)} features")
print(f"Instances: {list(instances)} | runs per method: {N_RUNS}")
print("spread = max - min over the runs (0 = the same every time)")

# The IG adapter reuses the network the framework trained
ig_results = quiet(run_ig, unified_payload=payload, prepared_inputs=prep, output_dir=OUT, df=df)
adapters = {
    "LIME": make_lime_explain_fn(prep, None),
    "TreeSHAP": make_tree_shap_explain_fn(prep, None),
    "KernelSHAP": make_kernel_shap_explain_fn(prep, None),
    "IG": make_ig_explain_fn(prep, ig_results[target]),
    "DiCE": make_dice_explain_fn(payload, prep),
}

# Local methods ----------------------------------------------------------------
for method, adapter in adapters.items():
    print(f"\n\n================ {method} ================")
    for i in instances:
        payload_i, prep_i = make_payload(model, df, target, task, known, "local", int(i))
        fw_runs = [framework_local(method, payload_i, prep_i) for _ in range(N_RUNS)]
        ad_runs = [quiet(adapter, X[i]) for _ in range(N_RUNS)]

        if method == "DiCE":
            # one row per run: the changed features of every CF (CFs separated by |)
            ad_runs = [run[0]["counterfactuals"] for run in ad_runs]
            table = pd.DataFrame({"framework": [cf_text(r, X[i]) for r in fw_runs],
                                  "adapter": [cf_text(r, X[i]) for r in ad_runs]},
                                 index=[f"run {r + 1}" for r in range(N_RUNS)])
            print(f"\n--- DiCE | instance {i} ---")
            print(table.to_string())
            fw, ad = fw_runs[0], ad_runs[0]
            same_fw = all(np.array_equal(r, fw) for r in fw_runs)
            same_ad = all(np.array_equal(r, ad) for r in ad_runs)
            diff = np.max(np.abs(fw - ad)) if fw.shape == ad.shape and fw.size else np.nan
            print(f"framework same in all runs: {same_fw} | adapter same in all runs: {same_ad}"
                  f" | max |fw - ad|: {diff:.3g}")
        else:
            side_by_side(f"{method} | instance {i}", fw_runs, ad_runs)

# Global methods ---------------------------------------------------------------
payload_g, prep_g = make_payload(model, df, target, task, known, "global", config.query_index)
global_adapters = {
    "PFI": make_pfi_explain_fn(payload_g, prep_g),
    "TreeSHAP global": make_tree_shap_global_explain_fn(prep_g, None),
    "PDP": make_pdp_explain_fn(prep_g, None),
    "ALE": make_ale_explain_fn(prep_g, None),
}
print("\n\n================ Global methods ================")
print("(PDP and ALE: slope importance; the framework saves curves of its selected features only)")
for method, adapter in global_adapters.items():
    fw_runs = [framework_global(method, payload_g, prep_g) for _ in range(N_RUNS)]
    ad_runs = [quiet(adapter) for _ in range(N_RUNS)]
    side_by_side(method, fw_runs, ad_runs)

# --------------------------------------------------------------------------- #
#  Anchors (classification demo)
# --------------------------------------------------------------------------- #
if RUN_ANCHORS:
    print("\n\n================ Anchors (classification demo) ================")
    model_c, df_c, target_c, task_c, known_c = load_demo("classification")
    payload_c, prep_c = make_payload(model_c, df_c, target_c, task_c, known_c,
                                     "local", config.query_index)
    anchors = make_anchors_explain_fn(payload_c, prep_c)
    X_c = prep_c["X_np"].astype(float)
    for i in np.linspace(0, len(X_c) - 1, N_INSTANCES).astype(int):
        payload_i, prep_i = make_payload(model_c, df_c, target_c, task_c, known_c, "local", int(i))
        fw_runs = []
        for _ in range(N_RUNS):
            quiet(run_anchors, unified_payload=payload_i, prepared_inputs=prep_i,
                  output_dir=OUT, df=df_c)
            fw_runs.append(raw(f"anchors_{target_c}.json")["rule"])
        ad_runs = [quiet(anchors, X_c[i]) for _ in range(N_RUNS)]
        # one row per run
        table = pd.DataFrame({"framework rule": [" AND ".join(r) for r in fw_runs],
                              "adapter rule": [" AND ".join(r) for r in ad_runs],
                              "fw = ad": [a == b for a, b in zip(fw_runs, ad_runs)]},
                             index=[f"run {r + 1}" for r in range(N_RUNS)])
        print(f"\n--- Anchors | instance {i} ---")
        print(table.to_string())

print(f"\nFramework outputs of this test: {OUT.resolve()}")