"""
Reproducibility check of the method adapters.

A. Repeatability: every adapter explains 3 instances 3 times; the results
   must be identical every time.
B. Same as the framework: the framework's own run_<method> functions run on
   the same demo, and the explanation they save in raw_results (the query
   instance) is compared with the adapter's explanation of that instance.

Run from the framework folder (next to main.py):
    python reproducibility/test_reproducibility.py
It uses the regression demo, and the classification demo for Anchors.
"""
import sys
from pathlib import Path
# The framework folder (one level up) and this folder (method_adapters.py),
# so their modules can be imported
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import json
import re
import shutil
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")                       # no plot windows
import numpy as np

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

OUT = Path(__file__).resolve().parent / "outputs_reproducibility_test"
TOL = 1e-6                                   # "identical" up to floating-point noise


def report(label, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {label:38s} {detail}")


def max_diff(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(np.max(np.abs(a - b))) if a.size else 0.0


def same(results):
    """Are all the results equal to the first one?"""
    first = results[0]
    for r in results[1:]:
        if isinstance(first, list) and first and isinstance(first[0], dict):   # DiCE
            if not all(np.array_equal(a["counterfactuals"], b["counterfactuals"])
                       for a, b in zip(first, r)):
                return False
        elif isinstance(first, list):                                          # Anchors
            if r != first:
                return False
        elif max_diff(first, r) > TOL:
            return False
    return True


def setup(demo_name):
    """The framework's payload and prepared inputs, built as main.py does."""
    demo_type, task = {"regression": ("regression", "regression"),
                       "classification": ("classification", "classification")}[demo_name]
    config.run_mode = "demo"
    demo = create_demo(demo_type, task, random_state=config.random_state)
    model = demo["model"]
    if demo.get("preprocessing") is not None:
        model = {"model": model, "scaler": demo["preprocessing"]}
    df = demo["X"].copy()
    df[demo["target_col"]] = demo["y"]
    target = demo["target_col"]
    df, known = fill_unknown_targets(model, df, [target], task)
    payload = build_unified_payload(
        model=model, df=df, target_col=target, task_type=task, scope="both",
        active_target=target, query_index=config.query_index,
        class_names=config.class_names, class_to_explain=config.class_to_explain,
        categorical_number_features=config.categorical_number_features,
        immutable_features=config.immutable_features,
        scoring_metric=config.scoring_metric, features_to_plot=config.features_to_plot,
        random_state=config.random_state, feature_metadata=config.feature_metadata,
        target_known=known)
    return payload, prepare_xai_inputs(payload), df, target


def raw(name):
    with open(OUT / "raw_results" / name, encoding="utf-8") as f:
        return json.load(f)


def by_feature(items, key, features):
    """List of {"feature": ..., key: ...} -> vector in the order of features."""
    values = {d["feature"]: d[key] for d in items}
    return np.array([values.get(f, 0.0) for f in features], dtype=float)


# --------------------------------------------------------------------------- #
shutil.rmtree(OUT, ignore_errors=True)
payload, prep, df, target = setup("regression")
features = prep["feature_names"]
X = prep["X_np"].astype(float)
q = payload["metadata"]["query_index"]
x_query = X[q]
instances = [X[q], X[(q + 1) % len(X)], X[(q + 2) % len(X)]]
cls = None                                   # regression: no class
print(f"Regression demo: {len(X)} rows, {len(features)} features, query instance {q}\n")

# Framework run (writes raw_results for the query instance)
print("Running the framework's methods ...")
kw = {"unified_payload": payload, "prepared_inputs": prep, "output_dir": OUT}
run_lime(**kw)
run_tree_shap(**kw)
run_kernel_shap(**kw)
ig_results = run_ig(**kw, df=df)
run_pfi(**kw, df=df)
run_pdp_ice(**kw, df=df)
run_ale(**kw, df=df)
run_counterfactuals(**kw, df=df)

adapters = {
    "LIME": make_lime_explain_fn(prep, cls),
    "TreeSHAP": make_tree_shap_explain_fn(prep, cls),
    "KernelSHAP": make_kernel_shap_explain_fn(prep, cls),
    "IG": make_ig_explain_fn(prep, ig_results[target]),
    "DiCE": make_dice_explain_fn(payload, prep),
}
global_adapters = {
    "PFI": make_pfi_explain_fn(payload, prep),
    "TreeSHAP global": make_tree_shap_global_explain_fn(prep, cls),
    "PDP": make_pdp_explain_fn(prep, cls),
    "ALE": make_ale_explain_fn(prep, cls),
}

# A. Repeatability ------------------------------------------------------------
print("\nA. Repeatability: 3 runs, identical results?")
for name, fn in adapters.items():
    ok = all(same([fn(x) for _ in range(3)]) for x in instances)
    report(f"{name} (3 instances x 3 runs)", ok)
for name, fn in global_adapters.items():
    report(f"{name} (3 runs)", same([fn() for _ in range(3)]))

# B. Same as the framework ----------------------------------------------------
print("\nB. Adapter vs framework (query instance)")

# TreeSHAP / KernelSHAP local
for name, file in [("TreeSHAP", f"treeshap_local_{target}.json"),
                   ("KernelSHAP", f"kernel_shap_local_{target}.json")]:
    fw = by_feature(raw(file)[target]["feature_contributions"], "shap_value", features)
    d = max_diff(fw, adapters[name](x_query))
    report(name, d < TOL, f"max diff {d:.2e}")

# IG
fw = by_feature(raw(f"integrated_gradients_{target}.json")["feature_attributions"],
                "attribution", features)
d = max_diff(fw, adapters["IG"](x_query))
report("IG", d < TOL, f"max diff {d:.2e}")

# LIME: the framework keeps its top features as rules; map each rule to its feature
fw_rules = raw(f"lime_{target}.json")["rules"]
ad = adapters["LIME"](x_query)
diffs = []
for rule, weight in fw_rules.items():
    j = [k for k, f in enumerate(features) if re.search(rf"(?<![\w]){re.escape(f)}(?![\w])", rule)]
    if len(j) == 1:
        diffs.append(abs(weight - ad[j[0]]))
d = max(diffs) if diffs else float("nan")
note = ("(framework: top 5 of {} features -> small differences expected; "
        "identical with num_features = all)".format(len(features))
        if len(fw_rules) < len(features) else "")
report(f"LIME ({len(fw_rules)} features shown)", d < TOL, f"max diff {d:.2e} {note}")

# PFI
fw = by_feature(raw(f"pfi_{target}.json")["features"], "importance_mean", features)
d = max_diff(fw, global_adapters["PFI"]())
report("PFI", d < TOL, f"max diff {d:.2e}")

# Global TreeSHAP
fw = by_feature(raw(f"treeshap_global_{target}.json")[target]["feature_importance"],
                "mean_abs_shap", features)
d = max_diff(fw, global_adapters["TreeSHAP global"]())
report("TreeSHAP global", d < TOL, f"max diff {d:.2e}")

# PDP: the framework's curves of its selected features vs the adapter's curves
pdp_raw = raw(f"pdp_ice_{target}.json")["pdp"]
d = 0.0
for f, curve in pdp_raw.items():
    grid, average, _ = global_adapters["PDP"].curves(features.index(f))
    d = max(d, max_diff(curve["grid_values"], grid),
            max_diff(np.asarray(curve["average_predictions"])[0], average))
report(f"PDP ({len(pdp_raw)} features)", d < TOL, f"max diff {d:.2e}")

# ALE: slope importance computed from the framework's saved curves
ale_raw = raw(f"ale_{target}.json")["features"]
ad = global_adapters["ALE"]()
d = 0.0
for f, curve in ale_raw.items():
    j = features.index(f)
    grid = pdp_grid(X[:, j])
    from_fw = pdp_slope_importance(grid, np.interp(grid, curve["feature_grid"], curve["ale_values"]),
                                   np.ptp(X[:, j]))
    d = max(d, abs(from_fw - ad[j]))
report(f"ALE ({len(ale_raw)} features)", d < 1e-4, f"max diff {d:.2e}")

# DiCE
fw_cfs = raw(f"counterfactuals_{target}.json")["counterfactuals"]
fw = np.array([[cf["full_features"][f] for f in features] for cf in fw_cfs], dtype=float)
ad = adapters["DiCE"](x_query)[0]["counterfactuals"]
ok = fw.shape == ad.shape and max_diff(fw, ad) < TOL
report("DiCE", ok, f"framework {fw.shape[0]} CFs, adapter {ad.shape[0]} CFs")

# Anchors (classification only) ---------------------------------------------------
print("\nClassification demo (Anchors)")
OUT_C = OUT / "classification"
payload_c, prep_c, df_c, target_c = setup("classification")
run_anchors(unified_payload=payload_c, prepared_inputs=prep_c, output_dir=OUT_C, df=df_c)
anchors = make_anchors_explain_fn(payload_c, prep_c)
X_c = prep_c["X_np"].astype(float)
q_c = payload_c["metadata"]["query_index"]
report("Anchors repeatability (3 x 3)",
       all(same([anchors(X_c[(q_c + i) % len(X_c)]) for _ in range(3)]) for i in range(3)))
with open(OUT_C / "raw_results" / f"anchors_{target_c}.json", encoding="utf-8") as f:
    fw_rule = json.load(f)["rule"]
ad_rule = anchors(X_c[q_c])
report("Anchors vs framework", fw_rule == ad_rule, f"{fw_rule} | {ad_rule}")

print(f"\nFramework outputs of this test: {OUT.resolve()}")