"""
Evaluation of the XAI explanations: stage 2 of the framework.

Stage 1 (main.py --evaluate) runs the XAI methods and saves, for every method,
everything the metrics need in <output_dir>/evaluation_inputs/<name>.pkl (the
"records"). This module reads the records and computes the metrics of
xai_assessment/ that apply to each method. It never runs an XAI method.
"""

import json
import pickle
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

import config
from xai_assessment.sparsity import sparsity_gini, counterfactual_sparsity
from xai_assessment.infidelity import infidelity
from xai_assessment.sensitivity_n import sensitivity_n
from xai_assessment.feature_deletion import aopcr
from xai_assessment.effective_complexity import effective_complexity
from xai_assessment.max_sensitivity import max_sensitivity_from_explanations
from xai_assessment.stability import stability_vsi
from xai_assessment.nmae_krc import (global_ablation_importance,
                                     local_perturbation_importance,
                                     pdp_slope_importance, nmae_krc)
from xai_assessment.feature_agreement import feature_agreement
from xai_assessment.neighbourhood_fidelity import neighbourhood_fidelity
from xai_assessment.validity import validity
from xai_assessment.proximity import proximity
from xai_assessment.justification_score import justification_score
from xai_assessment.precision_and_cover import anchor_precision_cover, parse_anchor_names
from xai_assessment.average_rule_length import average_rule_length
from xai_assessment.heterogeneity import ice_heterogeneity
from sklearn.metrics import mean_squared_error, zero_one_loss, r2_score
from sklearn.base import clone
from multi_output import _TargetViewBase

# --------------------------------------------------------------------------- #
#  1. Evaluation data
# --------------------------------------------------------------------------- #

def class_raw_score(model, X_df, class_index):
    """
    Raw score (before it becomes a probability) of one class, for boosting
    classifiers. Libraries expose it differently:
      scikit-learn: decision_function(X)
      XGBoost:      predict(X, output_margin=True)
      LightGBM:     predict(X, raw_score=True)
    Binary models give one score, for class 1; the score of class 0 is its
    negative. Raises AttributeError if the model gives no raw score.
    """
    scores = None
    if hasattr(model, "decision_function"):
        scores = model.decision_function(X_df)
    else:
        for option in ({"output_margin": True}, {"raw_score": True}):
            try:
                scores = model.predict(X_df, **option)
                break
            except TypeError:       # this library does not have that option
                continue
    if scores is None:
        raise AttributeError("The model gives no raw scores.")
    scores = np.asarray(scores, dtype=float)
    if scores.ndim == 2 and scores.shape[1] > 1:
        return scores[:, class_index]
    scores = scores.ravel()
    return scores if class_index == 1 else -scores


class OutputView:
    """
    The model as the metrics need to see it: .predict() returns the quantity
    that the explanations explain.

      regression     -> the predicted value (e.g. MW)
      classification -> the probability of the explained class
                        (SHAP, LIME and IG explain this probability, not the label)

    It also turns numpy arrays back into DataFrames with the feature names,
    because the metrics work with arrays but a model trained on a DataFrame
    may need the column names.
        output (classification only): the output space the method explained.
    "probability"       -> predict_proba of the explained class (default)
    "log_odds"          -> log(p / (1 - p)) of the explained class: the score
                            of a binary boosting model before it becomes a
                            probability (TreeSHAP explains this score)
    "raw_score"         -> the model's raw score of the explained class
                            (boosting with 3+ classes, see raw_scores())
    """

    def __init__(self, model, feature_names, task_type, class_index=None, output="probability"):
        self.model = model
        self.feature_names = list(feature_names)
        self.task_type = task_type
        self.class_index = class_index
        self.output = output

    def _as_frame(self, X):
        X = np.atleast_2d(np.asarray(X, dtype=float))
        return pd.DataFrame(X, columns=self.feature_names)

    def predict(self, X):
        X = self._as_frame(X)
        if self.task_type != "classification":
            return np.asarray(self.model.predict(X), dtype=float).ravel()
        if self.output == "raw_score":
            scores = class_raw_score(self.model, X, self.class_index)
            return scores[:, self.class_index] if scores.ndim == 2 else scores
        p = np.asarray(self.model.predict_proba(X))[:, self.class_index]
        if self.output == "log_odds":
            p = np.clip(p, 1e-12, 1 - 1e-12)   # avoid log(0)
            return np.log(p / (1 - p))
        return p

    def predict_label(self, X):
        """The predicted label / value (used by Anchors and counterfactual metrics)."""
        return np.asarray(self.model.predict(self._as_frame(X))).ravel()


class NetworkView:
    """
    The output that Integrated Gradients explained: the saved network (the
    model itself, or a surrogate of a non-differentiable model), on scaled
    inputs for the demo network, times the sign of the explained class:
        f(X) = output_sign * network(scaler(X))[:, output_target]
    """

    def __init__(self, record):
        self.network = record["network"].eval()
        self.scaler = record.get("scaler")
        self.target = record.get("output_target")
        self.sign = float(record.get("output_sign", 1.0))

    def predict(self, X):
        import torch
        X = np.atleast_2d(np.asarray(X, dtype=np.float32))
        if self.scaler is not None:
            X = self.scaler.transform(X).astype(np.float32)
        with torch.no_grad():
            out = self.network(torch.tensor(X, dtype=torch.float32)).cpu().numpy()
        out = out.reshape(len(X), -1)
        column = 0 if self.target is None else self.target
        return self.sign * out[:, column].astype(float)


def shap_output_space(record, data, model):
    """
    Classification: the model output that SHAP explained, found from SHAP's
    additivity (base value + sum of the attributions = f(x)) on the record's
    instances. TreeSHAP explains a random forest's probability but a boosting
    model's log-odds / raw score; KernelSHAP here explains the probability.
    """
    X = data["X"][record["instance_idx"]]
    explained = np.asarray(record["base_values"]) + np.asarray(record["attributions"]).sum(axis=1)
    errors = {}
    for output in ("probability", "log_odds", "raw_score"):
        view = OutputView(model, data["feature_names"], "classification",
                          record["class_index"], output)
        try:
            errors[output] = float(np.max(np.abs(view.predict(X) - explained)))
        except AttributeError:          # the model gives no raw score
            continue
    best = min(errors, key=errors.get)
    if errors[best] > 1e-3 * max(1.0, float(np.max(np.abs(explained)))):
        raise ValueError(f"No model output matches the SHAP values (max errors: {errors}).")
    return best


def model_view(record, data, model):
    """The model as the record's method explained it: .predict(X) returns the
    explained output, which the metrics perturb and compare."""
    if record["method"].startswith("IG"):
        return NetworkView(record)
    names, task_type = data["feature_names"], data["task_type"]
    if task_type != "classification":
        return OutputView(model, names, task_type)
    if "base_values" in record:         # TreeSHAP / KernelSHAP
        output = shap_output_space(record, data, model)
    else:                               # LIME and the other methods: predict_proba
        output = "probability"
    return OutputView(model, names, task_type, record.get("class_index"), output)


def load_records(output_dir, target):
    """The records of one target: {file name without .pkl: record dict}."""
    folder = Path(output_dir) / "evaluation_inputs"
    records = {}
    for path in sorted(folder.glob("*.pkl")):
        with open(path, "rb") as f:
            record = pickle.load(f)
        if str(record.get("target")) == str(target):
            records[path.stem] = record
    return records


def prepare_eval_data(unified_payload, prepared_inputs, test_size=0.2):
    """
    Data shared by all the metrics (the explanations come from the records).

    - Train/test split: the user's own test set if config.eval_test_start is
      set (its first row), else chronological: the last test_size of the rows.
      The rows are assumed to be in time order (energy time series with lag
      features: a random split would leak future information).
    - Only rows with a true target value are used where y is needed.
    - The baseline for removed features: the mean of the training features.

    Returns a dict with numpy arrays (features as float).
    """
    features = prepared_inputs["feature_names"]
    df = unified_payload["full_dataset"]
    target = prepared_inputs["active_target_col"]
    task_type = prepared_inputs["task_type"]

    # The metrics work with numbers: text categories must be encoded first
    non_numeric = [f for f in features if not pd.api.types.is_numeric_dtype(df[f])]
    if non_numeric:
        raise ValueError(
            f"The evaluation needs numeric features; encode {non_numeric} first."
        )

    X = df[features].to_numpy(dtype=float)
    y = df[target].to_numpy()
    known = unified_payload.get("target_known")
    known = np.ones(len(df), dtype=bool) if known is None else np.asarray(known, dtype=bool)

    # 1. Train/test split: the user's test set, else the last test_size of the rows
    if config.eval_test_start is not None:
        split = int(config.eval_test_start)
    else:
        split = len(df) - max(1, int(round(test_size * len(df))))
    train_idx = np.arange(split)
    test_idx = np.arange(split, len(df))

    # 2. Rows with a true target value
    train_known = train_idx[known[train_idx]]
    test_known = test_idx[known[test_idx]]

    # 3. Positions of the categorical features (for Proximity / counterfactuals)
    categorical = prepared_inputs["metadata"].get("categorical_features", [])
    categorical_idx = [features.index(f) for f in categorical if f in features]

    return {
        "feature_names": list(features),
        "task_type": task_type,
        # every row (the records give the positions of the explained instances)
        "X": X, "y": y, "known": known,
        "X_train": X[train_idx], "y_train": y[train_idx],
        "X_test": X[test_idx], "y_test": y[test_idx],
        # positions of the train / test rows (joint ablation of several targets)
        "train_idx": train_idx, "test_idx": test_idx,
        # with a true target value only (ablation, Justification)
        "X_train_known": X[train_known], "y_train_known": y[train_known],
        "X_test_known": X[test_known], "y_test_known": y[test_known],
        "baseline": X[train_idx].mean(axis=0),
        "categorical_idx": categorical_idx,
    }


# --------------------------------------------------------------------------- #
#  2. Metrics of every record, summary and saving
# --------------------------------------------------------------------------- #

def summarize(values, instance_idx=None):
    """Per-instance values -> median (main), mean, std, n (NaN ignored).
    The raw values are kept too ("values", NaN as None, in their original
    order) for metrics_per_instance.csv; "instance_idx" (same length) says
    which test instance each value belongs to, when known."""
    raw = np.asarray(values, dtype=float).ravel()
    kept = {"values": [None if np.isnan(v) else float(v) for v in raw]}
    if instance_idx is not None:
        kept["instance_idx"] = [int(i) for i in instance_idx]
    values = raw[~np.isnan(raw)]
    if values.size == 0:
        return {"median": None, "mean": None, "std": None, "n": 0, **kept}
    return {
        "median": float(np.median(values)),
        "mean": float(values.mean()),
        "std": float(values.std()),
        "n": int(values.size),
        **kept,
    }


def runtime_metrics(record, data, model):
    """Runtime: the seconds of every explanation in the record (one value for
    a global method, one per instance for a local one)."""
    return {"runtime_seconds": summarize(record["seconds"])}


# Methods whose record holds local attributions: "attributions" (n instances, n features)
LOCAL_ATTRIBUTION_METHODS = ("LIME", "TreeSHAP", "KernelSHAP", "IG")


def sparsity_metrics(record, data, model):
    """Sparsity (Gini index of |attributions|): per instance for the local
    attribution methods, once for PFI (as in the applicability table)."""
    if record["method"] in LOCAL_ATTRIBUTION_METHODS:
        return {"sparsity_gini": summarize([sparsity_gini(a) for a in record["attributions"]])}
    if record["method"] == "PFI":
        return {"sparsity_gini": summarize(sparsity_gini(record["importance"]))}
    return {}


def infidelity_metrics(record, data, model):
    """Infidelity (Yeh et al., 2019) of every instance, local attribution
    methods: the removed features take the training mean (data["baseline"])."""
    if record["method"] not in LOCAL_ATTRIBUTION_METHODS:
        return {}
    view = model_view(record, data, model)
    X = data["X"][record["instance_idx"]]
    values = [infidelity(view, x, a, data["baseline"], seed=config.random_state)
              for x, a in zip(X, record["attributions"])]
    return {"infidelity": summarize(values)}


def sensitivity_n_metrics(record, data, model):
    """Sensitivity-n (Ancona et al., 2018) of every instance, local attribution
    methods: one row per subset size n (the curve of the paper) and the mean
    over n of every instance (one value for the summary tables)."""
    if record["method"] not in LOCAL_ATTRIBUTION_METHODS:
        return {}
    view = model_view(record, data, model)
    X = data["X"][record["instance_idx"]]
    per_instance = [sensitivity_n(view, x, a, data["baseline"], seed=config.random_state)
                    for x, a in zip(X, record["attributions"])]

    def mean_over_n(correlations):
        values = [v for v in correlations.values() if not np.isnan(v)]
        return np.mean(values) if values else np.nan

    results = {f"sensitivity_n_{n}": summarize([r[n] for r in per_instance])
               for n in per_instance[0]}
    results["sensitivity_n_mean"] = summarize([mean_over_n(r) for r in per_instance])
    return results


def aopcr_metrics(record, data, model):
    """Feature Deletion as AOPCR (Ozyegen et al., 2022) of every instance, local
    attribution methods, in both directions: the removed features take random
    values of the training data. Regression: K = 10 as in the paper;
    classification: K = number of features of the direction's sign (max 10)."""
    if record["method"] not in LOCAL_ATTRIBUTION_METHODS:
        return {}
    view = model_view(record, data, model)
    X = data["X"][record["instance_idx"]]
    results = {}
    for direction in ("positive", "negative"):
        values = []
        for x, a in zip(X, record["attributions"]):
            # Regression: K = 10 as in the paper (min(K, n_features) inside aopcr).
            # Classification: only the features that push the output in this
            # direction, so removing them cannot reach the opposite sign
            # (with K = all features the probability falls again at the end)
            K = 10
            if data["task_type"] == "classification":
                n_signed = int(np.sum(a > 0) if direction == "positive" else np.sum(a < 0))
                K = min(10, n_signed)
            values.append(
                aopcr(view, x, a, data["X_train"], K=K, direction=direction,
                      seed=config.random_state)
                if K > 0 else np.nan       # no feature of this sign: undefined
            )
        results[f"aopcr_{direction}"] = summarize(values)
    return results


def effective_complexity_metrics(record, data, model):
    """Effective Complexity (Nguyen & Martinez, 2020) of every instance, local
    attribution methods, for every eps of config.eval_ec_eps_fractions: eps is
    that fraction of the range of the explained output on the training rows,
    so it has the same meaning for every model and output."""
    if record["method"] not in LOCAL_ATTRIBUTION_METHODS:
        return {}
    view = model_view(record, data, model)
    X = data["X"][record["instance_idx"]]
    predictions = view.predict(data["X_train"])
    output_range = float(np.max(predictions) - np.min(predictions))
    results = {}
    for fraction in config.eval_ec_eps_fractions:
        eps = fraction * output_range
        values = [effective_complexity(view, x, a, data["X_train"], eps,
                                       seed=config.random_state)
                  for x, a in zip(X, record["attributions"])]
        results[f"effective_complexity_eps{round(fraction * 100):g}"] = summarize(values)
    return results


def max_sensitivity_metrics(record, data, model):
    """Max-Sensitivity (Yeh et al., 2019) of every instance, local attribution
    methods, from the explanations of the perturbed points saved by Stage 1:
    no model is needed. An all-zero explanation gives NaN."""
    if record["method"] not in LOCAL_ATTRIBUTION_METHODS:
        return {}
    values = []
    for phi_x, phi_y in zip(record["attributions"], record["max_sens_attributions"]):
        try:
            values.append(max_sensitivity_from_explanations(phi_x, phi_y))
        except ValueError:
            values.append(np.nan)
    return {"max_sensitivity": summarize(values)}


def vsi_metrics(record, data, model):
    """VSI (Visani et al., 2022) for every p of config.eval_vsi_top_p, from the
    runs with different seeds saved by Stage 1: LIME and stochastic KernelSHAP
    per instance, PFI once. No method is run again. p >= n_features gives NaN
    (every run would trivially share all its features)."""
    if "vsi_attributions" in record:
        runs_per_item = record["vsi_attributions"]          # (n, R, d)
    elif "vsi_importance" in record:
        runs_per_item = record["vsi_importance"][None]      # (1, R, d)
    else:
        return {}
    seeds = [int(seed) for seed in record["vsi_seeds"]]
    n_features = runs_per_item.shape[-1]
    results = {}
    for top_p in config.eval_vsi_top_p:
        values = [
            stability_vsi(dict(zip(seeds, runs)).__getitem__, top_p,
                          n_runs=len(seeds), seeds=seeds)
            if top_p < n_features else np.nan
            for runs in runs_per_item
        ]
        results[f"vsi_top{top_p}"] = summarize(values)
    return results


def ablation_truth(data, model):
    """Real global importance (Liao et al., 2024): |test error without feature i
    - test error with all features|, after retraining a clone of the model.
    Error as in PFI: MSE for regression (same shares as R^2), 1 - accuracy for
    classification. Computed once per target and kept in data. None when the
    model cannot be retrained.

      one target, sklearn      -> clone + fit on that target
      several targets, sklearn -> joint_ablation_truth: the whole model is
                                  retrained on all its targets, as it was trained
      PyTorch network          -> None (its training loop is not known)
      anything else            -> None if clone / fit fails"""
    if "ablation_truth" in data:
        return data["ablation_truth"]
    error_fn = zero_one_loss if data["task_type"] == "classification" else mean_squared_error
    truth = None
    if getattr(model, "is_torch_wrapper", False):
        print("[INFO] No ablation ground truth: a PyTorch network cannot be "
              "retrained by the framework (its training loop is not known).")
    else:
        try:
            if isinstance(model, _TargetViewBase):
                truth = joint_ablation_truth(data, model, error_fn)[model.target_index]
            else:
                truth = global_ablation_importance(
                    model, data["X_train_known"], data["y_train_known"],
                    data["X_test_known"], data["y_test_known"], error_fn=error_fn)
        except (NotImplementedError, TypeError) as exc:
            print(f"[INFO] No ablation ground truth (the model cannot be retrained): {exc}")
    data["ablation_truth"] = truth
    return truth


def joint_ablation_truth(data, view, error_fn):
    """Ablation truth of every target of a multi-output sklearn model, which is
    trained on all its targets together (one forest for y1, y2, y3: its splits
    reduce the error of all of them), so a model of one target would be a
    different model. The whole model is cloned and retrained on all targets
    (rows where every target is known); one error per target column.
    Computed once for all targets (d + 1 trainings) and shared through
    data["all_targets"]. Returns an array (n_targets, n_features)."""
    shared = data["all_targets"]
    if "ablation" not in shared:
        X, Y, known = data["X"], shared["Y"], shared["known"]
        train = data["train_idx"][known[data["train_idx"]]]
        test = data["test_idx"][known[data["test_idx"]]]

        def errors(columns):
            # Train on the given features, test error of every target
            fitted = clone(view.model).fit(X[np.ix_(train, columns)], Y[train])
            pred = np.asarray(fitted.predict(X[np.ix_(test, columns)])).reshape(len(test), -1)
            return np.array([error_fn(Y[test, k], pred[:, k]) for k in range(Y.shape[1])])

        n_features = X.shape[1]
        e_all = errors(list(range(n_features)))
        importances = [np.abs(errors([j for j in range(n_features) if j != i]) - e_all)
                       for i in range(n_features)]
        shared["ablation"] = np.array(importances).T
    return shared["ablation"]


def perturbation_truth(data, model, instance_idx):
    """Real local importance of every instance (Liao et al., 2024): perturb one
    feature at a time and measure the change of the error against the true y,
    on the user's model (the same truth for every method). Regression: squared
    error; classification: (1 - probability of the true class)^2. Computed once
    per instance and kept in data; NaN row for an instance without a true y.
    Returns (n instances, n features)."""
    cache = data.setdefault("perturbation_truth", {})
    names, task_type = data["feature_names"], data["task_type"]
    for idx in map(int, instance_idx):
        if idx in cache:
            continue
        if not data["known"][idx]:
            cache[idx] = np.full(len(names), np.nan)
            continue
        y_true = data["y"][idx]
        if task_type == "classification":
            class_index = int(np.flatnonzero(np.asarray(model.classes_) == y_true)[0])
            view = OutputView(model, names, task_type, class_index)
            y_true = 1.0                    # squared error = (1 - p_true)^2
        else:
            view = OutputView(model, names, task_type)
        cache[idx] = local_perturbation_importance(
            view, data["X"][idx], float(y_true), data["X_train"],
            seed=config.random_state)
    return np.array([cache[int(idx)] for idx in instance_idx])


# Global methods whose record holds one importance per feature: "importance" (n features,)
GLOBAL_IMPORTANCE_METHODS = ("TreeSHAP global", "KernelSHAP global", "IG global", "PFI")


def xai_importance(record, data):
    """The importance of every feature according to the record's method, as
    rows (n instances or 1, n features); None if NMAE / KRC does not apply.
    PDP / ALE: mean absolute slope of the curve times the feature's range on
    the training rows (Liao et al., 2024, Eq. 7-8); ALE with several output
    columns (classes): the mean over the columns."""
    method = record["method"]
    if method in LOCAL_ATTRIBUTION_METHODS:
        return np.abs(np.asarray(record["attributions"], dtype=float))
    if method in GLOBAL_IMPORTANCE_METHODS:
        return np.asarray(record["importance"], dtype=float)[None]
    ranges = data["X_train"].max(axis=0) - data["X_train"].min(axis=0)
    if method == "PDP/ICE":
        return np.array([[pdp_slope_importance(grid, curve, ranges[j])
                          for j, (grid, curve) in enumerate(zip(record["grid_values"],
                                                                record["average"]))]])
    if method == "ALE":
        return np.array([[np.mean([pdp_slope_importance(grid, values[:, c], ranges[j])
                                   for c in range(values.shape[1])])
                          for j, (grid, values) in enumerate(zip(record["feature_values"],
                                                                 record["ale_values"]))]])
    return None


def nmae_krc_metrics(record, data, model):
    """NMAE and KRC (Liao et al., 2024) between the method's importance and the
    ground truth: local methods per instance against perturbation_truth,
    global methods (and PDP / ALE slopes) against ablation_truth."""
    importance = xai_importance(record, data)
    if importance is None:
        return {}
    if record["method"] in LOCAL_ATTRIBUTION_METHODS:
        truth = perturbation_truth(data, model, record["instance_idx"])
    else:
        truth = ablation_truth(data, model)
        if truth is None:
            return {}
        truth = truth[None]
    scores = [nmae_krc(t, i) if not np.isnan(t).any() else {"nmae": np.nan, "krc": np.nan}
              for t, i in zip(truth, importance)]
    return {"nmae": summarize([s["nmae"] for s in scores]),
            "krc": summarize([s["krc"] for s in scores])}


def lime_local_model(record, x, i):
    """LIME's local model g of instance i, rebuilt from the record as LIME
    builds it with discretize_continuous=True:
        g(x') = intercept + sum_j w_j * [x'_j is in the same bin as x_j]
    Bins: np.searchsorted on the saved bin edges, as LIME's discretizer does;
    a feature without edges (categorical): [x'_j == x_j]."""
    edges = record["bin_edges"]
    if edges is None:
        raise ValueError("LIME ran without discretisation: g cannot be rebuilt from the record.")
    weights = np.asarray(record["attributions"][i], dtype=float)
    intercept = float(record["intercepts"][i])

    def g(Z):
        Z = np.atleast_2d(np.asarray(Z, dtype=float))
        same_as_x = np.column_stack([
            np.searchsorted(e, Z[:, j]) == np.searchsorted(e, x[j]) if e is not None
            else Z[:, j] == x[j]
            for j, e in enumerate(edges)
        ]).astype(float)
        return intercept + same_as_x @ weights
    return g


def neighbourhood_fidelity_metrics(record, data, model):
    """Neighbourhood Fidelity (Plumb et al., 2019) of LIME: mean squared
    difference between LIME's local model g and the model on 100 neighbours
    of every instance (in squared output units)."""
    if record["method"] != "LIME":
        return {}
    view = model_view(record, data, model)
    X = data["X"][record["instance_idx"]]
    values = [neighbourhood_fidelity(view, lime_local_model(record, x, i), x,
                                     data["X_train"], seed=config.random_state)
              for i, x in enumerate(X)]
    return {"neighbourhood_fidelity": summarize(values)}


def feature_agreement_metrics(records, data):
    """Feature Agreement (Krishna et al., 2022) of every pair of records of one
    target that explain the same thing: local with local (same instances),
    global with global (incl. PDP / ALE slopes), for the same explained class
    (records without a class, e.g. PFI, ALE or regression, match every class).
    Diagnostic only: there is no ground truth. Rows: '<record a> vs <record b>'."""
    k = config.eval_fa_top_k
    groups = {"local": [], "global": []}
    for name, record in records.items():
        importance = xai_importance(record, data)
        if importance is not None:
            scope = "local" if record["method"] in LOCAL_ATTRIBUTION_METHODS else "global"
            groups[scope].append((name, record, importance))
    results = {}
    for scope, members in groups.items():
        for (name_a, rec_a, imp_a), (name_b, rec_b, imp_b) in combinations(members, 2):
            class_a, class_b = rec_a.get("explained_class"), rec_b.get("explained_class")
            if class_a is not None and class_b is not None and class_a != class_b:
                continue
            if scope == "local" and not np.array_equal(rec_a["instance_idx"], rec_b["instance_idx"]):
                continue
            fa = feature_agreement(imp_a, imp_b, k)["per_instance"]
            results[f"{name_a} vs {name_b}"] = {
                "method": f"{rec_a['method']} vs {rec_b['method']}",
                f"feature_agreement_top{k}": summarize(
                    fa, rec_a["instance_idx"] if scope == "local" else None),
            }
    return results



class DesiredClassView:
    """Classification as the counterfactual metrics (written for a target
    range) need to see it: .predict() returns 1 if the model predicts the
    desired class, else 0. With desired_range (1, 1), "inside the range"
    then means "the desired class"."""

    def __init__(self, view, desired_label):
        self.view = view
        self.desired_label = desired_label

    def predict(self, X):
        return (self.view.predict_label(X) == self.desired_label).astype(float)


def counterfactual_target(run, data, model):
    """Model, desired range and training targets for one DiCE run."""
    view = OutputView(model, data["feature_names"], data["task_type"])
    if data["task_type"] == "classification":
        desired = run["desired_label"]
        return (DesiredClassView(view, desired), (1.0, 1.0),
                (data["y_train_known"] == desired).astype(float))
    return view, tuple(run["desired_range"]), data["y_train_known"].astype(float)


def counterfactual_metrics(record, data, model):
    """Validity, Proximity, Sparsity and Justification of DiCE: one value
    per run (one run per desired target of each instance)."""
    if record["method"] != "DiCE":
        return {}
    values = {"validity": [], "proximity_continuous": [], "proximity_categorical": [],
              "cf_sparsity": [], "justification": []}
    run_instance = []          # the instance of every run (for the per-instance CSV)
    for i, runs in zip(record["instance_idx"], record["runs"]):
        x = data["X"][i]
        for run in runs:
            run_instance.append(i)
            view, desired_range, y_train = counterfactual_target(run, data, model)
            C = run["counterfactuals"]
            values["validity"].append(validity(view, C, desired_range, run["k_requested"]))
            prox = proximity(x, C, data["X_train"], data["categorical_idx"])
            values["proximity_continuous"].append(prox["continuous"])
            values["proximity_categorical"].append(prox["categorical"])
            values["cf_sparsity"].append(counterfactual_sparsity(x, C))
            values["justification"].append(justification_score(
                view, C, data["X_train_known"], y_train, desired_range,
                seed=config.random_state))
    return {name: summarize(v, run_instance) for name, v in values.items()}



class LabelView:
    """The model as Anchors' metrics need to see it: .predict() returns the
    predicted label (OutputView.predict_label), on numpy arrays."""

    def __init__(self, view):
        self.view = view

    def predict(self, X):
        return self.view.predict_label(X)


def anchors_metrics(record, data, model):
    """Precision and Coverage of each anchor on the test set, its rule length,
    and Anchors' own estimates (diagnostic: measured on its own samples)."""
    if record["method"] != "Anchors":
        return {}
    labels = LabelView(OutputView(model, data["feature_names"], data["task_type"]))
    precision, coverage, length = [], [], []
    for i, names in zip(record["instance_idx"], record["rules"]):
        conditions = parse_anchor_names(names, record["feature_names"])
        result = anchor_precision_cover(labels, data["X"][i], data["X_test"], conditions)
        precision.append(result["precision"])
        coverage.append(result["coverage"])
        # Shown conditions: a range "a < f <= b" counts as one
        length.append(average_rule_length([names]))
    return {
        "anchors_precision": summarize(precision),
        "anchors_coverage": summarize(coverage),
        "average_rule_length": summarize(length),
        "anchors_own_precision": summarize(record["own_precision"]),
        "anchors_own_coverage": summarize(record["own_coverage"]),
    }



def heterogeneity_metrics(record, data, model):
    """Heterogeneity of the ICE curves around the PDP, per feature and
    summarized over the features: R_L2 / (N*m) (squared output units) and its
    share of the curves' variation (unitless)."""
    if record["method"] != "PDP/ICE":
        return {}
    per_feature = {
        name: ice_heterogeneity(curves)
        for name, curves in zip(record["feature_names"], record["individual"])
    }
    results = {}
    for key, metric in (("mean", "ice_heterogeneity"), ("share", "ice_heterogeneity_share")):
        results[metric] = summarize([h[key] for h in per_feature.values()])
        for name, h in per_feature.items():
            results[f"{metric}_{name}"] = summarize([h[key]])
    return results



def surrogate_fidelity_metrics(record, data, model):
    """How closely the network that IG explained follows the user's model on
    the test rows (global surrogate fidelity): regression -> R^2 of the
    network's prediction against the model's prediction; classification ->
    share of rows where both predict the same class.

    Measured whenever IG explained another model than the user's:
      surrogate  (using_surrogate) -> a network trained to mimic the model;
                                      it standardizes its inputs itself
      demo network (a "scaler" is saved) -> a network trained on the true y
                                      (sklearn demos); its inputs are scaled
    Not measured when the user's model is itself the network IG explained."""
    is_demo_network = record.get("scaler") is not None
    if record["method"] != "IG" or not (record.get("using_surrogate") or is_demo_network):
        return {}
    import torch
    X = data["X_test"]
    model_out = OutputView(model, data["feature_names"], data["task_type"]).predict_label(X)
    X_in = record["scaler"].transform(X) if is_demo_network else X
    with torch.no_grad():
        out = record["network"].eval()(torch.tensor(X_in, dtype=torch.float32)).numpy()
    out = out.reshape(len(X), -1)
    if data["task_type"] != "classification":
        return {"surrogate_r2": summarize([r2_score(model_out.astype(float), out[:, 0])])}
    # One output: logit of the second class; several: one score per class.
    # The demo network is trained on the model's classes, in the same order
    classes = np.asarray(record["surrogate_classes"] if record.get("surrogate_classes")
                         else model.classes_)
    predicted = classes[(out[:, 0] > 0).astype(int) if out.shape[1] == 1 else out.argmax(axis=1)]
    return {"surrogate_agreement": summarize([np.mean(predicted == model_out)])}


def evaluate_record(name, record, data, model):
    """Every metric that applies to one record. A failing metric is reported
    and the other metrics still run."""
    results = {"method": record["method"]}
    for metric_fn in (runtime_metrics, sparsity_metrics, infidelity_metrics,
                      sensitivity_n_metrics, aopcr_metrics,
                      effective_complexity_metrics, max_sensitivity_metrics,
                      vsi_metrics, nmae_krc_metrics,
                      neighbourhood_fidelity_metrics,
                      counterfactual_metrics, anchors_metrics,
                      heterogeneity_metrics, surrogate_fidelity_metrics):
        try:
            results.update(metric_fn(record, data, model))
        except Exception as exc:
            print(f"[ERROR] {metric_fn.__name__} failed for {name}: "
                  f"{type(exc).__name__}: {exc}")
            results[metric_fn.__name__] = {"error": f"{type(exc).__name__}: {exc}"}
    # Local records: a metric with one value per explained instance gets the
    # record's instance_idx (metrics that pass their own, e.g. DiCE, keep it)
    if "instance_idx" in record:
        idx = np.asarray(record["instance_idx"]).ravel()
        for summary in results.values():
            if (isinstance(summary, dict) and "values" in summary
                    and "instance_idx" not in summary and len(summary["values"]) == len(idx)):
                summary["instance_idx"] = [int(i) for i in idx]
    return results


PER_INSTANCE_KEYS = ("values", "instance_idx")


def save_results(all_results, output_dir):
    """<output_dir>/evaluation_results/:
      metrics.json              summaries of every metric (no raw values)
      metrics.csv               one row per target, record and metric (summary)
      metrics_per_instance.csv  one row per value behind every summary:
                                target, record, method, metric, instance_idx, value
                                (instance_idx empty for global metrics; value
                                empty where the metric was NaN for that item)"""
    folder = Path(output_dir) / "evaluation_results"
    folder.mkdir(parents=True, exist_ok=True)

    def summary_only(summary):
        if not isinstance(summary, dict):
            return summary
        return {k: v for k, v in summary.items() if k not in PER_INSTANCE_KEYS}

    summaries = {
        target: {name: {metric: summary_only(summary) for metric, summary in results.items()}
                 for name, results in records.items()}
        for target, records in all_results.items()
    }
    with open(folder / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summaries, f, indent=4, ensure_ascii=False, default=str)
    rows = [
        {"target": target, "record": name, "method": results["method"],
         "metric": metric, **summary}
        for target, records in summaries.items()
        for name, results in records.items()
        for metric, summary in results.items() if metric != "method"
    ]
    pd.DataFrame(rows).to_csv(folder / "metrics.csv", index=False)

    per_instance = []
    for target, records in all_results.items():
        for name, results in records.items():
            for metric, summary in results.items():
                if not isinstance(summary, dict) or "values" not in summary:
                    continue
                idx = summary.get("instance_idx") or [None] * len(summary["values"])
                per_instance.extend(
                    {"target": target, "record": name, "method": results["method"],
                     "metric": metric, "instance_idx": i, "value": v}
                    for i, v in zip(idx, summary["values"]))
    pd.DataFrame(per_instance,
                 columns=["target", "record", "method", "metric", "instance_idx", "value"]
                 ).astype({"instance_idx": "Int64"}).to_csv(
        folder / "metrics_per_instance.csv", index=False)
    return folder


def run_evaluation(prepared, output_dir):
    """Stage 2: the metrics of every record of every target (prepared: the
    (target, payload, prepared_inputs) list of main.py)."""
    all_results = {}
    # Every target column and the rows where all of them are known: a
    # multi-output model is retrained on all its targets (joint_ablation_truth)
    targets = [target for target, _, _ in prepared]
    df = prepared[0][1]["full_dataset"]
    known = np.ones(len(df), dtype=bool)
    for _, payload, _ in prepared:
        if payload.get("target_known") is not None:
            known &= np.asarray(payload["target_known"], dtype=bool)
    all_targets = {"Y": df[targets].to_numpy(), "known": known}

    for target, payload, prepared_inputs in prepared:
        data = prepare_eval_data(payload, prepared_inputs)
        data["all_targets"] = all_targets       # shared by every target
        records = load_records(output_dir, target)
        print(f"\nEvaluation of target '{target}': {len(records)} records")
        all_results[str(target)] = {
            name: evaluate_record(name, record, data, prepared_inputs["model"])
            for name, record in records.items()
        }
        # Metrics of pairs of records (methods compared with each other)
        try:
            all_results[str(target)].update(feature_agreement_metrics(records, data))
        except Exception as exc:
            print(f"[ERROR] feature_agreement_metrics failed for target '{target}': "
                  f"{type(exc).__name__}: {exc}")
    folder = save_results(all_results, output_dir)
    # What the report (make_report.py) needs to know about the run and cannot
    # read from the metrics: the task type of every target, as main.py set it
    with open(folder / "run_info.json", "w", encoding="utf-8") as f:
        json.dump({"task_type": {str(target): inputs["task_type"]
                                 for target, _, inputs in prepared}}, f, indent=4)
    print(f"Evaluation results: {folder.resolve()}")
    return all_results
