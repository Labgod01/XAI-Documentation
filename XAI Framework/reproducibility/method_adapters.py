"""
Method adapters: one explain_fn per XAI method (no longer used by the
evaluation, which reads the stage-1 records; kept to show that the
framework's explanations are reproducible from the same settings, with
test_reproducibility.py and test_side_by_side.py in this folder).

An explain_fn takes one instance x (1D array) and, optionally, a random seed,
and returns the explanation as a 1D array (n_features,): no plots, no files.
It uses the same settings as the framework's run_<method>, so the metrics
evaluate the explanations that the framework produces.

Seed: seed=None uses the framework's random_state, so repeated calls on the
same x give the same explanation (Max-Sensitivity then measures the effect of
the input change only, not of the random sampling). Stability (VSI) passes
different seeds on purpose.
"""

import numpy as np
import pandas as pd
from lime.lime_tabular import LimeTabularExplainer
from sklearn.utils import check_random_state
from xai_assessment.nmae_krc import pdp_slope_importance
from evaluation import class_raw_score

def make_lime_explain_fn(prepared_inputs, class_index=None):
    """
    explain_fn for LIME, with the settings of xai_methods/lime.py.

    Differences from the framework, needed by the metrics:
      - all the features are explained (the framework shows the top 5);
      - the weights are read from exp.local_exp (feature index -> weight),
        so no mapping from LIME's rules to features is needed.

    The function also keeps the LIME explainer and the last explanation
    (explain_fn.explainer, explain_fn.last), needed by Neighbourhood-fidelity.
    """
    model = prepared_inputs["model"]
    feature_names = prepared_inputs["feature_names"]
    task_type = prepared_inputs["task_type"]
    metadata = prepared_inputs["metadata"]
    default_seed = metadata["random_state"]

    # Same prediction function as the framework
    if task_type == "classification":
        def predict_fn(X):
            return model.predict_proba(pd.DataFrame(X, columns=feature_names))
        label = class_index        # column of predict_proba = explained class
    else:
        def predict_fn(X):
            return model.predict(pd.DataFrame(X, columns=feature_names))
        label = 1                  # LIME stores a regression explanation under label 1

    # Same explainer as the framework
    cat_indices = [feature_names.index(c) for c in metadata["categorical_features"]
                   if c in feature_names]
    explainer = LimeTabularExplainer(
        training_data=prepared_inputs["X_np"],
        feature_names=feature_names,
        categorical_features=cat_indices if cat_indices else None,
        class_names=metadata["class_names"],
        mode=task_type,
        random_state=default_seed,
    )

    def explain_fn(x, seed=None):
        # Reset LIME's random generator, so the same seed gives the same samples.
        # LIME shares one generator between the explainer, its discretizer and
        # its linear-model part: all three must get the new one.
        rng = check_random_state(default_seed if seed is None else seed)
        explainer.random_state = rng
        explainer.base.random_state = rng
        if explainer.discretizer is not None:
            explainer.discretizer.random_state = rng
        # Same function as the framework one but for all the features
        exp = explainer.explain_instance(
            data_row=np.asarray(x, dtype=float).ravel(),
            predict_fn=predict_fn,
            num_features=len(feature_names),
            labels=(label,),
        )
        explain_fn.last = exp

        # Weights of all the features, in the order of feature_names
        weights = np.zeros(len(feature_names))
        for j, w in exp.local_exp[label]:
            weights[j] = w
        return weights

    explain_fn.explainer = explainer
    explain_fn.last = None
    return explain_fn

def make_tree_shap_explain_fn(prepared_inputs, class_index=None):
    """
    explain_fn for TreeSHAP, with the settings of xai_methods/tree_shap.py:
    shap.TreeExplainer(tree_model) without background data (the framework's
    default). The evaluation does not change this on purpose: with the
    metrics' baseline (training mean) as SHAP background, the removal metrics
    would measure SHAP's own definition (Infidelity close to 0 by construction).

    Output space (classification): TreeSHAP explains the probability for a
    random forest, but the raw score (log-odds) for boosting models. The
    explain_fn finds out which one, by SHAP's additivity
        base value + sum of SHAP values = the explained output,
    and stores it in explain_fn.output_space, so that the metrics use the
    same output ("probability", "log_odds" or "raw_score").

    Returns None (with a message) when TreeSHAP cannot explain the model,
    as in the framework (PyTorch networks, model chains).
    """
    import shap
    from multi_output import shap_for_class

    model = prepared_inputs["model"]
    feature_names = prepared_inputs["feature_names"]
    task_type = prepared_inputs["task_type"]

    # Same checks and model selection as the framework
    if getattr(model, "is_torch_wrapper", False):
        print("Evaluation: TreeSHAP skipped (not applicable to PyTorch networks).")
        return None
    tree_model, output_index = model, None
    if hasattr(model, "tree_model_for_shap"):
        tree_model, output_index = model.tree_model_for_shap()
        if tree_model is None:
            print(f"Evaluation: TreeSHAP skipped. {output_index}")
            return None

    try:
        explainer = shap.TreeExplainer(tree_model)
    except Exception as exc:   # e.g. sklearn GradientBoostingClassifier with 3+ classes
        print(f"Evaluation: TreeSHAP skipped ({type(exc).__name__}: {exc}).")
        return None

    def shap_values_of(x):
        x_df = pd.DataFrame(np.atleast_2d(np.asarray(x, dtype=float)), columns=feature_names)
        values = explainer(x_df)
        if output_index is not None:            # one target of a multi-output model
            values = values[..., output_index]
        return shap_for_class(values, class_index)[0]   # this class (None: regression)

    def explain_fn(x, seed=None):
        # TreeSHAP is exact and has no randomness: the seed is ignored
        return np.asarray(shap_values_of(x).values, dtype=float)

    def explain_many(X):
        """SHAP values of many rows at once, 2D array (n_rows, n_features)."""
        X_df = pd.DataFrame(np.atleast_2d(np.asarray(X, dtype=float)), columns=feature_names)
        values = explainer(X_df)
        if output_index is not None:
            values = values[..., output_index]
        return np.asarray(shap_for_class(values, class_index).values, dtype=float)

    explain_fn.explain_many = explain_many
    
    # Which output did TreeSHAP explain? Check the additivity on one instance
    explain_fn.output_space = "value" if task_type != "classification" else "probability"
    if task_type == "classification":
        x0 = prepared_inputs["X_np"][0]
        e0 = shap_values_of(x0)
        explained = float(np.sum(e0.values) + np.asarray(e0.base_values).ravel()[0])
        x0_df = pd.DataFrame(x0.reshape(1, -1), columns=feature_names)
        p = float(np.asarray(model.predict_proba(x0_df))[0, class_index])
        p_clip = min(max(p, 1e-12), 1 - 1e-12)
        try:
            raw = float(class_raw_score(model, x0_df, class_index)[0])
        except AttributeError:
            raw = None
        # The model's own raw score is preferred to log(p / (1 - p)): computing
        # it back from a rounded probability (e.g. float32 in XGBoost) is inexact
        if np.isclose(explained, p, atol=1e-4):
            explain_fn.output_space = "probability"
        elif raw is not None and np.isclose(explained, raw, atol=1e-3):
            explain_fn.output_space = "raw_score"
        elif np.isclose(explained, np.log(p_clip / (1 - p_clip)), atol=1e-3):
            explain_fn.output_space = "log_odds"
        else:
            print("Evaluation: could not match TreeSHAP's output to the model's "
                  "probabilities or scores; the metrics use probabilities.")

    explain_fn.explainer = explainer
    return explain_fn


def make_kernel_shap_explain_fn(prepared_inputs, class_index=None):
    """
    explain_fn for KernelSHAP, with the settings of xai_methods/kernel_shap.py:
    shap.KernelExplainer(predict_fn, background) with a background of 50 rows
    of the reference dataset (shap.sample), and the default number of samples.

    KernelSHAP estimates the SHAP values from random subsets of features, so
    it can have randomness. The framework does not fix it (two runs can give
    slightly different values); here it is fixed with the seed, so that the
    same seed gives the same explanation. The background stays the same for
    every seed, as in the framework (shap.sample uses its own fixed seed).

    Note: with the default number of samples (2 * M + 2048), a model with
    M <= 11 features has at most 2^11 = 2048 subsets, which KernelSHAP all
    evaluates: the result is then exact and the same for every seed
    (Stability / VSI = 100 by construction). Randomness appears from M = 12.

    The explained output is the one of predict_fn: the probability of the
    explained class (classification) or the value (regression).
    """
    import shap
    from multi_output import shap_for_class

    model = prepared_inputs["model"]
    feature_names = prepared_inputs["feature_names"]
    task_type = prepared_inputs["task_type"]
    default_seed = prepared_inputs["metadata"]["random_state"]

    # Same prediction function and background as the framework
    if task_type == "classification":
        def predict_fn(X):
            return model.predict_proba(pd.DataFrame(X, columns=feature_names))
    else:
        def predict_fn(X):
            return model.predict(pd.DataFrame(X, columns=feature_names))

    background = shap.sample(prepared_inputs["reference_dataset"], 50)
    explainer = shap.KernelExplainer(predict_fn, background)

    def explain_fn(x, seed=None):
        # KernelSHAP draws its random subsets with numpy's global generator
        np.random.seed(default_seed if seed is None else seed)
        values = explainer(np.atleast_2d(np.asarray(x, dtype=float)), silent=True)
        return np.asarray(shap_for_class(values, class_index)[0].values, dtype=float)

    explain_fn.output_space = "probability" if task_type == "classification" else "value"
    explain_fn.explainer = explainer
    return explain_fn

class IGOutput:
    """
    The output that Integrated Gradients explained, as a model with .predict():
    the network that IG used (the main PyTorch model, a user-given model, the
    demo network or a surrogate), on raw features.

      regression     -> the network's output (e.g. MW)
      classification -> the network's score (logit) of the explained class:
                        IG explains the network output, not the probability.
                        A network with one output gives the score of class 1;
                        class 0 is its negative, as in xai_methods/ig.py.
    """

    def __init__(self, network, scaler=None, target=None, sign=1.0):
        self.network = network
        self.scaler = scaler          # demo network: trained on scaled features
        self.target = target          # output column (networks with 2+ outputs)
        self.sign = sign              # -1 for class 0 of a one-output network

    def to_input(self, X):
        """Raw features -> the network's input (scaled for the demo network)."""
        import torch
        X = np.atleast_2d(np.asarray(X, dtype=np.float32))
        if self.scaler is not None:
            X = self.scaler.transform(X).astype(np.float32)
        return torch.tensor(X, dtype=torch.float32)

    def predict(self, X):
        import torch
        with torch.no_grad():
            out = self.network(self.to_input(X)).cpu().numpy()
        out = out.reshape(len(out), -1)
        column = out[:, self.target] if self.target is not None else out[:, 0]
        return self.sign * column.astype(float)


def make_ig_explain_fn(prepared_inputs, ig_result):
    """
    explain_fn for Integrated Gradients, with the settings of xai_methods/ig.py.

    It reuses the network that run_ig() used and returned (ig_result: the
    dict of one target / class returned by run_ig), so nothing is trained
    again. ig_result must contain "ig_model", "ig_scaler", "target_class",
    "baseline" and "n_steps".

    The metrics must use the output that IG explained: explain_fn.output is
    an IGOutput (the network's value or logit), to give to the metrics as the
    model f. When IG explains a surrogate, explain_fn.surrogate_fidelity(X)
    says how well the surrogate imitates the original model.
    """
    import torch
    from captum.attr import IntegratedGradients

    model = prepared_inputs["model"]
    feature_names = prepared_inputs["feature_names"]
    task_type = prepared_inputs["task_type"]
    network = ig_result["ig_model"]
    scaler = ig_result.get("ig_scaler")
    explained_index = ig_result.get("target_class")
    baseline_setting = ig_result["baseline"]
    n_steps = ig_result["n_steps"]

    # Output of the explained class: same rule as the framework (step 9)
    target, sign = None, 1.0
    if task_type == "classification":
        n_outputs = IGOutput(network, scaler).to_input(prepared_inputs["X_np"][:1])
        with torch.no_grad():
            n_outputs = network(n_outputs).shape[-1]
        if n_outputs == 1:
            sign = -1.0 if explained_index == 0 else 1.0
        else:
            target = explained_index
    output = IGOutput(network, scaler, target, sign)

    # Baseline: same rule as the framework (step 8), in the network's input space
    if baseline_setting == "zero" or (baseline_setting == "mean" and scaler is not None):
        # zero; or, for the demo network, zero in scaled space = training mean
        def baseline_for(x_tensor):
            return torch.zeros_like(x_tensor)
    elif baseline_setting == "mean":
        mean_values = np.asarray(prepared_inputs["reference_dataset"][feature_names].mean(axis=0),
                                 dtype=np.float32).reshape(1, -1)
        def baseline_for(x_tensor):
            return torch.tensor(mean_values, dtype=torch.float32)
    else:
        raise ValueError("ig_baseline must be 'zero' or 'mean'.")

    ig = IntegratedGradients(network)

    def explain_fn(x, seed=None):
        # IG has no randomness: the seed is ignored
        x_tensor = output.to_input(x)
        attributions = ig.attribute(x_tensor, baselines=baseline_for(x_tensor),
                                    target=target, n_steps=n_steps)
        return sign * attributions.detach().cpu().numpy().ravel().astype(float)

    def surrogate_fidelity(X):
        """
        How well IG's network imitates the original model on X (only
        meaningful when IG explains a surrogate):
          regression     -> R^2 between the two models' predictions
          classification -> fraction of rows where they predict the same class
        """
        X = np.atleast_2d(np.asarray(X, dtype=float))
        X_df = pd.DataFrame(X, columns=feature_names)
        original = np.asarray(model.predict(X_df))
        if task_type == "regression":
            imitation = output.predict(X)
            ss_res = np.sum((original - imitation) ** 2)
            ss_tot = np.sum((original - original.mean()) ** 2)
            return float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
        with torch.no_grad():
            scores = network(output.to_input(X)).cpu().numpy().reshape(len(X), -1)
        classes = ig_result.get("class_list")
        if classes is None:
            classes = list(np.unique(original))
        if scores.shape[1] == 1:
            predicted = np.where(scores[:, 0] >= 0, classes[1], classes[0])
        else:
            predicted = np.asarray(classes)[scores.argmax(axis=1)]
        return float(np.mean(predicted == original))

    explain_fn.output = output
    explain_fn.output_space = "value" if task_type == "regression" else "network_score"
    explain_fn.using_surrogate = bool(ig_result.get("using_surrogate", False))
    explain_fn.surrogate_fidelity = surrogate_fidelity
    explain_fn.baseline_for = baseline_for
    return explain_fn

# --------------------------------------------------------------------------- #
#  Global methods: explain_fn(seed=None) -> one value per feature for the
#  whole model (no instance x)
# --------------------------------------------------------------------------- #

def make_pfi_explain_fn(unified_payload, prepared_inputs):
    """
    explain_fn for Permutation Feature Importance, with the settings of
    xai_methods/pfi.py: sklearn's permutation_importance on the rows with a
    true target value, the framework's scoring metric (default: r2 for
    regression, accuracy for classification) and n_repeats=10.

    PFI is global: explain_fn(seed) takes no instance and returns
    importances_mean (one value per feature). The seed changes the random
    permutations (Stability / VSI); seed=None uses the framework's random_state.

    Returns None (with a message) when no row has a true target value.
    """
    from sklearn.inspection import permutation_importance

    model = prepared_inputs["model"]
    feature_names = prepared_inputs["feature_names"]
    metadata = prepared_inputs["metadata"]
    df = unified_payload["full_dataset"]
    target = prepared_inputs["active_target_col"]
    default_seed = metadata["random_state"]

    # Same scoring as the framework
    scoring = metadata.get("scoring_metric") or (
        "accuracy" if prepared_inputs["task_type"] == "classification" else "r2")

    # Same rows as the framework: only true target values
    known = unified_payload.get("target_known")
    rows = (pd.Series(True, index=df.index) if known is None
            else known.reindex(df.index, fill_value=False))
    if int(rows.sum()) == 0:
        print(f"Evaluation: PFI skipped (target '{target}' has no true values).")
        return None
    X_rows = df.loc[rows, feature_names]
    y_rows = df.loc[rows, target].values

    def explain_fn(seed=None):
        result = permutation_importance(
            estimator=model, X=X_rows, y=y_rows, scoring=scoring, n_repeats=10,
            random_state=default_seed if seed is None else seed,
            n_jobs=1 if getattr(model, "is_torch_wrapper", False) else -1,
        )
        return np.asarray(result.importances_mean, dtype=float)

    explain_fn.scoring = scoring
    return explain_fn

def make_tree_shap_global_explain_fn(prepared_inputs, class_index=None):
    """
    explain_fn for global TreeSHAP, with the settings of xai_methods/tree_shap.py:
    the mean absolute SHAP value of each feature over the reference dataset.

    Built on the local TreeSHAP explain_fn (same explainer, same class and
    output). TreeSHAP has no randomness, so the seed is ignored. The values
    are recomputed at every call (not stored), so that Runtime Latency
    measures the real cost.

    Returns None when TreeSHAP cannot explain the model.
    """
    local_fn = make_tree_shap_explain_fn(prepared_inputs, class_index)
    if local_fn is None:
        return None
    X_ref = np.asarray(prepared_inputs["reference_dataset"], dtype=float)

    def explain_fn(seed=None):
        return np.mean(np.abs(local_fn.explain_many(X_ref)), axis=0)

    explain_fn.output_space = local_fn.output_space
    return explain_fn

def make_pdp_explain_fn(prepared_inputs, class_index=None):
    """
    explain_fn for PDP / ICE, with the settings of xai_methods/pdp_ice.py:
    sklearn's partial dependence with grid_resolution=20 on the reference
    dataset, predict_proba for classification.

    Differences from the framework, needed by the metrics:
      - all the features are computed (the framework plots up to 6 PDPs and
        2 ICE plots);
      - the curves are computed with sklearn.inspection.partial_dependence,
        the function behind the framework's PartialDependenceDisplay (same grid,
        same values). The display only *draws* a sample of 50 ICE lines; the
        raw values it stores, and the ones used here, have one line per row.

    explain_fn(seed=None) returns one importance per feature: the PDP's mean
    absolute slope times the feature's range (Liao et al., 2024, Eq. 7-8,
    via pdp_slope_importance). PDP has no randomness: the seed is ignored.
    explain_fn.curves(j) returns (grid, pdp, ice) of feature j, where ice is
    a 2D array (n_rows, n_grid) for Heterogeneity.
    """
    from sklearn.inspection import partial_dependence
    from xai_assessment.nmae_krc import pdp_slope_importance

    model = prepared_inputs["model"]
    feature_names = prepared_inputs["feature_names"]
    task_type = prepared_inputs["task_type"]
    X_ref = prepared_inputs["reference_dataset"].astype(float)
    feature_range = np.ptp(X_ref.to_numpy(), axis=0)

    options = {"grid_resolution": 20, "kind": "both"}
    if task_type == "classification":
        options["response_method"] = "predict_proba"

    def curves(j):
        result = partial_dependence(model, X_ref, [j], **options)
        grid = np.asarray(result["grid_values"][0], dtype=float)
        average = np.asarray(result["average"], dtype=float)
        individual = np.asarray(result["individual"], dtype=float)
        if task_type == "classification":
            if average.shape[0] > 1:            # 3+ classes: one curve per class
                average, individual = average[class_index], individual[class_index]
            else:                               # binary: the curve of classes_[1]
                average, individual = average[0], individual[0]
                if class_index == 0:            # classes_[0]: probability 1 - p
                    average, individual = 1 - average, 1 - individual
        else:
            average, individual = average[0], individual[0]
        return grid, average, individual

    def explain_fn(seed=None):
        importance = np.zeros(len(feature_names))
        for j in range(len(feature_names)):
            grid, average, _ = curves(j)
            importance[j] = pdp_slope_importance(grid, average, feature_range[j])
        return importance

    explain_fn.curves = curves
    explain_fn.output_space = "probability" if task_type == "classification" else "value"
    return explain_fn

def pdp_grid(values, grid_resolution=20, percentiles=(0.05, 0.95)):
    """
    The grid scikit-learn uses for a PDP: the unique values if there are at
    most grid_resolution of them, else grid_resolution equally spaced points
    between the two percentiles.
    """
    values = np.asarray(values, dtype=float)
    unique = np.unique(values)
    if len(unique) <= grid_resolution:
        return unique
    from scipy.stats.mstats import mquantiles   # the percentiles scikit-learn uses
    low, high = mquantiles(values, prob=percentiles)
    return np.linspace(low, high, grid_resolution)


def make_ale_explain_fn(prepared_inputs, class_index=None):
    """
    explain_fn for ALE, with the settings of xai_methods/ale.py: alibi's ALE
    with the framework's prediction function (predict_proba for
    classification), explained on X_np (the reference dataset), for all
    features (the framework plots the first 3 or features_to_plot).

    explain_fn(seed=None) returns one importance per feature: the ALE curve's
    mean absolute slope times the feature's range (as for PDP; Liao et al.,
    2024, use PDP only, applying it to ALE is our extension). ALE has no
    randomness: the seed is ignored.

    The slope is taken on the same grid as the PDP (20 points between the 5th
    and 95th percentiles, or the unique values if there are fewer), with the
    ALE curve interpolated there. alibi's own grid can have hundreds of tiny
    bins; the mean absolute slope then adds up their noise, and a feature
    with no effect gets a clearly non-zero importance.

    alibi gives one ALE column per model output: regression has one,
    classification one per class (column class_index).
    """
    import numpy as _np
    if not hasattr(_np, "object"):        # same NumPy 2.x fix as the framework
        _np.object = object
    from alibi.explainers.ale import ALE
    from xai_assessment.nmae_krc import pdp_slope_importance

    model = prepared_inputs["model"]
    feature_names = prepared_inputs["feature_names"]
    task_type = prepared_inputs["task_type"]
    X_np = np.asarray(prepared_inputs["X_np"], dtype=float)
    feature_range = np.ptp(X_np, axis=0)

    # Same prediction function and explainer as the framework
    if task_type == "classification":
        def predict_fn(X):
            return model.predict_proba(pd.DataFrame(X, columns=feature_names))
    else:
        def predict_fn(X):
            return model.predict(pd.DataFrame(X, columns=feature_names))
    explainer = ALE(predictor=predict_fn, feature_names=feature_names,
                    target_names=prepared_inputs["metadata"].get("class_names"))
    column = class_index if task_type == "classification" else 0

    def explain_fn(seed=None):
        exp = explainer.explain(X_np)
        importance = np.zeros(len(feature_names))
        for j in range(len(feature_names)):
            ale_grid = np.asarray(exp.feature_values[j], dtype=float).ravel()
            curve = np.asarray(exp.ale_values[j], dtype=float)
            curve = curve[:, column] if curve.ndim == 2 else curve.ravel()
            if len(ale_grid) < 2:                   # constant feature: no slope
                continue
            grid = pdp_grid(X_np[:, j])
            importance[j] = pdp_slope_importance(grid, np.interp(grid, ale_grid, curve),
                                                 feature_range[j])
        return importance

    explain_fn.output_space = "probability" if task_type == "classification" else "value"
    return explain_fn

# --------------------------------------------------------------------------- #
#  Rules and counterfactuals: explain_fn(x, seed=None) -> not a vector
# --------------------------------------------------------------------------- #

def make_anchors_explain_fn(unified_payload, prepared_inputs):
    """
    explain_fn for Anchors, with the settings of xai_methods/anchors.py:
    AnchorTabularExplainer on X_np, categorical features turned into
    positions for the library, threshold=0.95, the random state fixed through
    numpy's global generator. Classification only.

    explain_fn(x, seed=None) returns the anchor of x as the list of its
    conditions (exp.names()), e.g. ["temperature > 30.10", "5.00 < hour <= 18.00"]:
    the input of Average rule length, and, through parse_anchor_names, of
    Precision and Coverage. explain_fn.last keeps the last explanation (its
    own precision() / coverage() estimates, for comparison).

    Anchors explains the class predicted for x (not class_to_explain).
    Returns None for regression, as the framework skips it.
    """
    from anchor import anchor_tabular

    if prepared_inputs["task_type"] != "classification":
        print("Evaluation: Anchors skipped (classification only).")
        return None

    model = prepared_inputs["model"]
    feature_names = prepared_inputs["feature_names"]
    X_np = prepared_inputs["X_np"]
    metadata = prepared_inputs["metadata"]
    default_seed = metadata["random_state"]

    # Same handling of categorical features as the framework
    cat_cols = metadata.get("categorical_features", [])
    cat_indices = [feature_names.index(col) for col in cat_cols if col in feature_names]
    categories = {idx: np.unique(X_np[:, idx]) for idx in cat_indices}
    categorical_names = {
        idx: [f"{v:g}" if isinstance(v, (int, float, np.number)) else str(v) for v in values]
        for idx, values in categories.items()
    }

    def to_positions(X):
        X = np.array(X, dtype=object if X_np.dtype == object else float, copy=True)
        for idx, values in categories.items():
            X[:, idx] = np.searchsorted(values, X[:, idx])
        return X

    def to_values(X):
        X = np.array(X, dtype=object if X_np.dtype == object else float, copy=True)
        for idx, values in categories.items():
            X[:, idx] = values[X[:, idx].astype(int)]
        return X

    def predict_fn(X):
        return model.predict(pd.DataFrame(to_values(X), columns=feature_names))

    class_names = metadata.get("class_names")
    if class_names is None:
        class_names = [str(c) for c in model.classes_]

    explainer = anchor_tabular.AnchorTabularExplainer(
        class_names=class_names,
        feature_names=feature_names,
        train_data=to_positions(X_np),
        categorical_names=categorical_names,
    )

    def explain_fn(x, seed=None):
        # The anchor library draws its samples with numpy's global generator
        np.random.seed(default_seed if seed is None else seed)
        exp = explainer.explain_instance(
            data_row=to_positions(np.asarray(x).reshape(1, -1))[0],
            classifier_fn=predict_fn,
            threshold=0.95,
            verbose=False,
        )
        explain_fn.last = exp
        return list(exp.names())

    explain_fn.last = None
    return explain_fn

def make_dice_explain_fn(unified_payload, prepared_inputs):
    """
    explain_fn for DiCE counterfactuals, with the settings of
    xai_methods/counterfactuals.py: dice_ml with the "random" method,
    total_CFs=3, the framework's immutable features and random seed.

    Target of the counterfactuals, as in the framework:
      regression     -> desired range [1.05 * f(x), 1.50 * f(x)] (sorted, so it
                        also works for a negative prediction)
      classification -> every explained class that differs from the
                        prediction of x (binary: the opposite class)

    explain_fn(x, seed=None) returns a list with one entry per target:
      {"counterfactuals": 2D array (n_found, n_features), may have 0 rows,
       "desired_range": (low, high) for regression, else None,
       "desired_class": the wanted label for classification, else None,
       "k_requested": 3}
    The counterfactuals are in feature_names order, as numbers (DiCE returns
    categorical features as text). These are the inputs of Validity,
    Proximity, Justification and Sparsity (||x - x'||_0).

    Single-target models only, as in the framework.
    """
    import dice_ml
    from raiutils.exceptions import UserConfigValidationException   # installed with dice-ml

    model = prepared_inputs["model"]
    feature_names = prepared_inputs["feature_names"]
    task_type = prepared_inputs["task_type"]
    metadata = prepared_inputs["metadata"]
    target = prepared_inputs["active_target_col"]
    default_seed = metadata.get("random_state", 42)
    df = unified_payload["full_dataset"]
    k_requested = 3

    # Same DiCE objects as the framework
    cat_cols = metadata.get("categorical_features", [])
    continuous_features = [col for col in feature_names if col not in cat_cols]
    d_dice = dice_ml.Data(dataframe=df[feature_names + [target]].copy(),
                          continuous_features=continuous_features, outcome_name=target)
    m_dice = dice_ml.Model(model=model, backend="sklearn",
                           model_type="classifier" if task_type == "classification" else "regressor")
    exp_dice = dice_ml.Dice(d_dice, m_dice, method="random")

    immutable = metadata.get("immutable_features") or []
    features_to_vary = [f for f in feature_names if f not in immutable]

    # The query keeps the dataset's own column types (DiCE stores categories as text)
    dtypes = df[feature_names].dtypes

    def explain_fn(x, seed=None):
        query = pd.DataFrame([np.asarray(x).ravel()], columns=feature_names).astype(dtypes)
        prediction = model.predict(query)[0]

        if task_type == "classification":
            classes = list(model.classes_)
            wanted = [label for label, _ in prepared_inputs["classes_to_explain"]
                      if label != prediction]
            if not wanted:
                wanted = [label for label in classes if label != prediction]
            runs = [(label, {"desired_class": "opposite"} if len(classes) == 2
                     else {"desired_class": classes.index(label)}) for label in wanted]
        else:
            p = float(prediction)
            runs = [(None, {"desired_range": sorted([p * 1.05, p * 1.50])})]

        results = []
        for label, desired in runs:
            # When DiCE finds no counterfactual it raises this exception: that is
            # a valid result (0 found, Validity = 0). Any other exception is a
            # real error (e.g. a library version problem) and is not caught, so
            # that it does not look like "0 found".
            try:
                dice_exp = exp_dice.generate_counterfactuals(
                    query_instances=query, total_CFs=k_requested,
                    features_to_vary=features_to_vary if immutable else "all",
                    random_seed=default_seed if seed is None else seed,
                    verbose=False, **desired)
                cf_df = dice_exp.cf_examples_list[0].final_cfs_df
            except UserConfigValidationException as exc:
                if "No counterfactuals found" not in str(exc):
                    raise
                cf_df = None
            if cf_df is None or cf_df.empty:
                cfs = np.empty((0, len(feature_names)))
            else:
                cfs = cf_df[feature_names].astype(float).to_numpy()
            results.append({
                "counterfactuals": cfs,
                "desired_range": tuple(desired["desired_range"]) if task_type != "classification" else None,
                "desired_class": label,
                "k_requested": k_requested,
            })
        return results

    return explain_fn