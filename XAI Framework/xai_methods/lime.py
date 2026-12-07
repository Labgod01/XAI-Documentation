import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import json
from pathlib import Path
from lime.lime_tabular import LimeTabularExplainer
from multi_output import class_suffix, to_json_value
from sklearn.utils import check_random_state
import config
from evaluation_inputs import timed, save_record
from xai_assessment.max_sensitivity import max_sensitivity_points

def reset_lime_seed(explainer, seed):
    """
    Give LIME a new random generator with this seed, so that an explanation
    with the same seed always uses the same random samples. LIME shares one
    generator between the explainer, its linear-model part (base) and its
    discretizer: all three must get the new one.
    """
    rng = check_random_state(seed)
    explainer.random_state = rng
    explainer.base.random_state = rng
    if explainer.discretizer is not None:
        explainer.discretizer.random_state = rng

def lime_weights_vector(exp, label, n_features):
    """LIME weights of all the features, in the order of the features (from exp.local_exp)."""
    weights = np.zeros(n_features)
    for j, w in exp.local_exp[label]:
        weights[j] = w
    return weights        

def lime_bin_edges(explainer, n_features):
    """
    Bin edges of LIME's discretizer for every feature (None: feature not discretized,
    e.g. categorical). Neighbourhood-fidelity needs them to rebuild LIME's local
    model g: a feature counts as 1 when it falls in the same bin as in x.
    """
    disc = explainer.discretizer
    if disc is None:
        return None
    return [disc.lambdas[j].__defaults__[0] if j in disc.lambdas else None
            for j in range(n_features)]

def lime_plot(exp, label, top_k):
    """
    LIME's bar plot (as Explanation.as_pyplot_figure) with only the top_k
    features by |weight| (None -> all). Only the plot is shortened: the
    explanation keeps all the features.
    """
    rules = exp.as_list(label=label)[:top_k]   # already sorted by |weight|, largest first
    names = [rule for rule, _ in rules][::-1]  # barh draws bottom-up: largest on top
    weights = [weight for _, weight in rules][::-1]
    fig = plt.figure()
    positions = np.arange(len(weights)) + 0.5
    plt.barh(positions, weights, align="center",
             color=["green" if w > 0 else "red" for w in weights])
    plt.yticks(positions, names)
    if exp.mode == "classification":
        plt.title(f"Local explanation for class {exp.class_names[label]}")
    else:
        plt.title("Local explanation")
    return fig

def run_lime(unified_payload, prepared_inputs, output_dir=None):
    """Generate local LIME explanations for the active target."""

    model = prepared_inputs["model"]
    feature_names = prepared_inputs["feature_names"]
    X_np = prepared_inputs["X_np"]
    x_1d = prepared_inputs["x_1d"]
    x_2d = prepared_inputs["x_2d"]
    task_type = prepared_inputs["task_type"]
    metadata = prepared_inputs["metadata"]

    current_target = metadata["active_target"]
    scope = unified_payload["scope"]

    all_lime_explanations = {}
    
    if scope == "global":
        print(
            "LIME: Only local explanations are supported. "
            "Skipping LIME for global scope."
        )
        return all_lime_explanations

    if scope == "both":
        print(
            "LIME: Only local explanations are supported. "
            "Generating local explanations only; global explanation skipped."
        )

    # Determine prediction function and mode dynamically
    if task_type == "classification":
        lime_mode = "classification"

        def predict_fn(x):
            return model.predict_proba(
                pd.DataFrame(x, columns=feature_names)
            )
    else:
        lime_mode = "regression"

        def predict_fn(x):
            return model.predict(
                pd.DataFrame(x, columns=feature_names)
            )

    # Map categorical column names to integer indices
    cat_cols = metadata["categorical_features"]
    cat_indices = [
        feature_names.index(col)
        for col in cat_cols
        if col in feature_names
    ]

    # Initialize LIME Tabular Explainer
    lime_explainer = LimeTabularExplainer(
        training_data=X_np,
        feature_names=feature_names,
        categorical_features=cat_indices if cat_indices else None,
        class_names=metadata["class_names"],
        mode=lime_mode,
        random_state=metadata["random_state"],
    )
    # Classification: the classes chosen by class_to_explain (all classes by
    # default). LIME explains label 1 unless told otherwise.
    # Regression: one explanation (the label is ignored).
    classes_to_explain = prepared_inputs["classes_to_explain"] or [(None, 1)]
    label_indices = tuple(index for _, index in classes_to_explain)

    # Generate instance explanation (one call for every explained class)
    exp_lime, query_seconds = timed(lambda: lime_explainer.explain_instance(
        data_row=x_1d,
        predict_fn=predict_fn,
        num_features=len(feature_names),
        labels=label_indices,
    ))

    raw_pred = model.predict(
        pd.DataFrame(x_2d, columns=feature_names)
    )[0]

    predicted_val = (
        float(raw_pred)
        if isinstance(raw_pred, (int, float))
        else str(raw_pred)
    )

    for explained_class, label_idx in classes_to_explain:
        suffix = class_suffix(explained_class, len(classes_to_explain))
        title_class = f" (class {explained_class})" if explained_class is not None else ""

        # Extract raw explanation weights
        lime_weights = exp_lime.as_list(label=label_idx)

        lime_llm_payload = {
            "target": current_target,
            "prediction": predicted_val,
            "explained_class": to_json_value(explained_class),
            "rules": {
                rule: float(weight)
                for rule, weight in lime_weights
            },
        }

        all_lime_explanations[f"{current_target}{suffix}"] = lime_llm_payload

        # Save raw explanation values
        if output_dir is not None:
            raw_dir = Path(output_dir) / "raw_results"
            raw_dir.mkdir(parents=True, exist_ok=True)

            raw_file = raw_dir / f"lime_{current_target}{suffix}.json"
            with open(raw_file, "w", encoding="utf-8") as f:
                json.dump(
                    lime_llm_payload,
                    f,
                    indent=4,
                    ensure_ascii=False
                )

        print(f"\n--------------- LIME - Raw Values{title_class}: ---------------")
        print(lime_llm_payload)

        # Visualize local explanation
        print(f"\n----------------- LIME - Plot{title_class}: -----------------")
        fig = lime_plot(exp_lime, label_idx, config.lime_plot_top_k)
        fig.suptitle(f"LIME Local Explanation - {current_target}{title_class}")
        fig.tight_layout()

        if output_dir is not None:
            plot_dir = Path(output_dir) / "plots"
            plot_dir.mkdir(parents=True, exist_ok=True)
            fig.savefig(
                plot_dir / f"lime_local_{current_target}{suffix}.png",
                bbox_inches="tight",
            )
        plt.close(fig)

    # ------------------------- Evaluation inputs (--evaluate) -------------------------
    eval_idx = prepared_inputs.get("eval_instance_idx")
    if eval_idx is not None:
        X_eval = X_np[eval_idx].astype(float)
        random_state = metadata["random_state"]
        n_features = len(feature_names)

        def explain(x, seed):
            """LIME explanation of one row with this seed (all the explained classes at once)."""
            reset_lime_seed(lime_explainer, seed)
            return lime_explainer.explain_instance(
                data_row=x,
                predict_fn=predict_fn,
                num_features=n_features,
                labels=label_indices,
            )

        # One list per explained class; the query instance (first) is the explanation shown above
        weights = {label: [lime_weights_vector(exp_lime, label, n_features)] for label in label_indices}
        intercepts = {label: [exp_lime.intercept[label]] for label in label_indices}
        seconds = [query_seconds]

        # The other evaluation instances, one at a time, timed (seed of the framework)
        for x in X_eval[1:]:
            exp, sec = timed(explain, x, random_state)
            for label in label_indices:
                weights[label].append(lime_weights_vector(exp, label, n_features))
                intercepts[label].append(exp.intercept[label])
            seconds.append(sec)

        # VSI: every instance explained again with other seeds;
        # the first seed (the framework's) is the explanation already computed above
        vsi_seeds = [random_state + r for r in range(config.eval_vsi_runs)]
        vsi_weights = {label: [] for label in label_indices}
        for i, x in enumerate(X_eval):
            runs = {label: [weights[label][i]] for label in label_indices}
            for seed in vsi_seeds[1:]:
                exp = explain(x, seed)
                for label in label_indices:
                    runs[label].append(lime_weights_vector(exp, label, n_features))
            for label in label_indices:
                vsi_weights[label].append(runs[label])

        # Max-Sensitivity: explanations of the perturbed points around every instance,
        # with the framework's seed, so that only the input changes
        ms_points = np.stack([
            max_sensitivity_points(x, X_np, config.eval_max_sens_radius,
                                   config.eval_max_sens_samples, random_state)
            for x in X_eval
        ])
        ms_weights = {label: [] for label in label_indices}
        for points in ms_points:
            per_point = {label: [] for label in label_indices}
            for y in points:
                exp = explain(y, random_state)
                for label in label_indices:
                    per_point[label].append(lime_weights_vector(exp, label, n_features))
            for label in label_indices:
                ms_weights[label].append(per_point[label])

        # One file per explained class (regression: one file)
        bin_edges = lime_bin_edges(lime_explainer, n_features)
        for explained_class, label_idx in classes_to_explain:
            suffix = class_suffix(explained_class, len(classes_to_explain))
            save_record(output_dir, f"lime_{current_target}{suffix}", {
                "method": "LIME",
                "target": current_target,
                "explained_class": explained_class,
                "class_index": label_idx if task_type == "classification" else None,
                "instance_idx": np.asarray(eval_idx),
                "attributions": np.array(weights[label_idx]),               # (30, n_features)
                "intercepts": np.array(intercepts[label_idx]),              # (30,)
                "seconds": np.array(seconds),                               # (30,)
                "bin_edges": bin_edges,                                     # per feature, for NF
                "vsi_seeds": np.array(vsi_seeds),                           # (10,)
                "vsi_attributions": np.array(vsi_weights[label_idx]),       # (30, 10, n_features)
                "max_sens_points": ms_points,                               # (30, 50, n_features)
                "max_sens_attributions": np.array(ms_weights[label_idx]),   # (30, 50, n_features)
            })

    return all_lime_explanations
