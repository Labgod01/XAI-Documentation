import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import json
import shap
import config
from pathlib import Path
from multi_output import class_suffix, shap_for_class, to_json_value
from evaluation_inputs import timed, save_record
from xai_assessment.max_sensitivity import max_sensitivity_points

def run_kernel_shap(unified_payload, prepared_inputs, output_dir=None):
    """Generate KernelSHAP explanations for the active target."""

    model = prepared_inputs["model"]
    feature_names = prepared_inputs["feature_names"]
    X_np = prepared_inputs["X_np"]
    x_1d = prepared_inputs["x_1d"]
    x_2d = prepared_inputs["x_2d"]
    task_type = prepared_inputs["task_type"]
    metadata = prepared_inputs["metadata"]
    reference_dataset = prepared_inputs["reference_dataset"]
    current_target = metadata["active_target"]
    scope = unified_payload["scope"]
    # Background data summary (50 samples for speed)
    background_data = shap.sample(reference_dataset, 50)

    output_dir = Path(output_dir or "outputs")
    raw_dir = output_dir / "raw_results"
    plots_dir = output_dir / "plots"

    raw_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    all_kernel_shap_explanations = {}
   
    # Determine prediction function and mode dynamically
    if task_type == "classification":
        kernel_shap_mode = "classification"

        def predict_fn(x):
            return model.predict_proba(
                pd.DataFrame(x, columns=feature_names)
            )
    else:
        kernel_shap_mode = "regression"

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

    # Direct KernelExplainer initialization
    # Wrapped with lambda to guarantee DataFrame input with feature names
    kernel_explainer = shap.KernelExplainer(
        predict_fn,
        background_data
    )
    
    # Classes to explain (classification); regression has one output
    classes_to_explain = prepared_inputs["classes_to_explain"] or [(None, None)]
    x_df = pd.DataFrame(x_2d, columns=feature_names)

    # Evaluation (--evaluate): the instances to explain; None -> no evaluation inputs
    eval_idx = prepared_inputs.get("eval_instance_idx")
    random_state = unified_payload["metadata"]["random_state"]

    def explain_rows(rows, seed):
        """KernelSHAP values (all classes) of one or more rows, with this seed."""
        np.random.seed(seed)
        return kernel_explainer(np.atleast_2d(rows))

    if scope in ("local", "both"):

        # Make KernelSHAP reproducible (the library uses the global np.random state)
        # Compute KernelSHAP Explanation for a single instance

        local_values, local_seconds = timed(explain_rows, x_2d, random_state)
        
        print(f"Local KernelSHAP values shape: {local_values.values.shape}")

        print("\n================= KernelSHAP Local =================")

        for explained_class, class_idx in classes_to_explain:
            suffix = class_suffix(explained_class, len(classes_to_explain))
            title_class = f" (class {explained_class})" if explained_class is not None else ""

            # ------------------------- Raw Values Extraction -------------------------

            # SHAP values of the query instance for this class
            exp_instance = shap_for_class(local_values, class_idx)[0]

            shap_vals = exp_instance.values
            base_val = float(exp_instance.base_values)

            # Map each feature to its corresponding SHAP value, sorted by impact
            feature_contributions = [
                {"feature": feat, "shap_value": float(val)}
                for feat, val in zip(feature_names, shap_vals)
            ]
            feature_contributions.sort(key=lambda x: abs(x["shap_value"]), reverse=True)

            local_llm_payload = {
                current_target: {
                    "method": "KernelSHAP",
                    "target": current_target,
                    "explained_class": to_json_value(explained_class),
                    "base_value": base_val,
                    "prediction": float(
                        model.predict_proba(x_df)[0][class_idx]
                    ) if task_type == "classification" else float(
                        model.predict(x_df)[0]
                    ),
                    "feature_contributions": feature_contributions
                }
            }
            all_kernel_shap_explanations.setdefault("local", {})[f"{current_target}{suffix}"] = (
                local_llm_payload[current_target]
            )

            # ------------------------- KernelSHAP Local Output -------------------------
            print(f"\n--------------- Local KernelSHAP - Raw Values{title_class}: ---------------")
            print(local_llm_payload[current_target])

            with open(
                raw_dir / f"kernel_shap_local_{current_target}{suffix}.json",
                "w",
                encoding="utf-8"
            ) as f:
                json.dump(local_llm_payload, f, indent=4, ensure_ascii=False)

            print(f"\n--------------- Local KernelSHAP - Plots{title_class} ---------------")

            # Waterfall Plot
            plt.figure()
            shap.plots.waterfall(exp_instance, show=False)
            plt.title(f"KernelSHAP Waterfall Plot - Target: {current_target}{title_class}")
            plt.tight_layout()
            plt.savefig(plots_dir / f"kernel_shap_local_waterfall_{current_target}{suffix}.png",
                        dpi=300, bbox_inches="tight")
            plt.close()

            # Force Plot (rendered via Matplotlib)
            shap.plots.force(
                base_value=exp_instance.base_values,
                shap_values=exp_instance.values,
                features=exp_instance.data,
                feature_names=feature_names,
                matplotlib=True,
                show=False
            )
            plt.title(f"Local KernelSHAP Force Plot - Target: {current_target}{title_class}")
            plt.tight_layout()
            plt.savefig(plots_dir / f"kernel_shap_local_force_{current_target}{suffix}.png",
                        dpi=300, bbox_inches="tight")
            plt.close("all")

        # ------------------------- Evaluation inputs (--evaluate) -------------------------
        if eval_idx is not None:
            X_eval = X_np[eval_idx].astype(float)
            n_features = len(feature_names)

            # The query instance (first) is reused; the others are explained one at a
            # time, timed. Each call explains all the classes.
            explanations = [local_values]
            seconds = [local_seconds]
            for x in X_eval[1:]:
                exp, sec = timed(explain_rows, x, random_state)
                explanations.append(exp)
                seconds.append(sec)
            
            # VSI: only if KernelSHAP samples coalitions, i.e. 2^M - 2 > 2M + 2048
            # (12+ features). With fewer features it is exact: the seed changes nothing.
            stochastic = 2 ** n_features - 2 > 2 * n_features + 2048
            vsi_seeds = [random_state + r for r in range(config.eval_vsi_runs)]
            vsi_explanations = None
            if stochastic:
                vsi_explanations = [[explain_rows(x, seed) for seed in vsi_seeds[1:]]
                                    for x in X_eval]

            # Max-Sensitivity: perturbed points around every instance, explained one at a
            # time with the framework's seed, so that only the input changes
            ms_points = np.stack([
                max_sensitivity_points(x, X_np, config.eval_max_sens_radius,
                                       config.eval_max_sens_samples, random_state)
                for x in X_eval
            ])
            ms_explanations = [[explain_rows(y, random_state) for y in points]
                               for points in ms_points]

            # One file per explained class (regression: one file)
            for explained_class, class_idx in classes_to_explain:
                suffix = class_suffix(explained_class, len(classes_to_explain))

                def row(exp):
                    """SHAP values of the (single) explained row, for this class."""
                    return shap_for_class(exp, class_idx)[0]

                record = {
                    "method": "KernelSHAP",
                    "target": current_target,
                    "explained_class": explained_class,
                    "class_index": class_idx,
                    "instance_idx": np.asarray(eval_idx),
                    "attributions": np.array([row(e).values for e in explanations]),             # (30, n_features)
                    "base_values": np.array([float(row(e).base_values) for e in explanations]),  # (30,)
                    "seconds": np.array(seconds),                                                # (30,)
                    "max_sens_points": ms_points,                                                # (30, 50, n_features)
                    "max_sens_attributions": np.array([[row(e).values for e in per_instance]
                                                       for per_instance in ms_explanations]),   # (30, 50, n_features)
                }
                if stochastic:
                    record["vsi_seeds"] = np.array(vsi_seeds)
                    record["vsi_attributions"] = np.array([
                        [row(explanations[i]).values] + [row(e).values for e in vsi_explanations[i]]
                        for i in range(len(X_eval))
                    ])                                                                           # (30, 10, n_features)
                save_record(output_dir, f"kernel_shap_local_{current_target}{suffix}", record)

    if scope in ("global", "both"):

        print("\n================= KernelSHAP Global =================")

        # Make KernelSHAP reproducible (the library uses the global np.random state)
        # Compute KernelSHAP Explanation across the entire reference dataset
        np.random.seed(random_state)
        global_values, global_seconds = timed(kernel_explainer, reference_dataset)
        
        print(f"Global KernelSHAP values shape: {global_values.values.shape}")

        for explained_class, class_idx in classes_to_explain:
            suffix = class_suffix(explained_class, len(classes_to_explain))
            current_label = str(explained_class) if explained_class is not None else current_target

            exp_global = shap_for_class(global_values, class_idx)

            # ------------------------- Raw Values Extraction -------------------------

            # Global feature importance (mean |SHAP|) for the LLM
            mean_abs_shap = np.mean(np.abs(exp_global.values), axis=0)

            if eval_idx is not None:
                save_record(output_dir, f"kernel_shap_global_{current_target}{suffix}", {
                    "method": "KernelSHAP global",
                    "target": current_target,
                    "explained_class": explained_class,
                    "class_index": class_idx,
                    "importance": mean_abs_shap,     # (n_features,) mean |SHAP|
                    "seconds": global_seconds,
                })

            global_contributions = [
                {"feature": feat, "mean_abs_shap": float(val)}
                for feat, val in zip(feature_names, mean_abs_shap)
            ]
            global_contributions.sort(key=lambda x: x["mean_abs_shap"], reverse=True)

            global_llm_payload = {
                current_label: {
                    "method": "KernelSHAP_Global",
                    "target": current_target,
                    "explained_class": to_json_value(explained_class),
                    "output_label": current_label,
                    "feature_importance": global_contributions
                }
            }
            all_kernel_shap_explanations.setdefault("global", {})[f"{current_target}{suffix}"] = (
                global_llm_payload[current_label]
            )

            print(f"\n--------------- Global KernelSHAP - Raw Values (output: {current_label}): ---------------")
            print(global_llm_payload[current_label])

            with open(
                raw_dir / f"kernel_shap_global_{current_target}{suffix}.json",
                "w",
                encoding="utf-8"
            ) as f:
                json.dump(global_llm_payload, f, indent=4, ensure_ascii=False)

            # ------------------------- KernelSHAP Global Output -------------------------
            print(f"\n--------------- Global KernelSHAP - Plots (output: {current_label}): ---------------")

            # Beeswarm / Summary Plot
            plt.figure()
            shap.plots.beeswarm(exp_global, show=False)
            plt.title(f"Global KernelSHAP Beeswarm Plot - Output: {current_label}", pad=15)
            plt.tight_layout()
            plt.savefig(plots_dir / f"kernel_shap_global_beeswarm_{current_target}{suffix}.png",
                        dpi=300, bbox_inches="tight")
            plt.close("all")

            # Global Feature Importance Bar Plot
            plt.figure()
            shap.plots.bar(exp_global, show=False)
            plt.title(f"Global KernelSHAP Bar Plot - Output: {current_label}", pad=15)
            plt.tight_layout()
            plt.savefig(plots_dir / f"kernel_shap_global_bar_{current_target}{suffix}.png",
                        dpi=300, bbox_inches="tight")
            plt.close("all")

            # Dependence Plot of the top feature
            top_feature = global_contributions[0]["feature"]
            plt.figure()
            shap.plots.scatter(
                exp_global[:, top_feature],   # Strictly 1D slice
                color=exp_global,             # 2D slice for interaction color
                show=False
            )
            plt.title(f"Global KernelSHAP Dependence: {top_feature} (Output: {current_label})", pad=15)
            plt.tight_layout()
            plt.savefig(plots_dir / f"kernel_shap_global_dependence_{current_target}{suffix}.png",
                        dpi=300, bbox_inches="tight")
            plt.close("all")

    return all_kernel_shap_explanations

if __name__ == "__main__":
    print("kernel_shap.py correcctly loaded.")

