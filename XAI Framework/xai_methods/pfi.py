import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import json
from pathlib import Path
from sklearn.inspection import permutation_importance
import config
from evaluation_inputs import timed, save_record


def run_pfi(unified_payload, prepared_inputs, output_dir=None, df=None):
    """Generate PFI explanations for the active target."""

    model = prepared_inputs["model"]
    feature_names = prepared_inputs["feature_names"]
    X_np = prepared_inputs["X_np"]
    task_type = prepared_inputs["task_type"]
    metadata = prepared_inputs["metadata"]
    current_target = metadata["active_target"]
    scope = unified_payload["scope"] 
    # Multi-target: main.py runs this method once per target, on a single-target
    # view of the model (multi_output.make_target_view)
    targets = [current_target]

    if df is None:
            raise ValueError(
                "The original DataFrame must be provided to run_pfi()."
            )
    
    output_dir = Path(output_dir or "outputs")
    raw_dir = output_dir / "raw_results"
    plots_dir = output_dir / "plots"

    raw_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    # Store PFI explanation objects and raw values separately
    pfi_explanations = {}
    pfi_raw_values = {}

    if scope == "local":
                print(
                    "PFI: Only global explanations are supported. "
                    "Skipping PFI for local scope."
                )
                return pfi_explanations
    
    if scope == "both":
        print(
            "PFI: Only global explanations are supported. "
            "Generating global explanations only; local explanation skipped."
        )

    # Iterate dynamically over each target
    for current_target in targets:

        # Update unified payload for the active target
        metadata["active_target"] = current_target
        unified_payload["target"] = df[current_target]

        # Execute only if the explanation scope is global or both
        if unified_payload["scope"] in ["global", "both"]:

            # Retrieve user-defined scoring metric or fallback dynamically based on task type
            user_metric = unified_payload["metadata"].get("scoring_metric")
            if user_metric is not None:
                active_scoring = user_metric
            else:
                active_scoring = (
                    "accuracy"
                    if unified_payload["metadata"]["task_type"] == "classification"
                    else "r2"
                )

            # PFI measures how much the score drops, so it needs the true
            # target values: rows that only hold the model's prediction
            # (see framework_adapter.fill_unknown_targets) are left out
            known = unified_payload.get("target_known")
            rows = (pd.Series(True, index=df.index) if known is None
                    else known.reindex(df.index, fill_value=False))
            n_rows = int(rows.sum())
            if n_rows == 0:
                print(f"PFI: target '{current_target}' has no true values in the "
                      "dataset, only predictions. Skipping PFI.")
                continue
            if n_rows < len(df):
                print(f"PFI: using the {n_rows} of {len(df)} rows that have a "
                      f"true value of '{current_target}'.")

            X_pfi = df.loc[rows, feature_names]
            y_pfi = df.loc[rows, current_target].values
            random_state = unified_payload["metadata"]["random_state"]

            def pfi_run(seed):
                """Permutation Feature Importance with the framework's settings;
                the seed decides how the columns are shuffled."""
                return permutation_importance(
                    estimator=model,
                    X=X_pfi,
                    y=y_pfi,
                    scoring=active_scoring,
                    n_repeats=10,
                    random_state=seed,
                    # torch already uses several threads; separate worker processes
                    # would each have to load torch and copy the network
                    n_jobs=1 if getattr(model, "is_torch_wrapper", False) else -1
                )

            # Compute Permutation Feature Importance (the user's run, timed)
            pfi_result, pfi_seconds = timed(pfi_run, random_state)

            # Store explanation object in dictionary
            pfi_explanations[current_target] = pfi_result

            # Sort features by mean importance in descending order
            sorted_indices = pfi_result.importances_mean.argsort()[::-1]
            sorted_features = [feature_names[i] for i in sorted_indices]
            sorted_means = pfi_result.importances_mean[sorted_indices]
            sorted_stds = pfi_result.importances_std[sorted_indices]

            # Prepare structured PFI raw values for LLM use
            pfi_raw = {
                "method": "PFI",
                "target": str(current_target),
                "task_type": unified_payload["metadata"]["task_type"],
                "scoring": active_scoring,
                "n_repeats": 10,
                "n_rows": n_rows,
                "features": [
                    {
                        "feature": str(name),
                        "importance_mean": float(mean_val),
                        "importance_std": float(std_val)
                    }
                    for name, mean_val, std_val in zip(
                        sorted_features, sorted_means, sorted_stds
                    )
                ]
            }
            pfi_raw_values[current_target] = pfi_raw

            print("\n--- PFI Raw Values ---")
            print(pfi_raw)
            with open(
                raw_dir / f"pfi_{current_target}.json",
                "w",
                encoding="utf-8"
            ) as f:
                json.dump(pfi_raw, f, indent=4, ensure_ascii=False)

            # Select top features for visualization (e.g., top 10)
            top_k = min(10, len(feature_names))
            top_features = sorted_features[:top_k][::-1]
            top_means = sorted_means[:top_k][::-1]
            top_stds = sorted_stds[:top_k][::-1]

            # Visualize Permutation Feature Importance with standard deviation bars
            plt.figure(figsize=(9, 6))
            plt.barh(
                top_features,
                top_means,
                xerr=top_stds,
                color="teal",
                edgecolor="black",
                alpha=0.8,
                capsize=4
            )
            plt.xlabel(f"Importance Score (Mean Metric Drop: {active_scoring})")
            plt.title(f"Permutation Feature Importance - Target: {current_target}", fontsize=12)
            plt.grid(axis="x", linestyle="--", alpha=0.6)
            plt.tight_layout()
            plt.savefig(plots_dir / f"pfi_{current_target}.png", dpi=300)
            #plt.show()

            # Print top feature importance summary
            print(f"\n--- Top Feature Importances (Target: {current_target}) ---")
            for rank, (name, mean_val, std_val) in enumerate(
                zip(sorted_features[:top_k], sorted_means[:top_k], sorted_stds[:top_k]), 1
            ):
                print(f"{rank:2d}. {name:<25} Mean: {mean_val:.4f} +/- {std_val:.4f}")

            # Evaluation inputs (--evaluate): importance, time and the VSI runs
            if prepared_inputs.get("eval_instance_idx") is not None:
                vsi_seeds = [random_state + r for r in range(config.eval_vsi_runs)]
                # The first seed is the user's run (reused); only the others are new
                vsi_importance = [pfi_result.importances_mean] + [
                    pfi_run(seed).importances_mean for seed in vsi_seeds[1:]
                ]

                save_record(output_dir, f"pfi_{current_target}", {
                    "method": "PFI",
                    "target": current_target,
                    "scoring": active_scoring,                       # same error for NMAE/KRC
                    "n_rows": n_rows,
                    "importance": pfi_result.importances_mean,       # (n_features,)
                    "importance_std": pfi_result.importances_std,    # (n_features,)
                    "seconds": pfi_seconds,
                    "vsi_seeds": np.array(vsi_seeds),                # (10,)
                    "vsi_importance": np.array(vsi_importance),      # (10, n_features)
                })

    return pfi_explanations