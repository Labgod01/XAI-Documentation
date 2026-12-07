import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import dice_ml
import json
from pathlib import Path
from multi_output import class_suffix, to_json_value
from raiutils.exceptions import UserConfigValidationException
from evaluation_inputs import timed, save_record

def run_counterfactuals(unified_payload, prepared_inputs, output_dir=None, df=None):
    """Generate Counterfactuals explanations for the active target."""

    model = prepared_inputs["model"]
    feature_names = prepared_inputs["feature_names"]
    x_2d = prepared_inputs["x_2d"]
    task_type = prepared_inputs["task_type"]
    metadata = prepared_inputs["metadata"]
    current_target = metadata["active_target"]
    scope = unified_payload["scope"] 
    # Multi-target: main.py runs this method once per target, on a single-target
    # view of the model (multi_output.make_target_view)
    targets = [current_target]

    if df is None:
        raise ValueError(
            "The original DataFrame must be provided to run_counterfactuals()."
        )

    output_dir = Path(output_dir or "outputs")
    raw_dir = output_dir / "raw_results"
    plots_dir = output_dir / "plots"

    raw_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    all_cf_explanations = {}

    if scope == "global":
            print(
                "Counterfactuals: Only local explanations are supported. "
                "Skipping Counterfactuals for global scope."
            )
            return all_cf_explanations
    
    if scope == "both":
        print(
            "Counterfactuals: Only local explanations are supported. "
            "Generating local explanations only; global explanation skipped."
        )

    for target_idx, current_target in enumerate(targets):
        # Print distinct header per target
        print(f"\n================ Target: {current_target} (Index: {target_idx}) ================")

        # Update unified payload for the active target
        metadata["active_target"] = current_target
        unified_payload["target"] = df[current_target]

        if scope in ("local", "both"):
            # 1. Reuse existing dataframe slice and identify continuous features
            df_dice_train = df[feature_names + [current_target]].copy()
            cat_cols = unified_payload["metadata"].get("categorical_features", [])
            continuous_features = [col for col in feature_names if col not in cat_cols]

            # 2. The model: already a single-target view for multi-target models
            active_model = model

            # 3. Initialize DiCE data and model objects
            d_dice = dice_ml.Data(
                dataframe=df_dice_train,
                continuous_features=continuous_features,
                outcome_name=current_target,
            )
            m_dice = dice_ml.Model(
                model=active_model,
                backend="sklearn",
                model_type="classifier" if task_type == "classification" else "regressor",
            )
            exp_dice = dice_ml.Dice(d_dice, m_dice, method="random")

            def desired_runs_for(query_df):
                """Prediction for one instance and the DiCE targets for it.
                Regression: a range 5%..50% above the prediction.
                Classification: every explained class that differs from the
                prediction (else every other class; binary: "opposite")."""
                raw_pred = active_model.predict(query_df)[0]
                if task_type == "classification":
                    model_classes = list(model.classes_)
                    wanted = [
                        label for label, _ in prepared_inputs["classes_to_explain"]
                        if label != raw_pred
                    ]
                    if not wanted:
                        wanted = [label for label in model_classes if label != raw_pred]
                    runs = [
                        (
                            label,
                            # DiCE wants a plain int: the column of the class in predict_proba
                            {"desired_class": "opposite"} if len(model_classes) == 2
                            else {"desired_class": model_classes.index(label)},
                        )
                        for label in wanted
                    ]
                else:
                    value = float(raw_pred)
                    runs = [(None, {"desired_range": sorted([value * 1.05, value * 1.50])})]
                return raw_pred, runs

            # 4. Prepare single query instance as DataFrame, with the dataset's
            # own column types: DiCE stores categories as text ("2"), and a
            # float copy (2.0) would not match them
            query_instance = unified_payload["query_instance"][feature_names].copy()

            # Prediction and DiCE targets of the query instance
            raw_pred, desired_runs = desired_runs_for(query_instance)
            predicted_val = raw_pred.item() if isinstance(raw_pred, np.generic) else raw_pred

            # 5. Configure counterfactual targets
            # Immutable features (e.g. age) keep their value in every counterfactual
            immutable = unified_payload["metadata"].get("immutable_features") or []
            unknown = [f for f in immutable if f not in feature_names]
            if unknown:
                raise ValueError(
                    f"immutable_features {unknown} are not features of the dataset."
                )
            features_to_vary = [f for f in feature_names if f not in immutable]
            if not features_to_vary:
                raise ValueError("immutable_features locks every feature: nothing can vary.")

            cf_kwargs = {
                "query_instances": query_instance,
                "total_CFs": 3,
                "features_to_vary": features_to_vary if immutable else "all",
                "random_seed": unified_payload["metadata"].get("random_state", 42),
                # Post-hoc sparsity step (Mothilal et al., 2020) by binary search:
                # DiCE's default linear search moves a feature by 10^-precision per
                # step (up to 10000 one-row predictions per feature), which takes
                # hours on float data, and in DiCE 0.12 it runs for classifiers only;
                # binary search runs for both tasks
                "posthoc_sparsity_algorithm": "binary",
            }

            def final_counterfactuals(dice_exp):
                """The counterfactuals of one DiCE call: after the post-hoc
                sparsity step (final_cfs_df_sparse, what DiCE's plots show)
                when DiCE made it, else the ones of the random search; None
                when nothing was found."""
                if dice_exp is None or not dice_exp.cf_examples_list:
                    return None
                example = dice_exp.cf_examples_list[0]
                if example is None:
                    return None
                if example.final_cfs_df_sparse is not None:
                    return example.final_cfs_df_sparse
                return example.final_cfs_df

            def cf_run(desired_label, desired_kwargs, cf_df):
                """One DiCE call for the evaluation record: its target and its
                counterfactuals as a (k, d) float array (k = 0 when none found)."""
                cfs = (
                    cf_df[feature_names].to_numpy(dtype=float)
                    if cf_df is not None and not cf_df.empty
                    else np.empty((0, len(feature_names)))
                )
                return {
                    "desired_label": desired_label,
                    **desired_kwargs,
                    "counterfactuals": cfs,
                    "k_requested": cf_kwargs["total_CFs"],
                }

            # Evaluation inputs of the query instance: its time is the sum
            # of its generate calls (one per desired target)
            query_seconds = 0.0
            query_runs = []

            for desired_label, desired_kwargs in desired_runs:
                suffix = class_suffix(desired_label, len(desired_runs))
                title_class = f" -> class {desired_label}" if desired_label is not None else ""

                # 6. Generate explanations and extract results
                dice_exp, seconds = timed(
                    exp_dice.generate_counterfactuals, **cf_kwargs, **desired_kwargs
                )
                query_seconds += seconds
                cf_df = final_counterfactuals(dice_exp)
                query_runs.append(cf_run(desired_label, desired_kwargs, cf_df))

                # 7. Build structured LLM payload with explicit feature deltas
                orig_dict = query_instance.iloc[0].to_dict()
                cf_llm_payload = {
                    "method": "DiCE_Counterfactuals",
                    "target": current_target,
                    "target_index": target_idx,
                    "predicted_value": predicted_val,
                    "desired_target": (
                        to_json_value(desired_label) if task_type == "classification"
                        else desired_kwargs["desired_range"]
                    ),
                    "counterfactuals": [],
                }

                if cf_df is not None and not cf_df.empty:
                    for idx, row in cf_df.iterrows():
                        cf_row = row.to_dict()
                        cf_target_val = cf_row.pop(current_target, None)
                        modifications = {}

                        for col, orig_val in orig_dict.items():
                            new_val = cf_row.get(col)
                            if isinstance(orig_val, (int, float, np.number)) and isinstance(new_val, (int, float, np.number)):
                                if not np.isclose(orig_val, new_val, atol=1e-4):
                                    modifications[col] = {
                                        "from": float(orig_val),
                                        "to": float(new_val),
                                        "delta": float(new_val - orig_val),
                                    }
                            elif orig_val != new_val:
                                modifications[col] = {"from": orig_val, "to": new_val}

                        cf_llm_payload["counterfactuals"].append({
                            "cf_index": idx + 1,
                            "target_prediction": float(cf_target_val) if isinstance(cf_target_val, (int, float, np.number)) else str(cf_target_val),
                            "modifications": modifications,
                            "full_features": cf_row,
                        })

                all_cf_explanations[f"{current_target}{suffix}"] = cf_llm_payload

                # 8. Print raw values and visualize
                print(f"\n--------------- Counterfactuals Payload ({current_target}{title_class}) ---------------")
                print(cf_llm_payload)

                with open(
                    raw_dir / f"counterfactuals_{current_target}{suffix}.json",
                    "w",
                    encoding="utf-8"
                ) as f:
                    json.dump(cf_llm_payload, f, indent=4, ensure_ascii=False)

                print(f"\n----------------- Counterfactuals Plots ({current_target}) -----------------")
                if cf_df is not None and not cf_df.empty:
                
                    # Bar plot of feature deltas for all counterfactuals
                    counterfactuals = cf_llm_payload["counterfactuals"]

                    plot_data = []
                    for cf in counterfactuals:
                        for feature, modification in cf["modifications"].items():
                            if "delta" in modification:
                                plot_data.append({
                                    "label": f"CF {cf['cf_index']} - {feature}",
                                    "delta": modification["delta"],
                                })

                    if plot_data:
                        labels = [item["label"] for item in plot_data]
                        deltas = [item["delta"] for item in plot_data]

                        fig_height = max(4, 0.6 * len(labels))
                        plt.figure(figsize=(10, fig_height))

                        y_pos = np.arange(len(labels))
                        plt.barh(y_pos, deltas, color="#2b5c8f")
                        plt.yticks(y_pos, labels)
                        plt.axvline(0, color="black", linewidth=0.8)
                        plt.xlabel("Delta (Counterfactual - Original)")
                        plt.title(
                            f"Counterfactual Feature Perturbations ({current_target}{title_class})"
                        )
                        plt.gca().invert_yaxis()
                        plt.tight_layout()
                        plt.savefig(
                            plots_dir / f"cf_deltas_{current_target}{suffix}.png",
                            dpi=300,
                            bbox_inches="tight",
                        )
                        plt.close()

                    # Display formatted table of changes
                    dice_exp.visualize_as_dataframe(show_only_changes=True)

            def generate_or_none(**kwargs):
                """DiCE's generate call; None when it finds no counterfactual
                (counts as Validity 0 in the evaluation, it is not skipped)."""
                try:
                    return exp_dice.generate_counterfactuals(**kwargs)
                except UserConfigValidationException as error:
                    if "No counterfactuals found" in str(error):
                        return None
                    raise

            # Evaluation instances (--evaluate): the query instance first (its
            # counterfactuals reused), then the others one at a time, timed
            eval_idx = prepared_inputs.get("eval_instance_idx")
            if eval_idx is not None:
                eval_seconds = [query_seconds]
                eval_runs = [query_runs]

                for row in eval_idx[1:]:
                    # Same column types as the query instance (iloc[[row]] keeps a DataFrame)
                    x_df = df[feature_names].iloc[[row]]
                    _, runs = desired_runs_for(x_df)

                    instance_seconds = 0.0
                    instance_runs = []
                    for desired_label, desired_kwargs in runs:
                        row_kwargs = {**cf_kwargs, "query_instances": x_df}
                        exp, sec = timed(generate_or_none, **row_kwargs, **desired_kwargs)
                        instance_seconds += sec
                        cf_df = final_counterfactuals(exp)
                        instance_runs.append(cf_run(desired_label, desired_kwargs, cf_df))

                    eval_seconds.append(instance_seconds)
                    eval_runs.append(instance_runs)

                save_record(output_dir, f"counterfactuals_{current_target}", {
                    "method": "DiCE",
                    "target": current_target,
                    "instance_idx": np.asarray(eval_idx),
                    "seconds": np.array(eval_seconds),   # (n,) sum of each instance's calls
                    "runs": eval_runs,                   # per instance: list of run dicts
                })

    return all_cf_explanations