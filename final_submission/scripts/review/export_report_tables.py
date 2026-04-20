#!/usr/bin/env python3
"""Export the compact CSV tables used in the final report.

This script assumes the canonical v03 result directories exist under --results-root:
ners590_v03_analysis, ners590_v03_rate_const, ners590_v03_super_rate,
ners590_v03_multitask, and ners590_v03_joint_review.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def copy_if_exists(source: Path, destination: Path) -> None:
    if not source.exists():
        raise FileNotFoundError(f"Missing required source table: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    pd.read_csv(source).to_csv(destination, index=False)


def compute_parameter_ranges(parsed_dir: Path, destination: Path) -> None:
    inputs = pd.read_csv(parsed_dir / "training_inputs.csv")
    input_cols = [column for column in inputs.columns if column.startswith("input_")]
    nonconstant_cols = [column for column in input_cols if inputs[column].nunique(dropna=False) > 1]

    rows = [
        {
            "variable_group": "Non-constant gas-density inputs",
            "unit": "normalized density / mole-fraction-like input",
            "minimum": inputs[nonconstant_cols].to_numpy(dtype=float).min(),
            "median": pd.Series(inputs[nonconstant_cols].to_numpy(dtype=float).ravel()).median(),
            "maximum": inputs[nonconstant_cols].to_numpy(dtype=float).max(),
            "entry_count": inputs.shape[0] * len(nonconstant_cols),
            "note": f"{len(nonconstant_cols)} non-constant gas species retained from {len(input_cols)} original input columns.",
        },
        {
            "variable_group": "E/N",
            "unit": "V cm2",
            "minimum": inputs["e_over_n_v_cm2"].min(),
            "median": inputs["e_over_n_v_cm2"].median(),
            "maximum": inputs["e_over_n_v_cm2"].max(),
            "entry_count": inputs.shape[0],
            "note": "Reduced electric field.",
        },
        {
            "variable_group": "Power deposition",
            "unit": "mJ/cm3",
            "minimum": inputs["power_mj"].min(),
            "median": inputs["power_mj"].median(),
            "maximum": inputs["power_mj"].max(),
            "entry_count": inputs.shape[0],
            "note": "Power deposition per pulse from source filename.",
        },
    ]

    for target, label in [("rate_const", "Rate coefficients Y1"), ("super_rate_cc_per_s", "Super-elastic rate Y2")]:
        values = []
        for chunk in pd.read_csv(parsed_dir / "rate_constants_long.csv", usecols=[target], chunksize=1_000_000):
            values.append(chunk[target])
        series = pd.concat(values, ignore_index=True)
        rows.append(
            {
                "variable_group": label,
                "unit": "cm3/s",
                "minimum": series.min(),
                "median": series.median(),
                "maximum": series.max(),
                "entry_count": len(series),
                "note": "All target entries including zeros.",
            }
        )

    destination.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(destination, index=False)


def export_case_tables(results_root: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    parameter_source = results_root / "ners590_v03_analysis/presentation_figures/parameter_ranges_summary.csv"
    if parameter_source.exists():
        copy_if_exists(parameter_source, output_dir / "paper_table1_parameter_ranges_summary.csv")
    else:
        compute_parameter_ranges(
            results_root / "ners590_v03_analysis/parsed",
            output_dir / "paper_table1_parameter_ranges_summary.csv",
        )
    copy_if_exists(
        results_root / "ners590_v03_analysis/presentation_figures/output_distribution_summary.csv",
        output_dir / "figure1_output_distribution_summary.csv",
    )
    copy_if_exists(
        results_root / "ners590_v03_analysis/presentation_figures/input_composition_pca_summary.csv",
        output_dir / "figure2_input_composition_pca_summary.csv",
    )

    comparison = pd.read_csv(results_root / "ners590_v03_joint_review/comparison_no_random_forest.csv")
    random_case = comparison[comparison["split"].eq("Random Case")].copy()

    table4 = random_case[
        random_case["strategy"].eq("Separate Task")
        & random_case["form"].eq("Direct")
        & random_case["model"].isin(["Ridge", "ExtraTrees", "FFN"])
    ][
        [
            "task",
            "model",
            "form",
            "model_key",
            "mean_validation_log_rmse",
            "mean_validation_log_mae",
            "mean_validation_log_r2",
        ]
    ].sort_values(["task", "mean_validation_log_rmse"])
    table4.to_csv(output_dir / "paper_table4_case1_model_family_comparison.csv", index=False)

    oracle_rows = []
    oracle_specs = [
        (
            "RATE CONST",
            results_root / "ners590_v03_rate_const/training_random_case/pca/oracle_validation_overall_by_k.csv",
            results_root / "ners590_v03_rate_const/training_random_case/pca/target_pca_explained_variance.csv",
        ),
        (
            "SUPER RATE",
            results_root / "ners590_v03_super_rate/training_random_case/pca/oracle_validation_overall_by_k.csv",
            results_root / "ners590_v03_super_rate/training_random_case/pca/target_pca_explained_variance.csv",
        ),
    ]
    for target, source, explained_source in oracle_specs:
        frame = pd.read_csv(source)
        explained = pd.read_csv(explained_source).set_index("component_index")
        k_col = "latent_k" if "latent_k" in frame.columns else "k"
        rmse_col = "overall_log_rmse" if "overall_log_rmse" in frame.columns else "log_rmse"
        for k in [8, 10, 12]:
            subset = frame[frame[k_col].eq(k)]
            oracle_rows.append(
                {
                    "target": target,
                    "pca_dimension_k": k,
                    "cumulative_explained_variance": explained.loc[k, "cumulative_explained_variance_ratio"],
                    "oracle_validation_log_rmse": subset[rmse_col].mean(),
                }
            )
    pd.DataFrame(oracle_rows).to_csv(output_dir / "paper_table5_oracle_pca_k8_k10_k12.csv", index=False)

    direct_latent_rows = []
    for target in ["RATE CONST", "SUPER RATE"]:
        subset = random_case[
            random_case["task"].eq(target) & random_case["strategy"].eq("Separate Task")
        ]
        for model in ["ExtraTrees", "FFN"]:
            direct = (
                subset[subset["model"].eq(model) & subset["form"].eq("Direct")]
                .sort_values("mean_validation_log_rmse")
                .head(1)
            )
            latent = (
                subset[
                    subset["model"].eq(model)
                    & subset["form"].eq("Latent-output")
                    & subset["model_key"].astype(str).str.contains("__k_12__")
                ]
                .sort_values("mean_validation_log_rmse")
                .head(1)
            )
            direct_latent_rows.append(
                {
                    "target": target,
                    "model": model,
                    "direct_validation_log_rmse": float(direct["mean_validation_log_rmse"].iloc[0]),
                    "latent_k12_validation_log_rmse": float(latent["mean_validation_log_rmse"].iloc[0]),
                    "direct_model_key": direct["model_key"].iloc[0],
                    "latent_model_key": latent["model_key"].iloc[0],
                }
            )
    pd.DataFrame(direct_latent_rows).to_csv(output_dir / "paper_table6_direct_vs_latent_k12.csv", index=False)

    experiment_summary = pd.read_csv(results_root / "ners590_v03_joint_review/experiment_summary.csv")
    table7 = experiment_summary[experiment_summary["split"].eq("Random Case")][
        [
            "task",
            "strategy",
            "selected_model_family",
            "selected_model_key",
            "test_overall_log_rmse",
            "test_overall_log_mae",
            "test_overall_log_r2",
            "p95_absolute_relative_error",
        ]
    ]
    table7.to_csv(output_dir / "paper_table7_separate_vs_joint_random_test.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=Path("results"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/report_tables"))
    args = parser.parse_args()
    export_case_tables(args.results_root, args.output_dir)
    print(f"[export-report-tables] wrote tables to {args.output_dir}")


if __name__ == "__main__":
    main()
