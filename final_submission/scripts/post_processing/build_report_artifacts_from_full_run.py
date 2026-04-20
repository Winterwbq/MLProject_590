#!/usr/bin/env python3
"""Build report tables and source figures after a full from-scratch run.

Use this script only after running the parsing, plotting, training, joint
post-processing, and parity-plot commands from the top-level README.

It reads the regenerated full-run folders under results/ners590_v03_* and writes
the compact submission folders:

- results/paper_tables
- results/source_tables
- results/source_figures

The composed/cropped paper figures in results/paper_figures are included in the
submission package. This script regenerates the direct Python source panels used
to build those figures.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd


def require_file(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"Missing required full-run artifact: {path}")
    return path


def copy_csv(source: Path, destination: Path) -> None:
    require_file(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    pd.read_csv(source).to_csv(destination, index=False)


def copy_figure(source: Path, destination: Path) -> None:
    require_file(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def build_table4(comparison: pd.DataFrame, paper_tables_dir: Path) -> None:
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
    table4.to_csv(paper_tables_dir / "paper_table4_case1_model_family_comparison.csv", index=False)


def build_table5(results_root: Path, paper_tables_dir: Path, source_tables_dir: Path) -> None:
    rows = []
    specs = [
        (
            "RATE CONST",
            "table5_rate_const_oracle_pca_source.csv",
            results_root / "ners590_v03_rate_const/training_random_case/pca/oracle_validation_overall_by_k.csv",
            results_root / "ners590_v03_rate_const/training_random_case/pca/target_pca_explained_variance.csv",
        ),
        (
            "SUPER RATE",
            "table5_super_rate_oracle_pca_source.csv",
            results_root / "ners590_v03_super_rate/training_random_case/pca/oracle_validation_overall_by_k.csv",
            results_root / "ners590_v03_super_rate/training_random_case/pca/target_pca_explained_variance.csv",
        ),
    ]
    for target, source_name, oracle_path, explained_path in specs:
        oracle = pd.read_csv(require_file(oracle_path))
        explained = pd.read_csv(require_file(explained_path)).set_index("component_index")
        oracle.to_csv(source_tables_dir / source_name, index=False)
        for k in [8, 10, 12]:
            subset = oracle[oracle["latent_k"].eq(k)]
            rows.append(
                {
                    "target": target,
                    "pca_dimension_k": k,
                    "cumulative_explained_variance": explained.loc[k, "cumulative_explained_variance_ratio"],
                    "oracle_validation_log_rmse": subset["overall_log_rmse"].mean(),
                }
            )
    pd.DataFrame(rows).to_csv(paper_tables_dir / "paper_table5_oracle_pca_k8_k10_k12.csv", index=False)


def build_table6(comparison: pd.DataFrame, paper_tables_dir: Path) -> None:
    random_case = comparison[comparison["split"].eq("Random Case")].copy()
    rows = []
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
            if direct.empty or latent.empty:
                raise ValueError(f"Missing direct or latent k=12 row for {target} / {model}.")
            rows.append(
                {
                    "target": target,
                    "model": model,
                    "direct_validation_log_rmse": float(direct["mean_validation_log_rmse"].iloc[0]),
                    "latent_k12_validation_log_rmse": float(latent["mean_validation_log_rmse"].iloc[0]),
                    "direct_model_key": direct["model_key"].iloc[0],
                    "latent_model_key": latent["model_key"].iloc[0],
                }
            )
    pd.DataFrame(rows).to_csv(paper_tables_dir / "paper_table6_direct_vs_latent_k12.csv", index=False)


def build_table7(experiment_summary: pd.DataFrame, paper_tables_dir: Path) -> None:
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
    table7.to_csv(paper_tables_dir / "paper_table7_separate_vs_joint_random_test.csv", index=False)


def build_report_artifacts(results_root: Path) -> None:
    paper_tables_dir = results_root / "paper_tables"
    source_tables_dir = results_root / "source_tables"
    source_figures_dir = results_root / "source_figures"
    paper_tables_dir.mkdir(parents=True, exist_ok=True)
    source_tables_dir.mkdir(parents=True, exist_ok=True)
    source_figures_dir.mkdir(parents=True, exist_ok=True)

    copy_csv(
        results_root / "ners590_v03_analysis/presentation_figures/parameter_ranges_summary.csv",
        paper_tables_dir / "paper_table1_parameter_ranges_summary.csv",
    )
    copy_csv(
        results_root / "ners590_v03_analysis/presentation_figures/output_distribution_summary.csv",
        source_tables_dir / "figure1_output_distribution_summary.csv",
    )
    copy_csv(
        results_root / "ners590_v03_analysis/presentation_figures/output_log10_histogram_counts.csv",
        source_tables_dir / "figure1_output_log10_histogram_counts.csv",
    )
    copy_csv(
        results_root / "ners590_v03_analysis/presentation_figures/input_composition_pca_summary.csv",
        source_tables_dir / "figure2_input_composition_pca_summary.csv",
    )

    comparison = pd.read_csv(require_file(results_root / "ners590_v03_joint_review/comparison_no_random_forest.csv"))
    comparison.to_csv(source_tables_dir / "table4_case1_model_family_comparison_source.csv", index=False)
    build_table4(comparison, paper_tables_dir)
    build_table5(results_root, paper_tables_dir, source_tables_dir)
    build_table6(comparison, paper_tables_dir)

    task_validation = pd.read_csv(
        require_file(results_root / "ners590_v03_joint_review/comparison_no_random_forest_task_specific_validation.csv")
    )
    task_validation.to_csv(source_tables_dir / "figure3_model_leaderboard_source.csv", index=False)

    copy_csv(
        results_root / "ners590_v03_rate_const/training_random_case/tuning/model_leaderboard_summary.csv",
        source_tables_dir / "rate_const_random_case_model_leaderboard_summary.csv",
    )
    copy_csv(
        results_root / "ners590_v03_super_rate/training_random_case/tuning/model_leaderboard_summary.csv",
        source_tables_dir / "super_rate_random_case_model_leaderboard_summary.csv",
    )

    experiment_summary = pd.read_csv(require_file(results_root / "ners590_v03_joint_review/experiment_summary.csv"))
    experiment_summary.to_csv(source_tables_dir / "table7_case3_separate_vs_joint_test_source.csv", index=False)
    build_table7(experiment_summary, paper_tables_dir)

    copy_csv(
        results_root / "ners590_v03_joint_review/thresholded_no_epsilon/parity_threshold_gt_1e-20_no_epsilon_summary.csv",
        source_tables_dir / "figure4_parity_threshold_summary.csv",
    )

    figure_specs = [
        (
            results_root / "ners590_v03_analysis/presentation_figures/input_composition_pca_scree.png",
            source_figures_dir / "source_input_composition_pca_scree.png",
        ),
        (
            results_root / "ners590_v03_analysis/presentation_figures/output_distribution_overview.png",
            source_figures_dir / "source_output_distribution_overview.png",
        ),
        (
            results_root / "ners590_v03_joint_review/figures/leaderboard_no_random_forest_rate_const_task_specific_val.png",
            source_figures_dir / "source_leaderboard_rate_const.png",
        ),
        (
            results_root / "ners590_v03_joint_review/figures/leaderboard_no_random_forest_super_rate_task_specific_val.png",
            source_figures_dir / "source_leaderboard_super_rate.png",
        ),
        (
            results_root / "ners590_v03_joint_review/thresholded_no_epsilon/figures/parity_rate_const_random_case_gt_1e-20_no_epsilon.png",
            source_figures_dir / "source_parity_rate_const.png",
        ),
        (
            results_root / "ners590_v03_joint_review/thresholded_no_epsilon/figures/parity_super_rate_random_case_gt_1e-20_no_epsilon.png",
            source_figures_dir / "source_parity_super_rate.png",
        ),
    ]
    for source, destination in figure_specs:
        copy_figure(source, destination)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-root",
        type=Path,
        default=Path("results"),
        help="Root directory containing regenerated ners590_v03_* results.",
    )
    args = parser.parse_args()
    build_report_artifacts(args.results_root)
    print(f"[build-report-artifacts] wrote report artifacts under {args.results_root}")


if __name__ == "__main__":
    main()
