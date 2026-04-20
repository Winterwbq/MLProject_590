#!/usr/bin/env python3
"""Export the compact CSV tables used in the final report.

This submission-package script only uses files included under:

- results/paper_tables
- results/source_tables
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


SOURCE_TABLE_FILES = [
    "figure1_output_distribution_summary.csv",
    "figure1_output_log10_histogram_counts.csv",
    "figure2_input_composition_pca_summary.csv",
    "figure3_model_leaderboard_source.csv",
    "figure4_parity_threshold_summary.csv",
    "rate_const_random_case_model_leaderboard_summary.csv",
    "super_rate_random_case_model_leaderboard_summary.csv",
    "table4_case1_model_family_comparison_source.csv",
    "table5_rate_const_oracle_pca_source.csv",
    "table5_super_rate_oracle_pca_source.csv",
    "table7_case3_separate_vs_joint_test_source.csv",
]

PAPER_TABLE_FILES_TO_COPY = [
    "paper_table1_parameter_ranges_summary.csv",
    "paper_table5_oracle_pca_k8_k10_k12.csv",
]


def copy_csv(source: Path, destination: Path) -> None:
    if not source.exists():
        raise FileNotFoundError(f"Missing required packaged table: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if source.resolve() == destination.resolve():
        return
    pd.read_csv(source).to_csv(destination, index=False)


def export_source_tables(package_source_dir: Path, output_source_dir: Path) -> None:
    for filename in SOURCE_TABLE_FILES:
        copy_csv(package_source_dir / filename, output_source_dir / filename)


def export_paper_table1_and_table5(package_paper_dir: Path, output_paper_dir: Path) -> None:
    for filename in PAPER_TABLE_FILES_TO_COPY:
        copy_csv(package_paper_dir / filename, output_paper_dir / filename)


def export_table4(source_tables_dir: Path, paper_tables_dir: Path) -> None:
    comparison = pd.read_csv(source_tables_dir / "table4_case1_model_family_comparison_source.csv")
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


def export_table6(source_tables_dir: Path, paper_tables_dir: Path) -> None:
    comparison = pd.read_csv(source_tables_dir / "table4_case1_model_family_comparison_source.csv")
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
                raise ValueError(f"Could not find direct and latent k=12 rows for {target} / {model}.")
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


def export_table7(source_tables_dir: Path, paper_tables_dir: Path) -> None:
    experiment_summary = pd.read_csv(source_tables_dir / "table7_case3_separate_vs_joint_test_source.csv")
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


def export_report_tables(results_dir: Path, paper_tables_dir: Path, source_tables_dir: Path) -> None:
    package_paper_dir = results_dir / "paper_tables"
    package_source_dir = results_dir / "source_tables"

    if not package_paper_dir.exists():
        raise FileNotFoundError(f"Missing packaged paper table directory: {package_paper_dir}")
    if not package_source_dir.exists():
        raise FileNotFoundError(f"Missing packaged source table directory: {package_source_dir}")

    paper_tables_dir.mkdir(parents=True, exist_ok=True)
    source_tables_dir.mkdir(parents=True, exist_ok=True)

    export_source_tables(package_source_dir, source_tables_dir)
    export_paper_table1_and_table5(package_paper_dir, paper_tables_dir)
    export_table4(source_tables_dir, paper_tables_dir)
    export_table6(source_tables_dir, paper_tables_dir)
    export_table7(source_tables_dir, paper_tables_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir",
        "--results-root",
        dest="results_dir",
        type=Path,
        default=Path("results"),
        help="Submission results directory containing paper_tables/ and source_tables/.",
    )
    parser.add_argument(
        "--paper-tables-dir",
        type=Path,
        default=Path("results/paper_tables"),
        help="Output directory for clean report tables.",
    )
    parser.add_argument(
        "--source-tables-dir",
        type=Path,
        default=Path("results/source_tables"),
        help="Output directory for source/audit tables.",
    )
    args = parser.parse_args()
    export_report_tables(args.results_dir, args.paper_tables_dir, args.source_tables_dir)
    print(f"[export-report-tables] wrote paper tables to {args.paper_tables_dir}")
    print(f"[export-report-tables] wrote source tables to {args.source_tables_dir}")


if __name__ == "__main__":
    main()
