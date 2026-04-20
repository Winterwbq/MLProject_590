#!/usr/bin/env python3
"""Build random-case-only v03 comparison assets for the final report."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from global_kin_ml.evaluation import save_csv, save_figure


MODEL_LABELS = {
    "ridge": "Ridge",
    "extra_trees": "ExtraTrees",
    "mlp": "FFN",
    "joint_single_head_mlp": "FFN",
}


def model_form(row: pd.Series, multitask: bool = False) -> str:
    if multitask:
        return "Joint Single-Head"
    return "Latent-output" if pd.notna(row.get("latent_k")) else "Direct"


def load_separate_validation_rows(task: str, results_dir: Path) -> list[dict[str, object]]:
    leaderboard = pd.read_csv(results_dir / "tuning" / "model_leaderboard_summary.csv")
    leaderboard = leaderboard[leaderboard["model_family"].isin(["ridge", "extra_trees", "mlp"])].copy()
    rows = []
    for _, row in leaderboard.iterrows():
        rows.append(
            {
                "task": task,
                "split": "Random Case",
                "strategy": "Separate Task",
                "model": MODEL_LABELS.get(str(row["model_family"]), row["model_family"]),
                "form": model_form(row),
                "mean_validation_log_rmse": row["mean_validation_log_rmse"],
                "mean_validation_log_mae": row.get("mean_validation_log_mae", pd.NA),
                "mean_validation_log_r2": row.get("mean_validation_log_r2", pd.NA),
                "source_csv": str(results_dir / "tuning" / "model_leaderboard_summary.csv"),
                "model_key": row["model_key"],
            }
        )
    return rows


def load_joint_validation_rows(branch_dir: Path) -> list[dict[str, object]]:
    selected = pd.read_csv(branch_dir / "selected_model.csv").iloc[0]
    rows = []
    for task, rmse_column, r2_column in [
        ("RATE CONST", "mean_validation_rate_log_rmse", "mean_validation_rate_log_r2"),
        ("SUPER RATE", "mean_validation_super_full_log_rmse", "mean_validation_super_full_log_r2"),
    ]:
        rows.append(
            {
                "task": task,
                "split": "Random Case",
                "strategy": "Joint Single Head",
                "model": MODEL_LABELS.get(str(selected["model_family"]), selected["model_family"]),
                "form": "Joint Single-Head",
                "mean_validation_log_rmse": selected[rmse_column],
                "mean_validation_log_mae": pd.NA,
                "mean_validation_log_r2": selected[r2_column],
                "source_csv": str(branch_dir / "selected_model.csv"),
                "model_key": selected["model_key"],
            }
        )
    return rows


def load_separate_summary(
    task: str,
    task_key: str,
    results_dir: Path,
) -> dict[str, object]:
    selected = pd.read_csv(results_dir / "tuning" / "selected_model.csv").iloc[0]
    overall = pd.read_csv(results_dir / "evaluation" / "test_overall_metrics.csv").iloc[0]
    relative = pd.read_csv(results_dir / "evaluation" / "test_relative_error_overall_summary.csv").iloc[0]
    target_meta = pd.read_csv(results_dir / "data_snapshots" / "target_metadata.csv").iloc[0]
    return {
        "task": task,
        "task_key": task_key,
        "split": "Random Case",
        "split_key": "random_case",
        "strategy": "Separate Task",
        "results_dir": str(results_dir),
        "selected_model_key": selected["model_key"],
        "selected_model_family": selected["model_family"],
        "selected_feature_set": selected["feature_set"],
        "selected_mean_validation_joint_log_rmse": selected["mean_validation_log_rmse"],
        "test_overall_log_rmse": overall["overall_log_rmse"],
        "test_overall_log_r2": overall["overall_log_r2"],
        "test_overall_log_mae": overall["overall_log_mae"],
        "test_factor5_accuracy": overall["factor5_accuracy_positive_only"],
        "median_absolute_relative_error": relative["median_absolute_relative_error"],
        "p95_absolute_relative_error": relative["p95_absolute_relative_error"],
        "full_target_count": int(target_meta["full_target_count"]),
        "kept_target_count": int(target_meta["kept_target_count"]),
        "dropped_target_count": int(target_meta["dropped_target_count"]),
    }


def load_joint_summary(
    task: str,
    task_key: str,
    branch_dir: Path,
    split_results_dir: Path,
) -> dict[str, object]:
    selected = pd.read_csv(branch_dir / "selected_model.csv").iloc[0]
    overall = pd.read_csv(branch_dir / "evaluation" / f"{task_key}_test_overall_metrics.csv").iloc[0]
    relative = pd.read_csv(
        branch_dir / "evaluation" / f"{task_key}_test_relative_error_overall_summary.csv"
    ).iloc[0]
    target_meta = pd.read_csv(split_results_dir / "data_snapshots" / f"{task_key}_target_metadata.csv").iloc[0]
    return {
        "task": task,
        "task_key": task_key,
        "split": "Random Case",
        "split_key": "random_case",
        "strategy": "Joint Single Head",
        "results_dir": str(branch_dir),
        "selected_model_key": selected["model_key"],
        "selected_model_family": selected["model_family"],
        "selected_feature_set": selected["feature_set"],
        "selected_mean_validation_joint_log_rmse": selected["mean_validation_joint_log_rmse"],
        "test_overall_log_rmse": overall["overall_log_rmse"],
        "test_overall_log_r2": overall["overall_log_r2"],
        "test_overall_log_mae": overall["overall_log_mae"],
        "test_factor5_accuracy": overall["factor5_accuracy_positive_only"],
        "median_absolute_relative_error": relative["median_absolute_relative_error"],
        "p95_absolute_relative_error": relative["p95_absolute_relative_error"],
        "full_target_count": int(target_meta["full_target_count"]),
        "kept_target_count": int(target_meta["kept_target_count"]),
        "dropped_target_count": int(target_meta["dropped_target_count"]),
    }


def annotate_bars(ax: plt.Axes) -> None:
    x_min, x_max = ax.get_xlim()
    offset = max((x_max - x_min) * 0.012, 1e-12)
    for patch in ax.patches:
        width = patch.get_width()
        if pd.notna(width) and width > 0:
            ax.text(
                width + offset,
                patch.get_y() + patch.get_height() / 2.0,
                f"{width:.4f}",
                ha="left",
                va="center",
                fontsize=10,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.75, "pad": 1.0},
            )


def save_leaderboard_figures(comparison: pd.DataFrame, figures_dir: Path) -> None:
    sns.set_theme(style="whitegrid")
    for task, filename in [
        ("RATE CONST", "leaderboard_no_random_forest_rate_const_task_specific_val.png"),
        ("SUPER RATE", "leaderboard_no_random_forest_super_rate_task_specific_val.png"),
    ]:
        plot_frame = comparison[comparison["task"].eq(task) & ~comparison["model"].eq("Ridge")].copy()
        plot_frame["label"] = (
            plot_frame["strategy"].replace({"Separate Task": "ST", "Joint Single Head": "Joint"})
            + " | "
            + plot_frame["form"].replace({"Joint Single-Head": "1H", "Latent-output": "Latent"})
            + " "
            + plot_frame["model"]
        )
        plot_frame = plot_frame.nsmallest(7, "mean_validation_log_rmse")
        fig, ax = plt.subplots(figsize=(7.0, 5.4))
        sns.barplot(
            data=plot_frame,
            x="mean_validation_log_rmse",
            y="label",
            hue="model",
            dodge=False,
            ax=ax,
        )
        ax.set_xlim(0.0, float(plot_frame["mean_validation_log_rmse"].max()) * 1.28)
        annotate_bars(ax)
        ax.set_title(f"{task} | Random Case", fontsize=13, fontweight="bold")
        ax.set_xlabel("Task-specific validation log RMSE", fontsize=11)
        ax.set_ylabel("")
        if ax.legend_:
            ax.legend_.remove()
        fig.tight_layout()
        save_figure(fig, figures_dir / filename)


def build_assets(
    rate_results_root: Path,
    super_rate_results_root: Path,
    multitask_results_root: Path,
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    rate_dir = rate_results_root / "training_random_case"
    super_dir = super_rate_results_root / "training_random_case"
    multitask_dir = multitask_results_root / "training_random_case"
    joint_branch_dir = multitask_dir / "branch_evaluation" / "joint_single_head_mlp"

    validation_rows = []
    validation_rows.extend(load_separate_validation_rows("RATE CONST", rate_dir))
    validation_rows.extend(load_separate_validation_rows("SUPER RATE", super_dir))
    validation_rows.extend(load_joint_validation_rows(joint_branch_dir))

    comparison = (
        pd.DataFrame(validation_rows)
        .sort_values(["task", "strategy", "model", "form", "mean_validation_log_rmse"])
        .groupby(["task", "strategy", "model", "form"], as_index=False, dropna=False)
        .first()
        .sort_values(["task", "mean_validation_log_rmse"])
        .reset_index(drop=True)
    )
    save_csv(comparison, output_dir / "comparison_no_random_forest.csv")

    task_specific = comparison[
        ["task", "split", "strategy", "model", "form", "mean_validation_log_rmse", "model_key"]
    ].rename(columns={"mean_validation_log_rmse": "task_validation_log_rmse"})
    save_csv(task_specific, output_dir / "comparison_no_random_forest_task_specific_validation.csv")
    save_leaderboard_figures(comparison, figures_dir)

    summary_rows = [
        load_separate_summary("RATE CONST", "rate_const", rate_dir),
        load_separate_summary("SUPER RATE", "super_rate", super_dir),
        load_joint_summary("RATE CONST", "rate_const", joint_branch_dir, multitask_dir),
        load_joint_summary("SUPER RATE", "super_rate", joint_branch_dir, multitask_dir),
    ]
    experiment_summary = pd.DataFrame(summary_rows).sort_values(["task", "strategy"]).reset_index(drop=True)
    save_csv(experiment_summary, output_dir / "experiment_summary.csv")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build random-case-only v03 comparison assets for the final report."
    )
    parser.add_argument(
        "--rate-results-root",
        type=Path,
        default=REPO_ROOT / "results" / "ners590_v03_rate_const",
    )
    parser.add_argument(
        "--super-rate-results-root",
        type=Path,
        default=REPO_ROOT / "results" / "ners590_v03_super_rate",
    )
    parser.add_argument(
        "--multitask-results-root",
        type=Path,
        default=REPO_ROOT / "results" / "ners590_v03_multitask",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "results" / "ners590_v03_joint_review",
    )
    args = parser.parse_args()
    build_assets(
        rate_results_root=args.rate_results_root,
        super_rate_results_root=args.super_rate_results_root,
        multitask_results_root=args.multitask_results_root,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
