from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.runner_utils import (
    REPO_ROOT,
    ensure_src_on_path,
    format_seconds,
    remap_ambiguous_v03_results_root,
)

ensure_src_on_path(REPO_ROOT)

from global_kin_ml.experiment_configs import build_super_rate_curated_configs
from global_kin_ml.pipeline import run_training_experiment


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the canonical v03 SUPER RATE training workflow."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=REPO_ROOT / "dataset/NERS590_data_V03",
        help="Directory containing the v03 raw .out files.",
    )
    parser.add_argument(
        "--results-root",
        type=Path,
        default=REPO_ROOT / "results" / "ners590_v03_super_rate",
        help="Canonical results root for v03 SUPER RATE training outputs.",
    )
    parser.add_argument(
        "--parsed-dir",
        type=Path,
        default=REPO_ROOT / "results" / "ners590_v03_analysis" / "parsed",
        help="Optional shared parsed dataset directory to reuse instead of parsing raw files again.",
    )
    args = parser.parse_args()
    args.results_root = remap_ambiguous_v03_results_root(
        raw_dir=args.raw_dir,
        results_root=args.results_root,
        canonical_name="ners590_v03_super_rate",
    )

    configs = build_super_rate_curated_configs()
    feature_sets = sorted({config.feature_set for config in configs})
    run_start = time.perf_counter()
    print(
        "[runner] SUPER RATE pipeline start | "
        f"raw_dir={args.raw_dir} | parsed_dir={args.parsed_dir} | results_root={args.results_root}",
        flush=True,
    )

    parsed_dataset_path = args.parsed_dir if args.parsed_dir.exists() else None
    if parsed_dataset_path is None:
        print("[runner] parsed_dir not found; training will parse raw files", flush=True)
    else:
        print(f"[runner] reusing parsed dataset: {parsed_dataset_path}", flush=True)

    random_results = args.results_root / "training_random_case"
    split_start = time.perf_counter()
    print(f"[runner] start split=random_case -> {random_results}", flush=True)
    run_training_experiment(
        raw_dataset_path=args.raw_dir,
        results_dir=random_results,
        feature_sets=feature_sets,
        configs=configs,
        target_name="super_rate",
        drop_constant_targets=True,
        parsed_dataset_path=parsed_dataset_path,
    )
    print(
        f"[runner] completed split=random_case | elapsed={format_seconds(time.perf_counter() - split_start)} | "
        f"path={random_results}",
        flush=True,
    )

    print(
        f"[runner] SUPER RATE pipeline done | total_elapsed={format_seconds(time.perf_counter() - run_start)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
