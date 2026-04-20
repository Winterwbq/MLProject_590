# NERS590 ML Final Report Reproducibility Package

This folder contains the minimal files needed to verify and reproduce the figures and numerical results used in `paper/590_ML_Report_v1.pdf`.

It intentionally excludes old v01/v02 exploratory work and large intermediate outputs that are not shown in the report.

## What Is Included

| Folder | Contents |
|---|---|
| `paper/` | Final report PDF used as the reference document. |
| `data/raw_v03_manifest/` | SHA-256 checksums and file sizes for the required raw v03 `.out` files. The raw files themselves are not copied here because they are about 1.6 GB. |
| `data/processed_tables/` | Small parser verification tables: parser summary, file summary, species map, and reaction map. |
| `src/global_kin_ml/` | Python package used for parsing, preprocessing, model definition, training, PCA reconstruction, and evaluation. |
| `scripts/` | Only the scripts needed for the report figures/tables and v03 training workflows. |
| `models/selected_configs/` | Saved selected-model CSVs and model-configuration catalogs. No binary checkpoints were saved; models are reproduced by rerunning the training scripts. |
| `results/tables/` | CSV tables used for Tables I and IV-VII, plus source leaderboard/PCA/parity summary tables. |
| `results/figures/` | Final figures used in the report and the regenerated source panels used to build them. |
| `environment/` | Python package requirements and a conda environment file. |

## Required Raw Data

Place the raw v03 dataset here before rerunning from scratch:

```text
dataset/NERS590_data_V03/
  global_kin_boltz_0p1mJ.out
  global_kin_boltz_0p2mJ.out
  ...
  global_kin_boltz_10mJ.out
```

Verify the raw files:

```bash
shasum -a 256 -c data/raw_v03_manifest/raw_v03_sha256.txt
```

Expected parsed dimensions are recorded in:

```text
data/processed_tables/parser_summary.csv
data/processed_tables/parser_file_summary.csv
```

The expected v03 dataset has 13 power files, 6409 cases per file, and 83317 total cases.

## Environment Setup

Option A, conda:

```bash
conda env create -f environment/environment.yml
conda activate ners590-ml
export PYTHONPATH="$PWD/src"
```

Option B, venv:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r environment/requirements.txt
export PYTHONPATH="$PWD/src"
```

The original run used Python 3.13.9 with `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `seaborn`, and `torch`.

## Reproduce Data Processing Figures and Tables

Parse the raw `.out` files:

```bash
python scripts/data/parse_ners590_dataset.py \
  --raw-dir dataset/NERS590_data_V03 \
  --output-dir results/ners590_v03_analysis/parsed
```

Regenerate the input PCA and output distribution source figures:

```bash
python scripts/plotting/plot_v03_io_space_for_slides.py \
  --parsed-dir results/ners590_v03_analysis/parsed \
  --output-dir results/ners590_v03_analysis/presentation_figures
```

Report mapping:

| Report item | Reproduced/source file |
|---|---|
| Table I | `results/tables/paper_table1_parameter_ranges_summary.csv` |
| Fig. 1 final image | `results/figures/figure1_output_distribution_used_in_report.png` |
| Fig. 1 source data | `results/tables/figure1_output_log10_histogram_counts.csv` |
| Fig. 2 final image | `results/figures/figure2_input_pca_used_in_report.png` |
| Fig. 2 source data | `results/tables/figure2_input_composition_pca_summary.csv` |

Note: the report uses cropped/composed images in `results/figures/figure*_used_in_report.png`. The scripts regenerate the underlying source panels.

## Reproduce Training Results

The full training run is CPU-heavy. Run these commands from this folder:

```bash
python scripts/training/run_ners590_v03_rate_const_training.py \
  --raw-dir dataset/NERS590_data_V03 \
  --results-root results/ners590_v03_rate_const

python scripts/training/run_ners590_v03_super_rate_training.py \
  --raw-dir dataset/NERS590_data_V03 \
  --results-root results/ners590_v03_super_rate

python scripts/training/run_ners590_v03_multitask_training.py \
  --raw-dir dataset/NERS590_data_V03 \
  --results-root results/ners590_v03_multitask
```

These scripts reproduce the separate-task RATE CONST models, separate-task SUPER RATE models, and joint single-head FFN models used in the report.

The model-selection CSVs included in this package are:

```text
models/selected_configs/rate_const_separate_task_selected_model.csv
models/selected_configs/super_rate_separate_task_selected_model.csv
models/selected_configs/joint_task_selected_model.csv
```

## Reproduce Report Comparison Figures and Tables

After training, regenerate the combined review CSVs and leaderboard source figures:

```bash
python scripts/review/build_ners590_v03_joint_review_assets.py \
  --rate-results-root results/ners590_v03_rate_const \
  --super-rate-results-root results/ners590_v03_super_rate \
  --multitask-results-root results/ners590_v03_multitask \
  --output-dir results/ners590_v03_joint_review
```

Regenerate the thresholded parity source panels used for Fig. 4:

```bash
python scripts/plotting/plot_v03_thresholded_parity_no_epsilon.py \
  --results-root results
```

Export the compact report tables:

```bash
python scripts/review/export_report_tables.py \
  --results-root results \
  --output-dir results/report_tables
```

Report mapping:

| Report item | Included file |
|---|---|
| Table IV | `results/tables/paper_table4_case1_model_family_comparison.csv` |
| Table V | `results/tables/paper_table5_oracle_pca_k8_k10_k12.csv` |
| Table VI | `results/tables/paper_table6_direct_vs_latent_k12.csv` |
| Table VII | `results/tables/paper_table7_separate_vs_joint_random_test.csv` |
| Fig. 3 final image | `results/figures/figure3_model_leaderboard_used_in_report.png` |
| Fig. 3 source panels | `results/figures/source_leaderboard_rate_const.png`, `results/figures/source_leaderboard_super_rate.png` |
| Fig. 4 final image | `results/figures/figure4_parity_plot_used_in_report.png` |
| Fig. 4 source panels | `results/figures/source_parity_rate_const.png`, `results/figures/source_parity_super_rate.png` |

## Important Reproducibility Notes

- All targets were trained in shifted log space: `log10(y + epsilon_j)`.
- Each `epsilon_j` was estimated from the training split only as `max(min_positive_train / 10, 1e-30)`.
- Final metrics were computed after inverse-transforming predictions back to original rate units.
- Input PCA was applied only to the 37 non-constant gas-density inputs. `log10(E/N)` and `log10(power)` were appended separately.
- Output PCA for latent-output models was applied to transformed log targets, not raw targets.
- Random seeds are fixed in the training code, but small numerical differences can still occur across hardware and package versions.

## Minimal Report Artifact Checklist

Before submission, this folder should contain:

```text
paper/590_ML_Report_v1.pdf
data/raw_v03_manifest/raw_v03_sha256.txt
data/processed_tables/parser_summary.csv
models/selected_configs/*.csv
results/tables/paper_table*.csv
results/figures/figure*_used_in_report.png
src/global_kin_ml/*.py
scripts/**/*.py
environment/requirements.txt
environment/environment.yml
```
