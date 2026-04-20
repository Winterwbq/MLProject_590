# NERS590 ML Final Report Reproducibility Package

This folder contains the files needed to verify and reproduce the figures and numerical results used in `590_ML_final_Report.pdf`.

## What Is Included

| Folder | Contents |
|---|---|
| `data/processed_tables/` | Small parser verification tables: parser summary, file summary, species map, and reaction map. |
| `src/global_kin_ml/` | Python package used for parsing, preprocessing, model definition, training, PCA reconstruction, and evaluation. |
| `scripts/` | The scripts needed for the report figures/tables and v03 training workflows. Post-training report assembly scripts are under `scripts/post_processing/`. |
| `model_settings/selected_configs/` | Selected model configurations and candidate catalogs. These are not binary checkpoints; fitted models are reproduced by rerunning training. |
| `results/paper_tables/` | Clean CSV tables shown in the report. |
| `results/paper_figures/` | Final figure images inserted into the report. |
| `results/source_tables/` | Source CSVs used to derive paper tables and figures. |
| `results/source_figures/` | Direct generated figure panels before report cropping/composition. |
| `environment/` | Python package requirements and a conda environment file. |

## Required Raw Data

Download the raw v03 `.out` files separately from google drive: https://drive.google.com/file/d/17Cv3VZv9-eZUFQCjypGQ0rnR_FGIrAfE/view?usp=sharing

and place them under:

```text
dataset/NERS590_data_V03/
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

The training scripts below reuse `results/ners590_v03_analysis/parsed` by default if that folder exists. If it does not exist, they fall back to parsing the raw `.out` files into their own result folders.

Regenerate the input PCA and output distribution source figures:

```bash
python scripts/plotting/plot_v03_io_space_for_slides.py \
  --parsed-dir results/ners590_v03_analysis/parsed \
  --output-dir results/ners590_v03_analysis/presentation_figures
```

Report mapping:

| Report item | Reproduced/source file |
|---|---|
| Table I | `results/paper_tables/paper_table1_parameter_ranges_summary.csv` |
| Fig. 1 final image | `results/paper_figures/figure1_output_distribution_used_in_report.png` |
| Fig. 1 source data | `results/source_tables/figure1_output_log10_histogram_counts.csv` |
| Fig. 2 final image | `results/paper_figures/figure2_input_pca_used_in_report.png` |
| Fig. 2 source data | `results/source_tables/figure2_input_composition_pca_summary.csv` |

Note: the report uses cropped/composed images in `results/paper_figures/figure*_used_in_report.png`. The scripts regenerate the underlying source panels in `results/source_figures/`.

## Reproduce Training Results

The full training run is CPU-heavy. Run these commands from this folder:

```bash
python scripts/training/run_ners590_v03_rate_const_training.py \
  --raw-dir dataset/NERS590_data_V03 \
  --parsed-dir results/ners590_v03_analysis/parsed \
  --results-root results/ners590_v03_rate_const

python scripts/training/run_ners590_v03_super_rate_training.py \
  --raw-dir dataset/NERS590_data_V03 \
  --parsed-dir results/ners590_v03_analysis/parsed \
  --results-root results/ners590_v03_super_rate

python scripts/training/run_ners590_v03_multitask_training.py \
  --raw-dir dataset/NERS590_data_V03 \
  --parsed-dir results/ners590_v03_analysis/parsed \
  --results-root results/ners590_v03_multitask
```

These scripts reproduce the separate-task RATE CONST models, separate-task SUPER RATE models, and joint single-head FFN models used in the report. The submission package trains and tests only the random-case split used for the main paper results.

The selected model-setting CSVs included in this package are:

```text
model_settings/selected_configs/rate_const_separate_task_selected_model.csv
model_settings/selected_configs/super_rate_separate_task_selected_model.csv
model_settings/selected_configs/joint_task_selected_model.csv
```

## Reproduce Report Comparison Figures and Tables

After training, regenerate the combined post-processing CSVs and leaderboard source figures:

```bash
python scripts/post_processing/build_ners590_v03_joint_review_assets.py \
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

After the commands above, build the compact report tables and source figures from the regenerated full-run outputs:

```bash
python scripts/post_processing/build_report_artifacts_from_full_run.py \
  --results-root results
```

This command creates or refreshes:

```text
results/paper_tables/
results/source_tables/
results/source_figures/
```

The final composed/cropped report figures are included in `results/paper_figures/`. The direct Python-generated panels are regenerated in `results/source_figures/`.

## Verify Included Report Tables Without Rerunning Training

If you only want to verify the already-included compact report tables, run:

```bash
python scripts/post_processing/export_report_tables.py \
  --results-dir results \
  --paper-tables-dir results/paper_tables \
  --source-tables-dir results/source_tables
```

This command uses only the packaged `results/paper_tables/` and `results/source_tables/` files. It does not require the large regenerated `results/ners590_v03_*` experiment folders.

Report mapping:

| Report item | Included file |
|---|---|
| Table IV | `results/paper_tables/paper_table4_case1_model_family_comparison.csv` |
| Table V | `results/paper_tables/paper_table5_oracle_pca_k8_k10_k12.csv` |
| Table VI | `results/paper_tables/paper_table6_direct_vs_latent_k12.csv` |
| Table VII | `results/paper_tables/paper_table7_separate_vs_joint_random_test.csv` |
| Fig. 3 final image | `results/paper_figures/figure3_model_leaderboard_used_in_report.png` |
| Fig. 3 source panels | `results/source_figures/source_leaderboard_rate_const.png`, `results/source_figures/source_leaderboard_super_rate.png` |
| Fig. 4 final image | `results/paper_figures/figure4_parity_plot_used_in_report.png` |
| Fig. 4 source panels | `results/source_figures/source_parity_rate_const.png`, `results/source_figures/source_parity_super_rate.png` |

## Important Reproducibility Notes

- All targets were trained in shifted log space: `log10(y + epsilon_j)`.
- Each `epsilon_j` was estimated from the training split only as `max(min_positive_train / 10, 1e-30)`.
- Final metrics were computed after inverse-transforming predictions back to original rate units.
- Input PCA was applied only to the 37 non-constant gas-density inputs. `log10(E/N)` and `log10(power)` were appended separately.
- Output PCA for latent-output models was applied to transformed log targets, not raw targets.
- Random seeds are fixed in the training code, but small numerical differences can still occur across hardware and package versions.
