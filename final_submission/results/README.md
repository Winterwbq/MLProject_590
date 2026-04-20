# Results Files

This folder contains only the random-case results used directly in the final report or needed to verify how those report results were produced.

## Folder Layout

| Folder | Meaning |
|---|---|
| `paper_tables/` | Final clean CSV tables corresponding to tables shown in the report. Start here if you only want the reported numbers. |
| `paper_figures/` | Final figure images inserted into the report. |
| `source_tables/` | Intermediate/source CSVs used to build the paper tables and figures. These are for auditing where numbers came from. |
| `source_figures/` | Direct Python-generated figure panels before report cropping or composition. |

## Paper Tables

| File | Report item |
|---|---|
| `paper_tables/paper_table1_parameter_ranges_summary.csv` | Table I: dataset parameter ranges. |
| `paper_tables/paper_table4_case1_model_family_comparison.csv` | Table IV: Ridge vs ExtraTrees vs FFN model-family comparison. |
| `paper_tables/paper_table5_oracle_pca_k8_k10_k12.csv` | Table V: oracle output-PCA reconstruction for `k = 8, 10, 12`. |
| `paper_tables/paper_table6_direct_vs_latent_k12.csv` | Table VI: direct-output vs latent-output PCA prediction. |
| `paper_tables/paper_table7_separate_vs_joint_random_test.csv` | Table VII: separate-task vs joint-task test comparison. |

## Paper Figures

| File | Report item |
|---|---|
| `paper_figures/figure1_output_distribution_used_in_report.png` | Fig. 1: output distribution of RATE CONST and SUPER RATE. |
| `paper_figures/figure2_input_pca_used_in_report.png` | Fig. 2: input gas-density PCA scree plot. |
| `paper_figures/figure3_model_leaderboard_used_in_report.png` | Fig. 3: best model comparison bar plot. |
| `paper_figures/figure4_parity_plot_used_in_report.png` | Fig. 4: predicted vs true parity plots. |

## Source Tables And Figures

The `source_tables/` and `source_figures/` folders are not extra report results. They are included so an RA can trace the final paper artifacts back to the raw pipeline outputs.

| Source file | Used for |
|---|---|
| `source_tables/figure2_input_composition_pca_summary.csv` | Numerical source for Fig. 2 PCA explained variance. |
| `source_tables/table4_case1_model_family_comparison_source.csv` | Full validation-comparison source table behind Table IV and Fig. 3. |
| `source_tables/table5_rate_const_oracle_pca_source.csv` | Full RATE CONST oracle PCA source table behind Table V. |
| `source_tables/table5_super_rate_oracle_pca_source.csv` | Full SUPER RATE oracle PCA source table behind Table V. |
| `source_figures/source_leaderboard_rate_const.png` | Direct generated RATE CONST leaderboard panel used to build Fig. 3. |
| `source_figures/source_parity_rate_const.png` | Direct generated RATE CONST parity panel used to build Fig. 4. |
