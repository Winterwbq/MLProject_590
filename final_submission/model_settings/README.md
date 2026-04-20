# Model Settings

This folder contains selected model settings and hyperparameter catalogs.

The original pipeline saved selected model configurations and result tables, not serialized fitted estimators. To reproduce the fitted models, rerun the training scripts listed in the top-level `README.md`.

## Files

| File | Meaning |
|---|---|
| `selected_configs/rate_const_separate_task_selected_model.csv` | Selected separate-task RATE CONST configuration used for the report's best RATE CONST model. |
| `selected_configs/super_rate_separate_task_selected_model.csv` | Selected separate-task SUPER RATE configuration used for the report's best SUPER RATE model. |
| `selected_configs/joint_task_selected_model.csv` | Selected joint single-head FFN configuration used for the separate-task vs joint-task comparison. |
| `selected_configs/rate_const_model_config_catalog.csv` | Catalog of RATE CONST candidate model configurations considered during training. |
| `selected_configs/super_rate_model_config_catalog.csv` | Catalog of SUPER RATE candidate model configurations considered during training. |

The report's selected RATE CONST model is a separate-task direct ExtraTrees model. The report's selected SUPER RATE model is also a separate-task direct ExtraTrees model.
