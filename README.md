# Prediction of biochemical remission after surgery for acromegaly

Analysis code for a clinical prediction model that estimates the probability of
biochemical remission three months after transsphenoidal surgery for
GH-secreting pituitary neuroendocrine tumors, using six preoperative
variables.

This repository contains the complete analysis pipeline: data validation,
model development and internal validation, benchmarking against nonlinear
algorithms, calibration assessment, coefficient interpretation and export of
the final model. It accompanies the manuscript and is released so that the
analysis can be inspected and re-run on other cohorts.

**The patient-level dataset is not included.** It cannot be shared publicly for
reasons of patient confidentiality. An empty template with the expected
columns is provided instead.

## Model

L2-penalized (ridge) logistic regression, implemented in scikit-learn as
`LogisticRegression(penalty='elasticnet', l1_ratio=0, solver='saga')`, which is
mathematically equivalent to ridge regression because the L1 component of the
elastic-net penalty vanishes at `l1_ratio = 0`.

| | |
|---|---|
| Predictors | Sex, age, tumor size, Knosp grade, prior surgical treatment, duration of preoperative medical treatment |
| Outcome | Biochemical remission at 3 months (positive class = 1) |
| Validation | Nested cross-validation, 5 outer folds for performance, 3 inner folds for tuning |
| Tuning | Grid search over `C ∈ {0.001, 0.01, 0.1, 1, 10, 100}`, negative log-loss |
| Selected | `C = 0.1` |
| Uncertainty | Percentile bootstrap, 1000 resamples with model refitting |
| Seed | 42 |

All hyperparameters, feature definitions and cross-validation settings live in
`configs/config.yaml`. Nothing is hard-coded in the scripts.

## Repository contents

```
configs/config.yaml          pipeline configuration (features, grid, CV, bootstrap)
feature_dictionary.xlsx      variable definitions and coding
cohort_template.csv/.xlsx    empty input template
environment.yml              conda environment with pinned versions
scripts/                     analysis pipeline
```

| Script | Purpose |
|---|---|
| `01_data_validation.py` | Checks columns, types, allowed value ranges and class balance |
| `02_nested_cv.py` | Nested cross-validation; writes fold metrics and out-of-fold predictions |
| `03_benchmark.py` | Compares the primary model with random forest, SVM, XGBoost, LightGBM and CatBoost |
| `04_calibration.py` | Calibration metrics and the flexible (loess) calibration figure |
| `05_feature_interpretation.py` | Coefficients and odds ratios with bootstrap confidence intervals |
| `06_forest_plot.py` | Forest plot of the odds ratios |
| `07_train_final_model.py` | Refits the selected model on the full cohort and exports it |
| `08_export_model_json.py` | Exports the final model specification as JSON |
| `run_complete_pipeline.py` | Runs the pipeline end to end and summarizes the artifacts |
| `pipeline_artifacts.py` | Shared helpers: configuration loading, feature resolution, calibration slope |

The scripts are the complete final pipeline and run in the order shown.

## Input data

Place the cohort as `data/acro_v3_4_3.csv` (the path is set in
`configs/config.yaml`), with one row per patient and the columns given in
`cohort_template.csv`. Coding is defined in `feature_dictionary.xlsx`:

| Variable | Type | Coding |
|---|---|---|
| `Sex` | binary | 0 = female, 1 = male |
| `Age` | continuous | years |
| `Size` | binary | 0 = microadenoma (<10 mm), 1 = macroadenoma (≥10 mm) |
| `KNOSP` | binary | 0 = grades 0–II, 1 = grades III–IV |
| `Any prior surgical treatment` | binary | 0 = no, 1 = yes |
| `Duration of medical treatment` | ordinal | 0 = none, 1 = ≤6 months, 2 = 6–12 months, 3 = ≥12 months |
| `Biochemical remission` | target | 0 = persistent hypersecretion, 1 = remission |

`01_data_validation.py` verifies these constraints before anything is fitted.

## Running the pipeline

```bash
conda env create -f environment.yml
conda activate ML_acromegaly

python scripts/run_complete_pipeline.py
```

Useful flags:

```bash
python scripts/run_complete_pipeline.py --help                 # all options
python scripts/run_complete_pipeline.py --skip-final-models    # validation only
```

Individual steps can also be run on their own, in numerical order. Results,
figures and run logs are written to `results/`; the fitted model and its
manifest to `model/`. Filenames carry a timestamp, so repeated runs do not
overwrite one another.

The pipeline is deterministic: with the same input data and the same
environment, a rerun reproduces the reported figures exactly.

## Reproducibility

Package versions are pinned in `environment.yml`. The analysis was run on
Python 3.13.9 with scikit-learn 1.7.2. Every run writes a
`model/model_manifest.json` recording the data file, feature set, hyperparameter
grid, selected parameters, cross-validation settings and library versions used
to produce that specific set of artifacts.

## Citation

If you use this code, please cite the accompanying article. Full reference to
be added on publication.

## License

Apache License 2.0. See [LICENSE](LICENSE).
