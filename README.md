# House Prices | Stacking and log-space blending

Predict residential sale prices for the [Kaggle House Prices competition](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques). This project combines regularized linear regression, native categorical boosting and a separate LightGBM forecast. The [interactive analysis](house_prices.ipynb) runs on fictional data by default.

## Run the demo

Use Python 3.12. From the project folder in Windows PowerShell, run

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m jupyterlab
```

On macOS or Linux, run

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m jupyterlab
```

Open **house_prices.ipynb** and run all cells. Keep `DEMO = True` for the first run. The included [training](data/demo/train.csv) and [test](data/demo/test.csv) files contain 320 and 80 synthetic homes respectively. They cover a subset of the competition schema. [sample_data.py](sample_data.py) regenerates both files with a fixed seed.

Expect five completed folds, a table of base-model errors and 80 rows in `outputs/demo/demo_predictions.csv`. These predictions are only for testing. Demo mode uses fewer boosting iterations and skips Optuna.

## Use the Kaggle data

1. Sign in to Kaggle, review the [competition rules](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/rules) and complete any required participation steps.
2. Download the files from the [official data page](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data). Extract `train.csv`, `test.csv` and optionally `sample_submission.csv` directly into `data/kaggle/`. Keep this folder local.
3. Set `DEMO = False`, restart the kernel and run all cells. This enables ten Optuna trials per outer fold. Set `TRIALS = 0` to skip tuning.
4. Review `outputs/kaggle/base_scores.csv` and `outputs/kaggle/submission.csv`. The submission keeps the test IDs in input order and converts log predictions back to dollar prices.

The repository excludes competition records, credentials and generated predictions. Before committing changes after a run on real data, clear outputs and check the staged files.

## How predictions are built

1. **Housing features.** [features.py](features.py) distinguishes missing amenities from unknown values and calculates total floor area, bathroom equivalents, age, remodeling and quality interactions. The original training rule excludes homes above 4,000 square feet of living area with prices below $300,000. Set `REMOVE_OUTLIERS = False` to measure the effect of keeping those sales.
2. **Five-fold cross-validation.** Neighborhood medians, category modes and LightGBM gain rankings are learned within each training fold. Four models predict held-out homes on the log1p scale. Ridge, Lasso and Elastic Net use one-hot encoding and robust scaling. CatBoost handles categorical predictors directly.
3. **Stacking.** An XGBoost regressor combines the four out-of-fold predictions with selected housing features. It learns from all labeled rows. Test inputs use predictions averaged across folds.
4. **Blending.** The final log prediction weights the stack at 70% and the separate LightGBM model at 30%. The weights are fixed design choices. Evaluating the whole ensemble requires a separate holdout or nested validation.

## Historical experiment on competition data

The original experiment used 1,458 training rows after filtering, 1,459 test rows and 46 selected features. Lower log-scale RMSE is better.

| Original base learner | Out-of-fold RMSE on log1p prices |
|---|---:|
| Lasso | 0.117191 |
| CatBoost with native categories | 0.117447 |
| Ridge | 0.118040 |
| Elastic Net | 0.120006 |

These are saved results from the original experiment. Feature selection used the full training set before the original folds, which could make those estimates optimistic. No final leaderboard score is reported here.

## Implementation notes

The housing features and ensemble structure follow the original experiment. This edition assigns zero garage age when the build year is absent. The LightGBM pipeline selects features within folds, tunes on an inner split using log-scale RMSE and averages fold predictions. Results can differ from the historical run.
