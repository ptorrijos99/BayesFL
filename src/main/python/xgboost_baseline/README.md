# XGBoost baseline

Scripts that run XGBoost as a baseline of the classification experiments. They need Python with
`xgboost` (3.0.2 was used), `scikit-learn`, `numpy`, `pandas` and `joblib`. Each run uses one thread,
100 trees and the remaining parameters at their defaults.

The datasets are read from `res/classification/<folder>/<dataset>.arff` or its gzipped copy, and the
results are written under `results/` at the root of the repository.

| Script | What it runs | Output |
|---|---|---|
| `baselines_sklearn.py --datasets Colon ...` | Leave-one-out on numeric microarrays (`res/classification/Microarray`) | `results/sk_baselines/<dataset>_XGB.csv`, one row per left-out case |
| `cv_xgb.py <folder> <dataset> <seed>` | Stratified 5-fold cross-validation on a tabular or discrete dataset | `results/xgb_cv/<dataset>_XGB_<seed>.csv`, one row per fold |
| `time_xgb.py <folder> <dataset>` | Build time on the first 6 leave-one-out folds of a microarray | `results/timing/<dataset>_XGB.csv` |

Numeric attributes with missing values are imputed with the mean of the training fold. Nominal
attributes are expanded to 0-1 variables.
