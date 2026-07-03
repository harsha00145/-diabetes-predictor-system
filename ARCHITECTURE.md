# Architecture

The diabetes predictor is a self-contained Python and Streamlit project.

## Data Flow

1. `src/data_loader.py` downloads the Pima Indians Diabetes CSV and caches it in `data/raw/`.
2. `src/preprocessing.py` replaces biologically impossible zero values with missing values, adds derived features, imputes medians, and scales numeric inputs.
3. `src/train.py` generates EDA outputs, compares models, selects the model with strongest recall-first performance, and writes `models/best_model.joblib`.
4. `app.py` loads the saved artifact, accepts user health metrics, predicts diabetes probability, explains risk drivers, and compares inputs with training distributions.

## Model Selection

The training script compares:

- Logistic Regression with balanced class weights
- Random Forest with balanced class weights
- Gradient Boosting

Selection is recall-first because missing a likely diabetes case is more harmful than producing an extra false positive in a screening context. ROC-AUC and F1 are used as tie-breakers.

## Artifacts

- `data/raw/pima_diabetes.csv`: downloaded source dataset
- `data/processed/summary_statistics.csv`: descriptive statistics
- `data/processed/class_balance.csv`: target class counts
- `data/processed/correlations.csv`: numeric correlation matrix
- `reports/figures/*.png`: EDA figures
- `reports/model_metrics.json`: cross-validation and holdout test metrics
- `models/best_model.joblib`: fitted preprocessing and model pipeline plus metadata
