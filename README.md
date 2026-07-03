# Health Predictor System: Diabetes Risk Prediction

End-to-end machine-learning system for diabetes risk screening using the Pima Indians Diabetes dataset and a Streamlit web app.

## Setup From A Clean Machine

Use Python 3.12 when possible. Some scientific Python wheels may lag behind brand-new Python releases.

```powershell
cd diabetes-predictor-system
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

On macOS/Linux:

```bash
cd diabetes-predictor-system
python -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Train The Model

```bash
python -m src.train
```

This downloads the dataset into `data/raw/`, runs EDA, trains multiple models, compares metrics, and saves the best recall-first model to `models/best_model.joblib`.

## Run The App

```bash
streamlit run app.py
```

## Dataset

This project uses the Pima Indians Diabetes dataset with these columns:

- `Pregnancies`
- `Glucose`
- `BloodPressure`
- `SkinThickness`
- `Insulin`
- `BMI`
- `DiabetesPedigreeFunction`
- `Age`
- `Outcome`

The loader downloads a CSV mirror from Plotly's public datasets repository:
`https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv`

The dataset is widely attributed to the National Institute of Diabetes and Digestive and Kidney Diseases and is commonly distributed through UCI/Kaggle mirrors for educational and research use. Verify licensing requirements for production or commercial use.

## Cleaning And Modeling Notes

Zero values in `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, and `BMI` are treated as missing because zero is biologically implausible for those measurements. Missing values are median-imputed inside the fitted preprocessing pipeline, then numeric features are standardized.

The training workflow compares Logistic Regression, Random Forest, and Gradient Boosting with stratified train/test splitting and cross-validation. Recall is prioritized for model selection because false negatives are especially costly in diabetes screening.

## Project Structure

```text
diabetes-predictor-system/
  app.py
  requirements.txt
  README.md
  ARCHITECTURE.md
  data/
    raw/
    processed/
  models/
  reports/
    figures/
  src/
    data_loader.py
    preprocessing.py
    train.py
```

## Important Medical Disclaimer

This application is a demonstration screening aid. It is not a medical device and does not diagnose diabetes. Any health decisions should be made with a qualified clinician.
