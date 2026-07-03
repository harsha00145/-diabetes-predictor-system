from __future__ import annotations

from pathlib import Path

import pandas as pd
import requests


DATA_URL = (
    "https://raw.githubusercontent.com/plotly/datasets/master/"
    "diabetes.csv"
)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
RAW_DATA_PATH = RAW_DATA_DIR / "pima_diabetes.csv"

EXPECTED_COLUMNS = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
    "Outcome",
]


def download_dataset(force: bool = False) -> Path:
    """Download and cache the Pima Indians Diabetes dataset."""
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    if RAW_DATA_PATH.exists() and not force:
        return RAW_DATA_PATH

    response = requests.get(DATA_URL, timeout=30)
    response.raise_for_status()
    RAW_DATA_PATH.write_bytes(response.content)
    return RAW_DATA_PATH


def load_dataset(force_download: bool = False) -> pd.DataFrame:
    """Load the cached dataset, downloading it first when needed."""
    path = download_dataset(force=force_download)
    df = pd.read_csv(path)

    missing = sorted(set(EXPECTED_COLUMNS) - set(df.columns))
    if missing:
        raise ValueError(f"Dataset is missing expected columns: {missing}")

    return df[EXPECTED_COLUMNS].copy()


if __name__ == "__main__":
    dataset_path = download_dataset(force=False)
    print(f"Dataset cached at: {dataset_path}")
