from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


FEATURE_COLUMNS = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]
TARGET_COLUMN = "Outcome"
ZERO_AS_MISSING_COLUMNS = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
]


@dataclass(frozen=True)
class DatasetSplit:
    X: pd.DataFrame
    y: pd.Series


def clean_impossible_zeros(df: pd.DataFrame) -> pd.DataFrame:
    """Replace biologically impossible zero measurements with NaN."""
    cleaned = df.copy()
    for column in ZERO_AS_MISSING_COLUMNS:
        cleaned[column] = cleaned[column].replace(0, np.nan)
    return cleaned


def add_feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """Add lightweight clinical context features without leaking target values."""
    engineered = df.copy()
    engineered["BMI_Age_Interaction"] = engineered["BMI"] * engineered["Age"]
    engineered["Glucose_BMI_Interaction"] = engineered["Glucose"] * engineered["BMI"]
    engineered["Age_Group"] = pd.cut(
        engineered["Age"],
        bins=[20, 30, 40, 50, 60, 90],
        labels=[0, 1, 2, 3, 4],
        include_lowest=True,
    ).astype(float)
    engineered["BMI_Category"] = pd.cut(
        engineered["BMI"],
        bins=[0, 18.5, 25, 30, 100],
        labels=[0, 1, 2, 3],
        include_lowest=True,
    ).astype(float)
    return engineered


def split_features_target(df: pd.DataFrame) -> DatasetSplit:
    cleaned = clean_impossible_zeros(df)
    engineered = add_feature_engineering(cleaned)
    X = engineered.drop(columns=[TARGET_COLUMN])
    y = engineered[TARGET_COLUMN].astype(int)
    return DatasetSplit(X=X, y=y)


def build_preprocessor(feature_names: list[str]) -> ColumnTransformer:
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    return ColumnTransformer(
        transformers=[("numeric", numeric_pipeline, feature_names)],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def prepare_single_input(raw_input: dict[str, float]) -> pd.DataFrame:
    row = pd.DataFrame([raw_input], columns=FEATURE_COLUMNS)
    cleaned = clean_impossible_zeros(row)
    return add_feature_engineering(cleaned)
