from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline

from src.data_loader import load_dataset
from src.preprocessing import build_preprocessor, split_features_target


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
MODEL_PATH = MODELS_DIR / "best_model.joblib"
METRICS_PATH = REPORTS_DIR / "model_metrics.json"


def make_dirs() -> None:
    for path in [MODELS_DIR, PROCESSED_DIR, FIGURES_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def generate_eda(df: pd.DataFrame) -> None:
    make_dirs()
    df.describe().to_csv(PROCESSED_DIR / "summary_statistics.csv")
    df["Outcome"].value_counts().rename_axis("Outcome").reset_index(
        name="count"
    ).to_csv(PROCESSED_DIR / "class_balance.csv", index=False)
    df.corr(numeric_only=True).to_csv(PROCESSED_DIR / "correlations.csv")

    plt.figure(figsize=(6, 4))
    sns.countplot(data=df, x="Outcome", hue="Outcome", palette="Set2", legend=False)
    plt.title("Diabetes Outcome Class Balance")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "class_balance.png", dpi=150)
    plt.close()

    plt.figure(figsize=(9, 7))
    sns.heatmap(df.corr(numeric_only=True), annot=True, fmt=".2f", cmap="vlag")
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "correlation_heatmap.png", dpi=150)
    plt.close()

    feature_columns = [column for column in df.columns if column != "Outcome"]
    axes = df[feature_columns].hist(figsize=(14, 10), bins=24)
    for row in axes:
        for axis in row:
            axis.set_xlabel("")
    plt.suptitle("Feature Distributions", y=1.01)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "feature_distributions.png", dpi=150)
    plt.close()


def build_models(feature_names: list[str]) -> dict[str, Pipeline]:
    return {
        "Logistic Regression": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(feature_names)),
                (
                    "model",
                    LogisticRegression(
                        solver="liblinear",
                        max_iter=2000,
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]
        ),
        "Random Forest": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(feature_names)),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=400,
                        min_samples_leaf=4,
                        class_weight="balanced",
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "Gradient Boosting": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(feature_names)),
                (
                    "model",
                    GradientBoostingClassifier(
                        learning_rate=0.04,
                        n_estimators=250,
                        max_depth=2,
                        random_state=42,
                    ),
                ),
            ]
        ),
    }


def evaluate_model(model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict[str, float]:
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]
    return {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1": f1_score(y_test, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_test, probabilities),
    }


def train_and_select() -> tuple[Pipeline, dict[str, dict[str, float]]]:
    make_dirs()
    df = load_dataset()
    generate_eda(df)

    split = split_features_target(df)
    X_train, X_test, y_train, y_test = train_test_split(
        split.X,
        split.y,
        test_size=0.2,
        stratify=split.y,
        random_state=42,
    )

    models = build_models(split.X.columns.tolist())
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }

    results: dict[str, dict[str, float]] = {}
    fitted_models: dict[str, Pipeline] = {}
    for name, model in models.items():
        cv_scores = cross_validate(model, X_train, y_train, cv=cv, scoring=scoring)
        model.fit(X_train, y_train)
        test_scores = evaluate_model(model, X_test, y_test)
        results[name] = {
            **{f"cv_{metric}": float(cv_scores[f'test_{metric}'].mean()) for metric in scoring},
            **{f"test_{metric}": float(value) for metric, value in test_scores.items()},
        }
        fitted_models[name] = model

    best_name = max(
        results,
        key=lambda name: (
            results[name]["test_recall"],
            results[name]["test_roc_auc"],
            results[name]["test_f1"],
        ),
    )
    best_model = fitted_models[best_name]

    artifact = {
        "model": best_model,
        "model_name": best_name,
        "feature_names": split.X.columns.tolist(),
        "raw_feature_names": [
            "Pregnancies",
            "Glucose",
            "BloodPressure",
            "SkinThickness",
            "Insulin",
            "BMI",
            "DiabetesPedigreeFunction",
            "Age",
        ],
        "training_data": split.X,
        "target": split.y,
    }
    joblib.dump(artifact, MODEL_PATH)

    metrics_payload = {
        "selection_note": (
            "Model selection prioritizes test recall first, then ROC-AUC and F1, "
            "because false negatives are riskier in diabetes screening."
        ),
        "best_model": best_name,
        "models": results,
    }
    METRICS_PATH.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    return best_model, results


if __name__ == "__main__":
    _, model_results = train_and_select()
    print(json.dumps(model_results, indent=2))
