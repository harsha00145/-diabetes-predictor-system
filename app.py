from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shap
import streamlit as st

from src.preprocessing import FEATURE_COLUMNS, prepare_single_input


PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "models" / "best_model.joblib"


@st.cache_resource
def load_artifact() -> dict:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Model artifact not found. Run `python -m src.train` before starting the app."
        )
    return joblib.load(MODEL_PATH)


def risk_band(probability: float) -> tuple[str, str]:
    if probability >= 0.7:
        return "High risk", "#c2410c"
    if probability >= 0.4:
        return "Moderate risk", "#b45309"
    return "Lower risk", "#15803d"


def model_contributions(artifact: dict, user_row: pd.DataFrame) -> pd.DataFrame:
    pipeline = artifact["model"]
    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]
    feature_names = artifact["feature_names"]
    transformed_input = preprocessor.transform(user_row[feature_names])

    if hasattr(model, "feature_importances_"):
        values = model.feature_importances_ * np.ravel(transformed_input)
    elif hasattr(model, "coef_"):
        values = model.coef_[0] * np.ravel(transformed_input)
    else:
        background = preprocessor.transform(artifact["training_data"][feature_names].sample(100, random_state=42))
        explainer = shap.Explainer(model.predict_proba, background)
        values = explainer(transformed_input).values[0, :, 1]

    contributions = pd.DataFrame(
        {
            "feature": feature_names,
            "contribution": values,
        }
    )
    contributions["absolute"] = contributions["contribution"].abs()
    return contributions.sort_values("absolute", ascending=False).head(8)


def comparison_chart(training_data: pd.DataFrame, user_row: pd.DataFrame, feature: str) -> go.Figure:
    figure = go.Figure()
    figure.add_trace(
        go.Histogram(
            x=training_data[feature],
            nbinsx=30,
            marker_color="#0f766e",
            opacity=0.65,
            name="Dataset",
        )
    )
    figure.add_vline(
        x=float(user_row.iloc[0][feature]),
        line_width=3,
        line_color="#dc2626",
        annotation_text="Your value",
        annotation_position="top right",
    )
    figure.update_layout(
        height=320,
        margin=dict(l=20, r=20, t=30, b=20),
        xaxis_title=feature,
        yaxis_title="Count",
        bargap=0.04,
        showlegend=False,
    )
    return figure


def main() -> None:
    st.set_page_config(page_title="Diabetes Risk Predictor", layout="wide")
    st.title("Diabetes Risk Predictor")
    st.caption("Screening support tool trained on the Pima Indians Diabetes dataset.")

    artifact = load_artifact()
    pipeline = artifact["model"]
    training_data = artifact["training_data"]

    with st.sidebar:
        st.header("Patient Metrics")
        with st.form("risk_form"):
            pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, value=1, step=1)
            glucose = st.number_input("Glucose", min_value=0.0, max_value=300.0, value=120.0, step=1.0)
            blood_pressure = st.number_input("Blood pressure", min_value=0.0, max_value=180.0, value=72.0, step=1.0)
            skin_thickness = st.number_input("Skin thickness", min_value=0.0, max_value=100.0, value=20.0, step=1.0)
            insulin = st.number_input("Insulin", min_value=0.0, max_value=900.0, value=80.0, step=1.0)
            bmi = st.number_input("BMI", min_value=0.0, max_value=70.0, value=32.0, step=0.1)
            pedigree = st.number_input(
                "Diabetes pedigree function",
                min_value=0.0,
                max_value=3.0,
                value=0.47,
                step=0.01,
            )
            age = st.number_input("Age", min_value=18, max_value=100, value=35, step=1)
            submitted = st.form_submit_button("Evaluate Risk", type="primary")

    raw_input = {
        "Pregnancies": float(pregnancies),
        "Glucose": float(glucose),
        "BloodPressure": float(blood_pressure),
        "SkinThickness": float(skin_thickness),
        "Insulin": float(insulin),
        "BMI": float(bmi),
        "DiabetesPedigreeFunction": float(pedigree),
        "Age": float(age),
    }
    user_row = prepare_single_input(raw_input)
    probability = float(pipeline.predict_proba(user_row[artifact["feature_names"]])[:, 1][0])
    prediction = int(probability >= 0.5)
    band, color = risk_band(probability)

    left, right = st.columns([0.9, 1.1])
    with left:
        st.subheader("Risk Evaluation")
        st.markdown(
            f"""
            <div style="border-left: 6px solid {color}; padding: 1rem 1.25rem; background: #f8fafc;">
                <div style="font-size: 1.8rem; font-weight: 700; color: {color};">{band}</div>
                <div style="font-size: 1.1rem; margin-top: .35rem;">Estimated diabetes probability: <b>{probability:.1%}</b></div>
                <div style="font-size: .95rem; margin-top: .35rem;">Classifier output: {"positive" if prediction else "negative"} screening result</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.progress(probability)
        st.info(
            "This is a machine-learning screening aid, not a diagnosis. Clinical follow-up is required for medical decisions."
        )

    with right:
        st.subheader("Key Risk Drivers")
        contributions = model_contributions(artifact, user_row)
        colors = ["#dc2626" if value > 0 else "#2563eb" for value in contributions["contribution"]]
        fig = go.Figure(
            go.Bar(
                x=contributions["contribution"],
                y=contributions["feature"],
                orientation="h",
                marker_color=colors,
            )
        )
        fig.update_layout(height=360, yaxis=dict(autorange="reversed"), margin=dict(l=20, r=20, t=10, b=20))
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Compare Inputs With Dataset")
    selected_feature = st.selectbox(
        "Feature",
        FEATURE_COLUMNS,
        index=FEATURE_COLUMNS.index("Glucose"),
        label_visibility="collapsed",
    )
    st.plotly_chart(comparison_chart(training_data, user_row, selected_feature), use_container_width=True)

    with st.expander("Model details"):
        st.write(f"Selected model: **{artifact['model_name']}**")
        st.write("Selection prioritized recall, then ROC-AUC and F1.")


if __name__ == "__main__":
    main()
