"""Streamlit dashboard for heart disease prediction."""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st


MODEL_PATH = Path("models/heart_disease_best_model.joblib")

# UCI Heart Disease: display label -> integer code (what the model expects).
CP_OPTIONS: dict[str, int] = {
    "Typical angina": 0,
    "Atypical angina": 1,
    "Non-anginal pain": 2,
    "Asymptomatic": 3,
}
FBS_OPTIONS: dict[str, int] = {
    "No — fasting blood sugar is 120 mg/dl or below": 0,
    "Yes — fasting blood sugar is above 120 mg/dl": 1,
}
RESTECG_OPTIONS: dict[str, int] = {
    "Normal": 0,
    "ST-T wave abnormality": 1,
    "Probable left ventricular hypertrophy": 2,
}
EXANG_OPTIONS: dict[str, int] = {
    "No": 0,
    "Yes": 1,
}
SLOPE_OPTIONS: dict[str, int] = {
    "Upsloping": 0,
    "Flat": 1,
    "Downsloping": 2,
}
CA_OPTIONS: dict[str, int] = {
    "None (0 major vessels)": 0,
    "One vessel": 1,
    "Two vessels": 2,
    "Three vessels": 3,
    "Four vessels": 4,
}
THAL_OPTIONS: dict[str, int] = {
    "Normal": 1,
    "Fixed defect": 2,
    "Reversible defect": 3,
}


def _select_mapped(sidebar_label: str, options: dict[str, int], help_text: str) -> int:
    """Show readable labels in the sidebar; return the dataset integer code."""
    choice = st.sidebar.selectbox(sidebar_label, list(options.keys()), help=help_text)
    return options[choice]


def human_readable_summary(row: pd.Series) -> pd.DataFrame:
    """One row of model features -> table of plain-language descriptions."""
    r = row
    sex_txt = "Female" if int(r["sex"]) == 0 else "Male"
    cp_txt = next(k for k, v in CP_OPTIONS.items() if v == int(r["cp"]))
    restecg_txt = next(k for k, v in RESTECG_OPTIONS.items() if v == int(r["restecg"]))
    exang_txt = next(k for k, v in EXANG_OPTIONS.items() if v == int(r["exang"]))
    slope_txt = next(k for k, v in SLOPE_OPTIONS.items() if v == int(r["slope"]))
    ca_txt = next(k for k, v in CA_OPTIONS.items() if v == int(r["ca"]))
    thal_txt = next(k for k, v in THAL_OPTIONS.items() if v == int(r["thal"]))

    rows = [
        ("Age", f"{int(r['age'])} years"),
        ("Sex", sex_txt),
        ("Chest pain type", cp_txt),
        ("Resting blood pressure", f"{int(r['trestbps'])} mm Hg"),
        ("Serum cholesterol", f"{int(r['chol'])} mg/dl"),
        ("Fasting blood sugar > 120 mg/dl", "No" if int(r["fbs"]) == 0 else "Yes"),
        ("Resting ECG", restecg_txt),
        ("Max heart rate achieved", f"{int(r['thalach'])} bpm"),
        ("Exercise-induced angina", exang_txt),
        ("Oldpeak (ST depression)", f"{float(r['oldpeak']):.1f}"),
        ("ST segment slope", slope_txt),
        ("Major vessels (fluoroscopy)", ca_txt),
        ("Thalassemia (thal)", thal_txt),
    ]
    return pd.DataFrame(rows, columns=["Feature", "Your value"])


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Model file not found. Run `python -m src.train` first to generate model artifacts."
        )
    return joblib.load(MODEL_PATH)


def build_input_frame() -> pd.DataFrame:
    st.sidebar.header("Patient inputs")
    st.sidebar.caption("Choose plain-language options; values are converted to the dataset codes for the model.")

    age = st.sidebar.slider("Age (years)", 20, 90, 54)
    sex_label = st.sidebar.selectbox(
        "Sex",
        ["Female", "Male"],
        help="In the data: Female = 0, Male = 1.",
    )
    sex = 0 if sex_label == "Female" else 1

    cp = _select_mapped(
        "Chest pain type",
        CP_OPTIONS,
        "How chest discomfort is classified in the UCI heart disease study.",
    )
    trestbps = st.sidebar.slider("Resting blood pressure (mm Hg)", 80, 220, 130)
    chol = st.sidebar.slider("Serum cholesterol (mg/dl)", 100, 600, 245)
    fbs = _select_mapped(
        "Fasting blood sugar over 120 mg/dl?",
        FBS_OPTIONS,
        "Whether fasting blood sugar exceeds 120 mg/dl.",
    )
    restecg = _select_mapped(
        "Resting electrocardiogram (ECG)",
        RESTECG_OPTIONS,
        "Resting ECG pattern.",
    )
    thalach = st.sidebar.slider("Maximum heart rate achieved (bpm)", 60, 220, 150)
    exang = _select_mapped(
        "Exercise-induced angina?",
        EXANG_OPTIONS,
        "Chest pain brought on by exercise.",
    )
    oldpeak = st.sidebar.slider(
        "Oldpeak — ST depression from exercise (relative to rest)",
        0.0,
        7.0,
        1.0,
        0.1,
    )
    slope = _select_mapped(
        "Slope of peak exercise ST segment",
        SLOPE_OPTIONS,
        "Shape of the ST segment on the stress test.",
    )
    ca = _select_mapped(
        "Major vessels colored by fluoroscopy",
        CA_OPTIONS,
        "Number of major vessels showing narrowing (0–4).",
    )
    thal = _select_mapped(
        "Thalassemia blood disorder (thal)",
        THAL_OPTIONS,
        "Blood flow status as recorded in the study.",
    )

    return pd.DataFrame(
        [
            {
                "age": age,
                "sex": sex,
                "cp": cp,
                "trestbps": trestbps,
                "chol": chol,
                "fbs": fbs,
                "restecg": restecg,
                "thalach": thalach,
                "exang": exang,
                "oldpeak": oldpeak,
                "slope": slope,
                "ca": ca,
                "thal": thal,
            }
        ]
    )


def app() -> None:
    st.set_page_config(
        page_title="Heart Disease Prediction Dashboard",
        page_icon="❤️",
        layout="wide",
    )

    st.markdown(
        """
        <style>
        .main-title {
            font-size: 2.2rem;
            font-weight: 700;
            color: #e11d48;
            margin-bottom: 0.25rem;
        }
        .subtitle {
            color: #475569;
            margin-bottom: 1rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="main-title">Heart Disease Prediction System</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="subtitle">Interactive ML dashboard powered by a tuned classification model.</div>',
        unsafe_allow_html=True,
    )

    model = load_model()
    input_df = build_input_frame()
    summary_df = human_readable_summary(input_df.iloc[0])

    col1, col2 = st.columns([1.1, 1])
    with col1:
        st.subheader("Patient summary (easy to read)")
        st.dataframe(summary_df, use_container_width=True, hide_index=True)
        with st.expander("Technical values (codes sent to the model)"):
            st.dataframe(input_df, use_container_width=True)

        if st.button("Predict heart disease risk", type="primary", use_container_width=True):
            prediction = model.predict(input_df)[0]
            probability = float(model.predict_proba(input_df)[0][1])

            if prediction == 1:
                st.error(f"High risk detected. Predicted probability: {probability:.2%}")
            else:
                st.success(f"Low risk detected. Predicted probability: {probability:.2%}")

            prob_df = pd.DataFrame(
                {
                    "Class": ["No Disease", "Disease"],
                    "Probability": [1 - probability, probability],
                }
            )
            fig = px.bar(
                prob_df,
                x="Class",
                y="Probability",
                text=prob_df["Probability"].map(lambda x: f"{x:.1%}"),
                color="Class",
                color_discrete_map={"No Disease": "#16a34a", "Disease": "#dc2626"},
                title="Prediction probabilities",
            )
            fig.update_layout(yaxis_range=[0, 1], template="plotly_white")
            st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Continuous measures (same units as the study)")
        numeric_for_plot = pd.DataFrame(
            {
                "Measure": [
                    "Age (years)",
                    "Resting BP (mm Hg)",
                    "Cholesterol (mg/dl)",
                    "Max heart rate (bpm)",
                    "Oldpeak (ST depression)",
                ],
                "Value": [
                    float(input_df.iloc[0]["age"]),
                    float(input_df.iloc[0]["trestbps"]),
                    float(input_df.iloc[0]["chol"]),
                    float(input_df.iloc[0]["thalach"]),
                    float(input_df.iloc[0]["oldpeak"]),
                ],
            }
        )
        fig_features = px.bar(
            numeric_for_plot,
            x="Measure",
            y="Value",
            text="Value",
            title="Numeric inputs you entered",
            color="Measure",
        )
        fig_features.update_layout(template="plotly_white", showlegend=False, xaxis_tickangle=-25)
        fig_features.update_traces(texttemplate="%{text:.1f}", textposition="outside")
        st.plotly_chart(fig_features, use_container_width=True)

        st.info(
            "Use the sidebar for all choices. Categories (chest pain, ECG, etc.) appear as full sentences "
            "there and in the summary table on the left."
        )


if __name__ == "__main__":
    app()
