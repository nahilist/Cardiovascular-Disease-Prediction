"""Streamlit dashboard for Cardiovascular Disease Classification & Prediction System."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.predict_system import CardioRiskPredictor, PatientRecord

PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUT_DIR / "figures"

st.set_page_config(
    page_title="Cardiovascular Disease ML System",
    page_icon="🫀",
    layout="wide",
)


@st.cache_data
def load_summary_data() -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    with open(OUTPUT_DIR / "run_metadata.json", "r", encoding="utf-8") as f:
        metadata = json.load(f)
    cv_df = pd.read_csv(OUTPUT_DIR / "cv_summary.csv")
    metrics_df = pd.read_csv(OUTPUT_DIR / "metrics_summary.csv")
    importance_df = pd.read_csv(OUTPUT_DIR / "feature_importance.csv")
    return metadata, cv_df, metrics_df, importance_df


@st.cache_resource
def load_predictor() -> CardioRiskPredictor:
    return CardioRiskPredictor(OUTPUT_DIR / "best_model.joblib")


def main() -> None:
    st.title("🫀 Cardiovascular Disease Classification & Prediction System")
    st.caption(
        "Comparative evaluation of Decision Tree, Naive Bayes, K-Nearest Neighbor, and Artificial Neural Network "
        "on patient clinical records."
    )

    required_files = [
        OUTPUT_DIR / "run_metadata.json",
        OUTPUT_DIR / "cv_summary.csv",
        OUTPUT_DIR / "metrics_summary.csv",
        OUTPUT_DIR / "feature_importance.csv",
        OUTPUT_DIR / "best_model.joblib",
    ]
    if not all(p.exists() for p in required_files):
        st.error("Model artifacts not found. Run `uv run python main.py` first to train and generate outputs.")
        st.stop()

    metadata, cv_df, metrics_df, importance_df = load_summary_data()
    cleaning = metadata["cleaning_report"]
    best_model = metadata["best_model"]

    # Top KPI strip
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Raw Records", f"{cleaning['raw_rows']:,}")
    k2.metric("Cleaned Records", f"{cleaning['final_rows']:,}", delta=f"-{cleaning['total_removed']:,} outliers/dups")
    k3.metric("Train / Test Split", f"{metadata['train_samples']:,} / {metadata['test_samples']:,}")
    k4.metric("Best Model (F1)", best_model)
    best_row = metrics_df.loc[metrics_df["Model"] == best_model].iloc[0]
    k5.metric("Best Test ROC-AUC", f"{best_row['ROC_AUC']:.4f}")

    tab_eda, tab_models, tab_feat, tab_predict = st.tabs(
        [
            "📊 Overview & EDA",
            "⚖️ Model Comparison",
            "🔍 Feature Importance",
            "🩺 Live Risk Predictor",
        ]
    )

    with tab_eda:
        st.subheader("Data Cleaning Summary")
        clean_table = pd.DataFrame(
            [
                {"Stage": "Raw Dataset (cardio_train.csv)", "Records": cleaning["raw_rows"]},
                {"Stage": "After Deduplication (id dropped)", "Records": cleaning["after_dedup_rows"]},
                {"Stage": "After Blood Pressure Filter (60<=ap_hi<=250, 40<=ap_lo<=200, ap_hi>ap_lo)", "Records": cleaning["after_bp_filter_rows"]},
                {"Stage": "After Height/Weight Filter (120-220 cm, 30-200 kg)", "Records": cleaning["after_anthro_filter_rows"]},
            ]
        )
        st.dataframe(clean_table, width="stretch", hide_index=True)

        eda_img = FIGURES_DIR / "01_eda_distributions.png"
        if eda_img.exists():
            st.subheader("Exploratory Data Analysis")
            st.image(str(eda_img), width="stretch")

    with tab_models:
        st.subheader("5-Fold Stratified Cross-Validation (Training Set)")
        st.dataframe(
            cv_df.style.format(
                {
                    "CV_Accuracy_Mean": "{:.4f}",
                    "CV_Accuracy_Std": "{:.4f}",
                    "CV_Precision_Mean": "{:.4f}",
                    "CV_Recall_Mean": "{:.4f}",
                    "CV_F1_Mean": "{:.4f}",
                    "CV_ROC_AUC_Mean": "{:.4f}",
                    "Fit_Time_Sec": "{:.3f}",
                }
            ),
            width="stretch",
            hide_index=True,
        )

        st.subheader("Hold-Out Test Set Performance")
        st.dataframe(
            metrics_df.style.format(
                {
                    "Accuracy": "{:.4f}",
                    "Precision": "{:.4f}",
                    "Recall": "{:.4f}",
                    "F1_Score": "{:.4f}",
                    "ROC_AUC": "{:.4f}",
                }
            ),
            width="stretch",
            hide_index=True,
        )

        c1, c2 = st.columns(2)
        comp_img = FIGURES_DIR / "02_model_comparison.png"
        roc_img = FIGURES_DIR / "04_roc_curves.png"
        if comp_img.exists():
            c1.image(str(comp_img), caption="Test Set Metric Comparison", width="stretch")
        if roc_img.exists():
            c2.image(str(roc_img), caption="ROC Curves Comparison", width="stretch")

        cm_img = FIGURES_DIR / "03_confusion_matrices.png"
        if cm_img.exists():
            st.subheader("Confusion Matrices")
            st.image(str(cm_img), width="stretch")

        st.subheader("Algorithm Strengths, Weaknesses & Limitations")
        comparison_notes = pd.DataFrame(
            [
                {
                    "Model": "Artificial Neural Network (MLP)",
                    "Strengths": "Captures non-linear interactions; highest Accuracy, Recall, F1-Score, and ROC-AUC.",
                    "Weaknesses / Limitations": "Longer training time; lower intrinsic interpretability; requires feature scaling.",
                },
                {
                    "Model": "Decision Tree",
                    "Strengths": "Fast training; interpretable threshold rules; invariant to monotonic feature scaling.",
                    "Weaknesses / Limitations": "Axis-aligned splits over-rely on ap_hi and miss smooth linear combinations.",
                },
                {
                    "Model": "K-Nearest Neighbor",
                    "Strengths": "Non-parametric; adapts to local patient neighborhoods without distributional assumptions.",
                    "Weaknesses / Limitations": "Slower inference on large datasets; sensitive to irrelevant dimensions and scaling.",
                },
                {
                    "Model": "Naive Bayes (GaussianNB)",
                    "Strengths": "Fastest baseline; highest Precision and low variance across folds.",
                    "Weaknesses / Limitations": "Conditional independence assumption is violated by correlated BP metrics, lowering Recall.",
                },
            ]
        )
        st.dataframe(comparison_notes, width="stretch", hide_index=True)

    with tab_feat:
        st.subheader(f"Feature Importance ({best_model} Permutation vs. Decision Tree Gini)")
        st.dataframe(
            importance_df.style.format(
                {
                    "Best_Model_Perm_Importance": "{:.4f}",
                    "Best_Model_Perm_Std": "{:.4f}",
                    "Decision_Tree_Gini_Importance": "{:.4f}",
                }
            ),
            width="stretch",
            hide_index=True,
        )
        feat_img = FIGURES_DIR / "05_feature_importance.png"
        if feat_img.exists():
            st.image(str(feat_img), width="stretch")

    with tab_predict:
        st.subheader("Conceptual Intelligent Healthcare Prediction System")
        st.write(
            f"Enter patient clinical parameters below to estimate cardiovascular disease risk using the **{best_model}** pipeline."
        )

        with st.form("patient_form"):
            col1, col2, col3 = st.columns(3)
            with col1:
                age_years = st.number_input("Age (years)", min_value=18, max_value=110, value=54)
                gender_label = st.selectbox("Gender", options=["Female (1)", "Male (2)"])
                height_cm = st.number_input("Height (cm)", min_value=120, max_value=220, value=168)
                weight_kg = st.number_input("Weight (kg)", min_value=30.0, max_value=200.0, value=76.0, step=0.5)
            with col2:
                ap_hi = st.number_input("Systolic BP (ap_hi, mmHg)", min_value=60, max_value=250, value=135)
                ap_lo = st.number_input("Diastolic BP (ap_lo, mmHg)", min_value=40, max_value=200, value=85)
                chol_label = st.selectbox(
                    "Cholesterol Level",
                    options=["1 - Normal", "2 - Above Normal", "3 - Well Above Normal"],
                    index=1,
                )
                gluc_label = st.selectbox(
                    "Glucose Level",
                    options=["1 - Normal", "2 - Above Normal", "3 - Well Above Normal"],
                    index=0,
                )
            with col3:
                smoke = st.checkbox("Active Smoker", value=False)
                alco = st.checkbox("Alcohol Intake", value=False)
                active = st.checkbox("Physically Active", value=True)

            submitted = st.form_submit_button("Assess Cardiovascular Risk", type="primary")

        if submitted:
            gender = 1 if gender_label.startswith("Female") else 2
            cholesterol = int(chol_label.split(" - ")[0])
            gluc = int(gluc_label.split(" - ")[0])

            try:
                record = PatientRecord(
                    age_years=float(age_years),
                    gender=gender,
                    height_cm=float(height_cm),
                    weight_kg=float(weight_kg),
                    ap_hi=int(ap_hi),
                    ap_lo=int(ap_lo),
                    cholesterol=cholesterol,
                    gluc=gluc,
                    smoke=int(smoke),
                    alco=int(alco),
                    active=int(active),
                )
                predictor = load_predictor()
                result = predictor.predict(record)

                r1, r2, r3, r4 = st.columns(4)
                r1.metric("Prediction", result["predicted_label"])
                r2.metric("Risk Probability", f"{result['risk_probability'] * 100:.1f}%")
                r3.metric("Risk Tier", result["risk_tier"])
                r4.metric("BMI / Pulse Pressure", f"{result['bmi']} / {result['pulse_pressure']} mmHg")

                st.progress(min(max(result["risk_probability"], 0.0), 1.0))

                if result["risk_tier"] == "HIGH RISK":
                    st.error(f"**Recommendation:** {result['recommendation']}")
                elif result["risk_tier"] == "MODERATE RISK":
                    st.warning(f"**Recommendation:** {result['recommendation']}")
                else:
                    st.success(f"**Recommendation:** {result['recommendation']}")

                st.markdown("**Identified Clinical Risk Factors:**")
                for factor in result["identified_risk_factors"]:
                    st.markdown(f"- {factor}")
            except ValueError as exc:
                st.error(f"Invalid clinical input: {exc}")


if __name__ == "__main__":
    main()
