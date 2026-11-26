"""End-to-end cardiovascular disease classification and comparative evaluation pipeline."""

from __future__ import annotations

from pathlib import Path

from sklearn.model_selection import train_test_split

from src.evaluation import (
    compute_feature_importance,
    evaluate_on_test,
    generate_eda_plots,
    generate_evaluation_plots,
    run_cross_validation,
    save_artifacts,
)
from src.models import get_model_pipelines
from src.predict_system import CardioRiskPredictor, PatientRecord
from src.preprocessing import clean_dataset, load_dataset, prepare_features_and_target


def main() -> None:
    project_root = Path(__file__).resolve().parent
    data_path = project_root / "Datasets" / "cardio_train.csv"
    output_dir = project_root / "outputs"
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    print("1. Loading and cleaning dataset...")
    raw_df = load_dataset(data_path)
    cleaned_df, cleaning_report = clean_dataset(raw_df)
    print(f"   Cleaning report: {cleaning_report.to_dict()}")

    print("2. Generating EDA plots...")
    generate_eda_plots(cleaned_df, figures_dir)

    print("3. Preparing features and stratified 80/20 train-test split...")
    X, y = prepare_features_and_target(cleaned_df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )
    print(f"   Train size: {len(X_train):,} | Test size: {len(X_test):,}")

    pipelines = get_model_pipelines(random_state=42)

    print("4. Running 5-fold Stratified Cross-Validation on training set...")
    cv_df = run_cross_validation(pipelines, X_train, y_train, n_splits=5, random_state=42)
    print("\n--- 5-Fold Cross-Validation Results ---")
    print(cv_df.to_string(index=False))

    print("\n5. Training on full training set and evaluating on hold-out test set...")
    metrics_df, fitted_models, details = evaluate_on_test(
        pipelines, X_train, y_train, X_test, y_test
    )
    print("\n--- Hold-Out Test Set Results ---")
    print(metrics_df.to_string(index=False))

    best_model_name = str(metrics_df.iloc[0]["Model"])
    print(f"\n6. Best-performing model (by F1-Score): {best_model_name}")

    print("7. Computing feature importance...")
    importance_df = compute_feature_importance(
        fitted_models, X_test, y_test, best_model_name=best_model_name
    )
    print("\n--- Feature Importance ---")
    print(importance_df.to_string(index=False))

    print("\n8. Generating evaluation plots and saving artifacts...")
    generate_evaluation_plots(metrics_df, details, importance_df, best_model_name, figures_dir)
    metadata = {
        "cleaning_report": cleaning_report.to_dict(),
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "target_positive_rate_cleaned": round(float(y.mean()), 4),
        "best_model": best_model_name,
    }
    save_artifacts(
        output_dir=output_dir,
        cv_df=cv_df,
        metrics_df=metrics_df,
        importance_df=importance_df,
        best_model=fitted_models[best_model_name],
        metadata=metadata,
    )

    print("\n9. Demonstrating Conceptual Intelligent Healthcare Prediction System...")
    predictor = CardioRiskPredictor(output_dir / "best_model.joblib")
    sample_patients = [
        (
            "Low-Risk Patient (38y, normal BP, active, normal cholesterol)",
            PatientRecord(
                age_years=38, gender=1, height_cm=165, weight_kg=60,
                ap_hi=112, ap_lo=74, cholesterol=1, gluc=1,
                smoke=0, alco=0, active=1,
            ),
        ),
        (
            "High-Risk Patient (62y, hypertensive 160/95, high cholesterol, smoker, inactive)",
            PatientRecord(
                age_years=62, gender=2, height_cm=172, weight_kg=95,
                ap_hi=160, ap_lo=95, cholesterol=3, gluc=2,
                smoke=1, alco=0, active=0,
            ),
        ),
    ]
    for label, record in sample_patients:
        result = predictor.predict(record)
        print(f"\n   [{label}]")
        for k, v in result.items():
            print(f"     {k}: {v}")


if __name__ == "__main__":
    main()
