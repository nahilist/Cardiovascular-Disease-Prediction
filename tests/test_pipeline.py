"""Unit tests for preprocessing, feature engineering, and healthcare prediction system."""

import unittest
from pathlib import Path

import pandas as pd

from src.predict_system import CardioRiskPredictor, PatientRecord
from src.preprocessing import clean_dataset, engineer_features


class TestCardioPipeline(unittest.TestCase):
    def test_clean_dataset_filters_anomalies(self) -> None:
        df = pd.DataFrame(
            [
                {"id": 1, "age": 20000, "gender": 1, "height": 165, "weight": 65.0, "ap_hi": 120, "ap_lo": 80, "cholesterol": 1, "gluc": 1, "smoke": 0, "alco": 0, "active": 1, "cardio": 0},
                {"id": 2, "age": 20000, "gender": 1, "height": 165, "weight": 65.0, "ap_hi": 120, "ap_lo": 80, "cholesterol": 1, "gluc": 1, "smoke": 0, "alco": 0, "active": 1, "cardio": 0},  # duplicate
                {"id": 3, "age": 20000, "gender": 1, "height": 165, "weight": 65.0, "ap_hi": 80, "ap_lo": 120, "cholesterol": 1, "gluc": 1, "smoke": 0, "alco": 0, "active": 1, "cardio": 1},  # invalid BP
                {"id": 4, "age": 20000, "gender": 1, "height": 55, "weight": 65.0, "ap_hi": 120, "ap_lo": 80, "cholesterol": 1, "gluc": 1, "smoke": 0, "alco": 0, "active": 1, "cardio": 0},   # invalid height
            ]
        )
        cleaned, report = clean_dataset(df)
        self.assertEqual(len(cleaned), 1)
        self.assertEqual(report.total_removed, 3)

    def test_engineer_features(self) -> None:
        df = pd.DataFrame(
            [
                {"age": 18262.5, "gender": 2, "height": 180, "weight": 81.0, "ap_hi": 130, "ap_lo": 85, "cholesterol": 1, "gluc": 1, "smoke": 0, "alco": 0, "active": 1}
            ]
        )
        out = engineer_features(df)
        self.assertAlmostEqual(float(out["age_years"].iloc[0]), 50.0, places=2)
        self.assertAlmostEqual(float(out["bmi"].iloc[0]), 25.0, places=2)
        self.assertEqual(int(out["pulse_pressure"].iloc[0]), 45)
        self.assertEqual(int(out["is_male"].iloc[0]), 1)

    def test_patient_validation_rejects_invalid_bp(self) -> None:
        bad = PatientRecord(
            age_years=50, gender=1, height_cm=165, weight_kg=65,
            ap_hi=80, ap_lo=120, cholesterol=1, gluc=1, smoke=0, alco=0, active=1,
        )
        with self.assertRaises(ValueError):
            bad.validate()

    def test_predictor_inference_with_saved_model(self) -> None:
        model_path = Path(__file__).resolve().parents[1] / "outputs" / "best_model.joblib"
        self.assertTrue(model_path.exists(), "outputs/best_model.joblib must exist")
        predictor = CardioRiskPredictor(model_path)
        res = predictor.predict(
            PatientRecord(
                age_years=60, gender=2, height_cm=175, weight_kg=90,
                ap_hi=155, ap_lo=95, cholesterol=3, gluc=2, smoke=1, alco=0, active=0,
            )
        )
        self.assertIn(res["predicted_class"], (0, 1))
        self.assertGreaterEqual(res["risk_probability"], 0.0)
        self.assertLessEqual(res["risk_probability"], 1.0)


if __name__ == "__main__":
    unittest.main()
