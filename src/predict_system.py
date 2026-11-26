"""Conceptual Intelligent Healthcare Prediction System using the best-performing model."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.preprocessing import FEATURE_COLUMNS, engineer_features


@dataclass
class PatientRecord:
    """Clinical input record for a single patient assessment."""

    age_years: float
    gender: int  # 1 = Female, 2 = Male
    height_cm: float
    weight_kg: float
    ap_hi: int  # Systolic blood pressure (mmHg)
    ap_lo: int  # Diastolic blood pressure (mmHg)
    cholesterol: int  # 1 = Normal, 2 = Above Normal, 3 = Well Above Normal
    gluc: int  # 1 = Normal, 2 = Above Normal, 3 = Well Above Normal
    smoke: int  # 0 = No, 1 = Yes
    alco: int  # 0 = No, 1 = Yes
    active: int  # 0 = No, 1 = Yes

    def validate(self) -> None:
        """Validate clinical input bounds."""
        if not (18 <= self.age_years <= 110):
            raise ValueError(f"age_years={self.age_years} out of valid range [18, 110].")
        if self.gender not in (1, 2):
            raise ValueError("gender must be 1 (Female) or 2 (Male).")
        if not (120 <= self.height_cm <= 220):
            raise ValueError(f"height_cm={self.height_cm} out of valid range [120, 220].")
        if not (30 <= self.weight_kg <= 200):
            raise ValueError(f"weight_kg={self.weight_kg} out of valid range [30, 200].")
        if not (60 <= self.ap_hi <= 250) or not (40 <= self.ap_lo <= 200):
            raise ValueError("Blood pressure values out of physiological range.")
        if self.ap_hi <= self.ap_lo:
            raise ValueError("Systolic BP (ap_hi) must be greater than Diastolic BP (ap_lo).")
        if self.cholesterol not in (1, 2, 3) or self.gluc not in (1, 2, 3):
            raise ValueError("cholesterol and gluc must be 1, 2, or 3.")
        for flag_name, val in [("smoke", self.smoke), ("alco", self.alco), ("active", self.active)]:
            if val not in (0, 1):
                raise ValueError(f"{flag_name} must be 0 or 1.")

    def to_feature_frame(self) -> pd.DataFrame:
        """Convert PatientRecord into an engineered feature DataFrame."""
        self.validate()
        raw = pd.DataFrame(
            [
                {
                    "age": self.age_years * 365.25,
                    "age_years": self.age_years,
                    "gender": self.gender,
                    "height": self.height_cm,
                    "weight": self.weight_kg,
                    "ap_hi": self.ap_hi,
                    "ap_lo": self.ap_lo,
                    "cholesterol": self.cholesterol,
                    "gluc": self.gluc,
                    "smoke": self.smoke,
                    "alco": self.alco,
                    "active": self.active,
                }
            ]
        )
        return engineer_features(raw)[FEATURE_COLUMNS]


class CardioRiskPredictor:
    """Inference wrapper for cardiovascular risk stratification and clinical factor explanation."""

    def __init__(self, model_path: str | Path) -> None:
        self.model = joblib.load(model_path)

    @staticmethod
    def _risk_tier(probability: float) -> tuple[str, str]:
        if probability < 0.35:
            return "LOW RISK", "Continue routine preventive care and annual checkups."
        if probability < 0.65:
            return "MODERATE RISK", "Recommend lifestyle modification and physician follow-up."
        return "HIGH RISK", "Prioritize clinical cardiovascular evaluation and diagnostic workup."

    @staticmethod
    def _identify_risk_factors(patient: PatientRecord, bmi: float) -> list[str]:
        factors = []
        if patient.ap_hi >= 140 or patient.ap_lo >= 90:
            factors.append(f"Hypertension ({patient.ap_hi}/{patient.ap_lo} mmHg)")
        elif patient.ap_hi >= 130 or patient.ap_lo >= 80:
            factors.append(f"Elevated Blood Pressure ({patient.ap_hi}/{patient.ap_lo} mmHg)")
        if patient.cholesterol >= 2:
            factors.append("Elevated Cholesterol" if patient.cholesterol == 2 else "Well Above Normal Cholesterol")
        if patient.gluc >= 2:
            factors.append("Elevated Glucose" if patient.gluc == 2 else "Well Above Normal Glucose")
        if bmi >= 30.0:
            factors.append(f"Obesity (BMI {bmi:.1f})")
        elif bmi >= 25.0:
            factors.append(f"Overweight (BMI {bmi:.1f})")
        if patient.age_years >= 55:
            factors.append(f"Age Risk Factor ({patient.age_years:.0f} yrs)")
        if patient.smoke == 1:
            factors.append("Active Smoker")
        if patient.active == 0:
            factors.append("Physical Inactivity")
        return factors or ["No major modifiable risk flags triggered"]

    def predict(self, patient: PatientRecord) -> dict[str, Any]:
        """Predict cardiovascular disease probability, risk tier, and clinical risk flags."""
        features = patient.to_feature_frame()
        prob = float(self.model.predict_proba(features)[0, 1])
        pred = int(prob >= 0.5)
        tier, recommendation = self._risk_tier(prob)
        bmi = float(features["bmi"].iloc[0])
        return {
            "predicted_class": pred,
            "predicted_label": "Cardiovascular Disease" if pred == 1 else "No Cardiovascular Disease",
            "risk_probability": round(prob, 4),
            "risk_tier": tier,
            "bmi": round(bmi, 2),
            "pulse_pressure": int(features["pulse_pressure"].iloc[0]),
            "identified_risk_factors": self._identify_risk_factors(patient, bmi),
            "recommendation": recommendation,
        }
