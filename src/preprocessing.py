"""Data loading, cleaning, feature engineering, and preprocessing pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


NUMERIC_FEATURES = [
    "age_years",
    "height",
    "weight",
    "bmi",
    "ap_hi",
    "ap_lo",
    "pulse_pressure",
    "map_pressure",
]

ORDINAL_CATEGORICAL_FEATURES = ["cholesterol", "gluc"]

BINARY_FEATURES = ["is_male", "smoke", "alco", "active"]

FEATURE_COLUMNS = NUMERIC_FEATURES + ORDINAL_CATEGORICAL_FEATURES + BINARY_FEATURES
TARGET_COLUMN = "cardio"


@dataclass
class CleaningReport:
    """Tracks record counts through each data cleaning stage."""

    raw_rows: int
    after_dedup_rows: int
    after_bp_filter_rows: int
    after_anthro_filter_rows: int
    final_rows: int

    @property
    def total_removed(self) -> int:
        return self.raw_rows - self.final_rows

    def to_dict(self) -> dict[str, int]:
        return {
            "raw_rows": self.raw_rows,
            "after_dedup_rows": self.after_dedup_rows,
            "after_bp_filter_rows": self.after_bp_filter_rows,
            "after_anthro_filter_rows": self.after_anthro_filter_rows,
            "final_rows": self.final_rows,
            "total_removed": self.total_removed,
        }


def load_dataset(csv_path: str | Path) -> pd.DataFrame:
    """Load the semicolon-delimited cardiovascular dataset."""
    return pd.read_csv(csv_path, sep=";")


def clean_dataset(df: pd.DataFrame) -> Tuple[pd.DataFrame, CleaningReport]:
    """Remove identifiers, duplicates, and physiologically invalid records."""
    raw_rows = len(df)
    cleaned = df.drop(columns=["id"], errors="ignore").drop_duplicates().copy()
    after_dedup_rows = len(cleaned)

    # Filter physiologically plausible blood pressure values (systolic > diastolic)
    bp_mask = (
        cleaned["ap_hi"].between(60, 250)
        & cleaned["ap_lo"].between(40, 200)
        & (cleaned["ap_hi"] > cleaned["ap_lo"])
    )
    cleaned = cleaned.loc[bp_mask].copy()
    after_bp_filter_rows = len(cleaned)

    # Filter plausible adult height (cm) and weight (kg)
    anthro_mask = cleaned["height"].between(120, 220) & cleaned["weight"].between(30, 200)
    cleaned = cleaned.loc[anthro_mask].reset_index(drop=True)
    after_anthro_filter_rows = len(cleaned)

    report = CleaningReport(
        raw_rows=raw_rows,
        after_dedup_rows=after_dedup_rows,
        after_bp_filter_rows=after_bp_filter_rows,
        after_anthro_filter_rows=after_anthro_filter_rows,
        final_rows=len(cleaned),
    )
    return cleaned, report


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive clinical features (age in years, BMI, pulse pressure, MAP, binary gender)."""
    out = df.copy()
    if "age_years" not in out.columns:
        out["age_years"] = out["age"] / 365.25
    height_m = out["height"] / 100.0
    out["bmi"] = out["weight"] / (height_m ** 2)
    out["pulse_pressure"] = out["ap_hi"] - out["ap_lo"]
    out["map_pressure"] = (out["ap_hi"] + 2.0 * out["ap_lo"]) / 3.0
    if "is_male" not in out.columns:
        # In cardio_train.csv: 1 = female, 2 = male
        out["is_male"] = (out["gender"] == 2).astype(int)
    return out


def build_preprocessor() -> ColumnTransformer:
    """Create a leak-free ColumnTransformer for scaling and encoding."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(
                    categories=[[1, 2, 3], [1, 2, 3]],
                    drop="first",
                    sparse_output=False,
                    handle_unknown="ignore",
                ),
                ORDINAL_CATEGORICAL_FEATURES,
            ),
            ("bin", "passthrough", BINARY_FEATURES),
        ],
        verbose_feature_names_out=False,
    )


def prepare_features_and_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Return engineered feature matrix X and target series y."""
    featured = engineer_features(df)
    X = featured[FEATURE_COLUMNS].copy()
    y = featured[TARGET_COLUMN].astype(int).copy()
    return X, y
