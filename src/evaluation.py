"""Cross-validation, test evaluation, feature importance, and visualization utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline

from src.preprocessing import FEATURE_COLUMNS, engineer_features

sns.set_theme(style="whitegrid", context="notebook")


def run_cross_validation(
    pipelines: dict[str, Pipeline],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_splits: int = 5,
    random_state: int = 42,
) -> pd.DataFrame:
    """Run Stratified K-Fold cross-validation for all models."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }

    rows = []
    for name, pipe in pipelines.items():
        scores = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
        )
        rows.append(
            {
                "Model": name,
                "CV_Accuracy_Mean": scores["test_accuracy"].mean(),
                "CV_Accuracy_Std": scores["test_accuracy"].std(),
                "CV_Precision_Mean": scores["test_precision"].mean(),
                "CV_Recall_Mean": scores["test_recall"].mean(),
                "CV_F1_Mean": scores["test_f1"].mean(),
                "CV_ROC_AUC_Mean": scores["test_roc_auc"].mean(),
                "Fit_Time_Sec": scores["fit_time"].mean(),
            }
        )
    return pd.DataFrame(rows).sort_values(by="CV_F1_Mean", ascending=False).reset_index(drop=True)


def evaluate_on_test(
    pipelines: dict[str, Pipeline],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> tuple[pd.DataFrame, dict[str, Pipeline], dict[str, dict[str, Any]]]:
    """Fit all pipelines on the full training set and evaluate on the hold-out test set."""
    fitted_models: dict[str, Pipeline] = {}
    details: dict[str, dict[str, Any]] = {}
    rows = []

    for name, pipe in pipelines.items():
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        cm = confusion_matrix(y_test, y_pred)
        fpr, tpr, _ = roc_curve(y_test, y_prob)

        metrics = {
            "Model": name,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred),
            "Recall": recall_score(y_test, y_pred),
            "F1_Score": f1_score(y_test, y_pred),
            "ROC_AUC": roc_auc_score(y_test, y_prob),
            "TN": int(cm[0, 0]),
            "FP": int(cm[0, 1]),
            "FN": int(cm[1, 0]),
            "TP": int(cm[1, 1]),
        }
        rows.append(metrics)
        fitted_models[name] = pipe
        details[name] = {
            "confusion_matrix": cm,
            "fpr": fpr,
            "tpr": tpr,
            "y_pred": y_pred,
            "y_prob": y_prob,
        }

    metrics_df = pd.DataFrame(rows).sort_values(by="F1_Score", ascending=False).reset_index(drop=True)
    return metrics_df, fitted_models, details


def compute_feature_importance(
    fitted_models: dict[str, Pipeline],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    best_model_name: str,
    sample_size: int = 5000,
    random_state: int = 42,
) -> pd.DataFrame:
    """Compute Decision Tree Gini importance and test-set Permutation Importance."""
    if len(X_test) > sample_size:
        X_sub, _, y_sub, _ = train_test_split(
            X_test, y_test, train_size=sample_size, stratify=y_test, random_state=random_state
        )
    else:
        X_sub, y_sub = X_test, y_test

    best_pipe = fitted_models[best_model_name]
    perm = permutation_importance(
        best_pipe,
        X_sub,
        y_sub,
        n_repeats=5,
        scoring="roc_auc",
        random_state=random_state,
        n_jobs=-1,
    )

    dt_pipe = fitted_models["Decision Tree"]
    dt_clf = dt_pipe.named_steps["classifier"]
    dt_feature_names = dt_pipe.named_steps["preprocessor"].get_feature_names_out()
    dt_importances = pd.Series(dt_clf.feature_importances_, index=dt_feature_names)

    # Aggregate one-hot encoded cholesterol and gluc back to original feature names for direct comparison
    dt_grouped = {}
    for feat in FEATURE_COLUMNS:
        if feat in dt_importances.index:
            dt_grouped[feat] = float(dt_importances[feat])
        else:
            matching = [col for col in dt_importances.index if col.startswith(f"{feat}_")]
            dt_grouped[feat] = float(dt_importances[matching].sum()) if matching else 0.0

    importance_df = pd.DataFrame(
        {
            "Feature": FEATURE_COLUMNS,
            "Best_Model_Perm_Importance": perm.importances_mean,
            "Best_Model_Perm_Std": perm.importances_std,
            "Decision_Tree_Gini_Importance": [dt_grouped[f] for f in FEATURE_COLUMNS],
        }
    ).sort_values(by="Best_Model_Perm_Importance", ascending=False).reset_index(drop=True)
    return importance_df


def generate_eda_plots(cleaned_df: pd.DataFrame, output_dir: Path) -> None:
    """Save exploratory data analysis plots."""
    featured = engineer_features(cleaned_df)
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))

    sns.countplot(data=featured, x="cardio", hue="cardio", palette="Set2", legend=False, ax=axes[0, 0])
    axes[0, 0].set_title("Target Class Distribution (0 = No CVD, 1 = CVD)")
    axes[0, 0].set_xlabel("Cardiovascular Disease")
    axes[0, 0].set_ylabel("Patient Count")

    sns.kdeplot(data=featured, x="age_years", hue="cardio", fill=True, common_norm=False, ax=axes[0, 1])
    axes[0, 1].set_title("Age Distribution by Cardiovascular Status")
    axes[0, 1].set_xlabel("Age (Years)")

    sns.boxplot(data=featured, x="cardio", y="ap_hi", hue="cardio", palette="Set2", legend=False, ax=axes[1, 0])
    axes[1, 0].set_title("Systolic Blood Pressure (ap_hi) vs CVD")
    axes[1, 0].set_xlabel("Cardiovascular Disease")
    axes[1, 0].set_ylabel("Systolic BP (mmHg)")

    corr_cols = ["age_years", "bmi", "ap_hi", "ap_lo", "pulse_pressure", "cholesterol", "gluc", "cardio"]
    corr = featured[corr_cols].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=axes[1, 1])
    axes[1, 1].set_title("Feature Correlation Matrix")

    plt.tight_layout()
    plt.savefig(output_dir / "01_eda_distributions.png", dpi=150)
    plt.close(fig)


def generate_evaluation_plots(
    metrics_df: pd.DataFrame,
    details: dict[str, dict[str, Any]],
    importance_df: pd.DataFrame,
    best_model_name: str,
    output_dir: Path,
) -> None:
    """Save model comparison, confusion matrices, ROC curves, and feature importance charts."""
    # 1. Model comparison bar chart
    melted = metrics_df.melt(
        id_vars="Model",
        value_vars=["Accuracy", "Precision", "Recall", "F1_Score", "ROC_AUC"],
        var_name="Metric",
        value_name="Score",
    )
    fig, ax = plt.subplots(figsize=(11, 6))
    sns.barplot(data=melted, x="Model", y="Score", hue="Metric", palette="viridis", ax=ax)
    ax.set_ylim(0.5, 0.85)
    ax.set_title("Test Set Performance Comparison Across All Four Classifiers")
    ax.set_ylabel("Score")
    ax.legend(loc="lower right")
    plt.xticks(rotation=10)
    plt.tight_layout()
    plt.savefig(output_dir / "02_model_comparison.png", dpi=150)
    plt.close(fig)

    # 2. Confusion matrices (2x2)
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    for ax, (name, info) in zip(axes.flat, details.items()):
        sns.heatmap(
            info["confusion_matrix"],
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=["No CVD (0)", "CVD (1)"],
            yticklabels=["No CVD (0)", "CVD (1)"],
            ax=ax,
        )
        ax.set_title(f"{name} Confusion Matrix")
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
    plt.tight_layout()
    plt.savefig(output_dir / "03_confusion_matrices.png", dpi=150)
    plt.close(fig)

    # 3. ROC curves
    fig, ax = plt.subplots(figsize=(8, 6))
    for _, row in metrics_df.iterrows():
        name = row["Model"]
        info = details[name]
        ax.plot(info["fpr"], info["tpr"], lw=2, label=f"{name} (AUC = {row['ROC_AUC']:.4f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random Baseline")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves Comparison")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(output_dir / "04_roc_curves.png", dpi=150)
    plt.close(fig)

    # 4. Feature importance
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    top_perm = importance_df.sort_values("Best_Model_Perm_Importance", ascending=True)
    axes[0].barh(top_perm["Feature"], top_perm["Best_Model_Perm_Importance"], color="#2b7bba")
    axes[0].set_title(f"{best_model_name}: Permutation Importance (ROC-AUC Drop)")
    axes[0].set_xlabel("Mean Importance")

    top_gini = importance_df.sort_values("Decision_Tree_Gini_Importance", ascending=True)
    axes[1].barh(top_gini["Feature"], top_gini["Decision_Tree_Gini_Importance"], color="#2ca02c")
    axes[1].set_title("Decision Tree: Gini Impurity Importance")
    axes[1].set_xlabel("Importance")

    plt.tight_layout()
    plt.savefig(output_dir / "05_feature_importance.png", dpi=150)
    plt.close(fig)


def save_artifacts(
    output_dir: Path,
    cv_df: pd.DataFrame,
    metrics_df: pd.DataFrame,
    importance_df: pd.DataFrame,
    best_model: Pipeline,
    metadata: dict[str, Any],
) -> None:
    """Persist CSV summaries, trained best model, and run metadata."""
    output_dir.mkdir(parents=True, exist_ok=True)
    cv_df.to_csv(output_dir / "cv_summary.csv", index=False)
    metrics_df.to_csv(output_dir / "metrics_summary.csv", index=False)
    importance_df.to_csv(output_dir / "feature_importance.csv", index=False)
    joblib.dump(best_model, output_dir / "best_model.joblib")
    with open(output_dir / "run_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
