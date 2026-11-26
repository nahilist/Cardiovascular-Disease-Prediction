"""Model definitions for the four required cardiovascular disease classifiers."""

from __future__ import annotations

from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.preprocessing import build_preprocessor


def get_model_pipelines(random_state: int = 42) -> dict[str, Pipeline]:
    """Build scikit-learn pipelines for Decision Tree, Naive Bayes, KNN, and ANN."""
    models = {
        "Decision Tree": DecisionTreeClassifier(
            criterion="gini",
            max_depth=8,
            min_samples_split=40,
            min_samples_leaf=20,
            random_state=random_state,
        ),
        "Naive Bayes": GaussianNB(),
        "K-Nearest Neighbor": KNeighborsClassifier(
            n_neighbors=25,
            weights="distance",
            metric="minkowski",
            p=2,
            n_jobs=-1,
        ),
        "Artificial Neural Network": MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            solver="adam",
            alpha=1e-3,
            batch_size=256,
            learning_rate_init=1e-3,
            max_iter=100,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=10,
            random_state=random_state,
        ),
    }

    return {
        name: Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", clf),
            ]
        )
        for name, clf in models.items()
    }
