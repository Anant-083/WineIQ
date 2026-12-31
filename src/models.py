from pathlib import Path

import joblib
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    cohen_kappa_score,
    mean_absolute_error,
)

from src.data import load_wine_data, create_duplicate_groups
from src.features import create_features


def train_baseline():
    # Load original data
    df = load_wine_data()

    # Group duplicates before feature engineering
    groups = create_duplicate_groups(df)

    # Generate features
    df = create_features(df)

    # Separate target
    X = df.drop(columns=["quality"])
    X = X.copy()

    # Convert wine type into numeric form
    X["wine_type"] = X["wine_type"].map({
        "red": 0,
        "white": 1
    })

    y = df["quality"]

    # Group-aware split
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.2,
        random_state=42
    )

    train_idx, test_idx = next(
        splitter.split(X, y, groups)
    )

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    # CPU-limited model
    model = RandomForestClassifier(
        n_estimators=150,
        max_depth=15,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=4
    )

    print("Training Random Forest...")
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    print("\nEvaluation Results")
    print("------------------")

    print("Accuracy:", accuracy_score(y_test, predictions))
    print("Macro F1:", f1_score(y_test, predictions, average="macro"))
    print("Weighted F1:", f1_score(y_test, predictions, average="weighted"))
    print("QWK:", cohen_kappa_score(y_test, predictions, weights="quadratic"))
    print("MAE:", mean_absolute_error(y_test, predictions))

    # Save model
    Path("models").mkdir(exist_ok=True)

    joblib.dump(
        model,
        "models/random_forest_baseline.joblib"
    )

    print("\nModel saved successfully!")


if __name__ == "__main__":
    train_baseline()