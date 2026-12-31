from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"


def load_wine_data():
    """Load red and white wine datasets."""

    frames = []

    for color in ("red", "white"):
        path = DATA_DIR / f"winequality-{color}.csv"

        df = pd.read_csv(path, sep=";")
        df["wine_type"] = color
        frames.append(df)

    data = pd.concat(frames, ignore_index=True)

    return data


def validate_data(df):
    """Check dataset integrity."""

    print("Total rows:", len(df))
    print("Columns:", len(df.columns))
    print("Missing values:", df.isnull().sum().sum())
    print("Duplicate rows:", df.duplicated().sum())
    print("Quality distribution:")
    print(df["quality"].value_counts().sort_index())


def create_duplicate_groups(df):
    """Assign identical observations to the same group."""

    feature_columns = [
        col for col in df.columns if col != "quality"
    ]

    groups = pd.factorize(
        pd.MultiIndex.from_frame(df[feature_columns])
    )[0]

    return groups