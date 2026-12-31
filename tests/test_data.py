import pandas as pd

from src.data import load_wine_data, create_duplicate_groups
from src.features import create_features


def test_dataset_shape():
    df = load_wine_data()

    assert len(df) == 6497
    assert df.shape[1] == 13


def test_no_missing_values():
    df = load_wine_data()

    assert df.isna().sum().sum() == 0


def test_wine_types():
    df = load_wine_data()

    assert set(df["wine_type"].unique()) == {
        "red", "white"
    }


def test_feature_engineering():
    df = create_features(load_wine_data())

    assert df.shape[1] == 19
    assert df.isna().sum().sum() == 0


def test_duplicate_groups():
    df = load_wine_data()

    groups = create_duplicate_groups(df)

    assert len(groups) == len(df)
    assert len(set(groups)) <= len(df)
