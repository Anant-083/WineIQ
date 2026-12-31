import numpy as np
import pandas as pd


def create_features(df):
    """Create chemistry-inspired features without using quality."""

    data = df.copy()
    eps = 1e-6

    data["total_acidity"] = (
        data["fixed acidity"] + data["volatile acidity"]
    )

    data["free_so2_ratio"] = (
        data["free sulfur dioxide"] /
        (data["total sulfur dioxide"] + eps)
    )

    data["sugar_alcohol_ratio"] = (
        data["residual sugar"] /
        (data["alcohol"] + eps)
    )

    data["sulphate_acidity_ratio"] = (
        data["sulphates"] /
        (data["total_acidity"] + eps)
    )

    data["density_alcohol_interaction"] = (
        data["density"] * data["alcohol"]
    )

    data["chloride_sulphate_ratio"] = (
        data["chlorides"] /
        (data["sulphates"] + eps)
    )

    return data