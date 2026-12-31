import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    cohen_kappa_score,
    mean_absolute_error,
    classification_report,
    confusion_matrix
)


def evaluate_predictions(y_true, y_pred):
    """Evaluate wine quality predictions."""

    return {
        "accuracy": accuracy_score(y_true, y_pred),

        "macro_f1": f1_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0
        ),

        "weighted_f1": f1_score(
            y_true,
            y_pred,
            average="weighted",
            zero_division=0
        ),

        "qwk": cohen_kappa_score(
            y_true,
            y_pred,
            weights="quadratic"
        ),

        "mae": mean_absolute_error(
            y_true,
            y_pred
        )
    }


def detailed_report(y_true, y_pred):
    """Generate per-class classification report."""

    return classification_report(
        y_true,
        y_pred,
        zero_division=0,
        output_dict=True
    )


def confusion_matrix_dataframe(y_true, y_pred):
    """Return labeled confusion matrix."""

    labels = sorted(
        set(y_true) | set(y_pred)
    )

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=labels
    )

    return pd.DataFrame(
        matrix,
        index=labels,
        columns=labels
    )