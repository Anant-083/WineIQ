import pytest

from src.evaluation import evaluate_predictions


def test_perfect_predictions():
    y_true = [5, 6, 7]
    y_pred = [5, 6, 7]

    metrics = evaluate_predictions(y_true, y_pred)

    assert metrics["accuracy"] == 1.0
    assert metrics["macro_f1"] == 1.0
    assert metrics["weighted_f1"] == 1.0
    assert metrics["qwk"] == 1.0
    assert metrics["mae"] == 0.0


def test_imperfect_predictions():
    y_true = [5, 6, 7]
    y_pred = [5, 6, 6]

    metrics = evaluate_predictions(y_true, y_pred)

    assert metrics["accuracy"] == pytest.approx(2 / 3)
    assert metrics["mae"] == pytest.approx(1 / 3)


def test_metrics_range():
    y_true = [3, 4, 5, 6, 7, 8]
    y_pred = [4, 4, 6, 6, 7, 7]

    metrics = evaluate_predictions(y_true, y_pred)

    assert 0 <= metrics["accuracy"] <= 1
    assert 0 <= metrics["macro_f1"] <= 1
    assert 0 <= metrics["weighted_f1"] <= 1
    assert -1 <= metrics["qwk"] <= 1
    assert metrics["mae"] >= 0