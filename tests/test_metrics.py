import math

import numpy as np

from src.evaluate import regression_metrics, safe_mape


def test_safe_mape_filters_small_true_values():
    y_true = np.array([0.0, 1.0, 2.0])
    y_pred = np.array([10.0, 2.0, 1.0])
    value, used = safe_mape(y_true, y_pred, epsilon=1.0)
    assert used == 2
    assert math.isclose(value, 75.0)


def test_regression_metrics_basic_values():
    metrics = regression_metrics(np.array([1.0, 2.0]), np.array([1.0, 4.0]), epsilon=0.1)
    assert metrics["MAE"] == 1.0
    assert metrics["RMSE"] > 0
    assert metrics["num_samples"] == 2
