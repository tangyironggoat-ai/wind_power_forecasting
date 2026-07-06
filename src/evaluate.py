"""评估指标模块。

这里实现 MAE、RMSE、MAPE、R2。
多步预测会同时计算整体指标和每个预测步长的指标。
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def safe_mape(y_true: np.ndarray, y_pred: np.ndarray, epsilon: float = 1.0) -> tuple[float, int]:
    """安全版 MAPE。

    普通 MAPE = abs((真实值-预测值)/真实值)。
    当真实功率接近 0 时，分母太小会导致 MAPE 爆炸，所以这里过滤掉
    abs(y_true) < epsilon 的样本。
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.abs(y_true) >= epsilon
    if not mask.any():
        return math.nan, 0
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100.0), int(mask.sum())


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray, epsilon: float = 1.0) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mape, mape_samples = safe_mape(y_true, y_pred, epsilon=epsilon)
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAPE": mape,
        "R2": float(r2_score(y_true, y_pred)) if len(y_true) > 1 else math.nan,
        "num_samples": int(len(y_true)),
        "mape_samples": int(mape_samples),
    }


def metrics_table(model: str, pred_len: int, y_true: np.ndarray, y_pred: np.ndarray, epsilon: float = 1.0) -> pd.DataFrame:
    """生成统一格式的指标表。

    对 pred_len > 1 的情况，会输出 overall 和 step_1/step_2/...。
    """
    rows = []
    overall = regression_metrics(y_true.reshape(-1), y_pred.reshape(-1), epsilon=epsilon)
    rows.append({"model": model, "pred_len": pred_len, "step": "overall", **overall})
    for step in range(pred_len):
        item = regression_metrics(y_true[:, step], y_pred[:, step], epsilon=epsilon)
        rows.append({"model": model, "pred_len": pred_len, "step": f"step_{step + 1}", **item})
    return pd.DataFrame(rows)


def predictions_frame(model: str, pred_len: int, target_timestamps: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray) -> pd.DataFrame:
    """把测试集预测结果整理成 CSV 友好的长表。"""
    rows = []
    for sample_index in range(y_true.shape[0]):
        for step in range(pred_len):
            rows.append(
                {
                    "model": model,
                    "pred_len": pred_len,
                    "sample_index": sample_index,
                    "step": step + 1,
                    "target_timestamp": pd.Timestamp(target_timestamps[sample_index, step]),
                    "actual_power_mw": float(y_true[sample_index, step]),
                    "predicted_power_mw": float(y_pred[sample_index, step]),
                    "error_mw": float(y_pred[sample_index, step] - y_true[sample_index, step]),
                }
            )
    return pd.DataFrame(rows)
