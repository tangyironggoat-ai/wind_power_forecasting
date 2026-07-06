"""标准化处理模块。

神经网络对不同量纲很敏感：功率是 MW，风速是 m/s，时间特征在 -1 到 1。
训练前统一标准化可以让优化更稳定。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler


@dataclass
class ScalerBundle:
    feature_scaler: StandardScaler
    target_scaler: StandardScaler
    feature_columns: list[str]
    target_column: str
    input_len: int
    pred_len: int


def fit_transform_windows(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    feature_columns: list[str],
    target_column: str,
    input_len: int,
    pred_len: int,
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray], ScalerBundle]:
    """拟合并应用 scaler。

    重要原则：只能用训练集 fit scaler。
    验证集和测试集只能 transform，不能参与 fit，否则就是数据泄漏。
    """
    feature_scaler = StandardScaler()
    target_scaler = StandardScaler()

    train_shape = x_train.shape
    # 只在训练集上计算均值/方差。
    feature_scaler.fit(x_train.reshape(-1, train_shape[-1]))
    target_scaler.fit(y_train.reshape(-1, 1))

    def transform_x(values: np.ndarray) -> np.ndarray:
        shape = values.shape
        return feature_scaler.transform(values.reshape(-1, shape[-1])).reshape(shape).astype("float32")

    def transform_y(values: np.ndarray) -> np.ndarray:
        shape = values.shape
        return target_scaler.transform(values.reshape(-1, 1)).reshape(shape).astype("float32")

    bundle = ScalerBundle(
        feature_scaler=feature_scaler,
        target_scaler=target_scaler,
        feature_columns=feature_columns,
        target_column=target_column,
        input_len=input_len,
        pred_len=pred_len,
    )
    return (
        (transform_x(x_train), transform_y(y_train)),
        (transform_x(x_val), transform_y(y_val)),
        (transform_x(x_test), transform_y(y_test)),
        bundle,
    )


def inverse_transform_target(values: np.ndarray, bundle: ScalerBundle) -> np.ndarray:
    """把模型输出从标准化空间还原回 MW。"""
    shape = values.shape
    try:
        return bundle.target_scaler.inverse_transform(values.reshape(-1, 1)).reshape(shape)
    except Exception as exc:
        raise RuntimeError(f"Failed to inverse-transform predictions. Check scaler compatibility. Cause: {exc}") from exc


def save_scalers(scalers: dict[int, ScalerBundle], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(scalers, path)


def load_scalers(path: Path) -> dict[int, ScalerBundle]:
    if not path.exists():
        raise FileNotFoundError(f"Scaler file not found: {path}")
    return joblib.load(path)
