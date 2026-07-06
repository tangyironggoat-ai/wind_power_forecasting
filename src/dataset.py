"""滑动窗口数据集。

深度学习模型需要固定长度输入，所以要把一条长时间序列切成很多样本：
例如 input_len=96, pred_len=4 时，
X = 过去 96 个时间步，y = 未来 4 个时间步。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


@dataclass
class WindowArrays:
    x: np.ndarray
    y: np.ndarray
    target_timestamps: np.ndarray
    input_end_timestamps: np.ndarray


class WindowDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray):
        self.x = torch.tensor(x, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self) -> int:
        return int(self.x.shape[0])

    def __getitem__(self, index: int):
        return self.x[index], self.y[index]


def build_windows(
    frame: pd.DataFrame,
    feature_columns: list[str],
    target_col: str,
    input_len: int,
    pred_len: int,
    stride: int = 1,
) -> WindowArrays:
    """按时间顺序构造监督学习窗口。

    这里特别注意：输入窗口只包含过去数据，目标 y 从 input_len 之后开始取，
    所以不会把未来功率泄漏到输入特征里。
    """
    if input_len + pred_len > len(frame):
        raise ValueError(
            f"input_len + pred_len is larger than available rows: {input_len}+{pred_len}>{len(frame)}. "
            "Use a shorter window or provide more data."
        )
    values = frame[feature_columns].to_numpy(dtype="float32")
    target = frame[target_col].to_numpy(dtype="float32")
    timestamps = frame["timestamp"].astype("datetime64[ns]").to_numpy()

    x_rows = []
    y_rows = []
    target_time_rows = []
    input_end_rows = []
    max_start = len(frame) - input_len - pred_len + 1
    for start in range(0, max_start, stride):
        # 输入片段：[start, start + input_len)
        # 预测目标：[start + input_len, start + input_len + pred_len)
        input_slice = values[start : start + input_len]
        target_slice = target[start + input_len : start + input_len + pred_len]
        if not np.isfinite(input_slice).all() or not np.isfinite(target_slice).all():
            continue
        x_rows.append(input_slice)
        y_rows.append(target_slice)
        target_time_rows.append(timestamps[start + input_len : start + input_len + pred_len])
        input_end_rows.append(timestamps[start + input_len - 1])

    if not x_rows:
        raise ValueError(
            "No valid sliding-window samples were created. Possible causes: too many missing values, "
            "input_len/pred_len too large, or fields were not aligned by timestamp."
        )
    return WindowArrays(
        x=np.asarray(x_rows, dtype="float32"),
        y=np.asarray(y_rows, dtype="float32"),
        target_timestamps=np.asarray(target_time_rows),
        input_end_timestamps=np.asarray(input_end_rows),
    )


def chronological_split(windows: WindowArrays, train_ratio: float, val_ratio: float) -> tuple[WindowArrays, WindowArrays, WindowArrays]:
    """按时间顺序切分训练集、验证集、测试集。

    时间序列不能随机打乱，否则未来样本可能泄漏到训练阶段，导致指标虚高。
    """
    total = len(windows.x)
    train_end = int(total * train_ratio)
    val_end = int(total * (train_ratio + val_ratio))
    if train_end <= 0 or val_end <= train_end or val_end >= total:
        raise ValueError(
            f"Invalid chronological split for {total} samples. "
            "Check train_ratio, val_ratio, test_ratio, and available data length."
        )

    def take(start: int, end: int) -> WindowArrays:
        return WindowArrays(
            x=windows.x[start:end],
            y=windows.y[start:end],
            target_timestamps=windows.target_timestamps[start:end],
            input_end_timestamps=windows.input_end_timestamps[start:end],
        )

    return take(0, train_end), take(train_end, val_end), take(val_end, total)
