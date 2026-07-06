import numpy as np
import pandas as pd

from src.dataset import build_windows, chronological_split


def test_sliding_window_order_and_target_timestamps():
    frame = pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-01-01", periods=8, freq="15min"),
            "f1": np.arange(8, dtype=float),
            "actual_power_mw": np.arange(10, 18, dtype=float),
        }
    )
    windows = build_windows(frame, ["f1"], "actual_power_mw", input_len=3, pred_len=2)
    assert windows.x.shape == (4, 3, 1)
    assert windows.y.shape == (4, 2)
    assert windows.x[0, :, 0].tolist() == [0.0, 1.0, 2.0]
    assert windows.y[0].tolist() == [13.0, 14.0]
    assert str(pd.Timestamp(windows.target_timestamps[0, 0])) == "2024-01-01 00:45:00"


def test_chronological_split_no_shuffle():
    frame = pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-01-01", periods=20, freq="15min"),
            "f1": np.arange(20, dtype=float),
            "actual_power_mw": np.arange(20, dtype=float),
        }
    )
    windows = build_windows(frame, ["f1"], "actual_power_mw", input_len=4, pred_len=1)
    train, val, test = chronological_split(windows, 0.6, 0.2)
    assert train.input_end_timestamps[-1] < val.input_end_timestamps[0] < test.input_end_timestamps[0]
