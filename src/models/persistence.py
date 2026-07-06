import numpy as np


def persistence_predict(x_real_scale: np.ndarray, power_feature_index: int, pred_len: int) -> np.ndarray:
    """持续法基线：未来每一步都等于输入窗口最后一个功率值。"""
    last_power = x_real_scale[:, -1, power_feature_index]
    return np.repeat(last_power[:, None], pred_len, axis=1)
