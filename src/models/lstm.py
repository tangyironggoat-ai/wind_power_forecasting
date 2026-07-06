from __future__ import annotations

from torch import nn


class LSTMForecaster(nn.Module):
    """LSTM 风功率预测模型。

    LSTM 适合建模时间序列中的长期依赖。
    这里取最后一个时间步的隐藏状态，映射成未来 pred_len 个功率值。
    """
    def __init__(self, input_dim: int, pred_len: int, hidden_size: int = 64, num_layers: int = 1, dropout: float = 0.0):
        super().__init__()
        lstm_dropout = dropout if num_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=lstm_dropout,
        )
        self.head = nn.Sequential(nn.LayerNorm(hidden_size), nn.Linear(hidden_size, pred_len))

    def forward(self, x):
        # x 的形状：[batch_size, input_len, feature_dim]
        output, _ = self.lstm(x)
        # output[:, -1, :] 表示最后一个历史时间步的序列表示。
        return self.head(output[:, -1, :])
