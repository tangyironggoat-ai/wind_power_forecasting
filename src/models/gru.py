from __future__ import annotations

from torch import nn


class GRUForecaster(nn.Module):
    """GRU 风功率预测模型。

    GRU 是 LSTM 的轻量版本，参数更少，训练速度通常更快。
    """
    def __init__(self, input_dim: int, pred_len: int, hidden_size: int = 64, num_layers: int = 1, dropout: float = 0.0):
        super().__init__()
        gru_dropout = dropout if num_layers > 1 else 0.0
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=gru_dropout,
        )
        self.head = nn.Sequential(nn.LayerNorm(hidden_size), nn.Linear(hidden_size, pred_len))

    def forward(self, x):
        # x 的形状：[batch_size, input_len, feature_dim]
        output, _ = self.gru(x)
        return self.head(output[:, -1, :])
