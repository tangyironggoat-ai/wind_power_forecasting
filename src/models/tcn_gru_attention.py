from __future__ import annotations

import torch
from torch import nn

from src.models.tcn import TCNBackbone


class TemporalAttention(nn.Module):
    """时间注意力层。

    它会给过去 input_len 个时间步分配权重，让模型自己学习哪些历史时刻更重要。
    """
    def __init__(self, hidden_size: int):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(hidden_size, hidden_size), nn.Tanh(), nn.Linear(hidden_size, 1))

    def forward(self, sequence):
        weights = torch.softmax(self.score(sequence), dim=1)
        context = torch.sum(weights * sequence, dim=1)
        return context, weights.squeeze(-1)


class TCNGRUAttentionForecaster(nn.Module):
    """TCN-GRU-Attention 主模型。

    流程：
    1. TCN 提取局部时间模式；
    2. GRU 建模时间依赖；
    3. Attention 汇总关键时间步；
    4. 全连接层输出未来 pred_len 个功率值。
    """
    def __init__(
        self,
        input_dim: int,
        pred_len: int,
        tcn_channels: list[int] | tuple[int, ...] = (64, 64),
        kernel_size: int = 3,
        gru_hidden_size: int = 64,
        gru_layers: int = 1,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.tcn = TCNBackbone(input_dim, tcn_channels, kernel_size=kernel_size, dropout=dropout)
        gru_dropout = dropout if gru_layers > 1 else 0.0
        self.gru = nn.GRU(
            input_size=self.tcn.output_dim,
            hidden_size=gru_hidden_size,
            num_layers=gru_layers,
            batch_first=True,
            dropout=gru_dropout,
        )
        self.attention = TemporalAttention(gru_hidden_size)
        self.head = nn.Sequential(
            nn.LayerNorm(gru_hidden_size),
            nn.Dropout(dropout),
            nn.Linear(gru_hidden_size, pred_len),
        )

    def forward(self, x):
        # 先用 TCN 提取每个时间点的局部序列特征。
        tcn_features = self.tcn(x)
        # 再用 GRU 建模这些特征随时间的变化。
        gru_output, _ = self.gru(tcn_features)
        # Attention 生成加权上下文向量。
        context, _ = self.attention(gru_output)
        return self.head(context)
