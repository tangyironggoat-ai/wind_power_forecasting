from __future__ import annotations

import torch
from torch import nn


class Chomp1d(nn.Module):
    """裁掉因 causal padding 多出来的未来位置，保证卷积不偷看未来。"""
    def __init__(self, chomp_size: int):
        super().__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        if self.chomp_size == 0:
            return x
        return x[:, :, :-self.chomp_size].contiguous()


class TemporalBlock(nn.Module):
    """TCN 的基本残差块。

    使用膨胀卷积扩大感受野，同时用残差连接缓解深层网络训练困难。
    """
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dilation: int, dropout: float):
        super().__init__()
        padding = (kernel_size - 1) * dilation
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size, padding=padding, dilation=dilation),
            Chomp1d(padding),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(out_channels, out_channels, kernel_size, padding=padding, dilation=dilation),
            Chomp1d(padding),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.downsample = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(self.net(x) + self.downsample(x))


class TCNBackbone(nn.Module):
    """TCN 特征提取骨干网络。

    输入是 [batch, time, features]，内部转成 Conv1d 需要的 [batch, channels, time]。
    """
    def __init__(self, input_dim: int, channels: list[int] | tuple[int, ...], kernel_size: int = 3, dropout: float = 0.1):
        super().__init__()
        layers = []
        in_channels = input_dim
        for index, out_channels in enumerate(channels):
            layers.append(
                TemporalBlock(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=kernel_size,
                    dilation=2**index,
                    dropout=dropout,
                )
            )
            in_channels = out_channels
        self.network = nn.Sequential(*layers)
        self.output_dim = in_channels

    def forward(self, x):
        return self.network(x.transpose(1, 2)).transpose(1, 2)


class TCNForecaster(nn.Module):
    """TCN 单模型预测器。"""
    def __init__(
        self,
        input_dim: int,
        pred_len: int,
        channels: list[int] | tuple[int, ...] = (64, 64),
        kernel_size: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.backbone = TCNBackbone(input_dim, channels, kernel_size=kernel_size, dropout=dropout)
        self.head = nn.Sequential(nn.LayerNorm(self.backbone.output_dim), nn.Linear(self.backbone.output_dim, pred_len))

    def forward(self, x):
        features = self.backbone(x)
        return self.head(features[:, -1, :])
