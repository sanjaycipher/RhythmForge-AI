"""
SE-ResNet-1D Raw Waveform Arrhythmia Classifier
===============================================
Compact Squeeze-and-Excitation 1D Residual Network operating directly on
5,000-sample (10-second, 500 Hz) single-lead ECG waveforms.
"""

import numpy as np
import torch
import torch.nn as nn


def normalize_waveform_5000(signal: np.ndarray, target_len: int = 5000) -> np.ndarray:
    """
    Center baseline (median subtraction), pad/resample/crop to target_len,
    and apply robust z-score normalization returning float32 array of shape (target_len,).
    """
    s = np.asarray(signal, dtype=np.float32).ravel()
    if len(s) == 0:
        return np.zeros(target_len, dtype=np.float32)

    s = np.nan_to_num(s, nan=0.0, posinf=0.0, neginf=0.0)
    if len(s) != target_len:
        x_old = np.linspace(0.0, 1.0, len(s), dtype=np.float32)
        x_new = np.linspace(0.0, 1.0, target_len, dtype=np.float32)
        s = np.interp(x_new, x_old, s).astype(np.float32)

    # Baseline centering + z-score normalization
    s = s - np.median(s)
    std = float(np.std(s))
    if std > 1e-6:
        s = s / std
    return np.clip(s, -10.0, 10.0).astype(np.float32)


class SEBlock1D(nn.Module):
    """Squeeze-and-Excitation channel attention for 1D feature maps."""

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        hidden = max(4, channels // reduction)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(channels, hidden, bias=False),
            nn.SiLU(inplace=True),
            nn.Linear(hidden, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.fc(x).unsqueeze(-1)
        return x * scale


class SEResBlock1D(nn.Module):
    """1D Residual Block with Squeeze-and-Excitation attention and Dropout."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 5,
        stride: int = 1,
        dropout: float = 0.25,
    ):
        super().__init__()
        padding = kernel_size // 2
        self.conv1 = nn.Conv1d(
            in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding, bias=False
        )
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.act = nn.SiLU(inplace=True)
        self.drop = nn.Dropout(p=dropout)
        self.conv2 = nn.Conv1d(
            out_channels, out_channels, kernel_size=kernel_size, stride=1, padding=padding, bias=False
        )
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.se = SEBlock1D(out_channels)

        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        out = self.act(self.bn1(self.conv1(x)))
        out = self.drop(out)
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        return self.act(out + residual)


class SEResNet1D(nn.Module):
    """
    SE-ResNet-1D for 13-class arrhythmia classification on 5,000-sample 500 Hz ECG strips.
    Input shape: (batch, 1, 5000)
    """

    def __init__(self, num_classes: int = 13, dropout: float = 0.25):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=15, stride=2, padding=7, bias=False),
            nn.BatchNorm1d(32),
            nn.SiLU(inplace=True),
        )

        # 4 Residual Stages: [32, 64, 128, 256] with multi-scale kernels (7, 5, 5, 3)
        self.stage1 = nn.Sequential(
            SEResBlock1D(32, 32, kernel_size=7, stride=1, dropout=dropout),
            SEResBlock1D(32, 32, kernel_size=7, stride=2, dropout=dropout),
        )
        self.stage2 = nn.Sequential(
            SEResBlock1D(32, 64, kernel_size=5, stride=2, dropout=dropout),
            SEResBlock1D(64, 64, kernel_size=5, stride=1, dropout=dropout),
        )
        self.stage3 = nn.Sequential(
            SEResBlock1D(64, 128, kernel_size=5, stride=2, dropout=dropout),
            SEResBlock1D(128, 128, kernel_size=5, stride=1, dropout=dropout),
        )
        self.stage4 = nn.Sequential(
            SEResBlock1D(128, 256, kernel_size=3, stride=2, dropout=dropout),
            SEResBlock1D(256, 256, kernel_size=3, stride=1, dropout=dropout),
        )

        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)
        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(256 * 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        avg_feat = self.avg_pool(x).squeeze(-1)
        max_feat = self.max_pool(x).squeeze(-1)
        feat = torch.cat([avg_feat, max_feat], dim=1)
        return self.head(feat)
