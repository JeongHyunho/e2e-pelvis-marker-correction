"""Temporal convolutional network that corrects the alternative pelvis markers."""

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils.parametrizations import weight_norm


class TemporalBlock(nn.Module):
    """Two causal dilated convolutions with weight normalization and a residual connection."""

    def __init__(self, n_in: int, n_out: int, kernel_size: int, dilation: int, dropout: float):
        super().__init__()
        self.padding = (kernel_size - 1) * dilation
        self.conv1 = weight_norm(nn.Conv1d(n_in, n_out, kernel_size, padding=self.padding, dilation=dilation))
        self.conv2 = weight_norm(nn.Conv1d(n_out, n_out, kernel_size, padding=self.padding, dilation=dilation))
        self.dropout = nn.Dropout(dropout)
        self.downsample = nn.Conv1d(n_in, n_out, 1) if n_in != n_out else None
        if self.downsample is not None:
            nn.init.normal_(self.downsample.weight, 0.0, 0.01)

    def _causal(self, conv: nn.Module, x: torch.Tensor) -> torch.Tensor:
        out = conv(x)
        if self.padding:
            out = out[:, :, :-self.padding]      # drop the frames that would see later inputs
        return self.dropout(torch.relu(out))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self._causal(self.conv2, self._causal(self.conv1, x))
        res = x if self.downsample is None else self.downsample(x)
        return torch.relu(out + res)


def rotate_about_vertical(delta: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate marker offsets (B, T, 3k) about the vertical (Y) axis."""
    B, T, D = delta.shape
    d = delta.reshape(B, T, D // 3, 3)
    cos = cos.unsqueeze(-1)
    sin = sin.unsqueeze(-1)
    x = cos * d[..., 0] + sin * d[..., 2]
    z = -sin * d[..., 0] + cos * d[..., 2]
    return torch.stack([x, d[..., 1], z], dim=-1).reshape(B, T, D)


class MarkerCorrectionTCN(nn.Module):
    """Offsets of the four alternative pelvis markers (B, T, 12), in the order of data.PELVIS_MARKERS.

    The offsets are predicted in the heading frame of the pelvis and rotated to the lab frame, so that they do not
    depend on the walking direction.
    """

    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int, kernel_size: int, dropout: float,
                 output_dim: int = 12):
        super().__init__()
        self.blocks = nn.Sequential(*[
            TemporalBlock(input_dim if i == 0 else hidden_dim, hidden_dim, kernel_size, 2 ** i, dropout)
            for i in range(num_layers)])
        self.output = nn.Conv1d(hidden_dim, output_dim, 1)
        nn.init.normal_(self.output.weight, 0.0, 0.01)
        nn.init.zeros_(self.output.bias)
        self.receptive_field = 1 + 2 * (kernel_size - 1) * (2 ** num_layers - 1)

    def forward(self, features: torch.Tensor, heading: torch.Tensor) -> torch.Tensor:
        """features: (B, T, input_dim), heading: (B, T, 2) as returned by data.pelvis_heading."""
        delta = self.output(self.blocks(features.transpose(1, 2))).transpose(1, 2)
        return rotate_about_vertical(delta, heading[..., 0], heading[..., 1])


def save_model(path: Path, model: MarkerCorrectionTCN, architecture: Dict, feature_set: str,
               feature_mean: np.ndarray, feature_std: np.ndarray) -> None:
    """Save the weights with the architecture and the input normalization."""
    torch.save({'state_dict': model.state_dict(), **architecture, 'feature_set': feature_set,
                'feature_mean': torch.as_tensor(feature_mean), 'feature_std': torch.as_tensor(feature_std)}, path)


def load_model(path: Path, device: str = 'cpu') -> Tuple[MarkerCorrectionTCN, Dict]:
    """Load a file written by save_model. Returns the model in eval mode and its input settings."""
    saved = torch.load(path, map_location='cpu', weights_only=True)
    model = MarkerCorrectionTCN(len(saved['feature_mean']), saved['hidden_dim'], saved['num_layers'],
                                saved['kernel_size'], saved['dropout'])
    model.load_state_dict(saved['state_dict'])
    model.eval()
    model.to(device)
    return model, {'feature_set': saved['feature_set'], 'feature_mean': saved['feature_mean'].numpy(),
                   'feature_std': saved['feature_std'].numpy()}
