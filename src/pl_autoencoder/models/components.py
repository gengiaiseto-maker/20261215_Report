"""Encoder / Decoder の nn.Module 定義."""

import torch
from torch import nn

IMAGE_SIZE: int = 28 * 28


class Encoder(nn.Module):
    """28x28 の画像ベクトルを低次元の潜在表現へ圧縮するエンコーダ."""

    def __init__(self, input_dim: int = IMAGE_SIZE, hidden_dim: int = 64, latent_dim: int = 3) -> None:
        super().__init__()
        self.net: nn.Sequential = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, input_dim) -> (B, latent_dim)."""
        return self.net(x)


class Decoder(nn.Module):
    """潜在表現から 28x28 の画像ベクトルを復元するデコーダ."""

    def __init__(self, latent_dim: int = 3, hidden_dim: int = 64, output_dim: int = IMAGE_SIZE) -> None:
        super().__init__()
        self.net: nn.Sequential = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """(B, latent_dim) -> (B, output_dim)."""
        return self.net(z)
