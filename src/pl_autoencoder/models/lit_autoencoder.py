"""LitAutoEncoder (LightningModule) の定義."""

import lightning as L
import torch
from torch import nn
from torch.nn import functional as F


class LitAutoEncoder(L.LightningModule):
    """Encoder / Decoder を組み合わせた MNIST 用 AutoEncoder."""

    def __init__(self, encoder: nn.Module, decoder: nn.Module, lr: float = 1e-3) -> None:
        super().__init__()
        self.encoder: nn.Module = encoder
        self.decoder: nn.Module = decoder
        self.lr: float = lr
        self.save_hyperparameters(ignore=["encoder", "decoder"])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """入力画像を再構成したテンソル (B, 784) を返す."""
        x = x.view(x.size(0), -1)
        return self.decoder(self.encoder(x))

    def training_step(self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> torch.Tensor:
        """再構成誤差 (MSE) を計算してスカラー損失を返す."""
        x, _ = batch
        x = x.view(x.size(0), -1)
        z = self.encoder(x)
        x_hat = self.decoder(z)
        loss = F.mse_loss(x_hat, x)
        self.log("train_loss", loss)
        return loss

    def configure_optimizers(self) -> torch.optim.Optimizer:
        """Adam オプティマイザを返す."""
        return torch.optim.Adam(self.parameters(), lr=self.lr)
