import pytest
import torch

from pl_autoencoder.models.components import Decoder, Encoder
from pl_autoencoder.models.lit_autoencoder import LitAutoEncoder


@pytest.fixture
def autoencoder_model() -> LitAutoEncoder:
    """テスト用の LitAutoEncoder インスタンスを生成するフィクスチャ"""
    encoder = Encoder()
    decoder = Decoder()
    return LitAutoEncoder(encoder=encoder, decoder=decoder)


def test_lit_autoencoder_training_step_shape(autoencoder_model: LitAutoEncoder) -> None:
    """training_step の損失計算結果がスカラーテンソル(shape=[])であることを検証する"""
    # Arrange (準備)
    batch_size = 4
    dummy_x = torch.randn(batch_size, 1, 28, 28)
    dummy_y = torch.zeros(batch_size, dtype=torch.long)
    batch = (dummy_x, dummy_y)

    # Act (実行)
    loss = autoencoder_model.training_step(batch, batch_idx=0)

    # Assert (検証)
    assert isinstance(loss, torch.Tensor), "戻り値が torch.Tensor ではありません"
    assert loss.shape == torch.Size([]), f"損失の形状がスカラーではありません: {loss.shape}"
    assert not torch.isnan(loss), "損失の値が NaN です"
    assert not torch.isinf(loss), "損失の値が Inf です"


def test_lit_autoencoder_forward_shape(autoencoder_model: LitAutoEncoder) -> None:
    """forward の出力が (B, 784) の再構成テンソルであることを検証する"""
    # Arrange
    batch_size = 4
    dummy_x = torch.randn(batch_size, 1, 28, 28)

    # Act
    x_hat = autoencoder_model(dummy_x)

    # Assert
    assert x_hat.shape == torch.Size([batch_size, 28 * 28])


def test_encoder_decoder_shapes() -> None:
    """Encoder / Decoder の潜在表現・再構成の形状を検証する"""
    # Arrange
    encoder = Encoder(latent_dim=3)
    decoder = Decoder(latent_dim=3)
    x = torch.randn(2, 28 * 28)

    # Act
    z = encoder(x)
    x_hat = decoder(z)

    # Assert
    assert z.shape == torch.Size([2, 3])
    assert x_hat.shape == x.shape


def test_configure_optimizers_returns_adam(autoencoder_model: LitAutoEncoder) -> None:
    """configure_optimizers が指定学習率の Adam を返すことを検証する"""
    # Act
    optimizer = autoencoder_model.configure_optimizers()

    # Assert
    assert isinstance(optimizer, torch.optim.Adam)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(1e-3)
