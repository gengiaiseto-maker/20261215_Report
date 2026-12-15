"""LitAutoEncoder の学習実行エントリーポイント."""

from pathlib import Path
from typing import Any

import lightning as L
import yaml

from pl_autoencoder.data.datamodule import get_mnist_dataloader
from pl_autoencoder.models.components import Decoder, Encoder
from pl_autoencoder.models.lit_autoencoder import LitAutoEncoder
from pl_autoencoder.utils.seed import seed_everything

CONFIG_PATH: Path = Path(__file__).parent / "configs" / "config.yaml"


def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    """YAML 設定ファイルを読み込む."""
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    """シード固定 → データ / モデル初期化 → 学習を実行する."""
    cfg = load_config()
    seed: int = cfg.get("seed", 42)
    seed_everything(seed)

    data_cfg: dict[str, Any] = cfg["data"]
    model_cfg: dict[str, Any] = cfg["model"]
    trainer_cfg: dict[str, Any] = cfg["trainer"]

    train_loader = get_mnist_dataloader(
        data_dir=data_cfg["data_dir"],
        batch_size=data_cfg["batch_size"],
        num_workers=data_cfg["num_workers"],
        seed=seed,
    )
    encoder = Encoder(hidden_dim=model_cfg["hidden_dim"], latent_dim=model_cfg["latent_dim"])
    decoder = Decoder(latent_dim=model_cfg["latent_dim"], hidden_dim=model_cfg["hidden_dim"])
    autoencoder = LitAutoEncoder(encoder=encoder, decoder=decoder, lr=model_cfg["lr"])

    trainer = L.Trainer(
        limit_train_batches=trainer_cfg["limit_train_batches"],
        max_epochs=trainer_cfg["max_epochs"],
        deterministic=True,
    )
    trainer.fit(model=autoencoder, train_dataloaders=train_loader)


if __name__ == "__main__":
    main()
