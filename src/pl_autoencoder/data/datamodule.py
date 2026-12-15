"""MNIST DataLoader 生成処理."""

import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import MNIST


def get_mnist_dataloader(
    data_dir: str = "./data",
    batch_size: int = 64,
    num_workers: int = 0,
    seed: int | None = None,
) -> DataLoader:
    """MNIST 学習データの DataLoader を返す.

    Args:
        data_dir: データセットのダウンロード / 保存先ディレクトリ。
        batch_size: ミニバッチサイズ。
        num_workers: DataLoader のワーカー数。
        seed: シャッフル順を固定するための乱数シード (None の場合は torch のグローバル RNG を使用)。

    Returns:
        シャッフル済みの MNIST 学習用 DataLoader。
    """
    dataset = MNIST(data_dir, train=True, download=True, transform=transforms.ToTensor())
    generator: torch.Generator | None = None
    if seed is not None:
        generator = torch.Generator()
        generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        generator=generator,
    )
