# PyTorch Lightning Assignment

講義「人工知能応用特論Ⅰ」期末課題：PyTorch Lightning チュートリアルのリファクタリングと再現性構築

PyTorch Lightning 公式 15 分チュートリアル（MNIST AutoEncoder）をベースに、
`src` レイアウト・`uv`・`Ruff`・`pytest`・Dev Container を用いて再現性の高いコードベースへ再構成したものです。

## ディレクトリ構成

```text
.
├── .devcontainer/          # Dev Container 設定 (Dockerfile, devcontainer.json)
├── configs/config.yaml     # ハイパーパラメータ設定
├── src/pl_autoencoder/
│   ├── models/             # Encoder / Decoder, LitAutoEncoder
│   ├── data/               # MNIST DataLoader
│   └── utils/              # 乱数シード固定
├── tests/test_models.py    # LitAutoEncoder の損失・形状テスト
├── train.py                # 学習実行エントリーポイント
├── pyproject.toml          # 依存関係 & Ruff 設定
└── uv.lock                 # ロックファイル
```

## 環境構築 (Dev Container / uv)
1. VS Code で本リポジトリを開き、`Reopen in Container` を選択します。
2. コンテナ起動後、依存関係を同期します：
   ```bash
   uv sync
   ```

## テスト実行 (pytest)
モデルの順伝播・損失計算（形状検証）の単体テストを実行します：
```bash
uv run pytest
```

## 静的解析・自動整形 (Ruff)
```bash
uv run ruff check
uv run ruff format
```

## 学習実行 (train.py)
モデルの実験学習を動かします：
```bash
uv run train.py
```

ハイパーパラメータ（シード値・バッチサイズ・学習率など）は `configs/config.yaml` で変更できます。
シード値は `seed_everything(42)` により `random` / `numpy` / `torch` で一元的に固定されます。
