FROM debian:bookworm-slim

RUN apt-get update && apt-get install -y \
    git \
    curl \
    tmux \
    && rm -rf /var/lib/apt/lists/*

# uv をマルチステージビルドで取得
COPY --from=ghcr.io/astral-sh/uv:0.13.3 /uv /uvx /bin/
