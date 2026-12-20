# amatsubame

Swift 6.x で一から設計・開発する、クロスプラットフォーム対応のローカル LLM 推論エンジンです。
最初のターゲットモデルは **`Qwen4-35B-A3B`**（テキスト推論優先）とし、**64 GB RAM + 12 GB VRAM（RTX 4070）** クラスのコンシューマ環境で快適に動かすための階層オフロードと Vulkan Compute バックエンドを独自設計します。

あわせて、LLM 推論エンジンの内部構造（量子化、Hybrid Attention、Hyper-Connections、MoE、Engram/PLE オフロード、GPU カーネル、OpenAI 互換ストリーミング API）を実装しながら学べる教材（`docs/learn/`）として整備します。

## 主な特徴

- **Swift 6.x クロスプラットフォーム**: Linux（Ubuntu 26.04 LTS）・Windows を主対象、macOS 任意対応（将来 `MetalBackend` を差し替え可能）。
- **抽象化された演算バックエンド（`ComputeBackend`）**:
  - 参照実装の `CPUBackend`（F32 / BF16 / FP16 / GGML `Q8_0`・`Q4_K`・`Q5_K`・`Q6_K`・`IQ4_NL` 対応）
  - 主軸の `VulkanBackend`（起動時 Capability 判定で、標準 Compute Shader → `VK_KHR_cooperative_matrix` / FP8 → 将来の FP4 経路へ自動切替）
- **Qwen4 固有構造へのネイティブ対応**:
  - 4 ストリーム Hyper-Connections（`hc_count=4`）
  - Hybrid Attention 40 層（GatedDeltaNet 線形アテンション 30 層 + Qwen Sparse Attention 10 層）
  - 256 エキスパート MoE（Top-8 + Sigmoid ゲート付き Shared Expert）
  - Layer 1 の Engram / PLE（約 20.5B）のゼロ VRAM（RAM / mmap）オフロード
  - Safetensors（Tiny Qwen4 / 公式モデル）＋ Qwen4 限定 GGUF v3 ローダー（`unsloth/Qwen4-35B-A3B-GGUF` `UD-Q4_K_XL` 対応）
- **CLI ファースト + OpenAI 互換サーバー**: `inspect` / `run` / `serve` / `bench` を順次実装。

## 開発環境の構築（導入ガイド）

詳細なチェック表やトラブルシューティングは [docs/setup.md](docs/setup.md) も参照してください。

### 1. Ubuntu 26.04 LTS（主開発環境）

#### (1) システムパッケージ（Vulkan 開発・シェーダーコンパイラ・C ビルド補助）

```sh
sudo apt update
sudo apt install -y \
  libvulkan-dev \
  vulkan-tools \
  vulkan-validationlayers \
  glslc \
  glslang-tools \
  spirv-tools \
  mesa-vulkan-drivers \
  clang \
  cmake \
  ninja-build \
  pkg-config \
  binutils-gold \
  libcurl4-openssl-dev \
  libxml2-dev \
  libpython3-dev \
  libz3-dev \
  unzip
```

#### (2) Swift 6.4 ツールチェーン（`swiftly` によるユーザー領域導入）

```sh
mkdir -p /tmp/swiftly-install && cd /tmp/swiftly-install
# IPv6 環境でタイムアウトする場合は -4 で IPv4 を明示する
curl -4 -fsSL "https://download.swift.org/swiftly/linux/swiftly-$(uname -m).tar.gz" | tar -xz
./swiftly init --assume-yes --quiet-shell-followup --skip-install
source "${SWIFTLY_HOME_DIR:-$HOME/.local/share/swiftly}/env.sh"
swiftly install 6.4.4 --use --assume-yes
rm -rf /tmp/swiftly-install

# Ubuntu デスクトップの通常ターミナル（非ログイン bash）でも swift が見つかるよう ~/.bashrc に追記
if ! grep -q "swiftly/env.sh" ~/.bashrc; then
  echo 'if [ -f "$HOME/.local/share/swiftly/env.sh" ]; then . "$HOME/.local/share/swiftly/env.sh"; fi' >> ~/.bashrc
fi
source ~/.bashrc
```

#### (3) Python 検証環境（Tier 2 PyTorch Golden Parity 用・任意）

システム Python を汚さず `uv` でプロジェクト配下（`Tools/reference/.venv`、Git 管理外）へ構築します。

```sh
uv venv --python 3.12 Tools/reference/.venv
uv pip install --python Tools/reference/.venv/bin/python torch safetensors numpy
# フィクスチャ再生成の例
Tools/reference/.venv/bin/python Tools/reference/generate_tiny_golden.py
```

#### (4) 導入確認コマンド

```sh
swift --version
swift format --version
vulkaninfo --summary
glslc --version
```

### 2. Windows（クロスプラットフォーム対応対象）

1. **Visual Studio Build Tools 2022 / 2026**（「C++ によるデスクトップ開発」+ Windows SDK）を導入。
2. **Swift 6.4.x for Windows** を公式インストーラまたは `winget install Swift.Toolchain` で導入。
3. **LunarG Vulkan SDK** を導入し、`VULKAN_SDK` と `glslc.exe` が PATH に通っていることを確認。

## クイックスタート（ビルド・テスト・実行）

```sh
# ビルド（デバッグ / リリース）
swift build
swift build -c release

# Tier 1 + Tier 2 テスト（全ユニットテスト + Tiny Qwen4 PyTorch Golden Parity）
swift test

# フォーマット検証
swift format lint --strict --recursive Sources Tests

# Tiny Qwen4 フィクスチャの検査・推論・ベンチマーク・OpenAI 互換 API サーバー（CPU / Vulkan）
swift run amatsubame inspect Tests/AmatsubameModelTests/Fixtures/tiny-qwen4
swift run amatsubame run Tests/AmatsubameModelTests/Fixtures/tiny-qwen4 --tokens "1,17,42,7,128,2,19,88" --max-tokens 4
swift run amatsubame run Tests/AmatsubameModelTests/Fixtures/tiny-qwen4 --backend vulkan --tokens "1,17,42,7,128,2,19,88" --max-tokens 4
swift run amatsubame run Tests/AmatsubameModelTests/Fixtures/tiny-qwen4 --backend vulkan --tokens "1,17,42,7,128,2,19,88" --max-tokens 4 --speculative --draft-tokens 3
swift run amatsubame bench Tests/AmatsubameModelTests/Fixtures/tiny-qwen4 --backend vulkan --offload-slabs 4 --kv-precision q8 --prompt-tokens 8 --decode-tokens 8
swift run amatsubame serve Tests/AmatsubameModelTests/Fixtures/tiny-qwen4 --backend vulkan --kv-precision q8 --port 8080
# ブラウザで http://127.0.0.1:8080/ を開くとチャット & メトリクス Web GUI が利用できます

# 実 GGUF モデル（--ple Engram 併用）の検査例
swift run amatsubame inspect /path/to/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --ple /path/to/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file
```

## ドキュメント・学習教材

- [docs/setup.md](docs/setup.md): 開発環境構築・必要パッケージ一覧とトラブルシューティング
- [docs/architecture.md](docs/architecture.md): アーキテクチャ設計、`Qwen4-35B-A3B` 実仕様、`ComputeBackend`・`VulkanBackend`・3 階層オフロード設計
- [docs/roadmap.md](docs/roadmap.md): PR 分割ロードマップ（PR #1〜#25+）と推奨モデル区分
- [AGENTS.md](AGENTS.md): 開発ルール（Git / PR / CI / テスト / モデル使い分け方針）
- `docs/learn/`: PR と同期した技術解説シリーズ（`00-engine-overview.md` 〜 `23-minimal-web-gui-and-telemetry.md`）

## ライセンス

[MIT](LICENSE)
