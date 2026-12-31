# 開発・導入ガイド（セットアップ手順）

このドキュメントでは、`amatsubame` の開発・検証に必要なパッケージとツールチェーンの導入手順をまとめています。

## 1. 開発マシンの確認結果（Ubuntu 26.04 LTS）

初期確認時点のローカル環境と不足項目は以下のとおりです。

| 項目 | 現在の状態 | 必要アクション |
| --- | --- | --- |
| OS / Kernel | Ubuntu 26.04.1 LTS (`resolute`), Linux 7.0 | OK |
| CPU / RAM | AMD Ryzen 7 5700X (16スレッド), 64 GB RAM (空き 56 GiB) | OK |
| Disk | NVMe 468 GB（空き 392 GB） | OK（実モデル配置に十分） |
| GPU / Driver | GeForce RTX 4070 (12 GB VRAM), Driver `595.112.07` | OK |
| Vulkan Runtime / ICD | `libvulkan.so.1`, `nvidia_icd.json`, `lvp_icd.json` 導入済み | OK |
| `git` / `gh` / `uv` | `git 2.53.0`, `gh 2.46.0`（認証済み）, `uv 0.13.5` | OK |
| **Swift 6.x** | **未導入** | **要導入（`swiftly` + Swift 6.4.4）** |
| **Vulkan 開発パッケージ** | **未導入**（ヘッダ・`vulkaninfo`・`glslc` なし） | **要導入（apt）** |
| **C ビルドツール** | **`clang` / `cmake` / `ninja-build` 未導入** | **要導入（apt）** |
| **Python 検証用 `.venv`** | **`torch` 等未導入**（システム Python は 3.14.4） | **要導入（`uv` で Python 3.12 環境）** |

## 2. Ubuntu 26.04 LTS でのセットアップ手順

### 2.1 システムパッケージ（Vulkan / シェーダーコンパイラ / ビルド補助）

Vulkan C ヘッダ、検証レイヤー、SPIR-V コンパイラ（`glslc`）、Swift が利用する C/システム依存を一括導入します。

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

導入確認:

```sh
vulkaninfo --summary
glslc --version
pkg-config --modversion vulkan
```

`vulkaninfo --summary` に **NVIDIA GeForce RTX 4070**（Vulkan 1.3/1.4）と **llvmpipe（Lavapipe）** の両方が表示され、さらに以下で RTX 4070 の拡張機能（Cooperative Matrix / FP8 等）を確認できれば準備完了です。

```sh
vulkaninfo | grep -E "VK_KHR_cooperative_matrix|VK_EXT_shader_float8|VK_KHR_shader_float16_int8|VK_KHR_8bit_storage"
```

### 2.2 Swift 6.x ツールチェーンの導入（`swiftly` 推奨）

`swift.org` 公式で Ubuntu 26.04 向け **Swift 6.4.4** がリリースされています。ツールチェーン管理ツール `swiftly` 経由での導入を推奨します。

```sh
# swiftly のインストール（IPv6 環境でタイムアウトする場合は -4 を付与）
curl -4 -L https://download.swift.org/swiftly/linux/swiftly-$(uname -m).tar.gz | tar -xz
./swiftly init --quiet-shell-followup
source "${SWIFTLY_HOME_DIR:-$HOME/.local/share/swiftly}/env.sh"

# Swift 6.4.4（または最新の 6.4.x）をインストール
swiftly install 6.4.4
swiftly use 6.4.4
```

導入確認:

```sh
swift --version
swift format --version
```

> 注: Ubuntu デスクトップ環境では、`swiftly init` が `~/.profile` にのみ `env.sh` 読み込みを追記し、通常の非ログイン対話シェル（GNOME Terminal 等）が読む `~/.bashrc` には追記されないことがあります。`コマンド 'swift' が見つかりません` と出る場合は、以下を実行して `~/.bashrc` に恒久反映してください。
>
> ```sh
> echo 'if [ -f "$HOME/.local/share/swiftly/env.sh" ]; then . "$HOME/.local/share/swiftly/env.sh"; fi' >> ~/.bashrc
> source ~/.bashrc
> ```

### 2.3 Python 検証環境のセットアップ（Tier 2 Golden Parity 用・任意）

システム Python（3.14.4）を汚さず、PyTorch リファレンス実行と Tiny モデル生成の再現性を保つため、`uv` でプロジェクト配下（`Tools/reference/.venv`、Git 管理外）に Python 3.12 仮想環境を作成します。

```sh
# PR #2 以降で Tools/reference/pyproject.toml を配置した後に実行
uv venv --python 3.12 Tools/reference/.venv
source Tools/reference/.venv/bin/activate
uv pip install torch safetensors tiktoken huggingface_hub numpy
```

> 理由: 2026 年 12 月時点でシステムの Python 3.14 よりも Python 3.12 の方が PyTorch / 科学計算系 wheel の互換性が高く安定しているためです。

## 3. Windows でのセットアップ手順（クロスプラットフォーム検証用）

1. **Visual Studio Build Tools 2022（または 2026）** で「C++ によるデスクトップ開発」と Windows SDK を導入します。
2. **Swift 6.4.x for Windows** を公式インストーラまたは `winget install Swift.Toolchain` で導入します。
3. **LunarG Vulkan SDK**（Windows 版）を導入し、環境変数 `VULKAN_SDK` が設定され `glslc.exe` が PATH に通っていることを確認します。
4. x64 Native Tools Command Prompt（または PowerShell）から以下で確認します。

```powershell
swift --version
glslc --version
vulkaninfo --summary
```

## 3.5 macOS（Apple Silicon / Metal）でのセットアップ手順

macOS 14 以降の Apple Silicon マシンでは、外部 Vulkan SDK や追加 SwiftPM 依存なしで標準の Xcode / Metal フレームワークのみでビルド・GPU 推論が可能です。

1. **Xcode 26 以降（Swift 6.3+）** と Command Line Tools を導入します。
2. リポジトリ直下でビルド・テスト・実モデル推論を実行します（MSL シェーダは `Bundle.module` から実行時コンパイルされるため追加ビルドツールは不要です）。

```sh
# ビルド（Release 推奨）
swift build -c release

# Tier 1 テスト + Tier 3 Metal テスト（Apple Silicon 実機）
AMATSUBAME_RUN_METAL_TESTS=1 swift test

# Metal バックエンドで推論・ベンチマーク（--backend auto で自動的に Metal を選択）
.build/release/amatsubame bench /path/to/Qwen4-35B-A3B-UD-IQ2_M-00001-of-00002.gguf --backend metal --prompt-tokens 256 --decode-tokens 64 --kv-precision f16
.build/release/amatsubame run /path/to/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf --backend auto --chat --prompt "Hello!"
```

macOS 向け開発ブランチ・CI 運用ルールは [docs/macos-development.md](macos-development.md) を参照してください。

## 4. 実モデルのダウンロード目安（Phase 4 以降・Tier 4 用）

Tier 1〜3 の開発・テストでは **実モデルのダウンロードは不要** です（数十 MB の Tiny Qwen4 モデルを使用します）。
Phase 4 以降で実モデル `Qwen4-35B-A3B` を検証する際の容量目安は以下のとおりです。

| リポジトリ / 形式 | サイズ目安 | 特徴 |
| --- | --- | --- |
| `unsloth/Qwen4-35B-A3B-GGUF`（`UD-Q4_K_XL` + Engram `IQ4_NL`） | 約 36.24 GB（本体 24.72 GB + Engram 11.52 GB） | llama.cpp / Unsloth Dynamic 3.1 量子化。Engram が別ファイル分離済み |
| `unsloth/Qwen4-35B-A3B-GGUF`（`UD-Q4_K_M` + Engram `IQ4_NL`） | 約 35.18 GB（本体 23.66 GB + Engram 11.52 GB） | 標準 Q4_K_M 相当 |
| `unsloth/Qwen4-35B-A3B-MLX-4bit`（Safetensors 4-bit Affine） | 約 35.46 GB | Safetensors 形式（`group_size=64`, Q4/Q5/Q8）。GGUF パーサ不要で直接読み込み可能 |
| `Qwen/Qwen4-35B-A3B-FP8`（公式 FP8 Safetensors） | 約 60.20 GB | 公式 E4M3 128×128 ブロック量子化（RTX 4070 ネイティブ FP8 検証向け） |
| `Qwen/Qwen4-35B-A3B`（公式 BF16 Safetensors） | 約 113.65 GB | 元重み（独自量子化・Golden 確認の原本） |

モデル配置先はリポジトリ外（例: `~/models/qwen4-35b-a3b/`）を推奨し、リポジトリ内には絶対にコミットしません。

## 5. トラブルシューティング

- **IPv6 環境で `curl` やダウンロードがタイムアウトする場合**: `curl -4` を付けて IPv4 を明示してください。
- **Lavapipe（ソフトウェア Vulkan）を明示指定してテストしたい場合**:
  ```sh
  VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json vulkaninfo --summary
  ```
- **Vulkan Validation Layer のログを確認したい場合**:
  ```sh
  AMATSUBAME_VULKAN_VALIDATION=1 swift test --filter VulkanTests
  ```
