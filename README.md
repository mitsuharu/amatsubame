# amatsubame

Swift 6.x で一から設計・開発する、クロスプラットフォーム対応のローカル LLM 推論エンジンです。
最初のターゲットモデルは **`Qwen4-35B-A3B`**（テキスト推論優先）とし、**64 GB RAM + 12 GB VRAM（RTX 4070）** クラスのコンシューマ環境で快適に動かすための階層オフロードと Vulkan Compute バックエンドを独自設計します。

あわせて、LLM 推論エンジンの内部構造（量子化、Hybrid Attention、Hyper-Connections、MoE、Engram/PLE オフロード、GPU カーネル、OpenAI 互換ストリーミング API）を実装しながら学べる教材（`docs/learn/`）として整備します。

## 主な特徴（設計目標）

- **Swift 6.x クロスプラットフォーム**: Linux（Ubuntu 26.04 LTS）・Windows を主対象、macOS 任意対応（`MetalBackend` を後から差し替え可能な設計）。
- **抽象化された演算バックエンド（`ComputeBackend`）**:
  - 参照実装の `CPUBackend`
  - 主軸の `VulkanBackend`（起動時の Capability 判定で、標準 Compute Shader → `VK_KHR_cooperative_matrix` / FP8 → 将来の FP4 経路へ自動切替）
- **Qwen4 固有構造へのネイティブ対応**:
  - 4 ストリーム Hyper-Connections（`hc_count=4`）
  - Hybrid Attention 40 層（GatedDeltaNet 線形アテンション 30 層 + Qwen Sparse Attention 10 層）
  - 256 エキスパート MoE（Top-8 + Shared Expert）
  - Layer 1 の Engram / PLE（Per-Layer Embedding、約 20.5B）の RAM / mmap オフロード
  - MTP（Multi-Token Prediction）による投機的デコード（後続フェーズ）
- **CLI ファースト + OpenAI 互換サーバー**: `inspect` / `run` / `serve` / `bench` を提供し、`/v1/chat/completions`（SSE ストリーミング）と `/v1/models` に対応。

## ドキュメント

- [docs/setup.md](docs/setup.md): 開発環境構築・必要パッケージ一覧（Ubuntu / Windows / Python 検証環境）
- [docs/architecture.md](docs/architecture.md): アーキテクチャ設計、`Qwen4-35B-A3B` 実仕様、`ComputeBackend`・`VulkanBackend`・オフロード設計
- [docs/roadmap.md](docs/roadmap.md): PR 分割ロードマップ（PR #1 から順）とテスト計画
- [AGENTS.md](AGENTS.md): 開発ルール（Git / PR / CI / テスト / モデル使い分け方針）

## 必要環境（概要）

詳しいインストール手順と確認コマンドは [docs/setup.md](docs/setup.md) を参照してください。

### Ubuntu 26.04 LTS（主開発環境）

| カテゴリ | 必要なツール・パッケージ | 用途 |
| --- | --- | --- |
| Swift ツールチェーン | `swiftly` + Swift `6.4.x`（例: `6.4.4`） | 本体のビルド・テスト・フォーマット |
| Vulkan 開発環境 | `libvulkan-dev`, `vulkan-tools`, `vulkan-validationlayers` | Vulkan C ヘッダ、検証レイヤー、`vulkaninfo` |
| シェーダーコンパイラ | `glslc`（または `glslang-tools`）, `spirv-tools` | GLSL Compute Shader → SPIR-V コンパイル・検証 |
| ソフトウェア Vulkan（CI/検証用） | `mesa-vulkan-drivers`（Lavapipe `lvp_icd.json`） | GPU なし環境での Vulkan シェーダーテスト |
| ビルド補助ツール | `clang`, `cmake`, `ninja-build`, `pkg-config` | C 相互運用・パッケージ検出 |
| NVIDIA ドライバ | NVIDIA Linux Driver（Vulkan 1.3/1.4 対応） | RTX 4070 実機での Vulkan 実行 |
| Python 検証環境（Tier 2 用） | `uv`, Python `3.12`（`.venv`）, `torch`, `safetensors`, `tiktoken`, `huggingface_hub` | Tiny モデル生成・PyTorch Golden Parity 検証 |
| Git / GitHub | `git`, `gh` | PR ベース開発・CI 確認 |

### Windows（クロスプラットフォーム対応対象）

| カテゴリ | 必要なツール・パッケージ | 用途 |
| --- | --- | --- |
| Swift ツールチェーン | Swift `6.4.x` for Windows + Visual Studio Build Tools（MSVC） | Windows 向けビルド・テスト |
| Vulkan SDK | LunarG Vulkan SDK（`VULKAN_SDK`、`glslc.exe` 同梱） | Vulkan ヘッダ・ライブラリ・SPIR-V コンパイル |

## クイックスタート（PR #1 導入後）

```sh
# ビルド
swift build

# Tier 1 テスト（CPU ユニットテスト + Tiny Qwen4 E2E）
swift test

# Tier 3 テスト（Vulkan / RTX 4070）
AMATSUBAME_RUN_VULKAN_TESTS=1 swift test --filter VulkanTests
```

## ライセンス

[MIT](LICENSE)
