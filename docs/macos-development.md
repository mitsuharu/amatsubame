# macOS 開発・Metal 最適化ガイドライン

このドキュメントは、`amatsubame` の macOS 対応（Apple Silicon / `MetalBackend`）を進める際に常に守るブランチ運用・CI 節約・検証・ベンチマークのルールを定義します。

---

## 1. ブランチ運用と PR 粒度

- **統合ブランチ**: macOS 対応および Metal 最適化の開発は、既存プラットフォーム（Linux / Windows / Vulkan）への影響を切り離して検証するため、専用の統合ブランチ（`feature/macos-support`）へ集約して進める。
- **PR 粒度**: Vulkan 最適化フェーズのような 1 カーネル単位の極小 PR ではなく、以下のマイルストーン／機能群単位である程度大きくまとまった PR を統合ブランチ向けに作成する。
  1. ビルド基盤・CI ランナー制御・開発ルール整備・ベースライン計測
  2. `AmatsubameMetal` / `MetalBackend` コア実装・CLI / Studio 配線・Tier 1/3 数値一致テスト・実モデル稼働確認
  3. Apple Silicon / Metal 最適化（SIMD-group 量子化 GEMV、`simdgroup_matrix` / TensorOps Prefill、融合カーネル、Unified Memory ゼロコピー最適化、実モデル比較ベンチマーク）
- **`main` への取り込み**: 統合ブランチ上で全テスト（Tier 1〜4）・実モデル稼働・パフォーマンス検証を完了したうえで、`feature/macos-support` → `main` の PR を作成して取り込む。

---

## 2. GitHub Actions `macos` ランナーの利用枠節約ルール

GitHub ホストの `macos-26` ランナーは Linux ランナーに比べて消費枠が大きい（10× 倍率・制限あり）ため、以下の運用を徹底する。

1. **CI トリガー条件**: `.github/workflows/ci.yml` の `macos` ジョブには `if: github.base_ref == 'main'` を設定し、`main` 向け PR でのみ実行する。
2. **統合ブランチ向け PR（`base: feature/macos-support`）**:
   - GitHub Actions 上では `ubuntu` と `windows` のみ実行し、既存プラットフォームへのコンパイル・テスト退行がないことを確認する。
   - macOS 側のビルド・ユニットテスト・Metal テストは **ローカルの Apple Silicon 実機** で実行し、結果を PR 説明に明記して担保する。
3. **`main` 向け PR（`base: main`）**:
   - 必ず GitHub Actions の `macos` ランナーを含む全ジョブ（`ubuntu` / `windows` / `macos`）の実行完了と成功を待ってからマージする。

---

## 3. ローカル macOS 検証手順

統合ブランチ向け PR を作成する前に、ローカル Apple Silicon 実機で以下をすべて確認する。

```sh
# 1. デバッグ / リリースビルド（警告・エラーゼロ）
swift build
swift build -c release

# 2. Tier 1 ユニットテスト（Tiny Qwen4 CPU E2E 含む）
swift test

# 3. Tier 3 Metal テスト（AmatsubameMetal 導入後）
AMATSUBAME_RUN_METAL_TESTS=1 swift test --filter MetalTests

# 4. フォーマット・空白チェック
swift format lint --strict --recursive Sources Tests
git diff --check
```

---

## 4. 実モデル検証 & ベンチマーク比較条件（Tier 4）

macOS（Apple Silicon）での実モデル検証・性能比較は、以下のクリーン条件で統一して [docs/performance.md](performance.md) へ記録する。

- **ビルド条件**: `swift build -c release`、診断用環境変数（`AMATSUBAME_PROFILE` / `AMATSUBAME_GPU_TIMING` / `AMATSUBAME_METAL_VALIDATION` 等）はすべて解除。
- **対象モデル（GGUF）**:
  - `unsloth/Qwen4-35B-A3B-GGUF` — `UD-IQ2_M`（2 分割 GGUF、本体 ~13.3 GB + Engram 11.5 GB）
  - `unsloth/Qwen4-35B-A3B-GGUF` — `UD-Q4_K_M`（2 分割 GGUF、本体 ~21.2 GB + Engram 11.5 GB）
- **比較ベースライン**:
  - **Unsloth Desktop 同梱 `llama.cpp`（Metal）**: `~/.unsloth/llama.cpp/build/bin/llama-bench`（同一 GGUF、`-fa 1 -ctk f16 -ctv f16`、同一プロンプト長・生成長）
  - **Unsloth Desktop 同梱 `mlx_lm`（参考・MLX モデル利用時）**: `~/.unsloth/studio/unsloth_studio/bin/mlx_lm.benchmark`
- **必須検証項目**:
  - `amatsubame inspect` によるモデル認識・メモリ見積り確認
  - 同一プロンプト・Greedy での出力テキスト正常性および CPU / Metal / MTP 出力一致確認
  - ロード時間・`pp64` / `pp256` / `pp2048` / `pp4096`・`tg64 @ d=64` / `tg64 @ d=2048` / `tg32 @ d=4096`・MTP `draft=3`・ホスト RSS / Metal 割り当てメモリの計測
