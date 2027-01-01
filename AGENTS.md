# AGENTS.md

このリポジトリで作業するエージェント（と人）が常に守るルールです。設計・計画の詳細は [docs/architecture.md](docs/architecture.md) と [docs/roadmap.md](docs/roadmap.md)、環境構築と必要パッケージは [README.md](README.md) と [docs/setup.md](docs/setup.md) を参照してください。

## プロジェクト

- Swift 6.x で一から設計・実装するローカル LLM 推論エンジン `amatsubame` のリポジトリです（llama.cpp のクローンではありません）。最初のターゲットモデルは `Qwen4-35B-A3B`（テキスト推論優先）です。
- LLM 推論エンジンの内部構造を学ぶための教材も兼ねています。各 PR は「1 PR = 1 概念／1 機能」に保ち、PR 説明と `docs/learn/` に数式・設計意図・パフォーマンス上の意味を分かりやすく残します。

## 必須の制約

- 言語・ツールチェーン: Swift 6.x（Strict Concurrency 準拠）。
- 対応プラットフォーム: Linux（Ubuntu 26.04 LTS）・Windows・macOS（Apple Silicon / Metal）。macOS 向けの開発・ブランチ・CI 運用ルールは [docs/macos-development.md](docs/macos-development.md) に従う。
- バックエンド抽象化: すべての演算は `ComputeBackend` プロトコル越しに呼び出す。参照実装の `CPUBackend`、Linux/Windows 主軸の `VulkanBackend`、macOS 主軸の `MetalBackend` を差し替え可能に保ち、起動時の Capability 判定でカーネル経路を切り替える。
- 依存ライブラリの方針: 推論コア（テンソル表現、量子化、オフロード管理、Vulkan カーネル、モデルグラフ）は外部推論ランタイムに依存せず自前実装する。SwiftPM 依存は CLI 引数解析や HTTP サーバーなど周辺領域の最小限に留める。
- モデル仕様の裏取り: `Qwen4-35B-A3B` のハイパーパラメータ・テンソル名・形状・数式は推測で書かず、公式 `config.json`、テンソルヘッダ、および PyTorch リファレンス実装で必ず検証する。
- マルチモーダル（Vision）は初期フェーズの対象外とし、まずテキスト推論に集中する。

## 進め方

- `main` へ直接コミット・pushしない。作業用ブランチを作り、すべてPRで進める。
- 作業を始める前に、現在のブランチ、worktreeの状態、未コミットの変更を確認する。
- 自分の作業と無関係な変更は残す。作者の承認なしにreset・discard・上書きをしない。
- 1 PR = 1目的で、小さく保つ。
- 判断に迷う設計変更や、既存の方針から外れる変更は、マージせず作者（@mitsuharu）に確認する。

### AI モデルの使い分け方針（トークン節約と品質の両立）

- Google AI Pro のトークン節約のため、作業内容に応じてモデルを使い分ける。
  - **設計・高難度タスク（Neon を使用）**: アーキテクチャ設計、データ構造・メモリ/オフロード設計、Qwen4 固有数式（Hyper-Connections、GatedDeltaNet、Qwen Sparse Attention、Engram/PLE、MTP）の実装、Vulkan Compute Shader / Cooperative Matrix 最適化、難所のデバッグ、重要レビュー。
  - **定型・実装タスク（他の軽量・標準モデルを使用）**: 確定済み設計に沿ったボイラープレート実装、ユニットテスト追加、CLI サブコマンドや設定パーサの肉付け、ドキュメントの軽微な修正、CI 整備。
- **品質と開発内容を最優先**とする。設計の整合性や数値精度に不安がある場合、または手戻りが増えそうな場合は、トークン節約より品質を優先して Neon で実施する。
- PR ロードマップ（[docs/roadmap.md](docs/roadmap.md)）に各 PR の推奨モデル区分を併記する。

### Phase 単位開発の統合ブランチ運用（`macos` ランナー節約ルール）

GitHub Actions の `macos` ランナー利用枠（Linux 比 10× 消費・制限あり）を節約するため、**Phase 単位で機能追加や最適化を進める場合**は、プラットフォーム（Vulkan / Metal / 共通コア等）を問わず以下のブランチ運用を徹底する。

- **Phase 専用の統合ブランチを切る**:
  - Phase 着手時に `main` から Phase 用の統合ブランチ（例: `feature/phase37-<内容>`、`feature/macos-support` 等）を作成する。
  - Phase 内の各 PR は `main` ではなく **その Phase 統合ブランチ向け（`--base feature/phase...`）** に作成してレビュー・CI・マージを進める。
- **GitHub Actions `macos` ランナーの節約**:
  - `.github/workflows/ci.yml` の `macos` ジョブは `if: github.base_ref == 'main'` で `main` 向け PR のみ実行する。
  - Phase 統合ブランチ向けの中間 PR では CI の `ubuntu` / `windows` ジョブで非退行を確認し（macOS 側の変更を含む場合はローカル Mac 実機でビルド・テスト・実モデル検証を担保する）、`macos` ランナー枠を消費しない。
  - Phase 完了後、**Phase 統合ブランチ → `main` の統合 PR** を作成し、この時点で必ず `ubuntu` / `windows` / `macos` の全ジョブ完了・成功を待ってからマージする。
- **例外（直接 `main` 向け PR で進めてよい作業）**:
  - **ドキュメントのみの更新**（`docs/*`、`README.md`、`AGENTS.md` 等 — `ci.yml` の `paths-ignore` 対象）。
  - **リリース更新作業**（`chore/release-X.Y.Z` のバージョン更新 PR 等）。
- macOS / Metal 固有の PR 粒度やローカル実機検証手順の詳細は [docs/macos-development.md](docs/macos-development.md) を参照する。

### ブランチ・コミット・PR

- ブランチ名: `feature/<内容>`, `fix/<内容>`, `docs/<内容>`, `ci/<内容>`, `refactor/<内容>`, `chore/<内容>`
- コミットは目的・機能ごとに分ける。1コミットにテストと実装を含めてよいが、無関係な変更を混ぜない。各コミットが単体で目的を説明できるようにする。
- コミットメッセージはConventional Commits形式（`feat:`, `fix:`, `docs:`, `test:`, `ci:`, `refactor:`, `chore:`）。本文は日本語でよい。
- エージェントがコードの作成・変更またはコミットを行った場合は、コミットメッセージ末尾に空行を挟んで `Co-authored-by: <エージェント名> <メールアドレス>` を必ず付ける。名前は実際に作業したエージェント自身の名前とし、メールアドレスはそのエージェント用のものを使う（例: `Co-authored-by: Antigravity <noreply@google.com>`）。マージコミットにも付け、コミット前に付け忘れがないことを確認する。
- PRの説明には「目的」「変更内容」「テスト内容」「要確認事項」を書く。加えて、学習教材として重要な PR では「数式・設計意図・パフォーマンス上の意味」を簡潔に添え、詳細は `docs/learn/` へリンクする。
- UI・画面（Web GUI、デスクトップアプリ画面、ビジュアル表示等）を追加・変更する PR を作成する際は、実際の画面を確認できるスクリーンショット等の画像を PR 概要欄へ添付する（`gh` CLI 等を活用）。

### マージ

- 初期開発フェーズでは、CI がすべて成功し、差分全体を読み直したセルフレビューで問題がないことを確認できれば、エージェントの判断でマージしてよい（判断に迷う設計変更や既存の方針から外れる変更がある PR はマージせず作者（@mitsuharu）に確認する）。
- squashではなく、コミット単位の履歴が残るmerge commitでマージし、マージコミットにも `Co-authored-by` を付ける。

### 取り消しにくい操作

- タグ、GitHub Release、パッケージの公開、force push、ブランチの削除など、公開されて取り消しにくい操作は、行う前に作者に確認する。
- リリース作業の手順（バージョン一元管理・タグ付け・プリビルド配布の確認）は [docs/release.md](docs/release.md) に従う。

## コメントとコミットメッセージ

何をどこに書くかを分ける。

| 書く場所 | 伝えること |
| --- | --- |
| コード | How（どう実現しているか）。コード自体で読み取れるように書く |
| テストコード | What（何を保証するか）。テスト名と本文で仕様が分かるように書く |
| コミットメッセージ | Why（なぜこの変更をしたか） |
| コードコメント | Why not（なぜ他の書き方をしなかったか）。自明な処理の説明は書かない |

- 説明文・コメント・ドキュメントは日本語で書く。識別子、パス、コマンドは英語表記のままにする。
- 設定ファイル（CIのワークフローなど）にも、選んだ値と採らなかった選択肢の理由を日本語のコメントで残す。

## テスト

- 追加・変更した振る舞いにはテストを書く。Swift Testing を使用する。
- 正常系だけでなく、エラー、境界値、並行処理・非同期オフロード・キャッシュ競合のケースを含める。
- 実時間、実行順、外部サービス（Hugging Face へのネットワーク通信など）に依存するフレーキーなテストを入れない。
- テストは 4 層構成で運用する（詳細は [docs/architecture.md](docs/architecture.md) を参照）。
  - **Tier 1（毎 PR・CI 必須）**: ユニットテストおよび Tiny Qwen4 互換モデルによる CPU End-to-End テスト（GPU・外部モデル DL 不要）。
  - **Tier 2（数値一致 / Golden Parity）**: PyTorch リファレンス出力との許容誤差比較（CPU / Vulkan）。
  - **Tier 3（Vulkan テスト）**: Ubuntu CI の Lavapipe によるシェーダー検証、およびローカル RTX 4070 実機での統合テスト。
  - **Tier 4（実モデルスモーク＆ベンチマーク）**: マイルストーン単位で実モデル（`Qwen4-35B-A3B` Q4 相当）の出力・TTFT・tokens/s・VRAM/RAM を手動計測。

## GitHub Actions

- サードパーティを含むすべてのアクションは、タグではなくコミットの完全なSHAで固定し、行末にバージョンをコメントで書く。

  ```yaml
  - uses: actions/checkout@<40桁のSHA> # v<バージョン>
  ```

- SHAは推測で書かず、公式リポジトリのリリースタグから確認する（例: `gh api repos/<owner>/<repo>/git/ref/tags/<tag>`、`git ls-remote --tags https://github.com/<owner>/<repo>`。注釈付きタグの場合は指すコミットまでたどる）。
- アクションを更新するときは、SHAとコメントのバージョンを同時に更新する。
- アクションの更新はDependabot（`.github/dependabot.yml` の `github-actions`、月1回）に任せる。新しい依存のエコシステムを追加したら、同じファイルに設定を足す。
- PRを検証するCIは `pull_request` の `types: [opened, synchronize, reopened]` で起動し、`push` トリガーは付けない。必要なら `paths` で対象のファイルを絞る。
- 同じPRで重複して走らないよう、workflowには次の `concurrency` を付ける。

  ```yaml
  concurrency:
    group: ci-${{ github.workflow }}-${{ github.ref }}
    cancel-in-progress: true
  ```

- PRのCIは軽く保つ。成果物の公開やReleaseの作成はPRのCIから行わない。
- キャッシュのキーには、出力の互換性を左右する値（ツールチェーンのバージョン、依存のロックファイル、関連するスクリプトなど）をすべて含める。
- runnerイメージやツールチェーンのバージョンは推測で書かず、[actions/runner-images](https://github.com/actions/runner-images) などの公開情報で確認する。

## よく使うコマンド

> 注: Vulkan / Lavapipe テストは PR #15（`CVulkan` / `AmatsubameVulkan` 導入）以降で有効になります。

```sh
# ビルド（デバッグ / リリース）
swift build
swift build -c release

# Tier 1 ユニットテスト + Tiny モデル CPU テスト
swift test

# Tier 3 Vulkan テスト（ソフトウェア Vulkan / Lavapipe）
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json AMATSUBAME_RUN_VULKAN_TESTS=1 swift test --filter VulkanTests

# Tier 3 Vulkan テスト（ローカル RTX 4070 実機）
AMATSUBAME_RUN_VULKAN_TESTS=1 swift test --filter VulkanTests

# Tier 3 Metal テスト（ローカル Apple Silicon 実機）
AMATSUBAME_RUN_METAL_TESTS=1 swift test --filter MetalTests

# フォーマット確認（Swift 6 同梱の swift format）
swift format lint --recursive Sources Tests

# コミット前の空白・改行チェック
git diff --check
```

## 検証

- コミットの前に `git diff --check` を実行する。
- PRを作る前に差分全体を読み直し、不要なファイル、生成物、機密情報（および巨大なモデル重みファイル）が含まれていないことを確かめる。
- 外部のツールやCLIの仕様を書くときは、推測せず公式ドキュメントを確認する。
- 完了を報告するときは、実施した検証と未実施の項目を区別する。

## ドキュメント

- 利用者向けの手順、仕様、対応バージョン、設定項目が変わったら、READMEなどの関連ドキュメントを同じPRで更新する。
- Phase 完了およびリリース（`vX.Y.Z`）時は、必ず [docs/roadmap.md](docs/roadmap.md) へ完了した Phase・変更内容・PR 番号・バージョンタグを追記し、あわせて [README.md](README.md) と公式サイト（`site/`）の導入手順・バージョン表記に漏れがないことを確認する（詳細は [docs/release.md](docs/release.md)）。
- 推論速度・メモリ使用量・GPU 同期回数などパフォーマンスに影響する変更・改善 PR では、Release ビルドかつ診断用環境変数（`AMATSUBAME_VULKAN_VALIDATION` / `AMATSUBAME_PROFILE` / `AMATSUBAME_GPU_TIMING`）を解除したクリーン条件で実測し、PR 概要と [docs/performance.md](docs/performance.md) の両方を同じ PR で更新する。
- 学習用の技術解説は `docs/learn/` に番号付き（例: `docs/learn/01-safetensors-and-mmap.md`）で蓄積する。
- 機能固有の詳細は `docs/` などの別ファイルに置き、このファイルからリンクする。このファイルにはどの作業でも守るルールだけを書く。
- 一時的な作業状態、進行中のPR番号、認証情報、一回限りのデバッグログはこのファイルに書かない。Gitの履歴、PR、issueに残す。

## 完了の定義（各PR共通）

- ビルド・テストが警告やエラーなく通り、CIがすべて成功している
- 追加・変更した振る舞いにテストがある
- 関連するドキュメント（必要に応じて `docs/learn/` や、パフォーマンス変更時の `docs/performance.md` を含む）が更新されている
- 差分に無関係な変更、生成物、機密情報が含まれていない
