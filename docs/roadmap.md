# amatsubame PR 分割ロードマップ（ドラフト）

各 PR は「**1 PR = 1 概念／1 機能**」の粒度で分割し、学習教材（`docs/learn/`）とテスト（Tier 1〜4）をセットで進めます。
また、Google AI Pro のトークン節約方針に基づき、各 PR に推奨モデル区分を併記します（品質・正確性を最優先とし、必要に応じて Neon を使用します）。

> **推奨モデル区分の目安**
> - **Neon**: 設計、複雑な数式・モデル層、Vulkan シェーダー／最適化、オフロード／並行制御、難所デバッグ
> - **標準/軽量**: 確定済み設計に沿った定型実装、パーサ、CLI 配線、CI、ドキュメント整備

---

## Phase 0: 土台・リポジトリ初期化・CI（最初の立ち上げ）

| PR | タイトル / 目的 | 主な成果物 | テスト | 学習教材 (`docs/learn/`) | 推奨モデル |
| --- | --- | --- | --- | --- | --- |
| **PR #1** | プロジェクト雛形・ルール・CI 基盤 | `Package.swift`（Swift 6.x）、各モジュール空骨組み、`AGENTS.md`、`CLAUDE.md`、`README.md`、`docs/`、`.github/workflows/ci.yml`（Ubuntu/Windows/macOS ビルド + CPU テスト）、`.github/dependabot.yml`、`LICENSE` | Tier 1（最小スモーク） | `00-engine-overview.md`（LLM 推論エンジンの全体像） | 標準/軽量（初期設計済み） |
| **PR #2** | コアデータ型と `Qwen4Config` パーサ | `AmatsubameCore`（`TensorShape`, `DType`, `QuantFormat`, `Qwen4Config`）、実モデル `config.json` 互換テスト | Tier 1 | `01-tensors-and-dtypes.md`（テンソル形状・BF16/FP16/Q4/FP8 のビット表現） | 標準/軽量 |
| **PR #3** | Safetensors mmap リーダーと `amatsubame inspect` | `AmatsubameWeights`（`WeightStore` プロトコル、ゼロコピー mmap Safetensors リーダー、複数シャード `index.json` 対応）、CLI `inspect` | Tier 1 | `02-safetensors-and-mmap.md`（mmap によるゼロコピー重み読み込み） | 標準/軽量（OS 差異部は Neon 確認） |

---

## Phase 1: トークナイザ + `ComputeBackend` + `CPUBackend` 参照実装

まず CPU 上で **Tiny Qwen4 互換モデル** を完全に動かし、PyTorch リファレンスと数値一致（Tier 2 Golden Parity）する「絶対に正しい基準」を作ります。

| PR | タイトル / 目的 | 主な成果物 | テスト | 学習教材 (`docs/learn/`) | 推奨モデル |
| --- | --- | --- | --- | --- | --- |
| **PR #4** | BPE トークナイザ & Qwen4 チャットエンコーダ | `AmatsubameTokenizer`（`tokenizer.json` / `tiktoken.model` 読み込み、BPE エンコード/デコード、`<\|im_start\|>` / `reasoning_effort` チャット整形） | Tier 1 | `03-bpe-and-chat-encoding.md`（バイトレベル BPE とチャットテンプレート） | 標準/軽量 |
| **PR #5** | `ComputeBackend` 抽象化と `CPUBackend` 基本演算 | `AmatsubameBackend` プロトコル、`AmatsubameCPU`（RMSNorm, Linear FP32/BF16, SiLU-Mul, Softmax, Embedding） | Tier 1 | `04-compute-backend-and-gemv.md`（推論の基本演算とメモリ帯域ボトルネック） | **Neon** |
| **PR #6** | PyTorch リファレンス & Tiny Qwen4 フィクスチャ生成ツール | `Tools/reference/`（Tiny Qwen4 定義、Safetensors 出力、各層の中間テンソル Golden 出力、再現可能な固定シード） | Tier 2 基盤 | `05-golden-parity-testing.md`（数値一致テストの設計と浮動小数点誤差） | **Neon** |
| **PR #7** | Hyper-Connections（4 ストリーム残差）実装 | `AmatsubameModel` に `HyperConnection`（`hc_count=4`, `hc_lowrank=256`, `block_inject`, 最終 `hyper_connection_mixer`）実装 | Tier 1 + 2 | `06-hyper-connections.md`（4 ストリーム残差と低ランク混合の数式） | **Neon** |
| **PR #8** | Qwen Sparse Attention（GQA + Partial MRoPE + Sigmoid Gate + Indexer） | 10 層 `full_attention` 実装、KV キャッシュ、Lightning Indexer（短文 Dense / 長文 Sparse 切替） | Tier 1 + 2 | `07-sparse-attention-and-mrope.md`（GQA・Partial RoPE・Lightning Indexer） | **Neon** |
| **PR #9** | GatedDeltaNet 線形アテンション（30 層） | Causal Conv1D + FP32 再帰状態更新（Prefill / Decode 両対応）+ 出力ゲート `in_proj_z` | Tier 1 + 2 | `08-gated-deltanet.md`（線形アテンションと固定長 SSM 状態の数式） | **Neon** |
| **PR #10** | MoE ルーター・Routed Experts・Shared Expert | Top-8 ルーティング、スタック 3D エキスパート実行、Sigmoid ゲート付き Shared Expert | Tier 1 + 2 | `09-mixture-of-experts.md`（疎な MoE と 35B/A3B の計算量構造） | **Neon** |
| **PR #11** | Engram / PLE（N-gram ハッシュ埋め込み） | Layer 1 の 2-gram/3-gram × 8 ヘッドハッシュ参照、128 シャード対応、`ple.{conv1d, key_proj, value_proj}` | Tier 1 + 2 | `10-engram-ple.md`（Engram N-gram テーブルと O(1) 参照の仕組み） | **Neon** |
| **PR #12** | Qwen4 全体グラフ統合・サンプラー・`amatsubame run`（Tiny CPU E2E） | 40 層（Tiny 4 層）接続、Greedy / Top-K / Top-P / Min-P サンプラー、CLI `run` | Tier 1 + 2 | `11-autoregressive-decoding.md`（Prefill と Decode、サンプリング戦略） | 標準/軽量（統合検証は Neon） |

> **マイルストーン 1 達成**: Tiny Qwen4 モデルが Swift CPU 上で PyTorch リファレンスと数値一致し、End-to-End テキスト生成できる状態！

---

## Phase 2: 量子化フォーマット（Q4 / FP8）と階層オフロード

| PR | タイトル / 目的 | 主な成果物 | テスト | 学習教材 (`docs/learn/`) | 推奨モデル |
| --- | --- | --- | --- | --- | --- |
| **PR #13** | 量子化カーネル（CPU）と Qwen4 限定 GGUF ローダー | `unsloth/Qwen4-35B-A3B-GGUF`（`UD-Q4_K_XL` 対象: `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`）の GGUF v3 パーサ・Qwen4 テンソル名マッピング・デクォンタイズ＆GEMV（および必要に応じ統一 Q4 パック変換） | Tier 1 + 2 | `12-quantization-and-gguf-blocks.md`（ブロック量子化・K-quant のビット構造と帯域トレードオフ） | **Neon** |
| **PR #14** | 階層オフロード基盤（`OffloadManager` + `ExpertLRUCache`） | Engram RAM/mmap 専用ローダー、MoE エキスパートの VRAM/RAM 階層管理と LRU キャッシュ（まず CPU シミュレーション＋統計カウンタ付きで徹底テスト） | Tier 1（並行/競合テスト含む） | `13-tiered-offloading.md`（12 GB VRAM + 64 GB RAM で 35B+20.5B を動かす設計） | **Neon** |

---

## Phase 3: `VulkanBackend`（ベース経路 → RTX 4070 高速経路）

| PR | タイトル / 目的 | 主な成果物 | テスト | 学習教材 (`docs/learn/`) | 推奨モデル |
| --- | --- | --- | --- | --- | --- |
| **PR #15** | `CVulkan` と Vulkan 初期化・Capability 判定・CI Lavapipe 接続 | `CVulkan`、`VulkanDevice`、バッファ確保・転送、Capability 検出（RTX 4070 / Lavapipe）、CI に Lavapipe テストジョブ追加 | Tier 3（Lavapipe + RTX 4070） | `14-vulkan-compute-basics.md`（Vulkan Compute の初期化・メモリ型・同期） | **Neon** |
| **PR #16** | SPIR-V シェーダービルド基盤と基本 Compute カーネル（Baseline） | `Shaders/compile.sh`、RMSNorm / SiLU-Mul / RoPE / FP32・FP16・Q4 GEMV シェーダーと CPU 数値一致検証 | Tier 3 | `15-glsl-compute-and-subgroups.md`（Workgroup、Shared Memory、Subgroup Reduction） | **Neon** |
| **PR #17** | Qwen4 固有 Vulkan カーネル（HC / GatedDeltaNet / Sparse Attention / MoE） | 全層を `VulkanBackend` 上で実行可能にし、Tiny Qwen4 の CPU vs Vulkan 出力一致を達成 | Tier 2 + 3 | `16-attention-and-ssm-on-gpu.md`（Flash-style Attention と GatedDeltaNet の GPU 実装） | **Neon** |
| **PR #18** | Vulkan + 階層オフロード統合（非同期 DMA + ハイブリッド CPU 実行） | Pinned Staging Ring による非同期転送、Hot Expert VRAM プール、Cold Expert の DMA / CPU ハイブリッド切替 | Tier 3（RTX 4070 実機重点） | `17-async-dma-and-hybrid-moe.md`（PCIe 転送隠蔽と CPU/GPU 協調 MoE） | **Neon** |
| **PR #19** | 高速経路: `VK_KHR_cooperative_matrix` & ネイティブ FP8（RTX 4070 最適化） | Prefill GEMM 向け Cooperative Matrix カーネル、FP8 E4M3 ブロック量子化カーネル、将来の FP4 経路インターフェース予約 | Tier 3（RTX 4070 実機） | `18-cooperative-matrix-and-fp8.md`（Tensor Core 活用と FP8 演算） | **Neon** |

> **マイルストーン 2 達成**: Tiny Qwen4 が Lavapipe（CI）および RTX 4070 実機（Vulkan）の両方で CPU 参照実装と数値一致して高速動作！

---

## Phase 4: 実モデル `Qwen4-35B-A3B` 稼働 & OpenAI API 互換サーバー

| PR | タイトル / 目的 | 主な成果物 | テスト | 学習教材 (`docs/learn/`) | 推奨モデル |
| --- | --- | --- | --- | --- | --- |
| **PR #20** | 実モデル `Qwen4-35B-A3B` Q4 結合検証 & `amatsubame bench` | 実モデルロード時のエッジケース修正、TTFT / tok/s / VRAM・RAM / キャッシュヒット率ベンチマーク CLI | Tier 4（実モデル手動検証） | `19-profiling-real-model.md`（RTX 4070 でのボトルネック計測と改善） | **Neon**（CLI 周辺は標準/軽量） |
| **PR #21** | OpenAI 互換 HTTP サーバー（`/v1/models`, `/v1/chat/completions` SSE） | `AmatsubameServer`、`amatsubame serve`、SSE ストリーミング、`reasoning_content` 対応、外部ハーネス接続確認 | Tier 1 + 4 | `20-openai-api-and-sse.md`（SSE ストリーミングとセッション/キャンセル管理） | 標準/軽量 |

> **マイルストーン 3 達成**: 手元の RTX 4070 + 64 GB RAM で実モデル `Qwen4-35B-A3B`（Q4 相当）が OpenAI 互換 API 経由で実用稼働！

---

## Phase 5: 発展機能（承認後に優先順位を決定）

| PR | タイトル / 目的 | 主な成果物 | 推奨モデル |
| --- | --- | --- | --- |
| **PR #22** | MTP（Multi-Token Prediction）投機的デコード | `mtp.*` 層による 2〜3 トークン先読み＆一括検証（約 1.3〜1.6x 高速化狙い） | **Neon** |
| **PR #23** | 長コンテキスト最適化（Lightning Indexer 本格スパース化 + ページ化 KV） | 32K〜128K+ での KV メモリ圧縮と Sparse Attention 最適化 | **Neon** |
| **PR #24** | 最小限の Web GUI（チャット・メトリクス表示） | `amatsubame serve` から配信する軽量チャット UI（トークン速度・Expert ヒット率可視化） | 標準/軽量 |
| **PR #25** | 実モデル `Qwen4-35B-A3B-UD-Q4_K_M` GGUF 完全 E2E 対応 | `IQ4_XS`（CPU/Vulkan）、GGUF 結合テンソル行スライス、量子化 `embed_tokens` ホスト gather、分割 GGUF ディレクトリ自動検出、GGUF 埋め込み BPE トークナイザ | **Neon** |

---

## Phase 6: ベンチマーク比較・DeepSeek ハーネス統合・インストーラー＆デスクトップアプリ化

> 既存 CLI（`inspect` / `run` / `bench` / `serve`）および他 PC から OpenAI 互換プロトコルで接続できるローカルサーバー機能（`--host 0.0.0.0` 等）はそのまま維持する。

| PR | タイトル / 目的 | 主な成果物 | 推奨モデル |
| --- | --- | --- | --- |
| **PR #26** | **Strata / llama.cpp パフォーマンス比較 & 最適化** | 同一モデル・同一ハードウェア条件（RTX 4070 + 64 GB RAM）での TTFT / Decode tok/s / VRAM / RAM 比較ベンチマークとボトルネック最適化（GPU 常駐化・コマンドバッチ化等） | **Neon** |
| **PR #27** | **DeepSeek ハーネス採用（Strata 参照）** | Strata が採用している DeepSeek 系ハーネス仕様の調査・取り込み（エージェント／ツール実行・推論制御ハーネス統合） | **Neon** |
| **PR #28** | **アプリ起動時モデル管理 UI & パラメータ設定** | 起動後すぐにモデル検索・ダウンロード（Hugging Face）・読み込み・量子化/KV/オフロード/サンプリング設定・LAN 共有設定（`0.0.0.0` OpenAI API）ができる GUI（スクリーンショット添付必須） | **Neon**（UI 細部は標準） |
| **PR #29** | **インストーラー配布（Linux / Windows）** | ワンクリック／ワンコマンドで導入できるパッケージャ・インストーラー（`.deb` / AppImage / Windows インストーラー）とデスクトップアプリランチャー | 標準/軽量 |
| **PR #30+** | 将来拡張: `MetalBackend`（macOS）/ ネイティブ FP4（RTX 5000 Blackwell）/ Vision Encoder | プラットフォーム・世代拡張 | **Neon** |
