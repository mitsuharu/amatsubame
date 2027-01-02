# amatsubame PR 分割ロードマップ

各 PR は「**1 PR = 1 概念／1 機能**」の粒度で分割し、学習教材（`docs/learn/`）とテスト（Tier 1〜4）をセットで進めます。
また、Google AI Pro のトークン節約方針に基づき、各 PR に推奨モデル区分を併記します（品質・正確性を最優先とし、必要に応じて Neon を使用します）。

> **推奨モデル区分の目安**
> - **Neon**: 設計、複雑な数式・モデル層、Vulkan シェーダー／最適化、オフロード／並行制御、難所デバッグ
> - **標準/軽量**: 確定済み設計に沿った定型実装、パーサ、CLI 配線、CI、ドキュメント整備

---

## Phase 0: 土台・リポジトリ初期化・CI（完了）

| PR | 状態 | タイトル / 目的 | 主な成果物 | テスト | 学習教材 (`docs/learn/`) | 推奨モデル |
| --- | --- | --- | --- | --- | --- | --- |
| **PR #1** | 完了 | プロジェクト雛形・ルール・CI 基盤 | `Package.swift`（Swift 6.x）、各モジュール空骨組み、`AGENTS.md`、`CLAUDE.md`、`README.md`、`docs/`、`.github/workflows/ci.yml`（Ubuntu/Windows/macOS ビルド + CPU テスト）、`.github/dependabot.yml`、`LICENSE` | Tier 1 | `00-engine-overview.md` | 標準/軽量 |
| **PR #2** | 完了 | コアデータ型と `Qwen4Config` パーサ | `AmatsubameCore`（`TensorShape`, `DType`, `QuantFormat`, `Qwen4Config`）、実モデル `config.json` 互換テスト | Tier 1 | `01-tensors-and-dtypes.md` | 標準/軽量 |
| **PR #3** | 完了 | Safetensors mmap リーダーと `amatsubame inspect` | `AmatsubameWeights`（`WeightStore` プロトコル、ゼロコピー mmap Safetensors リーダー、複数シャード `index.json` 対応）、CLI `inspect` | Tier 1 | `02-safetensors-and-mmap.md` | 標準/軽量 |

---

## Phase 1: トークナイザ + `ComputeBackend` + `CPUBackend` 参照実装（完了）

まず CPU 上で **Tiny Qwen4 互換モデル** を完全に動かし、PyTorch リファレンスと数値一致（Tier 2 Golden Parity）する基準を確立しました。

| PR | 状態 | タイトル / 目的 | 主な成果物 | テスト | 学習教材 (`docs/learn/`) | 推奨モデル |
| --- | --- | --- | --- | --- | --- | --- |
| **PR #4** | 完了 | BPE トークナイザ & Qwen4 チャットエンコーダ | `AmatsubameTokenizer`（`tokenizer.json` / `tiktoken.model` 読み込み、BPE エンコード/デコード、`<\|im_start\|>` / `reasoning_effort` チャット整形） | Tier 1 | `03-bpe-and-chat-encoding.md` | 標準/軽量 |
| **PR #5** | 完了 | `ComputeBackend` 抽象化と `CPUBackend` 基本演算 | `AmatsubameBackend` プロトコル、`AmatsubameCPU`（RMSNorm, Linear FP32/BF16, SiLU-Mul, Softmax, Embedding） | Tier 1 | `04-compute-backend-and-gemv.md` | **Neon** |
| **PR #6** | 完了 | PyTorch リファレンス & Tiny Qwen4 フィクスチャ生成ツール | `Tools/reference/`（Tiny Qwen4 定義、Safetensors 出力、各層の中間テンソル Golden 出力、再現可能な固定シード） | Tier 2 基盤 | `05-golden-parity-testing.md` | **Neon** |
| **PR #7** | 完了 | Hyper-Connections（4 ストリーム残差）実装 | `AmatsubameModel` に `HyperConnection`（`hc_count=4`, `hc_lowrank=256`, `block_inject`, 最終 `hyper_connection_mixer`）実装 | Tier 1 + 2 | `06-hyper-connections.md` | **Neon** |
| **PR #8** | 完了 | Qwen Sparse Attention（GQA + Partial MRoPE + Sigmoid Gate + Indexer） | 10 層 `full_attention` 実装、KV キャッシュ、Lightning Indexer（短文 Dense / 長文 Sparse 切替） | Tier 1 + 2 | `07-sparse-attention-and-mrope.md` | **Neon** |
| **PR #9** | 完了 | GatedDeltaNet 線形アテンション（30 層） | Causal Conv1D + FP32 再帰状態更新（Prefill / Decode 両対応）+ 出力ゲート `in_proj_z` | Tier 1 + 2 | `08-gated-deltanet.md` | **Neon** |
| **PR #10** | 完了 | MoE ルーター・Routed Experts・Shared Expert | Top-8 ルーティング、スタック 3D エキスパート実行、Sigmoid ゲート付き Shared Expert | Tier 1 + 2 | `09-mixture-of-experts.md` | **Neon** |
| **PR #11** | 完了 | Engram / PLE（N-gram ハッシュ埋め込み） | Layer 1 の 2-gram/3-gram × 8 ヘッドハッシュ参照、128 シャード対応、`ple.{conv1d, key_proj, value_proj}` | Tier 1 + 2 | `10-engram-ple.md` | **Neon** |
| **PR #12** | 完了 | Qwen4 全体グラフ統合・サンプラー・`amatsubame run`（Tiny CPU E2E） | 40 層（Tiny 4 層）接続、Greedy / Top-K / Top-P / Min-P サンプラー、CLI `run` | Tier 1 + 2 | `11-autoregressive-decoding.md` | 標準/軽量 |

> **マイルストーン 1 達成**: Tiny Qwen4 モデルが Swift CPU 上で PyTorch リファレンスと数値一致し、End-to-End テキスト生成できる状態。

---

## Phase 2: 量子化フォーマット（Q4 / FP8）と階層オフロード（完了）

| PR | 状態 | タイトル / 目的 | 主な成果物 | テスト | 学習教材 (`docs/learn/`) | 推奨モデル |
| --- | --- | --- | --- | --- | --- | --- |
| **PR #13** | 完了 | 量子化カーネル（CPU）と Qwen4 限定 GGUF ローダー | `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL` の GGUF v3 パーサ・Qwen4 テンソル名マッピング・デクォンタイズ＆GEMV | Tier 1 + 2 | `12-quantization-and-gguf-blocks.md` | **Neon** |
| **PR #14** | 完了 | 階層オフロード基盤（`OffloadManager` + `ExpertLRUCache`） | Engram RAM/mmap 専用ローダー、MoE エキスパートの VRAM/RAM 階層管理と LRU キャッシュ | Tier 1 | `13-tiered-offloading.md` | **Neon** |

---

## Phase 3: `VulkanBackend`（ベース経路 → RTX 4070 高速経路）（完了）

| PR | 状態 | タイトル / 目的 | 主な成果物 | テスト | 学習教材 (`docs/learn/`) | 推奨モデル |
| --- | --- | --- | --- | --- | --- | --- |
| **PR #15** | 完了 | `CVulkan` と Vulkan 初期化・Capability 判定・CI Lavapipe 接続 | `CVulkan`、`VulkanDevice`、バッファ確保・転送、Capability 検出（RTX 4070 / Lavapipe）、CI に Lavapipe テストジョブ追加 | Tier 3 | `14-vulkan-compute-basics.md` | **Neon** |
| **PR #16** | 完了 | SPIR-V シェーダービルド基盤と基本 Compute カーネル（Baseline） | `Shaders/compile.sh`、RMSNorm / SiLU-Mul / RoPE / FP32・FP16・Q4 GEMV シェーダーと CPU 数値一致検証 | Tier 3 | `15-glsl-compute-and-subgroups.md` | **Neon** |
| **PR #17** | 完了 | Qwen4 固有 Vulkan カーネル（HC / GatedDeltaNet / Sparse Attention / MoE） | 全層を `VulkanBackend` 上で実行可能にし、Tiny Qwen4 の CPU vs Vulkan 出力一致を達成 | Tier 2 + 3 | `16-attention-and-ssm-on-gpu.md` | **Neon** |
| **PR #18** | 完了 | Vulkan + 階層オフロード統合（非同期 DMA + ハイブリッド CPU 実行） | Pinned Staging Ring による非同期転送、Hot Expert VRAM プール、Cold Expert の DMA / CPU ハイブリッド切替 | Tier 3 | `17-async-dma-and-hybrid-moe.md` | **Neon** |
| **PR #19** | 完了 | 高速経路: `VK_KHR_cooperative_matrix` & ネイティブ FP8（RTX 4070 最適化） | Prefill GEMM 向け Cooperative Matrix カーネル、FP8 E4M3 ブロック量子化カーネル、将来の FP4 経路インターフェース予約 | Tier 3 | `18-cooperative-matrix-and-fp8.md` | **Neon** |

> **マイルストーン 2 達成**: Tiny Qwen4 が Lavapipe（CI）および RTX 4070 実機（Vulkan）の両方で CPU 参照実装と数値一致して高速動作。

---

## Phase 4: 実モデル `Qwen4-35B-A3B` 稼働 & OpenAI API 互換サーバー（完了）

| PR | 状態 | タイトル / 目的 | 主な成果物 | テスト | 学習教材 (`docs/learn/`) | 推奨モデル |
| --- | --- | --- | --- | --- | --- | --- |
| **PR #20** | 完了 | 実モデル `Qwen4-35B-A3B` Q4 結合検証 & `amatsubame bench` | 実モデルロード時のエッジケース修正、TTFT / tok/s / VRAM・RAM / キャッシュヒット率ベンチマーク CLI | Tier 4 | `19-profiling-real-model.md` | **Neon** |
| **PR #21** | 完了 | OpenAI 互換 HTTP サーバー（`/v1/models`, `/v1/chat/completions` SSE） | `AmatsubameServer`、`amatsubame serve`、SSE ストリーミング、`reasoning_content` 対応 | Tier 1 + 4 | `20-openai-api-and-sse.md` | 標準/軽量 |

---

## Phase 5: 発展機能 & Vulkan 徹底高速化（完了）

| PR | 状態 | タイトル / 目的 | 主な成果物 | 学習教材 (`docs/learn/`) | 推奨モデル |
| --- | --- | --- | --- | --- | --- |
| **PR #22** | 完了 | MTP（Multi-Token Prediction）投機的デコード | `mtp.*` 層による 2〜3 トークン先読み＆一括検証 | `21-mtp-speculative-decoding.md` | **Neon** |
| **PR #23** | 完了 | 長コンテキスト最適化（Lightning Indexer 本格スパース化 + ページ化 KV） | 32K〜128K+ での KV メモリ圧縮（`f16`/`q8`）と Sparse Attention 最適化 | `22-long-context-paged-kv-and-indexer.md` | **Neon** |
| **PR #24** | 完了 | 最小限の Web GUI（チャット・メトリクス表示） | `amatsubame serve` から配信する軽量チャット UI（トークン速度・Expert ヒット率可視化） | `23-minimal-web-gui-and-telemetry.md` | 標準/軽量 |
| **PR #25** | 完了 | 実モデル `Qwen4-35B-A3B-UD-Q4_K_M` GGUF 完全 E2E 対応 | `IQ4_XS`（CPU/Vulkan）、GGUF 結合テンソル行スライス、量子化 `embed_tokens` ホスト gather、分割 GGUF 自動検出、GGUF 埋め込み BPE トークナイザ | `24-real-gguf-qwen4-e2e.md` | **Neon** |
| **PR #26** | 完了 | 高速化 第1弾: Vulkan コマンドバッチ化・GPU 常駐化・VRAM スラブ拡大 | 非 MoE 重みの常駐化、`VRAM Arena` による 4096 確保上限突破、レイヤー単位コマンドバッチ化 | `25-vulkan-inference-optimization.md` | **Neon** |
| **PR #27** | 完了 | 高速化 第2弾: Subgroup 最適化 & GPU KV / SSM 常駐化 | Warp ベース量子化 GEMV、GPU 常駐 KV キャッシュ・GatedDeltaNet 状態による PCIe 往復削減 | `26-vulkan-subgroup-and-gpu-kv-optimization.md` | **Neon** |
| **PR #28** | 完了 | 高速化 第3弾: バッチ転送・GPU Top-K・実モデル MTP 最適化 | バッチアップロード、GPU Top-K ルーター、`lm_head` / MTP 最適化 | `27-batched-upload-gpu-topk-and-real-mtp.md` | **Neon** |
| **PR #29** | 完了 | 高速化 第4弾: AVX2 `Q8_K` SIMD・ハイブリッド MoE & GPU/CPU 並列オーバーラップ | `CAmatsubameSIMD`（AVX2/FMA/F16C）、スピン待機 `CPUWorkerPool`、`hybrid-warmup`、2 スロット `kickPendingWork` 非同期オーバーラップ、`HyperConnection.mix` 融合 | `28-avx2-hybrid-moe-and-gpu-cpu-overlap.md` | **Neon** |
| **PR #30** | 完了 | 高速化 第5弾: ハードウェア `dp4a`・結合射影ゼロコピー共有・SM 占有率・レジスタ列 GDN | `VK_KHR_shader_integer_dot_product` (`dp4a`) 量子化行列積、4-warp 高占有率 `vec1`、GGUF 結合射影（`hc_*_down_inject` / `attn_qkv_gate` / `ssm_beta_alpha`）+ `siluMul` 融合、128 スレッドレジスタ列 `gated_deltanet_step`、Wave4 `moe_reduce_weighted`、VRAM スラブ `gate+up` 融合 | `29-dp4a-fused-projections-and-gpu-occupancy.md` | **Neon** |

> **マイルストーン 3 達成（RTX 4070 12 GB + Ryzen 7 5700X / `Qwen4-35B-A3B-UD-Q4_K_M`）**:
> `pp64 = 152.79 tok/s`（`llama.cpp b13368` CUDA `150.40 tok/s` を上回る）、`tg16 = 37.1〜38.5 tok/s`（単発ピーク `45.0 tok/s`）、128 トークン日本語生成ウォールタイム `5.84 s`（`llama.cpp` `8.92 s` 比 1.53× 高速）。

---

## Phase 6: DeepSeek ハーネス対応・Studio アプリ UI・簡単導入（完了・`v0.1.0`〜`v0.1.1`）

> 既存 CLI（`inspect` / `run` / `bench` / `serve`）および他 PC から OpenAI 互換プロトコルで接続できるローカルサーバー機能（`--host 0.0.0.0` 等）はそのまま維持します。

| PR | 状態 | タイトル / 目的 | 主な成果物 | 学習教材 (`docs/learn/`) | 推奨モデル |
| --- | --- | --- | --- | --- | --- |
| **PR #31** | 完了 | **DeepSeek ハーネス（`dsh`）完全互換 & ツール呼び出し対応** | OpenAI `tools` / `tool_choice` / `tool_calls`（ストリーミング・非ストリーミング両対応）、`role: "tool"` / `tool_call_id` 順序整列、`content: null`・配列コンテンツ・`reasoning_content` 履歴再生、Qwen4 `<tool_call>` ストリームパーサ、`amatsubame dsh-config` と `GET /api/harness/dsh-config` | `30-deepseek-harness-and-tool-calling.md` | **Neon** |
| **PR #32** | 完了 | **Studio Web アプリ UI・モデルダウンロード＆動的読み込み・設定管理** | モデル未指定での待機起動（`amatsubame serve` / `amatsubame app --open`）、ローカルモデル一覧・Hugging Face GGUF 検索＆進捗付きダウンロード・動的 Load/Unload/切替、エンジン/サンプリング設定永続化（`~/.amatsubame/config.json`）、LAN OpenAI API & `dsh` YAML ワンクリックコピー（スクリーンショット添付必須） | `31-studio-webui-and-model-manager.md` | **Neon**（UI 細部は標準） |
| **PR #33** | 完了 | **ワンコマンドインストーラー & デスクトップランチャー（Linux / Windows）** | `Scripts/install.sh` / `Scripts/install.ps1`、Linux `.desktop` アプリランチャー（`amatsubame app --open`）、`PATH` 自動設定、README / `docs/setup.md` 更新 | — | 標準/軽量 |
| **PR #34** | 完了 | **マルチハーネス設定・`amatsubame update`・GGUF 互換自動判定** | `dsh` / OpenCode / Continue / Aider / Cline 設定生成（API・CLI・UI）、`amatsubame update`（GitHub 同期再ビルド）、GGUF `general.architecture` 判定バッジ | — | 標準/軽量 |
| **PR #35** | 完了 | **Studio リアルタイムパフォーマンスモニター** | `SystemTelemetryCollector`（`nvidia-smi` + `/proc/stat`・`/proc/meminfo`）、推論中ライブ速度・フェーズ計測、`GET /api/monitor`、3×2 KPI + 2×2 インライン SVG 時系列グラフ・リクエスト履歴 | `32-realtime-performance-monitor.md` | **Neon** |
| **PR #36** | 完了 | **アプリアイコン導入 & ライト／ダークテーマ対応** | `Assets/Icons/`（PNG / Windows `.ico`）、`GET /icon.png` / `/favicon.ico`、Studio ライト／ダークテーマ切替（`localStorage` 永続化・SVG グラフ連動）、Linux/Windows インストーラーアイコン適用 | — | 標準/軽量 |
| **PR #37〜#38** | 完了 | **Studio 設定タブ・`v0.1.0` 初期リリース・macOS 計画整理** | `設定` タブ（アプリ情報・更新確認・自己更新 UI）、`v0.1.0` リリース、README 修正、macOS 完全対応（`MetalBackend`）計画の明記 | — | 標準/軽量 |
| **PR #39〜#44** | 完了 | **Ubuntu / Windows インストーラー依存導入・ビルド環境整備** | `Scripts/windows-dependencies.ps1` / `ubuntu-dependencies.sh`（再起動待ち検出・ロック競合リトライ・CI モックテスト）、MSVC DevShell + Vulkan SDK ビルド設定 | — | 標準/軽量 |
| **PR #45〜#47** | 完了 | **マルチ GPU モニタリング & MoE 層自動分散配置** | `nvidia-smi` / Vulkan UUID 照合、GPU 別負荷＋CPU フォールバック率可視化、Studio GPU 選択 UI、`GPUPlacement` による副 GPU への MoE 自動分散と RTX 5060 Ti × 2 実測 | `33-multi-gpu-placement.md` | **Neon** |
| **PR #48〜#49** | 完了 | **Windows 自己更新の安全化（`amatsubame.commit`・ロールバック再起動）** | `GIT_CONFIG_*` 保護、`amatsubame.commit` による稼働バイナリ追跡、`Scripts/windows-self-update.ps1` / `windows-replace.ps1` による一時配置・停止・置換・再起動・自動復旧 | — | 標準/軽量 |
| **PR #50〜#55** | 完了 | **アップデートチャネル（`stable`/`nightly`）・CLI `--gpus`・`v0.1.1`・マルチ GPU 設計書** | `stable`/`nightly` チャネル切替、`--gpus` 指定、`v0.1.1` リリース、`docs/design/multi-gpu-pipeline-and-mul-mat-id.md`、ドキュメント専用 PR の CI 除外 | — | 標準/軽量 |

---

## Phase 7: マルチ GPU 徹底高速化・超長文 GPU Sparse Attention・Prompt Caching（完了・`v0.1.2`）

2× RTX 5060 Ti 16 GB（Vulkan）におけるマルチ GPU 連続層分割・GPU 完結間接 MoE・Cooperative Matrix Prefill・Decode 融合・4K+ GPU Sparse Attention・Prompt Caching を実装したフェーズです。

| PR | 状態 | タイトル / 目的 | 主な成果物 | 学習教材 (`docs/learn/`) | 推奨モデル |
| --- | --- | --- | --- | --- | --- |
| **PR #56〜#58** | 完了 | **マルチ GPU 連続層分割・GPU 完結 `mul_mat_id`（Step 1〜3）** | GPU 別同期・転送計測、連続層分割と KV/GDN 所有権、全 7 形式の GPU 完結間接 MoE（Decode `26.36 -> 44.30 tok/s`、同期 `84 -> 7 waits`） | `34-gpu-profile.md`, `35-gpu-stages.md`, `36-indirect-moe.md` | **Neon** |
| **PR #59〜#61** | 完了 | **GPU `expandStreams`/PLE・5 形式 `dp4a`・GDN128 レジスタ化・カーネル融合・`VK_KHR_push_descriptor`** | Decode 同期 `7 -> 2 waits`、5 形式 `dp4a` + 融合 Gate/Up/SiLU、GDN128 4-warp×32-col レジスタ化、融合 4 カーネル＋`kickPendingWork()`（2× RTX 5060 Ti で Prefill `220.4 tok/s` / Decode `59.2 tok/s`・定常 `63.5 tok/s`） | `37-dp4a-and-fused-moe.md`, `38-vulkan-overhead-and-kernel-fusion.md` | **Neon** |
| **PR #63〜#77** | 完了 | **Vulkan 徹底高速化シリーズ（CoopMat・Decode 融合・動的 22/18・256 チャンク・超長文 GPU Sparse Attention）** | 4 行 / 32×64×32 CoopMat MoE、`Q8_1` 直接出力 MoE、HC/RMSNorm 融合、Split-K FlashDecoding、動的マルチ GPU 層均衡配置（`22/18`）、256 チャンクパイプライン並列、4 パス IEEE-754 Radix Top-K GPU 完結長文 Sparse Attention（2× RTX 5060 Ti で Prefill `1,173 tok/s @ 2K` / `1,049 tok/s @ 4K`・Decode `66.8 tok/s`・MTP `87.9 tok/s`・超長文 Decode `67.8 tok/s` [8.55×]） | `39`〜`51`（[docs/performance.md](performance.md)） | **Neon** |
| **PR #78〜#79** | 完了 | **Prompt Caching（KV / SSM / PLE プレフィックス再利用）& `v0.1.2` リリース** | 単一 VRAM ライブキャッシュ + ホスト RAM 境界チェックポイント（pinned `systemBoundary` / `preGenerationBoundary` / 512 間隔）、`usage.prompt_tokens_details.cached_tokens`、2,200+ tok TTFT `3,344 ms → 296–313 ms`（9.7〜11.3×）、`v0.1.2` リリース | `52-prompt-prefix-caching.md` | **Neon** |

<details>
<summary>Phase 7 詳細履歴（PR #56〜#77 の段階別ベンチマーク推移・旧方式ボトルネック分析）</summary>

#### PR #45〜#55 時点での課題分析

[PR #45](https://github.com/mitsuharu/amatsubame/pull/45) で GPU 別の負荷と CPU フォールバックを可視化し、[PR #46](https://github.com/mitsuharu/amatsubame/pull/46) で使用する GPU の選択と [MoE 層の自動分散配置](learn/33-multi-gpu-placement.md) に対応しました。しかし旧方式では副 GPU 層ごとに CPU↔GPU 往復が入り約 78 回/tok の同期バブルが発生し、2 枚構成でも Decode 速度が横ばい（`31.98 -> 31.42 tok/s`）となっていました。これを PR #56〜#61 で連続層分割＋GPU 完結 `mul_mat_id`＋カーネル融合により `84 waits → 2 waits` まで削減し、さらに PR #63〜#77 で CoopMat・Decode 融合・動的 22/18 分割・256 チャンク並列・GPU 完結 Sparse Attention を積み上げました。

| 段階 | Prefill 64 tok | Decode 64 tok 平均 | Decode 定常（1 tok） | 最終 Decode 同期回数 | 主な実装 |
| --- | ---: | ---: | ---: | ---: | --- |
| PR #56（Step 1） | 157.25 tok/s | 26.36 tok/s | — | 84 waits (46 + 38) | GPU 別同期・転送計測、高分解能時計 |
| PR #57（Step 2） | 157.25 tok/s | 34.18 tok/s | — | 47 waits (26 + 21) | 連続層分割・キャッシュ所有権・MTP 配置 |
| PR #58（Step 3） | 164.10 tok/s (390 ms) | 44.30 tok/s (22.57 ms) | ~20.6 ms/tok (48.5 tok/s) | 7 waits (6 + 1) | 全 7 形式の GPU 完結 `mul_mat_id` |
| PR #59 | 166.3 tok/s (385 ms) | 46.15 tok/s (21.67 ms) | ~19.6 ms/tok (51.0 tok/s) | 2 waits (1 + 1) | GPU `expandStreams` / PLE |
| PR #60 | 179.7 tok/s (356 ms) | 46.09 tok/s (21.70 ms) | ~20.3 ms/tok (49.3 tok/s) | 2 waits (1 + 1) | 5 形式 `dp4a` + 融合 Gate/Up/SiLU + GPU タイムスタンプ |
| PR #61 | 220.44 tok/s (290.34 ms) | 59.19 tok/s (16.90 ms) | 15.7–15.8 ms/tok (63.5 tok/s) | 2 waits (1 + 1) | GDN128 レジスタ化・融合 4 カーネル・`VK_KHR_push_descriptor`・`kickPendingWork()` |
| PR #63 | 257.77 tok/s (248.29 ms) / `seq=256`: 253.11 tok/s | 59.55 tok/s (16.79 ms) | — | 2 waits (1 + 1) | Prefill/Multi-Token 一括間接 MoE・Q8_0 shuffle・バッチ内 `.storage` 再利用（`docs/learn/39`） |
| PR #64 | 343.84 tok/s (186.13 ms) / `seq=256`: 354.74 tok/s | 59.76 tok/s (16.73 ms) | — | 2 waits (1 + 1) | MoE 4 行エキスパートグルーピングタイリング（`moe_group_tiles`、`docs/learn/40`） |
| PR #65 | 344.78 tok/s (185.63 ms) / Spec: 317.43 tok/s | 59.63 tok/s / **Spec (`draft=3`): 75.02 tok/s** | — | 2 waits (1 + 1) | マルチ GPU MTP GPU 完結・`argmax_rows`・PLE GPU スナップショット・GDN ゼロコピー（`docs/learn/41`） |
| PR #66 | 431.17 tok/s (148.44 ms) / `seq=256`: 514.65 tok/s | 59.80 tok/s (peak 60.00) | — | 2 waits (1 + 1) | `VK_KHR_cooperative_matrix` 64×64×32 Q8_0/BF16 Prefill GEMM + SM 占有率ゲート（`docs/learn/42`） |
| PR #67 | 438.94 tok/s (`f16`: 443.78) / `seq=256`: 535.39 tok/s (peak 538.25) | 65.69 tok/s (`f16` peak: 65.99 tok/s) | 15.15–15.22 ms/tok | 2 waits (1 + 1) | Subgroup レジスタ常駐 Flash GQA（3.3×）・GPU FP16 KV キャッシュ（KV VRAM 半減）・FIFO プール＆MoE 4 独立射影並列化（`docs/learn/43`） |
| PR #70 | **481.54 tok/s (`f16` peak: 487.18) / `seq=256`: 753.20 tok/s (peak 757.27)** | 64.00–65.29 tok/s / Spec (`draft=3`): 77.63 tok/s (peak 77.74) | 12.86 ms/tok (Spec) / 15.32 ms/tok | 2 waits (1 + 1) | `VK_KHR_cooperative_matrix` 16×64×32 グループ化 MoE K-Quant Prefill（`Q4_K`/`Q5_K`/`Q6_K`/`IQ4_XS`・二重 `sB` 融合・レジスタ LUT）・Blackwell Transfer→Compute バリア修正（`docs/learn/44`） |
| PR #71 | 385.33 tok/s / `seq=256`: 562.86 tok/s *(GPU 1 1522 MHz 制約下)* | 57.70 tok/s *(同条件 PR #70 `50.96` 比 +13.2%)* / **Spec (`draft=3`): 87.85 tok/s** | 11.38 ms/tok (Spec) / GPU 0 `6.65 → 5.78 ms` (-13.1%) | 2 waits (1 + 1) | 融合 HC `Up+SigmoidMulMean`・`vec4` & 2-col/warp `Q8_0`・2 段並列 GPU `argmaxRows`＋`forwardLastTokenGreedy`（`970 KB → 4 B`）・ゼロ確保 push-descriptor 記録（`docs/learn/45`） |
| PR #72 | 382.58 tok/s / `seq=256`: 599.72 tok/s *(GPU 1 1522 MHz 制約下)* | 60.04 tok/s (avg `59.72`；同条件 PR #71 比 +4.7% avg) / Spec: `81.58 tok/s` | 16.66 ms/tok / GPU 0 `5.67–5.70 ms`・GPU 1 `8.78 ms` | 2 waits (1 + 1)・GPU 1 `submits=1` | MoE 直接 `Q8_1` 出力 `gate_up_q81_dp4a`（16 ワープ × 2 列）・5 ウェーブ並列 Decode MoE（160 バリア削減）・`AsyncStageHandoffBackend`・`IQ4_XS` レジスタ LUT（`docs/learn/46`） |
| PR #73 | 424.81 tok/s (`f16`: 422.35) *(GPU 1 1522 MHz 制約下・+11.0%)* | **66.80 tok/s** (avg **`64.27`**；同条件 PR #72 比 **+11.3% peak / +7.6% avg**、PR #70 比 **+31.1% / -4.65 ms/tok**) | **14.97 ms/tok / GPU 0 `5.20–5.22 ms` (-8.4%)・GPU 1 `7.98–8.01 ms` (-9.0%)** | 2 waits (1 + 1)・GPU 1 `submits=1` | 4 ワープ並列×2 列先発行 `hc_up_sigmoid_mul_mean_q8_0_4warp`＋`scaledSilu` 融合（-81 ディスパッチ）・79 箇所 `hc_stream_inject_rmsnorm` 融合（-79 `rmsnorm`）・2 列 `linear_q8_0_vec1_2col_vec4`・256 スレッド Subgroup `rmsnorm`（`docs/learn/47`） |
| PR #74 | 428.40 tok/s / `seq=256`: 701.25 tok/s (avg `666.95`；同条件 PR #73 比 +34.7% peak / +28.1% avg) | 62.10 tok/s (`768/16 f16` Split-K 有効: `49.04 tok/s`) | GPU 0 Prefill `163.62 → 110.13 ms` (-32.7%)・Split-K `< 0.06 ms/層` | 2 waits (1 + 1)・GPU 1 `submits=1` | CoopMat 32×64×32 グループ化 MoE K-Quant（`moe_group_tiles_32` + `*_coopmat32` 全 4 形式・重みレジスタ再利用）・2 段階 Split-K FlashDecoding（`validKeyCount >= 512`・FP32/FP16 KV・Wave32 ゲート）（`docs/learn/48`） |
| PR #75 | **446.69 tok/s** peak / `seq=256`: **744.43 tok/s** peak (avg `722.94`；PR #74 比 +8.4% avg) | **63.02 tok/s** peak (avg `62.62`) | GPU 0 `5.67 ms` (`10.90 GiB`) / GPU 1 `7.41 ms` (`10.81 GiB`・`-0.57 ms`・空き VRAM `+1.01 GiB`) | 2 waits (1 + 1)・GPU 1 `submits=1` | `Qwen4MemoryProfile`＋動的マルチ GPU 層ロードバランス（`20/20 → 22/18`・末尾 `lm_head`+`MTP` 考慮・異種/3 枚/iGPU 除外対応）（`docs/learn/49`） |
| PR #76 | `seq=768`: **905.01 tok/s** (+58.6%) / `seq=2048`: **1,173.16 tok/s** (avg `1,168.77`, OOM 解消) | `1920/16 f16`: 53.37 / `2048/16`: 7.93 | チャンク毎 GPU 0 / GPU 1 並列重複（`[256, 8192] = 8 MiB` ステージング）・O(1) ピーク VRAM | チャンク毎 `kickPendingWork` パイプライン並列 | 長文チャンク Prefill（`chunkSize = 256`・中間 `skipOutputHead`・MTP チャンクウォームアップ・`cache == nil` 安全ガード）（`docs/learn/50`） |
| **PR #77** | `seq=2048`: 1,033.7 / **`seq=4096`: 1,048.88 tok/s** (avg **`1,042.03`**) | **`2048/16 f16`: 67.80 tok/s** (**8.55×**) / **`4096/32 f16`: 50.73 tok/s** | 超長文でも `<= 2051` 選択トークンへ定数化・SMEM `<= 5.1 KiB`（全 GPU・Lavapipe 互換） | **2 waits (1 + 1)・長文でも同期増ゼロ** | `DeviceSparseAttentionBackend`＋GPU 完結 Lightning Indexer（増分プーリング＋並列スコア＋4 パス IEEE-754 Radix Top-K＋Bitonic Sort）＋スパース Split-K FlashDecoding（`docs/learn/51`） |

</details>

---

## Phase 8: アプリ体験・UI・配布改善・マルチモーダル（完了・PR #80〜#94）

ローカル LLM 推論アプリとしての日常体験・API 互換・ネイティブ配布・Vision マルチモーダル入力を一通り整備したフェーズです（Phase 8 本体 PR #80〜#89 ＋ Studio UI ポリッシュ・便利機能 Phase 8.5 PR #90〜#94）。

| PR | 状態 | タイトル / 目的 | 主な成果物 | 学習教材 (`docs/learn/`) | 推奨モデル |
| --- | --- | --- | --- | --- | --- |
| **PR #80〜#81** | 完了 | **会話セッション永続化・推論プリセット・モニターレポート & PNG 書き出し** | `~/.amatsubame/sessions/` 永続化（`ChatSessionStore` + `/api/sessions` CRUD / Export）、送信ショートカット切替（`Ctrl+Enter` / `Shift+Enter` / `Enter`）、公式推奨パラメータ既定値＋プリセット管理、モニター診断レポート出力（Markdown/JSON・パス自動マスク）および 16:9 PNG 書き出し | — | 標準/軽量 |
| **PR #82** | 完了 | **モデル探索フォルダ導線改善 & `amatsubame uninstall`** | Studio「モデル管理・DL」タブでの探索フォルダチップ一覧・ワンクリック追加/削除・保存先インライン編集、`amatsubame uninstall` 整備 | — | 標準/軽量 |
| **PR #84** | 完了 | **Windows / Linux プリビルドバイナリ配布（GitHub Releases・`v*` タグ限定）** | `.github/workflows/release.yml`（Linux / Windows `x86_64`・Swift ランタイム同梱＋`SHA256SUMS.txt`）、`install.sh --prebuilt` / `install.ps1 -Prebuilt`、配布 URL 抽象化・CI 往復テスト | — | 標準/軽量 |
| **PR #85** | 完了 | **OpenAI Responses API（`POST /v1/responses`）対応** | 非ストリーミング / 名前付き SSE ストリーミング、`reasoning` / `message` / `function_call` / `function_call_output`、`previous_response_id` 連鎖、`GET`/`DELETE /v1/responses/{id}`、Codex CLI 向け `harness-config codex` | `53-openai-responses-api.md` | **Neon** |
| **PR #87** | 完了 | **ネイティブデスクトップウィンドウ化（軽量 WebView ラッパー）** | `amatsubame app` で独立アプリウィンドウを起動（macOS: AppKit + `WKWebView`、Linux: `WebKitGTK` / Chromium `--app=`、Windows: Edge / Chrome `--app=`＋PWA `/manifest.json`、`--browser` / `--window-width` / `--window-height` / `--keep-alive`） | `54-native-desktop-webview-wrapper.md` | **Neon** |
| **PR #88〜#89** | 完了 | **マルチモーダル（Qwen4 Vision Encoder + 画像入力 UI）** | 実物 `mmproj-F16.gguf`（27 層 ViT / 2D Vision RoPE / 2×2 空間マージャ）検証、外部依存ゼロ純 Swift 画像デコーダ（PNG/JPEG/BMP/PPM）、`Qwen4VisionEncoder`、OpenAI `image_url` / Responses API `input_image`、CLI `--image` / `--mmproj`、Studio D&D・貼り付け・サムネイル UI | `55-qwen4-vision-encoder.md` | **Neon** |
| **PR #90〜#94** | 完了 | **Studio UI ポリッシュ & 日常・開発者向け便利機能（Phase 8.5・全 15 項目）** | UI ポリッシュ 6 件（保存済みバッジ折り返し修正、添付画像永続化＋拡大ライトボックス、Vision 解析フェーズ表示、狭幅サイドバー開閉、`Vision (mmproj)` バッジ＆手動指定、モデル読込層プログレス）、日常便利機能 6 件（オフライン Markdown 描画＋コードコピー、Context/Cache メーター、途中編集＆再送信・削除、テキスト/コード D&D 添付、セッション検索・ピン留め、システムプロンプトテンプレート＋思考秒数）、開発者向け 3 件（API リクエスト・インスペクタ、モデル別設定自動記憶、画像解像度モード切替＋トークン概算） | — | 標準/軽量 |

---

## Phase 9: 2× RTX 5060 Ti Vulkan 高速化 — `llama.cpp` Vulkan 同等到達（完了・PR #95〜#101）

Phase 8 完了後に実施した **Vulkan バックエンド同士の直接対決**（`amatsubame` Vulkan vs Unsloth 同梱 `llama.cpp b13559` Vulkan `NV_coopmat2v`）で明らかになったギャップ（ロード時間 54.7 s・4K Prefill・4K+ スパース Decode・Decode MoE ディスパッチ数・Windows WDDM 副 GPU クロック制約）を一つずつ解消し、**2× RTX 5060 Ti フルブースト統一比較で `llama.cpp` Vulkan と Decode 実質完全同等〜一部上回り**へ到達したフェーズです（詳細数値は [docs/performance.md](performance.md)）。

| PR | 状態 | タイトル / 目的 | 主な成果物・実測成果 | 学習教材 (`docs/learn/`) | 推奨モデル |
| --- | --- | --- | --- | --- | --- |
| **PR #95** | 完了 | **モデルロードの大口径 Pinned Staging リング＋マルチ GPU 並列転送化** | Win32 `MapViewOfFile`（32 GiB 全量ヒープコピー解消）＋64 MiB 永続ダブルバッファリング転送＋マルチ GPU 並列層ロード。2× GPU ロード **`54.72 s → 4.15–4.22 s`（13.2× 短縮）**、1× GPU ロード **`~43 s → 1.36 s`（31× 短縮）**、ヒープ RAM **-32 GiB** | `56-win32-mmap-and-parallel-vram-upload.md` | **Neon** |
| **PR #96** | 完了 | **長文 Prefill チャンク 256/512 検証 & 非 MoE Prefill 高速化** | 3 KiB SMEM `moe_group_tiles_32`・FP32 / Q8_0 32×32 CoopMat・1-Warp `rmsnorm_warp`・vec4 `rmsnorm`/`hc_stream_inject_rmsnorm`/`elementwise`。チャンク 256 が L2 32 MiB＋2 段パイプラインで 512 比 +40% 優位と実証し、**`pp256` +20.9%・`pp2048` +24.3%・`pp4096` +35.3%・`tg64` +16.9%** | `57-vulkan-prefill-coopmat32-and-vec4-kernels.md` | **Neon** |
| **PR #97** | 完了 | **GQA 8-Head 共有 SMEM Prefill Attention（Dense / Sparse）＋真の `vec4` SSBO 化 & CoopMat2 検証** | Blackwell 実測で `VK_NV_cooperative_matrix2` スカラー decode 経路（5〜6× 遅）および `BN=128` を不採用と判定。`pp4096` の `597.6 ms` を占めていた Attention を `TILE_KV=16`・`uvec4` ゼロスピル GQA-8 共有 SMEM へ刷新し **2.6× 高速化（`597.6 → ~230 ms`）**、`pp4096` **+8.8%** | `58-gqa8-shared-smem-attention-and-vec4-ssbo.md` | **Neon** |
| **PR #98** | 完了 | **4K+ 長文スパース Decode・マルチ GPU 非同期チャンク Prefill・3 層プール & バリア修正** | `indexer_score_groups_vec4`（128-bit 1-warp/group）・Subgroup `indexer_select_groups`（45→15 バリア）・GQA-8 共有 SMEM Split-K（Dense/Sparse）・永続スクラッチ・マルチ GPU 非同期チャンク Prefill・3 層プール（`.state` 除外＋Tiny/Medium/Large 分離）＆Blackwell `COMPUTE->TRANSFER` バリア修正。**`pp2048` +28.4%・`pp4096` +16.1%・`tg32 @ d4096` +27.2%** | `59-vulkan-sparse-decode-gqa8-splitk-and-async-prefill.md` | **Neon** |
| **PR #99** | 完了 | **Decode MoE 4 ウェーブ完全融合（Shared Gate+Up+SiLU & Routed Down+SharedSigmoid+Reduce）** | `linear_q8_0_gate_up_silu_vec4`（Shared Expert 40 層 3.1×・Wave 2 並列化）＋`linear_<fmt>_moe_down_reduce_dp4a`（全 4 形式・2 列同時先発行・-160 ディスパッチ / -40 バリア/tok）。2× GPU で **`tg64 = 83.78 tok/s`（`11.94 ms/tok`, 12 ms 切り）・`tg32 @ d4096 = 77.94 tok/s`・`pp4096 = 1,775.0 tok/s`** | `60-vulkan-decode-moe-down-reduce-and-shared-gate-up-fusion.md` | **Neon** |
| **PR #100〜#101** | 完了 | **両 GPU フルブースト条件統一比較（2× / 1× RTX 5060 Ti vs `llama.cpp b13559` Vulkan）** | 再起動後のフルブースト条件（`2,835–2,857 MHz`）で 2× GPU・1× GPU の両方を `llama.cpp b13559` Vulkan と同条件比較し、WDDM `1,530 MHz` 制約差（`-16〜-29%`）の検証結果とあわせて [docs/performance.md](performance.md) へ記録 | — | 標準/軽量 |

> **マイルストーン 4 達成（2× & 1× RTX 5060 Ti 16 GB・Vulkan 同士フルブースト統一比較）**:
> - **2× RTX 5060 Ti**: `tg64 @ d=64` **`83.78`** vs `llama.cpp` `84.65 ± 1.05 tok/s`（**99.0%・1σ 圏内**）、`tg16 @ d=2048` **`65.9–71.8`** vs `65.25 ± 23.04 tok/s`（**101–110%**）、`tg32 @ d=4096` **`77.94`** vs `80.40 ± 2.90 tok/s`（**96.9%**）、`pp4096` **`1,775.0`** vs `2,070.5 ± 369.0 tok/s`（**85.7%**）、ロード **`4.15 s`**（13.2× 短縮）。
> - **1× RTX 5060 Ti**: ロード **`1.36 s`**（31× 短縮）、`pp64` **3.90×**・`pp256` **2.23×**・`pp2048` **1.22×**・`tg16 @ d=2048` **101.8%** で優勢。

---

## Phase 10: 単 GPU 8〜16 GB VRAM（ハイブリッドオフロード）最適化（完了・PR #103〜#107・`v0.1.3`）

Ubuntu + RTX 4070 12 GB（PR #84 実測）および Windows 1× RTX 5060 Ti 16 GB（PR #101 実測）で明らかになった単機ハイブリッドオフロードのボトルネックを解消し、**単 GPU 12 GB / 16 GB 環境でも Prefill・Decode・長文 Decode の全面で `llama.cpp` Vulkan に並ぶ・上回る性能**へ到達したフェーズです（詳細数値は [docs/performance.md](performance.md)）。

<details>
<summary>着手前の課題メモ（PR #84 / #101 実測時点）</summary>

- 単 GPU オフロード時は全 40 層が `offloadedSource != nil`（スラブ LRU 経路）を通るため、Phase 7・Phase 9 で実装した **CoopMat 32×64×32 グループ化 MoE / 4 ウェーブ完全融合 Decode MoE / 同期削減（`42 waits → 大幅削減`）が 1 層も発動していなかった**（1× RTX 5060 Ti 定常 `41.2` vs `llama.cpp 47.1 tok/s`、RTX 4070 12 GB `tg64` `30.7–34.3` vs `40.0 tok/s`）。
- 長文 Prefill（`pp256` / `pp2048`）で CPU フォールバックするコールド Expert が 1 トークン単位の GEMV で実行され、RTX 4070 12 GB で `pp2048` が `177.4` vs `llama.cpp 742.3 tok/s` に留まっていた。
- PR #95 の Win32 `MapViewOfFile` 化（および Linux `mmap`）によりロードは `1.36 s` へ爆速化した一方、コールド環境での初回ページフォルト対策と推論中 I/O 競合回避が未整備だった。

</details>

| 順序 | 状態 | 最適化・検証項目 | 内容・狙い | 学習教材 (`docs/learn/`) | 推奨モデル |
| --- | --- | --- | --- | --- | --- |
| **10-1** | 完了（PR #103） | **単 GPU 層単位ハイブリッド配置（前方 N 層 GPU 常駐＋後方層オフロード） & `Qwen4MemoryProfile` 単 GPU 動的配分** | `Qwen4MemoryProfile` の層別非 Expert / Expert 計測・`f16`/`f32` KV 連動ワークスペース予約・汎用カバレッジ基準 `min(0.31, 0.62 * baselineCoverage)` による前方 N 層常駐＋後方層スラブ自動配分・`Qwen4Model` 層単位 `offloadedMoELayers`・CLI `--vram-budget` / `--resident-layers` を実装。1× RTX 5060 Ti 16 GB で `0..<16` 層常駐＋`1,924 slabs` を自動選択し **`tg64` `28.2 → 48.8–51.1 tok/s`（+73〜81%, `llama.cpp` 超過）・`tg16 @ d=2048` `36.4 → 42.8 tok/s`（+17.5%, 119.6%）・`pp64` `217 → 270–280 tok/s`（4.9×）**、12 GB 相当（`11,500 MiB`）でも `0..<8` 層常駐で **`tg16 @ d=2048` +9.0%** を達成 | `61-single-gpu-hybrid-layer-resident-and-memory-profile.md` | **Neon** |
| **10-2** | 完了（PR #104） | **CPU 側 MoE フォールバックのマルチトークン・バッチ GEMM タイル化** | 全 5 量子化形式（`IQ4_XS`/`Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`）で重みスーパーブロック 1 回展開＋4 行 YMM アンロール、`Q6_K` 16× HSUM 削減、AVX2+FMA `Q8_K` 量子化、`gatheredInputs`/`gatheredQ8K` 撤廃、Wave 1 32 行動的ワークスティーリングを実装。1× 16 GB で **`pp2048` `260.8 → 451.2–465.5 tok/s`（1.78×, `llama.cpp` 比 1.36×）・`pp256` `311 → 444.1 tok/s`（2.65×）・`tg64` `52.41 tok/s`（111.4%）・`tg128` `51.55 tok/s`（109.5%）・`tg16 @ d=2048` 最大 `46.48 tok/s`（129.9%）** と全指標で `llama.cpp` Vulkan を超過。12 GB 相当（`11,500 MiB`）でも **`pp2048` `136.9 → 298.1 tok/s`（2.18×）・`pp256` `172.7 → 279.0 tok/s`（+61.6%）・`tg64` `40.53 tok/s`** を達成 | `62-avx2-batched-moe-gemm-fallback.md` | **Neon** |
| **10-3** | 完了（PR #105・#107） | **mmap ページキャッシュ先行ウォームアップ & 推論中一時停止制御** | `MappedFile` 範囲指定先読み（Linux/macOS `madvise(MADV_WILLNEED)`・Windows `PrefetchVirtualMemory`・2 MiB ギャップ結合・`16 MiB` チャンク分割）、`GGUFWeightStore`/`SafetensorsWeightStore` の `prefetchTensors`、`MmapPrefetchWarmup`（オフロード対象層 `R..<L`＋MTP 限定・物理 RAM 50% 上限・`Qwen4Model` ライフサイクル連動キャンセル・`AMATSUBAME_DISABLE_MMAP_PREFETCH=1`）を実装。さらに PR #106 で判明した完全コールド時の NVMe I/O 競合に対し、PR #107 で `NSCondition` ベースの推論中一時停止（ネスト対応）＋`250 ms` アイドル猶予期間を導入 | `63-mmap-prefetch-warmup.md` | 標準/軽量 |
| **10-4** | 完了（PR #106） | **単 GPU 12 GB / 16 GB 実機統一ベンチマーク & `docs/performance.md` 更新** | Windows 1× RTX 5060 Ti 16 GB（PR #104）および Ubuntu 26.04 + RTX 4070 12 GB（PR #106、vs Unsloth `llama.cpp b13656` Vulkan `NV_coopmat2`）でクリーン計測を実施し、`docs/performance.md` §1.0 (B)・§1.2 へ記録。Ubuntu RTX 4070 12 GB（`0..<8` 層常駐＋`1,899 slabs`）でロード **`1.22–1.29 s`**、`pp64` **`238.8`**（**2.09×**）、`pp256` **`300.0`**（PR #84 比 +65.6%）、`pp2048` **`310.7`**（+75.1%）、`tg16 @ d=64` **`40.16`**（**123%**）、`tg64` **`36.49–39.82`**（**102–111%**）、`tg16 @ d=2048` **`37.50`**（**139%**）、MTP `draft=3` **`56.11–71.54 tok/s`** を実証 | — | 標準/軽量 |

> **マイルストーン 5 達成（単 GPU 16 GB / 12 GB ハイブリッドオフロード・Vulkan 同士統一比較）**:
> - **Windows 1× RTX 5060 Ti 16 GB**（vs `llama.cpp b13559` Vulkan）: `pp64` **`292.4`**（**5.14×**）、`pp256` **`444.1`**（**2.65×**）、`pp2048` **`451.2–465.5`**（**1.36×**）、`tg64` **`52.41`**（**111.4%**）、`tg128` **`51.55`**（**109.5%**）、`tg16 @ d=2048` **`39.5–46.5`**（**110–130%**）と **全指標で `llama.cpp` Vulkan を上回る**。
> - **Ubuntu 26.04 + 1× RTX 4070 12 GB**（vs Unsloth `llama.cpp b13656` Vulkan `NV_coopmat2`）: ロード **`1.22–1.29 s`**、`pp64` **`238.8`**（**2.09×**）、`tg16 @ d=64` **`40.16`**（**123%**）、`tg64` **`36.49–39.82`**（**102–111%**）、`tg128` **`35.75`**（**97.6%**）、`tg16 @ d=2048` **`37.50`**（**139.0%**）、MTP `draft=3` **`56.11–71.54 tok/s`**。

---

## Phase 11: 残る明確な伸び代の回収 — Prefill 徹底高速化 & 体感速度拡張（完了・PR #113〜#116）

Decode が 2× GPU・1× 16 GB・1× 12 GB のすべてで Vulkan 理論帯域近傍（`llama.cpp` Vulkan 比 97〜139%）へ到達したのを受け、**まだ明確な伸び代が残る 3 領域**（① 2× GPU 長文 Prefill、② 12 GB 単 GPU の長文 Prefill、③ マルチセッション Prompt Caching & MTP 検証の体感速度）を集中的に回収したフェーズです。

| 順序 | 状態 | 最適化・拡張項目 | 内容・狙い | 学習教材 (`docs/learn/`) | 推奨モデル |
| --- | --- | --- | --- | --- | --- |
| **11-1** | 完了（PR #113） | **2× GPU Prefill 高速化（`uvec4` `LDG.E.128` K-Quant CoopMat・重み `clamp` 削減・`tilesBuf` 共有）** | `Q4_K`/`Q5_K` MoE CoopMat の真の 128-bit `uvec4` ロード化、`Q4_K`/`Q5_K`/`Q6_K`/`IQ4_XS`/`Q8_0` CoopMat の不要な重み `clamp` 削減、`forwardIndirectMoERoutedPrefill` による Gate+Up/Down 間 `tilesBuf` 共有（-40 `moe_group_tiles`/chunk）を実装。2× RTX 5060 Ti で **`pp4096` `1,775 → 1,983–1,990 tok/s`（+12.1%, `llama.cpp` 比 96.1%）・`pp2048` `1,708 → 1,893–1,895 tok/s`（+11.0%, 81.9%）・`pp256` `1,232.3`・`pp64` `523.4 tok/s`** を達成（Blackwell SMEM 二重バッファ・直接 `coopMatStore` は実測不採用） | `64-prefill-coopmat-uvec4-and-tile-sharing.md` | **Neon** |
| **11-2** | 完了（PR #114） | **12 GB 単 GPU 長文 Prefill の動的 GPU ストリーミング MoE 経路** | Zipf 高集中コールド Expert（`>= max(16, 3/16 * seqLen)`）を一時ピンポン GPU バッファ（`<= 30 MiB`）へ単一 `vkCmdCopyBuffer`（`uploadContiguousSegments`）で非同期転送しつつ CoopMat16/32（`forwardStreamedMoEMiniBatch`＋`moe_reduce_weighted_id` ゼロ重みスキップ）で一括実行し、残りの均一な軽量 Expert 群を CPU AVX2 と並列重複実行（`evictions == 0`・定常 VRAM 増 0 B）。1× RTX 5060 Ti 12 GB 相当で **`pp2048` `302.9 → 470.0–471.5 tok/s`（+55.7%, `-2.42 s`）・`pp256` `280.2 → 395.2–407.7 tok/s`（+41〜45.5%）・`pp128` `258.3 → 318.2 tok/s`（+23.2%）・`pp64` `217.2 → 233.6 tok/s`（+7.5%）**、1× 16 GB フルでも **`pp256` `541.6`（+25.0%, `llama.cpp` 比 3.23×）・`pp2048` `587.8 tok/s`（+26.3%, 1.72×）** を達成 | `65-dynamic-gpu-streaming-moe-prefill.md` | **Neon** |
| **11-3** | 完了（PR #115） | **マルチセッション圧縮 Radix Tree＋ディスク永続 Prompt Caching** | `Qwen4FullPrefixSnapshot`（10 層生 KV/Indexer + 30 層 GDN + PLE、因果 O(1) KV スライス）・4 階層ルックアップ（`live_exact` → `checkpoint_rollback` / `radix_ram_hit` / `disk_hit`）・`PromptCacheDiskStore`（`~/.amatsubame/prompt-cache/`・`AMPC0001` バイナリ・FNV-1a チェックサム・アトミック置換・非同期書込・モデルフィンガープリント隔離）・`/api/metrics` 拡張を実装。2× RTX 5060 Ti 実モデル（2.3K〜2.8K tok・異 system 交互切替）で **`radix_ram_hit` `172 ms`（11.8〜15.1× 高速）・再起動後 `disk_hit` `516 ms`（3.78× 高速・出力 100% 完全一致）** を達成 | `66-radix-tree-and-disk-prompt-cache.md` | **Neon** |
| **11-4** | 完了（PR #116） | **MTP 投機的デコードの検証バッチ（`seq = 2..4`）専用カーネル最適化** | `HyperConnection` 結合重み `[260×8192]`＋`split_columns` の全 `seqLen` 適用（1-WG `[4×8192]` 滞留 `-3.65 ms` 解消）、`linear_q8_0_vec1_2col_vec4_r4`（8 ワープ/2 列重み共有）、`linear_q8_0.comp` `rCount=2..4` `subgroupShuffle` 3 ロード＋`rows=2..7` の `quantize_q8_1` 回避（420→44 回）、1 ディスパッチ多ステップ `gated_deltanet_step_snap`（28→10 MiB/層）＋O(1) スワップロールバック、`kv_cache_append_vec4`（128-bit）、`seq=2..15` `dp4a_grouped_id` `tilesBuf` 共有を実装。2× RTX 5060 Ti（`f16` KV）で **MTP `draft=3` `116.69 → 130.94 tok/s`（+12.2%, `-3.26 ms/verify`）・`draft=2` `110.30 → 119.58 tok/s`（+8.4%）・高棄却 `pp256 draft=3` `39.55 → 34.51 ms/verify`（-12.7%）・副次効果で `pp2048` `1,881.1 → 1,935.6 tok/s`（+2.9%）**、1× 16 GB でも **MTP `draft=3` `77.33 → 81.46 tok/s`（+5.3%）** を達成 | `67-mtp-verify-batch-optimization.md` | **Neon** |

> **マイルストーン 6 達成（Phase 11 全 4 項目完了）**:
> - **2× GPU Prefill & MTP**: `pp4096` **`1,990.2 tok/s`**（`llama.cpp` 比 **96.1%**）、`pp2048` **`1,935.6 tok/s`**（**83.7%**）、MTP `draft=3` **`130.94 tok/s`**（通常 `tg64` 比 **1.56×**）。
> - **1× GPU 12 GB / 16 GB 長文 Prefill**: 12 GB 相当 `pp2048` **`471.5 tok/s`（+55.7%）**・`pp256` **`407.7 tok/s`（+45.5%）**、16 GB フル `pp2048` **`587.8 tok/s`（1.72×）**・`pp256` **`541.6 tok/s`（3.23×）**・MTP `draft=3` **`81.46 tok/s`**。
> - **マルチセッション Prompt Caching**: 2.3K–2.8K tok 交互切替 **`radix_ram_hit` `172 ms`（11.8–15.1×）**・再起動後 **`disk_hit` `516 ms`（3.78×、出力完全一致）**。

---

## Phase 12: サービング／実用チャット高速化（完了・PR #118〜#119・`v0.1.4`）

Studio 実機検証で判明した「`amatsubame bench` は `83.8 / 130.9 tok/s` なのに、実用チャット（`amatsubame serve`・`temperature > 0`）は `22.44 tok/s` に留まり、かつ UI の MTP 投機的デコード設定がサーバー推論へ未接続」という 2 大実用ギャップを解消したフェーズです。

| 順序 | 状態 | 最適化・機能項目 | 内容・狙い | 学習教材 (`docs/learn/`) | 推奨モデル |
| --- | --- | --- | --- | --- | --- |
| **12-1** | 完了（PR #118） | **2 段階並列 GPU Top-K + Online Safe-Softmax サンプリング & CPU 部分選択化** | `topk_rows_stage1`/`stage2`（IEEE-754 順序保存 4 パス Radix Top-K・単一パック `168 B` 転送）・`top_k == 0` `coversFilterBounds` 自動高速経路・CPU $O(V)$ 部分選択化・`Qwen4Model.forwardLastTokenSampled`・`InferenceEngine` 統合。2× RTX 5060 Ti の実用チャット（`temp=0.6, top_k=20, top_p=0.95`）を **`22.44 → 77.44–78.93 tok/s`（3.52×、Greedy `77.44 tok/s` 完全同等）** へ高速化 | `68-gpu-topk-sampling.md` | **Neon** |
| **12-2** | 完了（PR #119） | **Studio / OpenAI API サーバーへの MTP 投機的デコード・ストリーミング接続（Greedy & 確率的サンプリング両対応）** | `Qwen4MTPModule` GPU `topKRows` 化・`SpeculativeVerifier.verifySparse`（O(K) 疎 Leviathan 棄却サンプリング・密分布版と 100% ビット一致）・`Qwen4SpeculativeSession`（マルチターン live MTP KV 引継・途中停止 O(1) 巻き戻し）・`Qwen4ChatEngine` / `serve --speculative` / Studio モデル再ロード不要のライブ ON/OFF 切替接続。2× RTX 5060 Ti 実用コード生成で **Greedy `101.79–102.78 tok/s`（160 tok 完全一致）・`temp=0.6` `96.89–98.82 tok/s`（Phase 12 以前比 4.40×）** を達成 | `69-server-mtp-speculative-streaming.md` | **Neon** |

> **マイルストーン 7 達成（Phase 12 全 2 項目完了 — 実用サービング速度 3.5〜4.4× 躍進）**:
> - **通常実用チャット（`temp=0.6, top_k=20, top_p=0.95`）**: `22.44 → 77.44–78.93 tok/s`（**3.52×・Greedy 完全同等**）。
> - **MTP 投機的デコード有効（コード生成・エージェント用途、`draft=2/3`）**: Greedy **`100.76–102.78 tok/s`**・`temp=0.6` **`96.89–98.82 tok/s`**（Phase 12 以前比 **4.40×**、モデル再ロード不要でライブ ON/OFF 切替可能）。

---

## Phase 13: 推論コア徹底強化・機能拡充・基盤整理（完了・PR #124〜#132）

コードベース全体監査およびマルチベンダー実機計測（Intel Arc B580 等）で洗い出した優先度の高い 6 領域を、1 項目 = 1 PR（13-6 は責務単位で 3 PR 分割）で完了したフェーズです。

| 順序 | 状態 | 項目 | 内容・狙い | 学習教材 (`docs/learn/`) | 推奨モデル |
| --- | --- | --- | --- | --- | --- |
| **13-1** | 完了（PR #124） | **GatedDeltaNet / SparseAttention 結合射影拡大 ＋ 融合 QKV+Norm+RoPE ＋ `split_columns_vec4`** | `WeightLoader.tryLoadConcatenatedMatrices`（追加 VRAM 0 B 結合）、`SparseAttention` `[9216×2048]` 結合＋`attn_qkv_split_norm_rope`（`subgroupAdd`＋`shared` キャッシュ 1 ディスパッチ統合、-55 ディスパッチ・-22 `positions` DMA）、`GDN` `inProjBAFused` 全 `seqLen`＋`inProjQKVZFused` `seqLen <= 16` 融合、128-bit `split_columns_vec4`。2× RTX 5060 Ti で **`pp4096` `2,046–2,057 tok/s`（1,990.8 ms・2 秒切り・`llama.cpp` 比 99.4%!!）・`pp2048` `1,948–1,952 tok/s`・`pp256` `1,247.9 tok/s`・`MTP draft=3` `127.3–129.2 tok/s`（GPU `seq=4` `-6.1%`）**、1× 16 GB で **`pp256` `555.1 tok/s`（3.31×）** を達成 | `70-fused-gdn-attn-projections-and-rope.md` | **Neon** |
| **13-2** | 完了（PR #125） | **GPU `--kv-precision q8` バグ修正＆本格 GPU `Q8_0` KV キャッシュ実装** | `Qwen4Model.makeCache` / `Qwen4MTP` の `q8`→FP32 確保バグを修正し、16B アライン単一バッファ `Q8KVBlockLayout`（272 B/head）・`kv_cache_append_q8`・GQA/Split-K/Sparse 全 8 カーネル Q8_0 オンザフライ展開・`PromptCacheDiskStore` 永続化を実装。2× GPU `pp4096` で **KV VRAM `105.79 → 68.01 MiB`（全体 -35.7%・KV 本体 -46.9%・旧バグ比 -63.5%）**・長文 Decode **`73.37 → 75.84 tok/s`（+3.4%・32 tok 一致）**・短文 `tg64` **`82.10 tok/s`（`f16` 同等）**・`MTP draft=3` **`128.42 tok/s`**、1× GPU `d2048` Decode **`44.18 → 45.10 tok/s`（+2.1%）** を達成 | `71-gpu-q8-kv-cache.md` | **Neon** |
| **13-3** | 完了（PR #126） | **反復ペナルティ（`presence_penalty` / `frequency_penalty` / `repetition_penalty`）GPU 実装＆API/Studio 連携** | $O(U)$ 疎ペア GPU ロジット補正カーネル `apply_logit_penalties.comp`（MTP 検証バッチ行別加算 1 ディスパッチ厳密整合）・`Sampler`/`Qwen4Model`/`Qwen4MTP`/`Qwen4SpeculativeSession`・OpenAI Chat/Responses API・`AppSettings` 後方互換・Studio UI 3 項目＋非思考プリセット `presence_penalty=1.5` を実装。2× GPU `serve` MTP `d=2` で **`presence=1.5`: `95.10 tok/s`・3 種全有効: `88.48 tok/s`**（`OFF`: `90.86 tok/s` と無劣化維持）を達成 | `72-gpu-repetition-penalties.md` | **Neon** |
| **13-4** | 完了（PR #128） | **Vision Encoder（27 層 ViT）の 100% GPU 完結化** | `layernorm_bias` / `bias_gelu_add` / `vision_rope_2d` / `vision_bidirectional_attn` ＋ Tensor Core 版 `vision_bidirectional_attn_coopmat`（FlashAttention-2）・`linear_f16_coopmat` 4-warp `64×64×32` 刷新・3 ブロック毎 `kickPendingWork()`（WDDM TDR 対策）を実装し、PCIe 往復を 111 回 → 1 回へ削減。実機 `mmproj-F16.gguf` で **`512px` `99.0 ms` / `768px` `336.8 ms` / `1024px` `772.9 ms` / `1536px` `3,343 ms`**（`cosSim = 0.999997`）、Release `serve` マルチモーダル E2E TTFT **`297 ms`（512px）/ `468 ms`（768px）** を達成 | `73-gpu-vision-encoder.md` | **Neon** |
| **13-5** | 完了（PR #129） | **`VkPipelineCache` 永続化 ＋ `VkShaderModule` 即時破棄 ＋ 分割 GGUF 自動シャード解決 ＋ `bench` CoopMat 診断表示** | `~/.amatsubame/pipeline-cache/v1-<vendor>-<device>-<driver>-<uuid>.bin` への `VkPipelineCache` ディスク永続化（破損フォールバック付き）・`vkCreateComputePipelines` 直後の `vkDestroyShaderModule` 即時破棄・`GGUFWeightStore.resolveSplitShardURLs` による `*-00001-of-0000N.gguf` 単一指定自動解決（CLI・Studio `ModelManager` 統合）・`BenchmarkReport` への `subgroup` / `coopmat16 [tiles]` / `dp4a` 診断表示を実装 | `74-pipeline-cache-and-architecture-hygiene.md` | 標準/軽量 |
| **13-6** | 完了（PR #130〜#132） | **モノリスファイル分割・GLSL `#include` 共通化・`~Copyable` 所有型・2 層 `ComputeBackend` 分離** | **13-6a（PR #130）**: 6 モノリス（`WebUI` / `VulkanBackend` / `VulkanDevice` / `HTTPProtocol` / `Qwen4Model` / `Qwen4SparseMoE`）を 22 モジュールへ責務分割。**13-6b（PR #131）**: `Shaders/glsl/common/` 3 ヘッダ抽出・14 シェーダー `#include` 共通化・`compile.sh` マニフェスト拡張。**13-6c（PR #132）**: Swift 6 `~Copyable` `OwnedBuffer`/`OwnedTensor`＋`withScratchScope`（`Qwen4VisionEncoder` 採用）・`CoreComputeBackend`（14 最小プリミティブ）/`ComputeBackend` 2 層分離＋`ComputeBackend+Defaults.swift`・`LockedBox` によるサーバーストア `@unchecked Sendable` 削減 | `74-pipeline-cache-and-architecture-hygiene.md` | **Neon** / 標準 |

> **マイルストーン 8 達成（Phase 13 全 6 項目完了 — 推論コア・マルチモーダル・基盤衛生の総仕上げ）**:
> - **Prefill / Decode / KV / Penalty**: 2× RTX 5060 Ti で `pp4096` **`2,057 tok/s`（`llama.cpp` 比 99.4%）**・`Q8_0` KV キャッシュ（VRAM `-46.9%`・長文 Decode `+3.4%`）・GPU 反復ペナルティ無劣化（`95.1 tok/s`）・MTP `draft=3` **`129.2 tok/s`**。
> - **Vision Encoder 100% GPU 完結化**: 27 層 ViT の PCIe 往復 111 回 → 1 回・Tensor Core FlashAttention-2 により `512px` `99.0 ms` / `768px` `336.8 ms`（E2E TTFT `297–468 ms`）。
> - **保守性・拡張性**: `VkPipelineCache` 永続化・分割 GGUF 自動解決・6 モノリス → 22 モジュール分割・GLSL `#include` 共通化・`~Copyable` `OwnedTensor`/`ScratchScope`・`CoreComputeBackend` 2 層分離を完了し、将来の `MetalBackend` や第 2 モデル追加の土台を確立。

---

## Phase 14: 全体監査・実機検証で見つかった不具合修正・クロスプラットフォーム仕上げ（完了・PR #133〜#137）

Phase 13 完了後の全体コード監査および 2× RTX 5060 Ti 実機（CLI / `bench` / `serve` / Studio ブラウザ）検証で特定した正確性・性能・クロスプラットフォーム・UI 課題を 5 本の PR で一掃したフェーズです。

| 順序 | 状態 | 項目 | 内容・狙い | 学習教材 (`docs/learn/`) | 推奨モデル |
| --- | --- | --- | --- | --- | --- |
| **14-1** | 完了（PR #133） | **推論コア正確性・境界・型安全性修正** | `LayerKVSnapshot.sliced(to:)` の `Q8_0`（`.int8`）バイト長バグ修正＋`restoreFromFullSnapshot` フォールバック時の stale GPU KV クリア、`WeightLoader.loadTensorAsFloat32` による BF16/FP16 `q_norm`/`k_norm` 融合対応＋`fusedAttnQKVSplitNormRoPE` 境界チェック、`Qwen4Model.generateSpeculative` 反復ペナルティ配線、`Q8KVBlockLayout` `NaN`/`Inf` 安全クランプ、`repetitionPenalty` `[0.01, 100.0]` 上下限検証、`LockedBox<Value: Sendable>` / `OwnedTensor: Sendable` 制約強化、`ComputeBackend+Defaults.swift` コメント文字化け修正 | `75-phase14-stability-and-cross-platform-polish.md` | **Neon** |
| **14-2** | 完了（PR #134） | **モデルローダ・CLI・単 GPU Vision VRAM 予算統合** | `GGUFWeightStore.discoverModelGGUFURLs` による `mmproj` 自動除外・大文字小文字非依存化・分割 GGUF 欠損シャード即時エラー化（`ModelManager` 不完全検出連動）、CLI `bench`/`run` の既定マルチ GPU 活用、`GPUPlacement.extraHeadBytes` による単 GPU（12/16 GB）ハイブリッド環境での GPU Vision 有効化、CLI `run` のペナルティ引数追加・`--image` 時の GPU `forwardLastTokenSampled` 化 | `75-phase14-stability-and-cross-platform-polish.md` | **Neon** |
| **14-3** | 完了（PR #135） | **Vulkan `VkPipelineCache` マルチ GPU マージ保存 ＋ `Q8_0` Split-K `vec4` 最適化 ＋ Wave32 Subgroup 制御** | `vkMergePipelineCaches` による同一 2× GPU 間キャッシュ統合・初回ターン後自動永続化・古い `.tmp` 掃除、`loadKQ8Vec4`/`loadVQ8Vec4` による `Q8_0` Split-K 2 反復一括ロード（2× GPU `d2048 tg64`: **`80.59 tok/s`** [`f16` `80.06` 超過]・`d4096 tg64`: **`78.07 tok/s`**）、Vulkan 1.3 `subgroupSizeControl` による Wave32 前提シェーダーへの `requiredSubgroupSize = 32` 指定 | `75-phase14-stability-and-cross-platform-polish.md` | **Neon** |
| **14-4** | 完了（PR #136） | **Windows ホストテレメトリ（CPU / RAM / RSS）実装 ＋ パス正規化・モデル重複解消・設定原子性修正** | Win32 API（`GetSystemTimes` / `GlobalMemoryStatusEx` / `K32GetProcessMemoryInfo`）による Windows ホスト CPU・RAM・RSS 取得、`AppSettings.normalizePathKey` / `normalizeModelProfiles` による `\`/`/` 正規化＆自動マージ、シャード指定起動時の親ディレクトリ紐づけ・表示名整形によるモデルカード重複解消、`AppSettingsStore` ロック内ディスク書込＆原子的 `mutate` 化 | `75-phase14-stability-and-cross-platform-polish.md` | **Neon** / 標準 |
| **14-5** | 完了（PR #137） | **Studio WebUI / SSE バグ修正・UX 仕上げ＆Phase 14 学習まとめ** | 応答完了直後にユーザー発言「編集して再送信」「削除」が `disabled` になるバグ修正、Markdown 空行入り番号付きリストの連番・`ol.start` 修正、完了時スクロール余白・トースト位置改善、`Top-P` `min="0.01"`・SSE 開始前 HTTP 400 バリデーション・タブ切替時ツールチップ消去・Developer Logs ペナルティ記録/表示、実機ブラウザ検証＆学習教材作成 | `75-phase14-stability-and-cross-platform-polish.md` | **Neon** / 標準 |

> **マイルストーン 9 達成（Phase 14 全 5 項目完了 — 実機監査指摘事項を全件解消）**:
> - **推論コア & ローダ信頼性**: `Q8_0` Prompt Cache スライス整合、BF16/FP16 Norm 融合、`generateSpeculative` 反復ペナルティ、`mmproj` 誤読込・欠損シャード防止、単 GPU（12/16 GB）GPU Vision 予算統合を完了。
> - **Vulkan 基盤 & 速度**: `vkMergePipelineCaches` 2× GPU 統合永続化・Wave32 明示固定・`Q8_0` Split-K `vec4` 化により、`q8` KV `d2048` Decode **`80.59 tok/s`**（`f16` 超過・KV `-35.7%`）を達成。
> - **Windows & Studio UX**: Win32 ネイティブ CPU/RAM/RSS 表示、`config.json` パス自動統合・モデル重複解消、ユーザー発言編集/削除ボタン復帰・Markdown 連番リスト・SSE 事前 HTTP 400 検証を実機ブラウザで確認完了。

---

## Phase 15: 実機プロンプト検証・GPU プロファイル監査で見つかった改善・高速化の全面実装（完了・PR #138〜#142）

Phase 14 完了後の徹底コード監査・公式 GGUF `chat_template`/特殊トークン突合・2×/1× RTX 5060 Ti 実機 Studio マルチプロンプト検証および `AMATSUBAME_GPU_TIMING=1` 計測で特定した **残存バグ・プロンプト/キャッシュ課題・カーネル高速化余地** を 5 本の PR で全面解消・回収したフェーズです。

| 順序 | 状態 | 項目 | 内容・狙い | 学習教材 (`docs/learn/`) | 推奨モデル |
| --- | --- | --- | --- | --- | --- |
| **15-1** | 完了（PR #138） | **残存バグ・基盤安全性修正（KV フォールバック `clearLayer`・Wave32 Subgroup 網羅＆RDNA ゲート・パイプラインキャッシュ `dirty` 保護・`model_profiles` 統合・`--gpus` 番号指定）** | `AttentionDeviceKVBox.clearLayer` の完全解放＋単層 `truncateLayer` 化、`requiresSubgroupSize32` の全 Subgroup/CoopMat シェーダー網羅＋`VulkanDevice.supportsWave32` 導入、`VulkanPipelineCache.saveToDisk` の世代管理 `dirty` 保護＆CLI 終了時フラッシュ、`AppSettings.normalizeModelProfiles` の大文字小文字／分割シャード親フォルダ統合、同フォルダ複数単体 GGUF 混在保護、`--gpus 0` 番号指定＋選択 GPU 基準 Vision VRAM 判定 | `76-phase15-prompt-cache-and-kernel-polish.md` | **Neon** |
| **15-2** | 完了（PR #139） | **チャットテンプレート・トークナイザ特殊トークン整合・SSE 事前検証＆エラー伝播・`seed`/`maxSeqLen` 修正** | `Qwen4ChatEncoder` の `<tool_call>`/`</tool_call>` `allowSpecial: true` 分離＆アシスタント `<think>...</think>` 常時出力、`AmatsubameCLI.loadTokenizer` `tiktoken.model` 特殊トークン欠落＆`ByteLevelBPE` 特殊タグ登録修正、`seed == nil` 時のランダムシード生成、`maxPositionEmbeddings` 上限検証＆クランプ、SSE 開始前リクエスト検証拡充＋ストリーム途中エラーフレーム配信＆Studio 空バブル保存防止 | `76-phase15-prompt-cache-and-kernel-polish.md` | **Neon** |
| **15-3** | 完了（PR #140） | **実用マルチターン Prompt Cache 高速化（BPE 再トークナイズ揺れ解消・長文 Decode チェックポイント・Vision 埋め込み＆KV 再利用・`downloadBatch` 同期集約）** | `AssistantTurnTokenCache`＋`EncodeSegment.pretokenizedIds` による生成 ID 列保持（BPE 再トークナイズ揺れ完全解消）、長文 Decode ストライドチェックポイント採取、`VisionInputCache`＋128-bit 負 `Int32` 仮想画像ハッシュキー（Vision 時の他セッション Radix/Disk 消去撤廃・別画像誤ヒット 0）、`VulkanDevice.downloadBatch` によるスナップショット同期 `61–91 → 2–4 回` 集約。2× RTX 5060 Ti Studio 実測で **Text Turn 2 TTFT `1,110 → 109.0 ms`（10.2×）・`768×768` Vision Turn 2 TTFT `781.0 → 125.0 ms`（6.25×）** を達成 | `76-phase15-prompt-cache-and-kernel-polish.md` | **Neon** |
| **15-4** | 完了（PR #141） | **K-Quant `rows=1..3` `dp4a` 解放 ＆ 単 GPU ハイブリッドオフロード間接スラブ MoE 高速化** | `dp4aLinearKernelName` の `!isIndirect` K-Quant `rows = 1..3`（`outFeatures >= 512`）解放、`OffloadManager` 256 MiB アリーナ単位の間接スラブバッチ MoE（Decode `forwardOffloadedMoEDecode`: 融合 Shared `linear_q8_0_gate_up_silu_vec4`＋単一 `quantize_q8_1`＋`moe_gate_up_q81_dp4a`＋`moe_down_reduce_dp4a`、Prefill `dispatchResidentArenaPrefillBatches`: `forwardStreamedMoEMiniBatch` CoopMat・`gather`/`quantize_q8_1`/`scatter` 撤廃）、オフロード層 Router 先行による GPU Shared+Slab と CPU AVX2 の完全重複を実装。1× RTX 5060 Ti 16 GB で **`pp64` `292.4 → 516.6 tok/s`（+76.7%, `llama.cpp` 比 9.08×）・`pp256` `541.6 → 903.8 tok/s`（+66.9%, 5.39×）・`pp2048` `587.8 → 976.3 tok/s`（+66.1%, 2.86×）・`tg64` `52.41 → 57.02 tok/s`（121.2%, `q8`: `57.32`）・`tg16 @ d=2048` `46.48 → 50.40 tok/s`（140.8%）**、12 GB 相当でも **`pp64` +50.4%・`pp256` +37.0%・`pp2048` `471.5 → 668.4 tok/s`（+41.8%）・`tg64` `42.70 tok/s`（+6.4%）** を達成 | `77-single-gpu-slab-moe-and-kquant-dp4a.md` | **Neon** |
| **15-5** | 完了（PR #142） | **2× GPU 短〜中文 Prefill・中距離 Split-K・MTP Conv1D/GPU Embedding・GDN/Attention 融合最適化 ＆ 総合実機検証** | 中距離 Decode（`validKeyCount >= 128`）への GQA-8 Split-K 拡大、`HyperConnection` `split_columns_vec4` への `scaledSilu` 融合（-80 発火/chunk、1 行 1 WG レイアウトを A/B 採用）、Full Attention / GDN `sigmoidMul` 融合、MTP `causal_conv1d_silu_snap`（-180 発火/verify）、GDN `inProjQKVZ+BA` 結合、全 6 GGML 量子化形式 GPU 常駐 `quantizedEmbeddingLookup`（＋単 GPU ホスト並列ゼロ確保展開）、単一チャンク短文早期 `kickPendingWork()`＋ゼロ確保並列 `EngramHostLoader.gatherRowsBatch` を実装。2× RTX 5060 Ti で **`pp64` `524.6 → 623.2 tok/s`（+18.8%）・中距離 `tg64 @ d=256` `64.25 → 85.68 tok/s`（+33.4%・中距離の谷を解消）・`pp256` `1,262.2`・`pp2048` `1,980.7`・`MTP d=3` `130.83 tok/s`（`q8`: `129.32`）**、1× 16 GB で **`pp64` `555.1 tok/s`（9.76×）・`d256` Decode `50.77 tok/s`（+14.3%）** を達成し、Studio マルチターン Text / Vision ライブ検証（JS エラー 0）を完了 | `78-prefill-mtp-and-attention-fusions.md` | **Neon** |

> **マイルストーン 10 達成（Phase 15 全 5 項目完了 — プロンプト精度・マルチモーダルキャッシュ・単機/2× GPU カーネル総仕上げ）**:
> - **プロンプト整合・安全性**: 公式 `chat_template` `<tool_call>` 特殊トークン整合・`tiktoken.model` 特殊トークン復元・SSE 事前検証＆途中エラー伝播・Wave32 Subgroup 全網羅・`VkPipelineCache` 世代管理 `dirty` 保護を完了。
> - **実用マルチターン & Vision Prompt Cache**: 生成 ID キャッシュによる BPE 再トークナイズ揺れ完全解消・128-bit 仮想画像ハッシュ＆`VisionInputCache`・`downloadBatch` 同期集約により、2× GPU Studio 実測で **Text Turn 2 TTFT `1,110 → 109 ms`（10.2×）・`768px` Vision Turn 2 TTFT `781 → 125 ms`（6.25×）** を達成。
> - **単 GPU / 2× GPU 推論速度の全面底上げ**: 1× RTX 5060 Ti 16 GB で **`pp64` `555.1`（`llama.cpp` 比 9.76×）・`pp256` `903.8`（5.39×）・`pp2048` `976.3`（2.86×）・`tg64` `57.32`（121.8%）**、2× RTX 5060 Ti で **`pp64` `623.2`（+18.8%）・中距離 `tg64 @ d=256` `85.68`（+33.4%）・`pp2048` `1,980.7`・`MTP d=3` `130.83 tok/s`** を達成。

---

## Phase 16: 実用チャット体感 TTFT・MTP 適応制御 & 2× GPU Prefill 逆転高速化（完了・PR #143〜#146・`v0.1.5`）

Phase 15 完了後のライブ Studio 動作計測および `AMATSUBAME_GPU_TIMING=1` 詳細プロファイルで特定した **「実チャット体感速度の大きな伸び代（TTFT 内スナップショット転送・思考パート MTP 減速）」** と **「2× GPU 中〜長文 Prefill で `llama.cpp` Vulkan に残る差の主因（65.9 MiB ゼロ状態 PCIe アップロード・`Q8_0` CoopMat の 1 ウェーブ SM 遊休＆スカラー入力ロード・Shared Expert 一時バッファ）」** を 4 本の PR で全面解消したフェーズです。

| 順序 | 状態 | 項目 | 内容・狙い | 学習教材 (`docs/learn/`) | 推奨モデル |
| --- | --- | --- | --- | --- | --- |
| **16-1** | 完了（PR #143） | **GPU 常駐遅延チェックポイント化による実用チャット TTFT 短縮 & 投機 Prefill 非同期ステージ転送化** | TTFT 区間内および長文 Decode 中の `captureHostSnapshot()` 同期 PCIe 転送（`65.9 MiB`×1〜2 回＋2〜4 フェンス待機）を VRAM 内 GPU-to-GPU コピー（再利用プール付き `captureDeferredCheckpoint`＋MTP 棄却対応 `pruneDeferredCheckpoints`）へ置換し、全 SSE トークン送出完了後の `commit()` でリーフ状態と単一 `downloadBatch` 統合回収。併せて投機 Prefill 中間チャンクの `AsyncStageHandoffBackend` 解放と Vision マルチターン MTP ライブ KV 引き継ぎを実装。2× RTX 5060 Ti `serve` で **MTP `d=2` Text Turn 1 TTFT `672 → 204 ms`（3.29×）・Text Turn 2 `204 → 94 ms`（2.17×）・`768px` Vision Turn 2 `390 → 78 ms`（5.00×!!）、通常モード Text Turn 2 `109 → 78 ms`・Vision Turn 2 `125 → 63 ms`（1.98×）・再試行 `16 ms`** を達成 | `79-deferred-device-checkpoints-ttft.md` | **Neon** |
| **16-2** | 完了（PR #144） | **MTP 投機的デコードの動的ドラフト長制御（Adaptive Draft `K`）** | ドラフト深度別条件付き受諾率 EMA と実機コスト比 $C(K)=1.13+0.33K$ による `AdaptiveDraftController`（`K ∈ {0..maxK}`・4 ステップ周期プローブ・`</think>` 構造遷移即時ウェイクアップ）、全語彙 Safe-Softmax Top-1 確信度によるドラフト早期打ち切り、および $K=0$ 時の GPU 1 MTP KV 裏同期オーバーラップ・CLI `--adaptive-draft` を実装。2× RTX 5060 Ti `serve` で **Greedy `<think>` `66.86 → 84.00 tok/s`（+25.6%）・日本語 `<think>` `temp=0.6` `58.6–68.1 → 74.6–75.2 tok/s`（非投機割れ解消）・Swift コード生成 `temp=0.6` `draft=3` `113.09 tok/s`（`bench --adaptive-draft` `130.97 tok/s`・受諾率 `44/44 = 100.0%`）** を達成 | `80-adaptive-mtp-draft-length.md` | **Neon** |
| **16-3** | 完了（PR #145） | **GPU ゼロ初期化（`vkCmdFillBuffer`）・256-Expert MoE チャンク粒度実証・単一チャンク先行 Kick・細長高 `K` `Q8_0` CoopMat32 解放** | `GatedDeltaNetState`/`PLEState` 遅延ゼロ保持＋`VulkanDevice.clearBuffer`（`vkCmdFillBuffer`）により初回 Prefill 毎に発生していた `65.9 MiB` オールゼロ配列の CPU 確保と PCIe アップロード・16 MiB ステージング溢れ途中フラッシュを完全撤廃（`uploadKB: 74,849 → 10,241 KB`・CPU `tGDN: 176.3 → 6.2 ms`・RSS `-79 MiB`）。併せて `128` マイクロチャンク反証（256-Expert MoE で `seq=128` 時点 98% 活性化により重み帯域倍増を確認し `256` 維持）、単一チャンク先行 `kickPendingWork()` 一般化、および `rows >= 128` 細長高 `K` `Q8_0`（`inProjBA [64×2048]`）の `CoopMat32` 解放（`quantize_q8_1` 30 回完全消滅）を実装。2× RTX 5060 Ti で **`pp64` `660.0 tok/s`（`97.0 ms`）・`pp256` `1,374.7 tok/s`（+8.9%）・`pp2048` `2,187.0 tok/s`（+10.4%, `llama.cpp` 比 94.5%）・`pp4096` `2,190.4 tok/s`（`1,869.9 ms`, `llama.cpp` 比 105.8% 逆転!!）**、1× 16 GB で **`pp256` `912.0`・`pp2048` `990.7 tok/s`** を達成 | `81-zero-upload-state-init-and-prefill-pipeline.md` | **Neon** |
| **16-4** | 完了（PR #146） | **2 ウェーブ飽和 `64×32` & `vec4` `Q8_0` CoopMat・Shared Expert インプレース `vec4` 行乗算・GPU タイムスタンプ分離 & 総合実機検証** | `AMATSUBAME_GPU_TIMING=1` の `ALL_COMMANDS`＋`TOP_OF_PIPE` 分離でタイムスタンプ漏れを解消し、実機 4-way Ablation により CoopMat 内 `exp()` Epilogue 融合の VGPR 占有率低下（`+4.2〜+6.1 ms`）を実証排除したうえで、2 ウェーブ（`64` WG）基準の `64×32` `linear_q8_0_coopmat32_m64`（`pp64` `[2048×4096]` `-30.5%`・`pp256` `[512×2048]` `-35.5%`）、全 `Q8_0` CoopMat 入力 128-bit `vec4`（`LDG.E.128`）ロード化、`gather_scatter_rows_vec4`＋Shared Expert インプレース `sigmoidScaleRows`（一時バッファ 40 個/chunk 撤廃）を実装。2× RTX 5060 Ti で **`pp64` `672.1`（`95.2 ms`）・`pp256` `1,436.5`（+13.8%）・`pp2048` `2,261.6`（`llama.cpp` 比 `97.8%`!!）・`pp4096` `2,280.6 tok/s`（`1,796.1 ms`, `110.1%` 大幅逆転!!）**、1× 16 GB で **`pp2048` `1,028.6 tok/s`（単機 1,000 tok/s 突破・3.01×!!）**、12 GB 相当で **`pp256` `611.3`（+9.5%）・`pp2048` `690.8 tok/s`（`2.96 s`）** を達成し `serve` Text/Vision MTP 検証を完了 | `82-coopmat-64x32-vec4-rowscale-and-occupancy.md` | **Neon** |

> **マイルストーン 11 達成（Phase 16 全 4 項目完了 — 実用 TTFT ゼロ PCIe 化・適応 MTP・2×/1× GPU Prefill 新記録）**:
> - **実用マルチターン & Vision TTFT の劇的短縮**: GPU 常駐遅延チェックポイント（`captureDeferredCheckpoint`）により TTFT 区間内の `65.9 MiB` PCIe 転送をゼロ化し、MTP `d=2` で **Text Turn 1 `672 → 204 ms`（3.29×）・Turn 2 `204 → 94 ms`（2.17×）・`768px` Vision Turn 2 `390 → 78 ms`（5.00×!!、通常 `63 ms`）** を達成。
> - **Adaptive MTP 投機制御**: `AdaptiveDraftController`（$C(K)=1.13+0.33K$・`</think>` 即時復帰）＋Top-1 確信度打ち切りにより、自由 `<think>` 思考での非投機割れを解消（**`75.2–84.0 tok/s`**）しつつ、コード生成で **`113.1 tok/s`**（`bench` `130.4–131.0 tok/s`・受諾 `100%`）を達成。
> - **2× / 1× GPU Prefill の `llama.cpp` Vulkan 逆転・肉薄**: `vkCmdFillBuffer` ゼロ初期化＋2 ウェーブ `64×32` & `vec4` `Q8_0` CoopMat＋`gather_scatter_rows_vec4` により、クロスベンダー `VK_KHR_cooperative_matrix` のまま 2× RTX 5060 Ti で **`pp4096` `2,280.6 tok/s`（`NV_coopmat2v` 版 `llama.cpp` 比 `110.1%` 逆転!!）・`pp2048` `2,261.6 tok/s`（`97.8%`）・`pp256` `1,436.5 tok/s`・`pp64` `672.1 tok/s`（`95.2 ms`）**、1× 16 GB で **`pp2048` `1,028.6 tok/s`（`3.01×`）** を達成。

---

## Phase 17: 低量子化（Q2〜Q3 / IQ2〜IQ3 系）対応・実用 API 強化・パッケージ配布基盤（完了・PR #149〜#154）

省メモリ環境（16〜32 GB RAM・8〜12 GB VRAM）でも `Qwen4-35B-A3B` クラスのモデルを実用稼働させるための **低量子化 GGUF カーネル群（CPU / AVX2 / Vulkan）** を主軸に、エージェント向け構造化出力・サーバー応答性改善・パッケージマネージャ配布基盤（`v1.0.0` 本配布に向けた準備）を段階的に整備したフェーズです。

| 順序 | 状態 | 項目 | 内容・狙い | 学習教材 (`docs/learn/`) | 推奨モデル |
| --- | --- | --- | --- | --- | --- |
| **17-1** | 完了（PR #149） | **低量子化 GGUF 第 1 弾：`Q2_K` / `Q3_K`（CPU・AVX2・Vulkan 基盤＆Prefill/Decode カーネル）** | `QuantFormat`・`GGUFFile`（type 10/11）・`GGMLDequantizer`・`FastCPUQuantGEMM`（Swift SIMD8＋C AVX2 `Q8_K`）・Vulkan Baseline / `dp4a` / Indirect MoE Decode 直接 `Q8_1` / Prefill CoopMat16・32 / GPU Embedding（mode 9/10）へ `Q2_K`（84 B）・`Q3_K`（110 B）を一気通貫実装し、Tier 1/2/3 数値一致テストを確立 | `83-low-bit-kquants-q2k-q3k.md` | **Neon** |
| **17-2** | 完了（PR #151） | **低量子化 GGUF 第 2 弾：`IQ2_*` / `IQ3_*`（`IQ2_XXS` / `IQ2_XS` / `IQ2_S` / `IQ3_XXS` / `IQ3_S`）& 実モデル検証** | 公式 `ggml-common.h` 準拠の単一情報源 `amatsubame_iq_grids.c` ＋ 17 KiB GPU 共通 LUT バッファ（`VulkanDevice.iqGridVkBuffer`）・キャリーなし `iqApplySign4x8` により、全 5 形式を CPU / Swift SIMD8 / C AVX2 `Q8_K` / Vulkan 全経路（Baseline / `dp4a` / Indirect MoE Decode 直接 `Q8_1` / Prefill CoopMat16・32）へ一気通貫実装。実モデル `Qwen4-35B-A3B-UD-IQ2_M` が **1× RTX 5060 Ti 16 GB 単機にオフロード 0 で全層常駐**し、**`tg64` `78.96 tok/s`・`d=2048` `70.34 tok/s`・`MTP draft=3` `100.83 tok/s`（64/64 完全一致）・`pp2048` `623.0 tok/s`（`load 4.5 s`）** を達成 | `84-importance-quants-iq2-iq3.md` | **Neon** |
| **17-3** | 完了（PR #152） | **構造化出力（`response_format`: `json_object` / `json_schema` 制約付きデコード）** | バイトレベル JSON / JSON Schema PDA（`$defs`/`$ref`・`const`・`enum`・`anyOf`/`oneOf`・厳密 `object`/`required`/`additionalProperties: false`・`array` `minItems`/`maxItems`）・先頭バイト 256 バケット＋`plainStringMask` 高速索引・`<think>...</think>` 透過・GPU インプレース `apply_logit_bitmask.comp`（31 KiB 転送・`-1e30` NaN 防止番兵・全語彙ダウンロードゼロ）を実装し、OpenAI `/v1/chat/completions` (`response_format`) および `/v1/responses` (`text.format`) と事前 HTTP 400 検証を統合 | `85-structured-outputs-and-constrained-decoding.md` | **Neon** |
| **17-4** | 完了（PR #153） | **Prefill / Vision 即時キャンセル応答・HTTP/1.1 Keep-Alive・BPE トークナイザ $O(N \log N)$ 高速化** | `InferenceCancellationToken`＋`ModelError.cancelled` を Prefill チャンク／デコーダ層／ViT ブロック境界へ伝播し、`poll`/`WSAPoll`＋`MSG_PEEK` 切断検知で GPU バッファ即解放＆未完キャッシュ非 commit を実現。`HTTPProtocol`/`HTTPServer` を HTTP/1.1 Keep-Alive（`TCP_NODELAY`・アイドル 15 秒・最大 100 要求・SSE は `close` 維持）へ対応し、`ByteLevelBPE.encodeChunkBytes` をゼロアロケーション FNV-1a ハッシュ表＋双方向連結リスト＋最小ヒープによる $O(N \log N)$ 実装へ高速化 | — | 標準/軽量 |
| **17-5** | 完了（PR #154） | **バイナリ配布拡充の準備（プリビルド自己更新 ＋ `winget` / `Homebrew` / Ubuntu `.deb` パッケージ生成・検証基盤）** | 純 Swift RFC 6234 SHA-256 検証＋原子的置換（Windows `.old` スワップ・失敗時ロールバック対応）の `PrebuiltReleaseUpdater` を `amatsubame update --channel stable`（`--prebuilt`/`--source`）および `AppUpdateManager` へ統合。加えて Ubuntu `.deb`（`Packaging/deb/`＋`Scripts/build-deb.sh`）・Windows `winget`（`Scripts/generate-winget-manifest.ps1`）・`Homebrew` Formula（`Packaging/homebrew/`＋`Scripts/generate-homebrew-formula.sh`）の生成・検証基盤を**準備まで**整備し、[docs/release.md](release.md) へ手順を記載（※ 実際の `winget-pkgs` 登録・Homebrew Tap 公開・APT 配布は **`v1.0.0` リリース時**に実施） | — | 標準/軽量 |

> **マイルストーン 12 達成（Phase 17 全 5 項目完了 — 低量子化 7 形式・Structured Outputs・Keep-Alive/キャンセル/高速 BPE・配布基盤準備）**:
> - **低量子化 GGUF 全 7 形式（`Q2_K`/`Q3_K`/`IQ2_XXS`/`IQ2_XS`/`IQ2_S`/`IQ3_XXS`/`IQ3_S`）一気通貫対応**: 実モデル `Qwen4-35B-A3B-UD-IQ2_M` が **1× RTX 5060 Ti 16 GB 単機にオフロード 0 で全層常駐**し、**`tg64` `78.96 tok/s`・`d=2048` `70.34 tok/s`・`MTP draft=3` `100.83 tok/s`（64/64 完全一致）・`pp2048` `623.0 tok/s`** を達成。
> - **Structured Outputs（`response_format` / `text.format`）**: バイトレベル JSON Schema PDA ＋ GPU インプレースビットマスク（`apply_logit_bitmask.comp`・`-1e30` NaN 防止番兵・全語彙ダウンロードゼロ）＋`<think>` 透過を実装。
> - **サーバー応答性・トークナイザ基盤**: Prefill/Vision 即時キャンセル（ソケット切断検知＋GPU バッファ即解放）、HTTP/1.1 Keep-Alive、$O(N \log N)$ ゼロアロケーション BPE（64 KiB 単一チャンク 71 ms）を実装。
> - **配布基盤の準備完了**: `amatsubame update --channel stable` の SHA-256 検証付きプリビルド直接置換と、`v1.0.0` 本配布向けの `.deb` / `winget` / `Homebrew` 生成・テスト基盤を整備完了（外部公開は `v1.0.0` で実施）。

---

## Phase 18: マルチベンダー GPU 列挙 & RDNA 4 / 大容量単 GPU / 汎用 Vulkan 高速化（完了・PR #155〜#158）

AMD Radeon AI PRO R9700 32 GB × 2 実機計測（PR #150・[docs/performance.md](performance.md) §1.4）およびプロファイル分析で特定した、**RDNA 4 / Intel Arc / RTX の全 Vulkan 環境へ共通して効く 4 つの高効果項目**を 1 項目 = 1 PR で完了したフェーズです。

| 順序 | 状態 | 項目 | 内容・狙い | 学習教材 (`docs/learn/`) | 推奨モデル |
| --- | --- | --- | --- | --- | --- |
| **18-1** | 完了（PR #155） | **短距離 Decode（`d >= 32`）GQA-8 Split-K 解放 & `64×32` Split-K `linear_f32_coopmat`（MoE Router）高速化** | `VulkanBackend+Attention.swift` の GQA-8 Split-K 閾値を `>= 128` から `>= 32` へ引き下げ（`TILE_KV=16` 整合分割数・FP16/Q8_0 両対応）、`linear_f32_coopmat.comp` を 32-lane 128B 単一行コアレス維持のまま `64×32` タイル（`matB` 2× 再利用）＋Z 軸 Split-K＋決定論的 `reduce_splitk_f32.comp`＋直接 `coopMatStore` へ刷新。2× RTX 5060 Ti で **`d=64` Decode `77.22 → 86.00–86.33 tok/s`（+11.8%・`11.58 ms/tok`）・`linear_f32_coopmat` ~3× 短縮（Top 12 消滅）** を達成 | `86-short-range-splitk-and-f32-router-coopmat.md` | **Neon** |
| **18-2** | 完了（PR #156） | **初回 Prefill 状態バッファ（GDN 30 層 + KV 10 層）のサブアロケーション＆プール再利用化** | `.state` 専用 VRAM スラブ・サブアロケータ（`StateArenaFreeList` Best-Fit＋隣接結合・64 MiB スラブ）＋完全一致状態バッファプール（KV 倍増時自動フラッシュ＆結合）を実装し、初回 Prefill の `.state` `vkAllocateMemory` を 90+ 回 → 1〜2 回（再利用時 0 回）へ統合。2× RTX 5060 Ti で **`pp64` `119.6 → 106.9 ms`（`-12.8 ms`）・`pp2048` `905.3 → 888.7 ms`（`2,304.6 tok/s`・対 `llama.cpp` 99.6%!!）・プロファイル `gdn=1.3 ms / attn=0.3 ms`** を達成 | `87-state-buffer-pooling-and-suballocation.md` | **Neon** |
| **18-3** | 完了（PR #157） | **単 GPU 大容量 VRAM（`>= 20 GiB`・全層常駐）向け Prefill チャンクサイズ動的拡張（`256 → 512`）** | `Qwen4Model.computeRecommendedPrefillChunkSize` により 2× GPU パイプラインおよび 12/16 GB・オフロード構成では `256` を維持しつつ、`>= 20 GiB` 単 GPU 全層常駐・CoopMat 対応環境では `512` へ自動切替（`AMATSUBAME_PREFILL_CHUNK_SIZE` 明示指定対応・大容量 GPU の `maxLargePoolBytes` `96 → 192 MiB` 拡張込み）。`seqLen=512・topK=8`（`totalSlots=4096`）CoopMat32 数値一致と実モデル `pp2048` 動作を検証完了 | — | **Neon** |
| **18-4** | 完了（PR #158） | **非 NVIDIA GPU 向け Vulkan 物理デバイス直接列挙 & `VK_EXT_memory_budget` テレメトリ／マルチ GPU 配置** | キャッシュ済み軽量 `VkInstance` による `VulkanDevice.enumerateTelemetryDevices()`（`VkPhysicalDeviceIDProperties` UUID＋`VK_EXT_memory_budget` 実 VRAM 使用量・予算）と単体 GPU 優先フィルタ（Lavapipe 除外・単体 GPU 共存時の iGPU 自動除外）を実装し、`SystemTelemetryCollector.mergeGPUDevices`（UUID 重複排除・`nvidia-smi` 優先統合）経由で Studio モニター・GPU 選択・`GPUPlacement` へ統合。AMD（2× R9700 等）や Intel Arc でも `nvidia-smi` なしでマルチ GPU 配置・VRAM 監視が動作 | — | 標準/軽量 |

> **マイルストーン 13 達成（Phase 18 全 4 項目完了 — RDNA 4 / 大容量単 GPU / マルチベンダー Vulkan 全面強化）**:
> - **短距離 Decode & MoE Router**: `d >= 32` GQA-8 Split-K ＋ `64×32` Split-K `linear_f32_coopmat` により、2× RTX 5060 Ti で `d=64 tg64` **`86.00–86.33 tok/s`**（+11.8%、**`llama.cpp b13559` Vulkan `84.65 tok/s` を超過!!**）、Router ~3× 短縮を達成。
> - **初回 Prefill `.state` サブアロケーション**: 90+ 回の `vkAllocateMemory` を 1〜2 回（再利用時 0 回）へ統合し、2× RTX 5060 Ti で `pp64` **`-12.8 ms`**、`pp2048` **`2,304.6 tok/s`**（`888.7 ms`・**`llama.cpp` 比 99.6%!!**）を達成。
> - **大容量単 GPU `chunkSize = 512` & 非 NVIDIA Vulkan テレメトリ**: `>= 20 GiB` 単 GPU 全層常駐環境での `512` チャンク自動拡張、および `VK_EXT_memory_budget` 対応のマルチベンダー GPU 自動列挙・マルチ GPU 配置統合を完了（AMD R9700 × 2 / Intel Arc で即利用可能）。

---

## Phase 19: 次世代量子化・ローカル RAG・適応マルチ GPU 再配分・システムトレイ常駐（完了・PR #159〜#164）

Phase X から優先度の高い 6 領域を昇格させ、1 項目 = 1 PR で段階的に実装・実機検証を完了したフェーズです。

| 順序 | 状態 | 項目 | 内容・狙い | 学習教材 (`docs/learn/`) | 推奨モデル |
| --- | --- | --- | --- | --- | --- |
| **19-1** | 完了（PR #159） | **非 MoE Dense `Q4_K` / `Q5_K` / `Q6_K` の Tensor Core CoopMat GEMM 化** | 1 テンプレート `linear_kquant_coopmat.comp`（64×64 & 64×32・128-bit `uvec4`/`vec4` ロード・2 ウェーブ占有率ゲート）で 6 本の SPIR-V を生成し `VulkanKernelDispatcher` / `VulkanBackend` へ統合。1× RTX 5060 Ti `UD-IQ2_M` で **`pp256` `611.7 → 1,401.3 tok/s`（2.29×）・`pp2048` `623.0 → 1,472.1 tok/s`（2.36×・`-1.90 s`）・`pp64` `407.1 → 560.2 tok/s`（+37.6%）** を達成 | `88-dense-kquant-coopmat-gemm.md` | **Neon** |
| **19-2** | 完了（PR #160） | **極低量子化（1-bit 系 `IQ1_S` / `IQ1_M`・Ternary `TQ1_0` / `TQ2_0`）& `Q8_K` 追加 GGUF 型対応** | 公式 `ggml-common.h` 準拠で `Q8_K` (type 15)・`IQ1_S` (19)・`IQ1_M` (29)・`TQ1_0` (34)・`TQ2_0` (35) を `GGUFFile` / `GGMLDequantizer` / `FastCPUQuantGEMM`（Swift SIMD8＋C AVX2 `Q8_K`）/ Vulkan 全経路（33 KiB 共有 LUT バッファ・Baseline / `dp4a` / Indirect MoE 35 本の SPIR-V）へ一気通貫実装し、Tier 1/3 数値一致テストを確立 | `89-ultra-low-bit-1bit-ternary-and-q8k-quants.md` | **Neon** |
| **19-3** | 完了（PR #161） | **軽量ローカル RAG（ローカルフォルダ全文検索・BM25・引用付き回答＋Studio UI）** | 外部依存ゼロの純 Swift `LocalRAGStore`（Okapi BM25＋日英バイグラム/識別子分割・増分 `mtime` キャッシュ・シンボリックリンク脱出防御・行番号付きチャンク）・`/api/rag/*` API・`/v1/chat/completions` & `/v1/responses` 自動コンテキスト注入＆構造化 `citations`・Studio サイドバー管理パネル＆引用カードを実装・ブラウザ実機確認完了 | `90-local-folder-rag-bm25-and-citations.md` | **Neon** |
| **19-4** | 完了（PR #162） | **ネイティブ FP4（`MXFP4` / `NVFP4`・Blackwell `VK_EXT_shader_ocp_microscaling_types` 判定＆Vulkan / CPU カーネル）** | GGML `MXFP4` (type 39: 17 B, E8M0 + 32×E2M1)・`NVFP4` (type 40: 36 B, 4×UE4M3 + 64×E2M1) を全経路へ実装。Blackwell `VK_EXT_shader_ocp_microscaling_types` 検出で `nativeFP4` Capability を有効化し、AVX2 `vpshufb`・Vulkan Baseline / `dp4a` / Indirect MoE / Tensor Core 64×64・64×32 CoopMat（18 本の SPIR-V）を RTX 5060 Ti 実機（Validation Layer 有効）で検証完了 | `91-mxfp4-e2m1-and-blackwell-native-fp4.md` | **Neon** |
| **19-5** | 完了（PR #163） | **マルチ GPU クロック・サーマル実態に応じた動的層境界再配分** | `nvidia-smi` 12 列（SM クロック・最大クロック・NVML スロットル理由 `0xEC`、旧 7/8/9 列後方互換・アイドル P8 保護）・`GPUHardwareMetrics.effectivePerformanceScore`・`GPUPlacement` 性能重み付き配置＆実測ステップ時間フィードバック用 **Minimax DP（`rebalanceForMeasuredTimings`・VRAM 制約厳守）** を実装 | `92-adaptive-multi-gpu-clock-thermal-rebalancing.md` | **Neon** |
| **19-6** | 完了（PR #164） | **システムトレイ常駐＋クイック呼び出し（`--tray` / `--tray-hotkey`）** | `SystemTrayHost`（Windows Win32 `Shell_NotifyIconW`＋`RegisterHotKey` 既定 `Ctrl+Alt+A`・Linux Ayatana AppIndicator3 動的 `dlopen`・macOS `NSStatusBar`）を実装し、`amatsubame app --tray` / `amatsubame serve --tray` / `--tray-hotkey <combo\|none>` と右クリックメニュー（状態表示・Studio 再表示・モデルアンロード・API URL コピー・終了）を整備 | `93-system-tray-residency-and-quick-launch.md` | **Neon** / 標準 |

> **マイルストーン 14 達成（Phase 19 全 6 項目完了 — 次世代量子化・ローカル RAG・Blackwell FP4・適応マルチ GPU・トレイ常駐）**:
> - **Dense K-Quant CoopMat GEMM（PR #159）**: 1× RTX 5060 Ti `UD-IQ2_M` で **`pp2048` `623.0 → 1,472.1 tok/s`（2.36×・`-1.90 s`）・`pp256` `611.7 → 1,401.3 tok/s`（2.29×）** を達成。
> - **極低量子化 1-bit / Ternary / `Q8_K`（PR #160）**: `Q8_K`・`IQ1_S`・`IQ1_M`・`TQ1_0`・`TQ2_0` の 5 形式を CPU / AVX2 / Vulkan 全経路（35 本の SPIR-V・33 KiB LUT 統合）へ一気通貫対応。
> - **軽量ローカル RAG（PR #161）**: 外部依存ゼロの純 Swift BM25＋日英バイグラム索引・増分 `mtime` キャッシュ・`/api/rag/*`・チャット自動注入＆引用カード・Studio サイドバー UI を実装（`docs/learn` 91 files / 568 chunks 実機ブラウザ確認済）。
> - **OCP Microscaling FP4 & Blackwell `nativeFP4`（PR #162）**: `MXFP4`（type 39）・`NVFP4`（type 40）と RTX 5060 Ti 実機 `VK_EXT_shader_ocp_microscaling_types` 検出・Tensor Core CoopMat / `dp4a` / AVX2（18 本の SPIR-V、計 301 本）を Validation Layer 有効で検証完了。
> - **適応マルチ GPU クロック/サーマル再配分（PR #163）**: `nvidia-smi` 12 列拡張（アイドル P8 保護）＋実測時間ベースの大域最適 Minimax DP 層境界再配分（VRAM 上限厳守）を実装。
> - **システムトレイ常駐＋クイック呼び出し（PR #164）**: クロスプラットフォームトレイ常駐とグローバルホットキー即起動を実装。

---

## Phase 20: 汎用 Vulkan Prefill 深掘り高速化 & Blackwell FP4 Decode 融合（完了・PR #165〜#168）

RTX 5060 Ti 実機プロファイルで残っていた Prefill の明確なボトルネック（細長・高 `K` `Q8_0` 射影、MoE `IQ4_XS` / 入力スカラーロード、GatedDeltaNet 直列再帰）を汎用 `VK_KHR_cooperative_matrix` / Vulkan 1.3 準拠のまま解消し、あわせて他 GPU 環境へ一切悪影響を与えずに Blackwell FP4 融合 MoE 経路を整備完了したフェーズです。

| 順序 | 状態 | 項目 | 内容・狙い | 学習教材 (`docs/learn/`) | 推奨モデル |
| --- | --- | --- | --- | --- | --- |
| **20-1** | 完了（PR #165） | **細長・高 `K` `Q8_0` CoopMat への Z 軸 Split-K ＋ 直接 `coopMatStore` 導入** | `linear_q8_0_coopmat32.comp`（`32×32` / `64×32`）へ Z 軸 Split-K（2/4/8 分割＋決定論的 `reduce_splitk_f32`）と 4 要素アライン直接 `coopMatStore` を導入し、`[260×8192]` / `[512×2048]` / `[64×2048]` の SM 遊休と `pp64` の `quantize_q8_1 + dp4a` 落ちを解消。2× RTX 5060 Ti で **`pp64` `579.3 → 797.4 tok/s`（`80.26 ms`, +37.7%・`llama.cpp` 102.4% 逆転）・`pp256` `1,423.6 → 1,536.9 tok/s`（+8.0%）・`pp2048` `2,293.7 → 2,417.3 tok/s`（`847.2 ms`, +5.4%・`llama.cpp` 104.5% 逆転）** を達成 | `94-q80-coopmat-splitk.md` | **Neon** |
| **20-2** | 完了（PR #166） | **MoE Prefill CoopMat（`IQ4_XS` 最適化・全形式 `vec4` 入力ロード・LUT 共有メモリ化）** | `linear_moe_kquant_coopmat.comp` 全 11 形式の入力 `X` を 128-bit `vec4` ロード（4→1 命令）へ刷新し、`IQ4_XS`（136 B = 17×8 B）を 64-bit `uvec2` 非重複ロード（4→1 ロード）＋共有メモリ `sIQ4Lut[16]` 化。2× RTX 5060 Ti で **`pp2048` `2,417.3 → 2,752.6 tok/s`（`744.0 ms`, +13.9%・`llama.cpp` 比 119.0%!!）・`pp4096` `2,498.6 tok/s`（120.7%!!）・`pp256` `1,536.9 → 1,694.5 tok/s`（+10.3%）**、1× 16 GB で **`UD-Q4_K_M` `pp256` `1,003.3 tok/s`（5.98×）・`UD-IQ2_M` `pp2048` `1,686.2 tok/s`（+14.5%）** を 100% ビット一致で達成 | `95-moe-coopmat-vec4-and-iq4xs.md` | **Neon** |
| **20-3** | 完了（PR #167） | **GatedDeltaNet & Causal Conv1D Prefill 最適化（レジスタ・スライディングウィンドウ＋4 トークン先読み・バリア削減）** | `causal_conv1d_silu.comp`（通常＆MTP スナップショット）に `kernelSize=4, histLen=3` 明示レジスタ・スライディングウィンドウを導入し毎トークンのグローバル読込を 8→1 回へ削減（Top 12 ボトルネックから完全消滅）。併せて `gated_deltanet_step.comp` の 4 トークン先読み L2 正規化・共有 `decay/beta`・二重バッファ化で `barrier()` を 6→2.75 回/tok へ削減（Warp-K 並列 2 案は実機 A/B 計測で Q/K 帯域増幅＋Shuffle 遅延を実証し不採用）。2× RTX 5060 Ti で **`pp256` `1,694.5 → 1,795.2 tok/s`（`142.6 ms`, `llama.cpp` 比 94.7%）・`pp2048` `2,752.6 → 2,916.2 tok/s`（`702.3 ms`, 126.1%!!）・`pp4096` `2,498.6 → 2,910.7 tok/s`（`1,407.2 ms`, +16.5%・140.6%!!）** を 100% ビット一致で達成 | `96-gated-deltanet-prefill-optimization.md` | **Neon** |
| **20-4** | 完了（PR #168） | **Blackwell `MXFP4` / `NVFP4` Decode 融合 MoE & Prefill CoopMat カーネル（他 GPU 影響ゼロ）** | `MXFP4`（type 39）/ `NVFP4`（type 40）向けに Decode 4-Wave 融合（`moe_gate_up_q81_dp4a` / `moe_down_reduce_dp4a`）および Prefill / Streamed MiniBatch 向け Tensor Core CoopMat16/32（`moe[_gate_up]_coopmat[32]`）の新規 12 SPIR-V シェーダー（計 313 本）を純粋追加。既存 301 本の `.spv` 差分ゼロ・他 GPU／既存量子化経路への悪影響ゼロを厳守しつつ RTX 5060 Ti（Vulkan Validation Layer 有効）で全経路の数値一致を確認 | `97-fp4-fused-moe-decode.md` | **Neon** |

> **マイルストーン 15 達成（Phase 20 全 4 項目完了 — クロスベンダー Vulkan で `llama.cpp` Vulkan を全面超過・FP4 MoE 完全融合）**:
> - **2× RTX 5060 Ti `UD-Q4_K_M`（`f16` KV・100% ビット一致）**: 汎用 `VK_KHR_cooperative_matrix` のまま **`pp64` `797.4 tok/s`（`llama.cpp` 比 102.4%）・`pp256` `1,795.2 tok/s`（94.7%）・`pp2048` `2,916.2–2,921.7 tok/s`（126.1–126.3% 圧勝!!）・`pp4096` `2,910.7 tok/s`（140.6% 圧勝!!）** に到達し、単機 16 GB でも **`UD-Q4_K_M` `pp256` `1,003.3 tok/s`（5.98×）・`UD-IQ2_M` `pp2048` `1,686.2 tok/s`** を記録。
> - **Blackwell `MXFP4` / `NVFP4` 融合 MoE**: Decode 4-Wave 融合（`gate_up_q81_dp4a`＋`down_reduce_dp4a`）と Prefill CoopMat16/32（新規 12 SPIR-V）を既存 301 シェーダー 0 バイト変更で整備完了。

---

## Phase 21: 実機プロファイル由来の汎用 Vulkan 追加高速化（完了・PR #170〜#172）

Phase 20 完了時点の `AMATSUBAME_GPU_TIMING=1` / `AMATSUBAME_PROFILE=1` 実測で特定した 4 つのボトルネックを、クロスベンダー Vulkan 1.3 のまま 1 項目 = 1 PR（A/B 実証ベース）で解消したフェーズです。

| 順序 | 状態 | 項目 | 内容・狙い | 学習教材 (`docs/learn/`) | 推奨モデル |
| --- | --- | --- | --- | --- | --- |
| **21-1** | 完了（PR #170） | **Decode MoE ルーター刷新（`moe_topk_warp` バリア 0 化 ＋ 4 ワープ `linear_f32_vec4` & Dual Router 融合）** | `moe_topk_warp.comp`（Wave32 1 ワープ・`barrier()` 0 回・レジスタ保持・`subgroupMin` 厳密タイブレーク、`0.51 → < 0.08 ms`）と `linear_f32_vec4.comp`（4 ワープ/列 28.4 ワープ/SM・`LDG.E.128` 2 回先発行・MTP 4 行重み共有）および Decode Wave 1 `routerGate + sharedExpertGate` 融合 `linear_f32_vec4_dual`（-40 ディスパッチ/tok）を実装。2× RTX 5060 Ti で **`tg64` `85.76 → 87.39 tok/s`（`11.44 ms/tok`, `llama.cpp` 比 103.2%）・`MTP d=3` `130.97 → 140.67 tok/s`（140 tok/s 突破!!・64/64 一致）・`pp64` `827.4 tok/s`（106.3%）** を達成 | `98-fast-moe-router-and-warp-topk.md` | **Neon** |
| **21-2** | 検証済（最適確認） | **Decode `Q8_0 [260×8192]` 並列度・`hc_up` 4 列化・GPU 0 `submits` A/B 実測** | 2× RTX 5060 Ti クリーン A/B 計測で 4 案（`hc_up` 4 列/WG: `85.9`/`127.0`、`Q8_0` 128 スレッド: `85.9`/`125.8`、`submits=1`: `78.5–80.7`、`kickOffset=2`: `83.8–84.5`）がいずれも現行 `main`（`87.39`/`140.67 tok/s`）を下回ることを実証し、現行 256 スレッド・2 列・`kickOffset=4` の最適性を確認（不採用・知見を教材記録） | `99-moe-coopmat-indirect-dispatch-and-decode-ab.md` | **Neon** |
| **21-3** | 完了（PR #171） | **MoE Prefill CoopMat の `vkCmdDispatchIndirect` 化 & 直接スキャッタ `moe_group_tiles_16`** | `tiles[1..6]` 埋め込み `VkDispatchIndirectCommand`（追加バッファ 0・選択的 `DRAW_INDIRECT_BIT` バリア）と `moe_group_tiles_16` の直接スキャッタ化（SMEM `15→3 KiB`・2,048 スロット上限撤廃）を実装（`seq=256` `TILE_M16` vs `TILE_M32` は A/B で `TILE_M32` 優位を確認し維持）。`pp256` GPU 合計 `-3.25 ms`、1× `UD-IQ2_M` **`pp2048` `1,686.2 → 1,771.2 tok/s`（+5.0%）**、2× `UD-Q4_K_M` **`pp4096` `1,398.75 ms`（`2,928.3 tok/s`・141.4%）** を達成 | `99-moe-coopmat-indirect-dispatch-and-decode-ab.md` | **Neon** |
| **21-4** | 完了（PR #172） | **2× GPU Prefill 負荷均衡（`22/18 → 20/20`）& 4 ストリーム融合 `hc_stream_inject_rmsnorm_vec4_ms4`** | 同クラスマルチ GPU の Prefill 計算量均等配置（`layerCap` 厳守・デスクトップ消費時自動クランプ・異種 GPU 従来維持）により GPU 0/1 不均衡を `24.1% → 1.8%`（`77.07/62.08 → 70.42/69.15 ms`）へ解消し、Prefill 専用 4 ストリーム一括融合 `hc_stream_inject_rmsnorm_vec4_ms4`（WG/バリア/`blockOut` 読込 1/4 化）を追加。2× RTX 5060 Ti で **`pp2048` `3,136.1 tok/s`（`653.1 ms`, 3,100 tok/s 突破・`llama.cpp` 比 135.6%!!）・`tg64` `87.48 tok/s`（過去最高・103.3%）・`pp4096` `2,905.6 tok/s`（140.3%）** を達成（※ 2 GPU 並列モデルロードは `Qwen4Model.swift` 実装済みを確認） | `100-prefill-pipeline-balance-and-hc-inject.md` | **Neon** |

> **マイルストーン 16 達成（Phase 21 全 4 項目完了 — 2× GPU `pp2048` 3,136 tok/s・`tg64` 87.5 tok/s・`MTP d=3` 140.7 tok/s 突破!!）**:
> - **Decode & MTP 新記録（PR #170 + #172）**: Wave32 バリア 0 `moe_topk_warp`＋4 ワープ `linear_f32_vec4_dual` により、2× RTX 5060 Ti で **`tg64` `87.48 tok/s`（`11.43 ms/tok`, `llama.cpp` 比 103.3%）**、**`MTP d=3` `140.67 tok/s`（`7.11 ms/tok`, 140 tok/s 突破・64/64 完全一致）**、**`pp64` `827.4 tok/s`（106.3%）** を達成（Phase 21-2 A/B 実測で既存 `Q8_0` / `hc_up` / `kickOffset=4` の最適性も確認）。
> - **Prefill `vkCmdDispatchIndirect` & 2× GPU パイプライン均衡化（PR #171 + #172）**: 空タイル WG ゼロの `vkCmdDispatchIndirect`＋直接スキャッタ `moe_group_tiles_16`＋`20/20` 計算量均等配置＋`hc_stream_inject_rmsnorm_vec4_ms4` により、2× RTX 5060 Ti で **`pp2048` `3,136.1 tok/s`（`653.1 ms`, 3,100 tok/s 突破・`llama.cpp` 比 135.6%!!）・`pp4096` `2,905.6–2,928.3 tok/s`（140.3–141.4% 圧勝!!）**、1× `UD-IQ2_M` で **`pp2048` `1,771.2 tok/s`（+5.0%）** を達成。

---

## Phase 22: FlashAttention-2 CoopMat・`Q8_0`/MoE CoopMat 刷新・MTP 並列融合 ＆ `ReadFile` ロード短縮（完了・PR #173〜#176）

クロスベンダー Vulkan 1.3 のまま `llama.cpp` Vulkan（`NV_coopmat2v`）を全項目で完全逆転し、さらに長文 Prefill・MTP 投機・モデル起動速度を引き上げるフェーズです。

| 順序 | 状態 | 項目 | 内容・狙い | 学習教材 (`docs/learn/`) | 推奨モデル |
| --- | --- | --- | --- | --- | --- |
| **22-1** | 完了（PR #173） | **Prefill Attention（Dense / Sparse）の Tensor Core CoopMat（FlashAttention-2）化** | Split-D 4-Warp `VK_KHR_cooperative_matrix` カーネル（`gqa_attention_gqa8_coopmat.comp`・Dense/Sparse × FP16/Q8_0 全 4 変種・`25.6 KiB < 32 KiB` SMEM・スピル 0・32 キーあたり 3 バリア・`totalKVLen > 256` ゲート）を実装。Dense Attention **`41.4 → 15.1 ms`（2.74×）**・Sparse `-13%`、2× `UD-Q4_K_M` **`pp2048` `3,258.6 tok/s`（`628.5 ms`, `llama.cpp` 比 140.9%!!）**、1× `UD-IQ2_M` **`pp2048` `1,849.0 tok/s`（+4.4%）** を達成 | `101-coopmat-flash-attention-prefill.md` | **Neon** |
| **22-2** | 完了（PR #174） | **非 MoE `Q8_0` CoopMat 刷新（`BK=64`＋分岐発散 0＋4 スレッド/行コアレス＋直接 `coopMatStore`）** | `linear_q8_0_coopmat.comp` / `linear_q8_0_coopmat32.comp` を `BK=64`（2 ブロック一括・`barrier()` 半減）・`wBlk = tid >> 6` 分岐発散 0・4 スレッド/行コアレス読込・直接 `coopMatStore` へ刷新。`pp256` GPU 合計 `-2.45 ms`（GPU 0 `69.36 ms`・GPU 1 `67.76 ms`、`[4096×2048]` -12.0%・`[9216×2048]` -12.5%・`[260×8192] sk4` -9.1%）、2× `UD-Q4_K_M` **`pp2048` `3,351.9 tok/s`（`611.0 ms`, 3,350 tok/s 突破・`llama.cpp` 比 144.9%!!）** を 100% ビット一致で達成 | `102-q80-coopmat64-direct-store-and-bk64.md` | **Neon** |
| **22-3** | 完了（PR #175） | **MoE Prefill CoopMat32（`Q6_K` `BK=64`・`IQ4_XS` シャッフル LUT・`Q4_K`/`Q5_K` レジスタ再利用）最適化** | 占有率 A/B 計測に基づき `Q6_K` のみ `BK=64`＋`read4U32LE` 5 ワード連読＋`qh` 4× 再利用（**`~42.5 → 33.98 ms`, -20.0%・~395 GB/s**）、`IQ4_XS` を `subgroupShuffle` LUT（ゼロ SMEM `iq4LutVal` フォールバック）＋連続 `STS` 化（**`92.75 → 89.10 ms`, -3.9%**）、`Q4_K`/`Q5_K` を `BK=32` 6 WG/SM 維持のまま `subPair` `cachedQv` レジスタ再利用化。2× `UD-Q4_K_M` **`pp256` `1,824.1 tok/s`（`140.3 ms`, `llama.cpp` 比 96.2%）・`pp2048` `3,372.5 tok/s`（`607.3 ms`, 145.8%!!）**、1× `UD-IQ2_M` **`pp2048` `1,851.1 tok/s`** を 100% ビット一致で達成 | `103-moe-coopmat32-iq4xs-q6k-optimization.md` | **Neon** |
| **22-4** | 完了（PR #176） | **MTP 投機検証（`seq=2..4`）並列融合 & Windows `ReadFile` 直接ステージング転送** | `linear_iq4_xs_dp4a` `subgroupShuffle` LUT＋`xQ8` 再利用（**`1.49–2.34 → 0.45 ms`, 3.3〜4.8×**）、`moe_group_tiles` `vkCmdDispatchIndirect`、`forwardIndirectMoEBatch4`（Dual Router＋`rows=1..4` `gate_up_silu_vec4`、-120 ディスパッチ/verify）、`linear_q8_0_2col_vec4` `rows=1..4`（`[2048×4096]` -26%）、および Win32 プール済み `ReadFile` 直接 Vulkan `HOST_CACHED` ステージング転送＋`embed_tokens` 並列ロードを実装。2× `UD-Q4_K_M` **`MTP d=3` `142.85 tok/s`（`7.00 ms/tok`）・`MTP d=2` `126.29 tok/s`（+5.6%）・`host_rss` `23,013 → 467 MiB`（-98.0%!!）・`load_ms` `4,962 → 4,502 ms`**（GPU 1 PCIe Gen4 x2 物理上限到達）、1× `UD-IQ2_M` **`load_ms` `4,671 → 2,658 ms`（1.76×, `-2.01 s`）・`host_rss` `14,867 → 628 MiB`（-95.8%!!）** を 64/64 ビット一致で達成 | `104-mtp-batch4-and-parallel-model-load.md` | **Neon** |

> **マイルストーン 17 達成（Phase 22 全 4 項目完了 — `pp2048` 3,372 tok/s・`MTP d=3` 142.9 tok/s・Windows ロード 1.76×＆ホスト RAM -98%!!）**:
> - **Prefill Attention & `Q8_0` / MoE CoopMat 全面刷新（PR #173〜#175）**: Split-D 4-Warp FlashAttention-2 CoopMat（Dense Attention **2.74×**）、非 MoE `Q8_0` `BK=64`（分岐発散 0・4t/row コアレス・直接 `coopMatStore`）、MoE `Q6_K` `BK=64`（**-20.0%・~395 GB/s**）・`IQ4_XS` シャッフル LUT（-3.9%）・`Q4_K`/`Q5_K` レジスタキャッシュにより、2× RTX 5060 Ti で **`pp2048` `3,372.5 tok/s`（`607.3 ms`, `llama.cpp` 比 145.8% 圧勝!!）・`pp256` `1,824.1 tok/s`（96.2%）**、1× `UD-IQ2_M` で **`pp2048` `1,851.1 tok/s`** を達成。
> - **MTP `seq=2..4` 並列融合 & Win32 `ReadFile` 直接ステージング（PR #176）**: 2× GPU で **`MTP d=3` `142.85 tok/s`（`7.00 ms/tok`）・`MTP d=2` `126.29 tok/s`（+5.6%）** を 64/64 ビット一致で達成。さらに Windows の `MapViewOfFile` 4 KiB ソフトページフォルト競合をプール済み `ReadFile` 直接ステージングで迂回し、**1× `UD-IQ2_M` `load_ms` `4,671 → 2,658 ms`（1.76×）・2× `UD-Q4_K_M` `host_rss` `23,013 → 467 MiB`（-98.0% / -22.5 GiB!!）** を達成。

---

## Phase 23: MTP ドラフト軽量 `lm_head`・低量子化 Prefill/Decode・`pp256` 完全逆転 ＆ Chunkwise GDN（完了・PR #177〜#180）

Phase 22 完了後の実機プロファイルから特定した 4 つの残余ボトルネックを 1 項目 = 1 PR で解消し、汎用 Vulkan のまま `llama.cpp` Vulkan（`NV_coopmat2v`）に対する **全 Prefill / Decode 項目での完全逆転** を達成したフェーズです。

| 順序 | 状態 | 項目 | 内容・狙い | 学習教材 (`docs/learn/`) | 推奨モデル |
| --- | --- | --- | --- | --- | --- |
| **23-1** | 完了（PR #177） | **MTP ドラフト専用オンザフライ `Q4_K` `lm_head` ＆ 分岐ゼロ K-Quant `dp4a`** | `quantize_to_q4_k.comp`（`Q8_0`/`Q6_K`/`F16`/`BF16 → Q4_K`・空き VRAM `>= 1 GiB` ゲート・~2 ms）で MTP ドラフト専用軽量 `lm_head`（286 MB）を生成（検証は厳密 `lmHead` 維持で 100% ビット一致）し、`linear_q4_k_dp4a` / `linear_q5_k_dp4a` の `decodeScaleMinK4` 分岐ゼロ化＋2 ブロック先読みを導入。2× `UD-Q4_K_M` **`MTP d=3` `165.65 tok/s`（`6.04 ms/tok`, +16.0%）・`MTP d=2` `143.65 tok/s`（+13.7%）**、1× `UD-IQ2_M` **`MTP d=3` `83.68 → 98.14 tok/s`（+17.3%）** を 64/64 ビット一致で達成 | `105-mtp-draft-q4k-lmhead-and-branchless-kquant.md` | **Neon** |
| **23-2** | 完了（PR #178） | **低量子化（`UD-IQ2_M` 等）Prefill（`IQ2`/`IQ3` SMEM LUT・ワイドロード）＆ Decode（`Q6_K` HC Up 融合・`qHidden` 再利用）** | `linear_moe_kquant_coopmat` 全 5 IQ2/IQ3 形式の共有メモリ `sIqGrid`＋ヘッダ再利用・ワイドロード（`IQ2_S` **2.33×**・`IQ3_S` **1.53×**・`pp2048` GPU `-154.6 ms`）、`hc_up_sigmoid_mul_mean_q6_k` 4 ワープ単一カーネル融合（324→81 ディスパッチ）、非 `Q8_0` Shared Expert `qHidden` 再利用（`quantize_q8_1` 264→141 回）、`quantize_to_q4_k` `Q5_K` 対応を実装（16 GB 単機 `chunk=512` は OOM 実証により `>= 20 GiB` 維持）。1× `UD-IQ2_M` **`pp64` `1,033.2`（+32.7%）・`pp256` `2,075.4`（+24.0%）・`pp2048` `2,239.0 tok/s`（`914.7 ms`, +21.0%・1 秒切り!!）・`tg64` `94.42 tok/s`（+15.7〜20.0%）・`d=2048` `82.33 tok/s`・`MTP d=3` `101.11 tok/s`** を達成 | `106-low-bit-prefill-and-decode-optimization.md` | **Neon** |
| **23-3** | 完了（PR #179） | **非融合 CoopMat MoE Gate/Up 並列化・分岐レス K-Quant・量子化コスト重み付き `19/21` 層均衡** | `forwardIndirectMoERoutedPrefill` の非融合 CoopMat Gate/Up 並列ディスパッチ（`tilesBuf` 3 射影共有・SMEM `16.9→11.8 KiB`・バリアなし末尾重複・ピーク VRAM 増 0・混在量子化対応）、`linear_moe_kquant_coopmat`/`linear_kquant_coopmat` 分岐レス `decodeScaleMinK4` ＆ `IQ4_XS` 2 サブブロック 32B セクタ読込、`Qwen4MemoryProfile.layerPrefillCosts` による `19/21` 自動層均衡（GPU 0/1 不均衡 `8.1% → 2.7%`）を実装。2× `UD-Q4_K_M` **`pp64` `848.4 tok/s`（109.0%）・`pp256` `1,837.0 tok/s`（`139.4 ms`, 96.9%）・`pp2048` `3,515.2 tok/s`（`582.6 ms`, 3,500 tok/s 突破・151.9%!!）**、1× `UD-IQ2_M` **`pp256` `2,098.3`・`pp2048` `2,276.2 tok/s`（`899.7 ms`, 900 ms 切り!!）** を達成 | `107-unfused-coopmat-moe-and-quant-aware-balance.md` | **Neon** |
| **23-4** | 完了（PR #180） | **`GatedDeltaNet` Prefill の Chunkwise 並列化（WY 表現＋Tensor Core CoopMat）** | チャンクサイズ $C=32$ の WY 表現 Chunkwise Parallel GatedDeltaNet（`gated_deltanet_chunk_prep_coopmat.comp` [256 WG 飽和・32 列並列バリア 0 厳密 FP32 三角逆行列] ＋ `gated_deltanet_chunk_state_coopmat.comp` [FP32 CoopMat レジスタ常駐状態更新・逐次 256→8 チャンク]）を実装。2× `UD-Q4_K_M` **`pp64` `913.4 tok/s`（117.3%）・`pp256` `1,908.5–1,916.7 tok/s`（`133.56 ms`, `llama.cpp` `1,895.95` 比 101.1% 完全逆転!!）・`pp2048` `3,606.5 tok/s`（`567.9 ms`, 3,600 tok/s 突破・155.9%!!）・`pp4096` `3,218.9 tok/s`（`1,272.5 ms`, 155.5%!!）**、1× `UD-IQ2_M` **`pp256` `2,144.6`（`119.4 ms`）・`pp2048` `2,346.4 tok/s`（`872.8 ms`）** を達成 | `108-chunkwise-parallel-gated-deltanet.md` | **Neon** |

> **マイルストーン 18 達成（Phase 23 全 4 項目完了 — `llama.cpp` Vulkan に対し全項目完全逆転・`pp2048` 3,606 tok/s・`MTP d=3` 165.7 tok/s・単機 `UD-IQ2_M` 2,346 / 94.4 / 101.1 tok/s!!）**:
> - **2× RTX 5060 Ti `UD-Q4_K_M`（汎用 Vulkan 1.3 / `VK_KHR_cooperative_matrix`）**: **`pp64` `913.4 tok/s`（`llama.cpp` 比 117.3%）・`pp256` `1,916.7 tok/s`（101.1% — 最後の 1 項目を完全逆転!!）・`pp2048` `3,606.5 tok/s`（155.9%）・`pp4096` `3,218.9 tok/s`（155.5%）・`tg64` `87.48 tok/s`（103.3%）・`MTP d=3` `165.65 tok/s`（`6.04 ms/tok`, 64/64 ビット一致）**。
> - **1× RTX 5060 Ti 16 GB `UD-IQ2_M`（単機全 40 層常駐・オフロード 0）**: **`pp64` `1,033.2 tok/s`・`pp256` `2,144.6 tok/s`（`119.4 ms`）・`pp2048` `2,346.4 tok/s`（`872.8 ms`）・`tg64` `94.42 tok/s`・`d=2048` `82.33 tok/s`・`MTP d=3` `101.11 tok/s`**。

---

## Phase 24: MTP `seq=2..4` 4-Wave 直接融合・GDN ベクトル化・低ビット K-Quant/IQ 詰め ＆ 長コンテキスト `d=4096` 完全逆転（完了・PR #181〜#184）

Phase 23 完了後の実測プロファイルから特定した 4 つの高 ROI 伸び代を 1 項目 = 1 PR で詰め切り、MTP・単発 Decode・Prefill・低量子化・長コンテキスト `d=4096` の全領域で過去最高記録を更新し、`llama.cpp` Vulkan（`NV_coopmat2v`）に対する **全 Prefill / Decode（短文〜4K 長文）項目での完全逆転** を達成したフェーズです。

| 順序 | 状態 | 項目 | 内容・狙い | 学習教材 (`docs/learn/`) | 推奨モデル |
| --- | --- | --- | --- | --- | --- |
| **24-1** | 完了（PR #181） | **MTP `seq=2..4` 4-Wave 直接 Q8_1 MoE 融合・4 行共有 HC Up・分岐ゼロ K-Quant & `IQ4_XS` LUT** | `linear_moe_gate_up_q81_dp4a` / `linear_moe_down_reduce_dp4a` を `groupCountY = seqLen`（Push Constant 変更 0）で `seq=2..4` へ解放し 4-Wave 直接融合化（-160 ディスパッチ/verify・-12.8 MB 中間 VRAM・`seq=1` と完全同一丸め順）＋分岐ゼロ `decodeScaleMinK4`＆`IQ4_XS` `subgroupShuffle` LUT、`hc_up_sigmoid_mul_mean_q8_0_4warp` の `seq=1..4` 単一バリア重み共有（-162 ディスパッチ/verify）、`linear_q8_0_2col_vec4` `rows=2..4` `outFeatures <= 16384` 拡大を実装。2× `UD-Q4_K_M` **`tg64` `88.12–88.41 tok/s`（過去最高・`llama.cpp` 比 104.4%!!）・`MTP d=3` `22.36 → 20.63 ms/verify`（-7.7%, 1.084×）・`MTP d=2` `145.19 tok/s`（過去最高!!）**、1× `UD-IQ2_M` **`MTP d=3` `103.05 tok/s`（過去最高!!）** を達成 | `109-mtp-batch4-direct-q81-and-hc-up-fusion.md` | **Neon** |
| **24-2** | 完了（PR #182） | **Chunkwise GDN `f16vec4`/`vec4` ベクトル化・下三角ゼロ省略 ＆ MoE CoopMat タイル A/B 実証** | `gated_deltanet_chunk_prep_coopmat` / `gated_deltanet_chunk_state_coopmat` を `vec4`（`LDG/STG.E.128`）＆`f16vec4`（`LDG/STG.E.64`）へ完全ベクトル化（16B アラインガード付き）し、因果下三角行列の厳密ゼロ領域 3 箇所（Step 3 上三角象限・Step 7 `T_01=0`＋`matK0/V0` 再利用・Stage 2 `M_01=0`）を完全省略。併せて MoE CoopMat `TILE_N=32`・非融合 `BK=64`・`pp256 TILE_M=16` を実機 A/B 検証し現行構成の最適性を実証。2× `UD-Q4_K_M` **`pp256` `1,924.9 tok/s`（`133.00 ms`, `llama.cpp` 比 101.5%!!）・`pp2048` `3,634.5 tok/s`（`563.50 ms`, 157.1%!!）**、1× `UD-IQ2_M` **`pp256` `2,177.6`（`117.56 ms`）・`pp2048` `2,354.6 tok/s`（`869.79 ms`）** の過去最高記録を更新 | `110-gdn-chunkwise-vectorization-and-moe-tile-ab.md` | **Neon** |
| **24-3** | 完了（PR #183） | **低ビット（`1× UD-IQ2_M`）Dense K-Quant CoopMat・`IQ3_XXS` 先読み ＆ Shared Expert `dp4a` 融合** | `linear_kquant_coopmat` の `Q6_K BK=64`（`read4U32LE`＋`qh` 4× 再利用）＆`Q4_K`/`Q5_K` `subPair` `cachedQv` 再利用＋不要 `sA` `clamp` 撤廃、`linear_moe_kquant_coopmat` の `IQ3_XXS` 4 サブブロック `aux` 先読み（16→10 ワード読込）、`common/iq_unpack.glsl` `readU16LE` 統合、非 `Q8_0` Shared Expert（`Q4_K`/`Q5_K`）`dp4a_gate_up` 融合（`seq=1..4` 両対応・-80 ディスパッチ/-40 バリア/tok・Decode `sIqGrid` は L1 常駐 A/B 実証により不採用）を実装。1× `UD-IQ2_M` **`pp64` `1,090.2`（`58.71 ms`, +5.5%）・`pp256` `2,257.7`（`113.39 ms`, +3.7%）・`pp2048` `2,443.9 tok/s`（`838.02 ms`, -31.8 ms）・`tg64` `96.89 tok/s`（`10.32 ms/tok`, +2.6%）・`d=2048 tg64` `90.08 tok/s`・`MTP d=3` `21.43 ms/verify`** の過去最高記録を更新 | `111-lowbit-kquant-coopmat-and-iq-decode.md` | **Neon** |
| **24-4** | 完了（PR #184） | **長コンテキスト Decode（`d=4096`）`llama.cpp` 完全逆転 — 並列ストリームコンパクション ＆ `BF16/F16 vec4` GEMV** | `indexer_select_groups` の Bitonic Sort（16+ バリア）を全廃し 4 パス Radix 閾値探索＋並列ストリームコンパクション＋8 ワープ分離ヒストグラム＋レジスタキャッシュへ刷新、Wave32 4 ワープ・バリア 0・128-bit `linear_bf16_f16_vec4`＋`Qwen4LightningIndexer.projectQKOnDevice` 融合（-10 ディスパッチ/tok）、ゼロバリア 4 グループ/ワープ `indexer_score_groups_vec4`、`gqa_attention_splitk_stage2_vec4`＋2 冪シフトを実装。2× `UD-Q4_K_M` **`d=4096 tg32` `85.90 tok/s`（`q8`: `86.50 tok/s`, `llama.cpp` `80.40` 比 106.8–107.6% 完全逆転!!）・`d=2048 tg64` `87.06 tok/s`（133.4%!!）・`d=64 tg64` `89.89 tok/s`（過去最高・106.2%!!）・`pp2048` `3,659.2 tok/s`（158.2%!!）** を達成 | `112-long-context-decode-4096-optimization.md` | **Neon** |

> **マイルストーン 19 達成（Phase 24 全 4 項目完了 — 短文〜4K 長文・Prefill・Decode・MTP・低量子化の全領域で過去最高記録 ＆ `llama.cpp` Vulkan 全項目完全完勝!!）**:
> - **2× RTX 5060 Ti `UD-Q4_K_M`（汎用 Vulkan 1.3）**: **`tg64 @ d=64` `89.89 tok/s`（`llama.cpp` 比 106.2%）・`tg64 @ d=2048` `87.06 tok/s`（133.4%）・`tg32 @ d=4096` `85.90`（`q8`: `86.50 tok/s`, 106.8–107.6% — 最後の 1 項目 `d=4096` も完全逆転!!）・`MTP d=3` `20.63 ms/verify`（-7.7%）・`MTP d=2` `145.19 tok/s`・`pp64` `913.4`（117.3%）・`pp256` `1,924.9`（101.5%）・`pp2048` `3,659.2`（158.2%）・`pp4096` `3,218.9 tok/s`（155.5%）**。
> - **1× RTX 5060 Ti 16 GB `UD-IQ2_M`（単機全 40 層常駐・オフロード 0）**: **`pp64` `1,090.2`・`pp256` `2,257.7`・`pp2048` `2,443.9 tok/s`・`tg64` `96.89 tok/s`・`d=2048 tg64` `90.08 tok/s`・`MTP d=3` `103.05 tok/s`（`21.43 ms/verify`）**。

---

## Phase 25: 低ビット 100 tok/s 圏・GPU 0 1-Wait ＆ `Q8_0` 大行列・短文 Prefill Split-K ＆ K-Quant `uvec4`（完了・PR #185〜#188）

Phase 24 完了時点の `AMATSUBAME_GPU_TIMING=1` / `AMATSUBAME_PROFILE=1` 実測で特定した 4 つの残余ボトルネック（低ビット `Q6_K` / `quantize_q8_1` / Shared Expert、GPU 0 途中同期と `Q8_0` 大行列 GEMV、短文・低ビット Prefill の SM 遊休、`Q4_K`/`Q5_K` `dp4a` の 128-bit 化）を 1 項目 = 1 PR で解消完了したフェーズです。

| 順序 | 状態 | 項目 | 内容・狙い | 学習教材 (`docs/learn/`) | 推奨モデル |
| --- | --- | --- | --- | --- | --- |
| **25-1** | 完了（PR #185） | **低ビット Decode 最適化（2-Load コアレス `Q6_K` HC Up・ゼロバリア `quantize_q8_1`・SM 飽和ゲート直接 `Q8_1` Shared Expert・`Q6_K dp4a` 2 ブロック先読み）** | `hc_up_sigmoid_mul_mean_q6_k` を 2-Load コアレス `subgroupShuffle`（ライブ重みレジスタ 4 本）＋`vec4`＋`seq=1..4` 単一バリア重み共有へ刷新（**`0.90 → 0.78 ms`, -13.3%・`Q8_0` 4-warp 同速**）、`quantize_q8_1` を Wave32 ゼロ SMEM・ゼロバリア化、`linear_q6_k_dp4a` へ 2 ブロック先読みアンロールを追加し、SM 飽和ゲート（`rows * (outFeatures / 32) >= 32`）付き `linear_q4_k`/`q5_k_shared_gate_up_q81_dp4a` と `linear_bf16_f16_vec4` の `requiresSubgroupSize32` 登録を実装。1× `UD-IQ2_M` で **`pp64` `1,101.9 tok/s`（1,100 tok/s 突破）・`pp2048` `2,456.4 tok/s`・`d=2048 tg64` `92.13 tok/s`（+2.3%・過去最高）・`MTP d=3` `21.08 ms/verify`（-1.6%）** を達成 | `113-lowbit-coalesced-q6k-and-shared-q81-dp4a.md` | **Neon** |
| **25-2** | 完了（PR #186） | **GPU 0 1-Wait 統合 ＆ 大行列 `linear_q8_0` GEMV（`[12352×2048]` / `[9216×2048]` / `lm_head`）最適化** | `VulkanDevice.waitSlotsLocked` で 2 スロット同時飛行（`kickAfterLayer[4]` 先行投入＋末尾提出）の完了待ちを単一 `vkWaitForFences` へ統合（GPU 0 / 1× GPU `waits=2 → 1`）し、`linear_q8_0_2col_vec4` の `rows == 1` 上限を `4096 → 262144` へ拡張＋1 ステップ先読みソフトウェアパイプライン、`linear_q8_0_vec1_2col_vec4` / `linear_q8_0_gate_up_silu_vec4` の分岐レス同時ロード先発行を実装。2× `UD-Q4_K_M` **`tg64 @ d=64` `93.95 tok/s`（`10.64 ms/tok`, +4.5%・`llama.cpp` Vulkan 比 111.0%・CUDA 99.5%!!）・`d=2048` `88.82 tok/s`（136.1%）・`d=4096` `88.50 tok/s`（110.1%）**、1× `UD-IQ2_M` **`tg64` `99.18 tok/s`（`10.08 ms/tok`, +2.4%）** を達成 | `114-gpu0-single-wait-and-large-q80-gemv.md` | **Neon** |
| **25-3** | 完了（PR #187） | **短文 Prefill（`reduce_splitk_f32_vec4`・小 `BF16` SM 飽和）＆ 低ビット Prefill（Dense K-Quant CoopMat Z 軸 Split-K・`IQ3`/`IQ2` バースト連読）** | `reduce_splitk_f32_vec4`（128-bit 集約）、小 `BF16`（`tileCount64 < 8`）の `linear_bf16_f16_vec4` 切替（`bf16_coopmat` Top 12 消滅）、Dense `linear_kquant_coopmat`（`Q4_K`/`Q5_K`/`Q6_K`）Z 軸 Split-K（`Q5_K[512×2048]` 3.25×・`Q6_K[2048×4096]` 1.57×）、および `linear_moe_kquant_coopmat` `IQ3_XXS`/`IQ3_S`/`IQ2_S` の 4 サブブロック `read4U32LE` + `subgroupShuffleXor` 連読（-7.4〜-12.3%）を実装。1× `UD-IQ2_M` **`pp64` `1,252.5 tok/s`（`51.10 ms`, +13.7%）・`pp256` `2,381.1 tok/s`（`107.51 ms`, +5.5%）・`pp2048` `2,555.5 tok/s`（`801.42 ms`, `-32.3 ms`!!）**、2× `UD-Q4_K_M` `pp64` GPU `-0.74 ms` を達成 | `115-prefill-splitk-vec4-and-lowbit-coopmat.md` | **Neon** |
| **25-4** | 完了（PR #188） | **`linear_q4_k_dp4a` / `linear_q5_k_dp4a` 128-bit `uvec4` ＆ 2-col/warp 最適化** | 16B 整列の `Q4_K`（`9×16 B`）/ `Q5_K`（`11×16 B`）大行列向け Wave32 2 列/ワープ・128-bit `uvec4` ロード・ゼロ SMEM/ゼロバリア `linear_kquant_dp4a_2col.comp`（全 334 SPIR-V）を実装し、`VulkanBackend` ＆ `tryLinearPreQuantizedQ81` へ統合（16 レーン `subgroupShuffle` 案も実機 A/B 検証し `uvec4` 優位を実証）。`Q4_K[12288×2048]` `1.26 → 1.20 ms`（-4.8%）・`2× Q4` MTP ドラフト `lm_head` `2.10 → 2.03 ms`（`0.68 ms/回`, 94.0% GDDR7 BW）・**`2× Q4 MTP d=3` `20.03 ms/verify`**、1× `UD-IQ2_M` **`tg128` `99.29 tok/s`（`10.07 ms/tok`）・`pp2048` `799.15 ms`（`2,562.7 tok/s`, 800 ms 切り!!）・`d=2048 tg64` `92.52 tok/s`・`MTP d=3` `116.31 tok/s`（`20.83 ms/verify`）** を達成 | `116-kquant-dp4a-uvec4-and-2col.md` | **Neon** |

> **マイルストーン 20 達成（Phase 25 全 4 項目完了 — `2× Q4 tg64` 93.95 tok/s [CUDA 99.5%!]・`1× IQ2` 99.3 tok/s / `pp2048` 800 ms 切り / `MTP d=3` 116.3 tok/s!!）**:
> - **2× RTX 5060 Ti `UD-Q4_K_M`（汎用 Vulkan 1.3）**: **`tg64 @ d=64` `93.95 tok/s`（`10.64 ms/tok`・`llama.cpp` Vulkan 比 111.0%・`llama.cpp` CUDA `94.39 tok/s` の 99.5%!!）・`d=2048` `88.82 tok/s`（136.1%）・`d=4096` `88.50 tok/s`（110.1%）・`MTP d=3` `20.03 ms/verify`（ドラフト `lm_head` 94.0% GDDR7 帯域）**。
> - **1× RTX 5060 Ti 16 GB `UD-IQ2_M`（単機全 40 層常駐・オフロード 0）**: **`pp64` `1,255.3 tok/s`（`50.99 ms`）・`pp256` `2,381.1 tok/s`（`107.51 ms`）・`pp2048` `2,562.7 tok/s`（`799.15 ms`・800 ms 切り!!）・`tg128` `99.29 tok/s`（`10.07 ms/tok`）・`d=2048 tg64` `92.52 tok/s`・`MTP d=3` `116.31 tok/s`（`20.83 ms/verify`）**。

---

## Phase 26: 純 Vulkan `llama.cpp` CUDA 超過・単機 100 tok/s 突破・Prefill 3,883 tok/s ＆ MTP 180 tok/s（完了・PR #189〜#192）

Phase 25 完了後の実測プロファイルから特定した 4 つのボトルネック（MoE `dp4a` 128-bit 化＆`Q6_K` 2-Load コアレス、`rCount` 適応ハイブリッド MoE Prefill 分離＆`Q6_K` `TILE_M64`、全 5 IQ2/IQ3・`Q6_K` コアレス MoE Decode＆GDN `Sigmoid` `vec4` 融合、Batch-4 Dense/Sparse Split-K GQA-8）を 1 項目 = 1 PR で完遂したフェーズです。

| 順序 | 状態 | 項目 | 内容・狙い | 学習教材 (`docs/learn/`) | 推奨モデル |
| --- | --- | --- | --- | --- | --- |
| **26-1** | 完了（PR #189） | **MoE `dp4a` 128-bit `uvec4`＋4 方向先発行 ＆ 2-Load コアレス `linear_q6_k_dp4a_2col`** | `linear_moe_gate_up_q81_dp4a` / `down_reduce_dp4a` の `Q4_K`/`Q5_K` を 128-bit `uvec4` 連読＋4 方向先発行化（`IQ4_XS` 含む）し、Wave32 2-Load コアレス `subgroupShuffle` 2 列/ワープの `linear_q6_k_dp4a_2col.comp` を実装・統合。`Q6_K[2048×4096]` `0.72 → 0.66 ms`（-8.3%）・`q4_k_moe_gate_up_q81` -9.8%。2× `UD-Q4_K_M` **`tg64 @ d=64` `94.26 tok/s`（CUDA 99.86%）・`d=2048` `90.66 tok/s`（初の 90 tok/s 突破!!）・`MTP d=3` `19.86 ms/verify`（初の 20 ms 切り!!）**、1× `UD-IQ2_M` **`d=2048` `92.71 tok/s`** を達成 | `117-moe-dp4a-uvec4-and-coalesced-q6k-2col.md` | **Neon** |
| **26-2** | 完了（PR #190） | **`rCount` 適応ハイブリッド MoE Prefill（`moe_group_tiles_split` + `silu_mul_tiles`）＆ `Q6_K` `TILE_M64`** | 1 パス 3 系統グルーピング `moe_group_tiles_split.comp`（`rCount <= 4 → dp4a_gate_up_grouped_id` / `> 4 → CoopMat` + `silu_mul_tiles.comp`、`siluMulTiles` 後置により Blackwell SMEM/L2 競合 `+48〜200 ms` を完全解消・`IQ2/IQ3` LUT 系は `!useTile32` 限定）と `linear_q6_k_moe_coopmat64`（`TILE_M64`, `Q6_K Down` -24%）を実装。2× `UD-Q4_K_M` **`pp64` `947.5 tok/s`（121.7%）・`pp256` `2,093.6 tok/s`（初の 2,000 tok/s 突破・110.4%!!）・`pp2048` `3,882.7 tok/s`（`527.5 ms`, +6.1%・167.8%!!）・`pp4096` `3,325.8 tok/s`（160.6%!!）**、1× `UD-IQ2_M` **`pp64` `1,296.7 tok/s`（`49.36 ms`, 初の 50 ms 切り!!）** を達成 | `118-moe-hybrid-split-and-q6k-m64.md` | **Neon** |
| **26-3** | 完了（PR #191） | **1-Load コアレス IQ2/IQ3・2-Load コアレス `Q6_K` MoE Decode ＆ 1-Warp `vec4` GDN `RMSNorm+Gate+Q8_1` 融合** | 全 5 IQ2/IQ3 形式の 1-Load コアレス `subgroupShuffle`＋4 方向先発行（`IQ3_S down` -24.4%・`IQ3_XXS gate_up` -8.8%）、`Q6_K` MoE Decode 2-Load コアレス化（`Q6_K down` -28%）、および実 GGUF の `outputGateType == "sigmoid"` に対応した 1-Warp `vec4` ゼロ SMEM/ゼロバリア `gdn_rmsnorm_silu_mul_vec4` / `_vec4_q81`（30 層 `rmsNorm+sigmoidMul+quantize_q8_1` 融合、`quantize_q8_1` `141 → 111 回`）を実装。**1× `UD-IQ2_M` `tg64` `103.26 tok/s`（`tg128`: `102.65`, 単機初の 100 tok/s 突破!!）・`d=2048` `96.68 tok/s`・`MTP d=3` `132.22 tok/s`（`19.85 ms/verify`）**、**2× `UD-Q4_K_M` `tg64` `94.49 tok/s`（純 Vulkan で `llama.cpp` CUDA `94.39` を超過!!）・`d=2048` `91.62 tok/s`（140.4%）・`MTP d=3` `172.88 tok/s`** を達成 | `119-coalesced-iq-q6k-moe-and-gdn-q81-fusion.md` | **Neon** |
| **26-4** | 完了（PR #192） | **Batch-4（`seq=1..4`）Dense/Sparse Split-K GQA-8 ＆ Phase 26-4 A/B 実証（`Q3_K` ドラフト・`Q8_0` CoopMat 先読み）** | Dense / Sparse Split-K GQA-8（FP16 / Q8_0 KV）を Push Constant 変更 0 で `gl_WorkGroupID.z = 0..<seqLen` 並列化し、短文フォールバックの `useGQA8`/`useSparseGQA8` 下限も `seqLen >= 2` へ引き下げて MTP `seq=2..3` のスカラー転落を完全解消（`seq=3 @ d=2048` Sparse 8 層計 `0.33 ms`）。併せて `Q3_K` ドラフト `lm_head`（受諾率・帯域両面悪化）と `Q8_0` CoopMat レジスタ先読み（占有率低下）を実機 A/B 実証のうえ不採用・撤去。2× `UD-Q4_K_M` **`MTP d=3 @ d=64` `180.65 tok/s`（`5.54 ms/tok`, `19.37 ms/verify`, 初の 180 tok/s 突破!!）・`MTP d=2` `160.92 tok/s`（+10.8%）・`d=2048` `156.62 tok/s`・`d=4096` `169.95 tok/s`・`pp256` `2,106.2 tok/s`**、1× `UD-IQ2_M` **`MTP d=3 @ d=64` `133.70 tok/s`・`d=2048` `138.43 tok/s`** を達成 | `120-batch4-splitk-gqa8-and-phase26-ab.md` | **Neon** |

> **マイルストーン 21 達成（Phase 26 全 4 項目完了 — 純 Vulkan で `llama.cpp` CUDA 超過 `94.49 tok/s`・単機 16 GB `103.26 tok/s`・Prefill `3,883 tok/s`・MTP `180.65 tok/s`!!）**:
> - **2× RTX 5060 Ti `UD-Q4_K_M`（汎用 Vulkan 1.3）**: **`tg64 @ d=64` `94.49 tok/s`（`10.58 ms/tok`・`llama.cpp` Vulkan 比 111.6%・`llama.cpp` CUDA `94.39` を純 Vulkan で超過!!）・`d=2048` `91.62 tok/s`（140.4%）・`MTP d=3` `180.65 tok/s`（`5.54 ms/tok`, 初の 180 tok/s 突破!!）・`MTP d=2` `160.92 tok/s`・`MTP d=3 @ d=4096` `169.95 tok/s`・`pp64` `947.5`（121.7%）・`pp256` `2,106.2`（111.1%）・`pp2048` `3,882.7`（167.8%）・`pp4096` `3,325.8 tok/s`（160.6%）**。
> - **1× RTX 5060 Ti 16 GB `UD-IQ2_M`（単機全 40 層常駐・オフロード 0）**: **`pp64` `1,297.6 tok/s`（`49.32 ms`・初の 50 ms 切り）・`pp256` `2,383.1 tok/s`・`pp2048` `2,562.7 tok/s`（`799.15 ms`）・`tg64` `103.26 tok/s`（`tg128`: `102.65`, 単機初の 100 tok/s 突破!!）・`d=2048` `96.68 tok/s`・`MTP d=3` `133.70 tok/s`（`19.63 ms/verify`, `d=2048`: `138.43 tok/s`）**。

---

## Phase 27: グループ化 2 列 128-bit MoE・`HC+Q8_1` 融合＆小 `N` GEMV・MTP 重複 Expert 共有 ＆ 低ビット IQ2/IQ3 Prefill（完了・PR #193〜#196）

Phase 26 完了後の実機プロファイルから特定した 4 つの残余ボトルネックを 1 項目 = 1 PR で完遂したフェーズです。

| 順序 | 状態 | 項目 | 内容・狙い | 学習教材 (`docs/learn/`) | 推奨モデル |
| --- | --- | --- | --- | --- | --- |
| **27-1** | 完了（PR #193） | **グループ化小バッチ MoE 2 列 128-bit `dp4a`（`Q4_K`/`Q5_K`/`IQ4_XS`）＆ `Q5_K` `TILE_M64`・`20/20` 分割 A/B 実証** | Wave32・2 列/ワープ・128-bit `uvec4` / 64-bit `uvec2` 4 方向先発行＋`rCount==1` 専用経路＆`col0`/`col1` 分離展開によるレジスタ軽量化（`linear_kquant_grouped_gate_up_dp4a_2col.comp`）とスロット間間接ディスパッチバリア `includeIndirect: true` を実装（`IQ4_XS` -18.3%・`Q4_K` -12.4%・`Q5_K` Top 12 消滅；`Q5_K` `TILE_M64` / `chunk=512` / `20/20` 分割は実機 A/B により不採用実証）。2× `UD-Q4_K_M` **`pp64` `960.2 tok/s`（123.3%）・`pp256` `2,124.4 tok/s`（112.0%）・`pp2048` `3,935.3 tok/s`（`520.4 ms`, 170.1%!!）・`pp4096` `3,376.2 tok/s`（`1,213.2 ms`, 163.1%!!）** を達成 | `121-grouped-moe-dp4a-2col-and-q5k-m64-ab.md` | **Neon** |
| **27-2** | 完了（PR #194） | **`HC Up` + `Q8_1` 同時出力融合 ＆ 小 `N` SM 飢餓 Decode GEMV（`[260×8192]` / `[256×2048]` / `[512×2048]`）帯域解放** | `hc_up_sigmoid_mul_mean_{q8_0,q6_k}_q81.comp`（`seqLen==1` 限定 FP32+`Q8_1` 同時出力融合・`quantize_q8_1` `111→41` 回/-70 バリア）、`linear_q8_0_vec1_1col_vec4.comp`（4 ワープ/1 列・260 WG SM 飽和）、`linear_q8_0_gate_up_silu_1warp.comp`（ゼロ SMEM/ゼロバリア）、`linear_f32_vec4` 4-way 先読みバーストを実装。**2× `UD-Q4_K_M` GPU 0 `5.14→4.93 ms`（初 5 ms 切り）・GPU 1 `7.13→6.85 ms`（初 7 ms 切り）・`tg64` `95.23 tok/s`（`tg128`: `95.88`, 初 95 超・112.5%!!）・`pp2048` `3,966.9 tok/s`（171.5%）**、**1× `UD-IQ2_M` GPU sum `10.71→10.20 ms`（`-0.51 ms`）・`tg64` `104.38–105.04 tok/s`（単機初 105 超!!）・`d=2048` `97.44 tok/s`** を達成 | `122-hc-up-q81-fusion-and-small-n-gemv.md` | **Neon** |
| **27-3** | 完了（PR #195） | **MTP `seq=2..4` 重複 Expert 重み 1 回読込統合 ＆ `seq=2..4` `QKVZ+BA` 結合回復** | 1 WG・4 ワープ・アトミック 0 の重複圧縮 `moe_topk_dedup_batch4.comp` ＋ 全 9 形式（`Q4_K`/`Q5_K`/`Q6_K`/`IQ4_XS`/5 IQ2・IQ3）対応 `linear_*_moe_{gate_up_q81,down_reduce}_dp4a_b4.comp`（2 列並列先発行＋インライン L1 `xQ8` 読込、1-col 版は実機 A/B で排除）＋ 4 分割 `split_columns4_vec4.comp` による `seq=2..4` `QKVZ+BA` 結合回復（-60 発火/verify）を実装。`Q5_K Gate+Up` -40.8%・`IQ3_XXS Gate+Up` -24.6%・`Q6_K Down` -14.0%、**2× `UD-Q4_K_M` `MTP d=3 tg128` `193.74 tok/s`（初 190 超!!）・`MTP d=2` `161.67 tok/s`**、**1× `UD-IQ2_M` `MTP d=3 tg64` `135.90 tok/s`（`-7.64 ms`）・`tg128` `160.74 tok/s`（単機初 160 超!!）** を達成 | `123-mtp-batch4-dedup-moe-and-qkvzba-fusion.md` | **Neon** |
| **27-4** | 完了（PR #196） | **低ビット（`1× UD-IQ2_M`）1-Load コアレス 2-col IQ2/IQ3 グループ化 Prefill ＆ `useTile32` 小タイル分割解放（`IQ3` `TILE_M64` A/B 実証）** | 全 5 種 IQ2/IQ3 形式向け Wave32 1-Load コアレス `subgroupShuffle` 2 列/ワープ融合カーネル（`linear_iq_grouped_gate_up_dp4a_2col.comp`：`IQ3_XXS` -9.3%・`IQ2_S` -3.6%、任意バイト境界ガード付き）を実装し、`useTile32`（`pp256`/`pp2048`）へも小タイル分割（`smallThresh = 4`）を解放（`IQ3_S`/`IQ3_XXS` Down `TILE_M64` はレジスタ占有率低下による後退を実機 A/B 実証し不採用）。**1× `UD-IQ2_M` `pp64` `1,296.9–1,304.2 tok/s`（初の 1,300 超!!）・`pp256` `2,406.5 tok/s`（初の 2,400 超!!）・`pp2048` `2,581.5 tok/s`（`793.3 ms`, 単機最速更新!!）** を達成 | `124-iq-coalesced-grouped-prefill-and-m64-ab.md` | **Neon** |

> **マイルストーン 22 達成（Phase 27 全 4 項目完了 — 2× GPU Decode `95.88 tok/s`・Prefill `3,967 tok/s`・MTP `193.74 tok/s`、単機 16 GB Decode `105.04 tok/s`・Prefill `2,581 tok/s`・MTP `160.74 tok/s`!!）**:
> - **2× RTX 5060 Ti `UD-Q4_K_M`（汎用 Vulkan 1.3）**: **`tg64 @ d=64` `95.23 tok/s` / `tg128` `95.88 tok/s`（初の 95 tok/s 突破・`llama.cpp` Vulkan 比 112.5%・CUDA `94.39` 超過!!）・GPU 0 `4.93 ms`（初 5 ms 切り）・GPU 1 `6.85 ms`（初 7 ms 切り）・`MTP d=3 tg128` `193.74 tok/s`（`5.16 ms/tok`, 初の 190 tok/s 突破!!）・`MTP d=3 @ d=4096` `171.28 tok/s`（初の 170 tok/s 突破!!）・`pp64` `960.2`（123.3%）・`pp256` `2,124.4`（112.0%）・`pp2048` `3,966.9`（`516.3 ms`, 171.5%!!）・`pp4096` `3,376.2 tok/s`（163.1%!!）**。
> - **1× RTX 5060 Ti 16 GB `UD-IQ2_M`（単機全 40 層常駐・オフロード 0）**: **`pp64` `1,304.2 tok/s`（初の 1,300 tok/s 突破!!）・`pp256` `2,406.5 tok/s`（初の 2,400 tok/s 突破!!）・`pp2048` `2,581.5 tok/s`（`793.3 ms`）・`tg64` `104.38–105.04 tok/s`（単機初の 105 tok/s 突破!!）・`d=2048` `97.44 tok/s`・`MTP d=3 tg64` `135.90 tok/s` / `tg128` `160.74 tok/s`（単機初の 160 tok/s 突破!!）**。

---

## Phase 28: `Q8_0` CoopMat 4,300+ tok/s 突破・MTP `HC+Q8_1` & Shared Expert 融合・`1× IQ2` Decode 107 tok/s ＆ `GDN vec4`（完了）

Phase 27 完了後の実機フルプロファイル（`2× UD-Q4_K_M` & `1× UD-IQ2_M` の Decode / Prefill / MTP）から抽出した 4 つの実測ボトルネックを 1 項目 = 1 PR で解消したフェーズです。

| 順序 | 状態 | 項目 | 内容・狙い | 学習教材 (`docs/learn/`) | 推奨モデル |
| --- | --- | --- | --- | --- | --- |
| **28-1** | 完了（PR #197） | **`Q8_0` CoopMat 8 連続レーン コアレス `subgroupShuffle` ＆ Tensor Core MMA 重複重み先発行** | `linear_q8_0_coopmat.comp` / `linear_q8_0_coopmat32.comp` の 8 行ストライド重複ロードを 8 連続レーン × 2 ブロック（17 `uint`）コアレス `subgroupShuffle` へ刷新し、MMA 直前に次反復重みを先発行（新規 SPIR-V 0・追加 VRAM 0、`[8192×2048]` -27.3%・`[4096×2048]` -25.6%・`[9216×2048]` -23.7%・`[2048×4096]` -19.8%・GPU 1 `seq=256` 合計 -10.0%）。**2× `UD-Q4_K_M` `pp64` `1,012.9–1,014.5 tok/s`（初 1,000 超・130.0%!!）・`pp256` `2,281.1 tok/s`（初 2,200 超・120.3%!!）・`pp2048` `4,030.3–4,304.8 tok/s`（`475.8 ms`, 初 4,300 超・186.1%!!）・`pp4096` `3,641.8 tok/s`（`-88.5 ms`, 175.9%!!）**、**1× `UD-IQ2_M` `pp64` `1,322.8–1,325.3`・`pp256` `2,468.2`・`pp2048` `2,635.1 tok/s`（単機初 2,600 超!!）** を達成 | `125-q80-coopmat-coalesced-prefetch.md` | **Neon** |
| **28-2** | 完了（PR #198） | **16 ワープ SoA `HC Up + Q8_1` 同時出力融合の `seq=1..4` 展開（40/70 `quantize_q8_1` 撤廃）** | `hc_up_sigmoid_mul_mean_{q8_0,q6_k}_q81.comp` を 16 ワープ/WG（占有率 2 倍・反復半減）＋バンクコンフリクト 0 SoA `sX[4][8][32]`＋単一エピローグへ刷新し、`seq=1..4` へ解放＋`Qwen4GatedDeltaNet` `inProjQKVZBAFused` へ `preQuantizedQ81` を接続（`2× Q4` 40 回・`1× IQ2` 70 回の MTP `quantize_q8_1`＋バリアを完全撤廃、`hc_up_q8_0_q81` -37%・`hc_up_q6_k_q81` -26.2%、`hc_up_q8_0_4warp` 2 バリア化は A/B 不採用）。**2× `UD-Q4_K_M` `tg64 @ d=64` `96.00 tok/s`（`10.42 ms/tok`, 純 Vulkan `tg64` 初の 96.0 到達・113.4%!!）・GPU 0 `seq=4` `7.20 ms`・`MTP d=3 tg128` `193.27 tok/s`**、**1× `UD-IQ2_M` `tg64` `106.33 tok/s`（`9.40 ms/tok`, 単機初の 106 超!!）・`tg128` `104.25 tok/s`** を達成 | `126-mtp-hc-up-q81-16warp-soa-fusion.md` | **Neon** |
| **28-3** | 完了（PR #199） | **MTP `seq=2..4` Shared Expert ゼロバリア 1 ワープ化 ＆ 単一ウェーブ 2 行共有 `Q8_1` 融合** | `linear_q8_0_gate_up_silu_1warp.comp` を `rows=1..4` ゼロ SMEM・ゼロバリア・1 ステップ重み先読みへ拡張し `forwardIndirectMoEBatch4` / `forwardOffloadedMoEDecode` へ接続（GPU 0 `0.31→0.25 ms` [-19.4%]・GPU 1 `<0.29 ms`・GPU 0 `seq=4` `6.98 ms` 初 7 ms 切り!!）、`linear_shared_gate_up_q81_dp4a.comp` を 2 行共有/WG（32 WG 単一ウェーブ・重み読込半減・並列 `Q8_1` 書き出し）へ刷新（`Q5_K[512×2048]` `0.75→0.69 ms` [-8.0%]・`1× IQ2` GPU 0 `seq=4` `19.38 ms` 過去最速!!）。`K-Quant` 分割/1-col/4-col・`[260×8192]` 1-col `r4`・`uvec4` 過先発行は Blackwell LSU/占有率 A/B 計測により不採用・教材化。**2× `UD-Q4_K_M` `MTP d=3 pp4096 tg64` `171.37 tok/s`（4K MTP 過去最速!!）**、新規 SPIR-V 0・128/128 完全一致 | `127-mtp-shared-expert-1warp-and-single-wave-q81.md` | **Neon** |
| **28-4** | 完了（PR #200） | **`1× IQ2` Decode 残余 40 `quantize_q8_1` 撤廃（Wave 1 並列融合）＆ `GatedDeltaNet` 128-bit `vec4` 化** | `tryFusedSharedGateUpQ81Dp4a` を `rows==1`（Wave 1 の 257-WG Router と並列実行）へ解放＋`rCount==1` Gate/Up 重み同時先発行により、`1× IQ2` Decode で最後に残った 40 回の `quantize_q8_1`＋40 フルバリアを完全撤廃（`41 → 1` 回/tok・`seq=1` GPU 合計 `10.07 → 9.90 ms` 初 10 ms 切り!!）。あわせて `gated_deltanet_step_vec4.comp`（通常 / `_snap`）で 128-bit `vec4` 状態更新＋ワープ内 `subgroupShuffle` ゼロ SMEM Q/K 化（SMEM `8.5→1.7 KiB` [-80.5%]・バリア `4→3`・メモリアクセス命令数 1/4）。**1× `UD-IQ2_M` `tg64 @ d=64` `107.19 tok/s`（`587.72 ms` / `9.33 ms/tok`, 単機初 107 超!!）・`tg128` `105.53 tok/s`（初 105 超!!）・`pp64` `1,335.2`・`pp2048` `2,636.2 tok/s`**、**2× `UD-Q4_K_M` `pp64` `1,020.0`（131.0%）・`pp2048` `4,329.1 tok/s`（187.1%!!）** を達成 | `128-seq1-shared-q81-and-gdn-vec4.md` | **Neon** |

> **Milestone 23（Phase 28 完了）**: `Q8_0` CoopMat の 8 連続レーンコアレス先発行、16 ワープ SoA `HC Up + Q8_1` の `seq=1..4` 展開、Shared Expert ゼロバリア 1 ワープ化＋単一ウェーブ 2 行共有 `Q8_1`、`1× IQ2` Decode 残余 40 `quantize_q8_1` 完全撤廃（`41 → 1`）、および `GatedDeltaNet` 128-bit `vec4` 化を完了。**2× `UD-Q4_K_M` `pp64` `1,020.0`（131.0%）・`pp256` `2,281.1`（120.3%）・`pp2048` `4,329.1`（187.1%）・`pp4096` `3,641.8 tok/s`（175.9%）・`tg64` `96.00 tok/s`（113.4%）・`MTP d=3 d=4096` `171.37 tok/s`**、**1× `UD-IQ2_M` `pp64` `1,335.2`・`pp256` `2,468.2`・`pp2048` `2,636.2`・`tg64` `107.19 tok/s`（`9.33 ms/tok`）・`tg128` `105.53 tok/s`** へ全方位で新記録を更新。

---

## Phase 29: Dense/MoE K-Quant CoopMat 先発行・`GDN uvec4`/MoE Reduce 9 並列 MLP ＆ 小タイル MoE 6 行刷新（完了・PR #201〜#204）

Phase 28 完了後の `2× UD-Q4_K_M` ＆ `1× UD-IQ2_M` `pp256` 実測プロファイルから特定した Prefill 4 大ボトルネック（Dense K-Quant CoopMat・MoE CoopMat・GDN Chunkwise Stage 2＋`moe_reduce_weighted_id`・グループ化小タイル MoE）を 1 項目 = 1 PR で完遂したフェーズです。

| 順序 | 状態 | 項目 | 内容・狙い | 学習教材 (`docs/learn/`) | 推奨モデル |
| --- | --- | --- | --- | --- | --- |
| **29-1** | 完了（PR #201） | **Dense K-Quant CoopMat `BK=64` 統一・`TILE_N=32` 4 スレッド/行化・MMA 重複重み先発行** | `linear_kquant_coopmat.comp`（`Q4_K`/`Q5_K`/`Q6_K` × `64×64`/`64×32`）で全 3 形式の `BK=64` 統一（`Q4_K`/`Q5_K` バリア `16→8` 半減）、`TILE_N=32` の 4 スレッド/行（全 128 スレッド稼働）、MMA 直前重み先発行、および `Q6_K` `ql` 重複ロード排除（`if (!nIsB)`）を実装（新規 SPIR-V 0・Lavapipe 互換、`Q5_K_m64n32[512×2048]` `2.56→<1.83 ms` [>-28.5%]・`Q4_K` -5.1〜-6.0%・`Q6_K` -4.4〜-5.9%）。**1× `UD-IQ2_M` `pp64` `1,381.1 tok/s`（`46.34 ms`, +3.4%）・`pp256` `2,527.8 tok/s`（`101.27 ms`, 単機初 2,500 超!!）・`pp2048` `2,688.2 tok/s`（`761.85 ms`, `-15.0 ms`）** を達成 | `129-dense-kquant-coopmat-bk64-and-mma-prefetch.md` | **Neon** |
| **29-2** | 完了（PR #202） | **MoE K-Quant / IQ CoopMat（`linear_moe_kquant_coopmat.comp`）MMA 重複重み先発行 ＆ `Q6_K` `ql` 再利用** | `linear_moe_kquant_coopmat.comp` へ追加レジスタ 0 の MMA 直前重み先発行（`Q4_K`/`Q5_K`/`IQ4_XS`/`Q6_K`＋遅延 `subgroupShuffleXor` `IQ2_S`）と `Q6_K` `subPair=1,3` `ql` 重複ロード排除（50% 削減）を実装（新規 SPIR-V 0、`IQ3_XXS`/`IQ3_S` はレジスタ占有率崖 A/B 実証により既存維持）。`2× UD-Q4_K_M` `pp256` GPU sum **`-5.13 ms`**（`Q4_K` `-1.42 ms`・`Q5_K` `-0.94 ms`・`IQ4_XS` `-0.50 ms`・`Q6_K` `-0.30 ms`）、**`pp64` `1,035.3 tok/s`（`61.82 ms`, 133.0%!!）・`pp2048` `4,415.7 tok/s`（`463.80 ms`, 初の 4,400 超・190.9%!!）・`pp4096` `3,692.4 tok/s`（`1,109.31 ms`, 178.3%!!）** を達成 | `130-moe-coopmat-mma-prefetch-and-iq3-occupancy-ab.md` | **Neon** |
| **29-3** | 完了（PR #203） | **`moe_reduce_weighted_id_vec4` 9 並列 MLP ＆ GDN Chunkwise Stage 2 128-bit `uvec4` 先発行** | `gated_deltanet_chunk_state_coopmat.comp` の `packedHalf` を 128-bit `uvec4`（`LDG.E.128`）へ昇格し `W`/`M`/`Q`/`K` を 4 ステージ完全重複先発行（GDN Stage 2 ~50% 短縮・Top 12 消滅、`2× Q4` GPU 0 初 70 ms 切り / GPU 1 初 55 ms 切り、`1× IQ2` `68.76→67.82 ms`）、さらに `moe_reduce_weighted_id_vec4`（128-bit `vec4`＋`k==8` 9 並列 MLP 高速経路・ゼロ重み NaN スキップ保護、WG 数 1/4）を実装。**2× `UD-Q4_K_M` `pp64` `1,044.8 tok/s`（134.2%）・`pp2048` `4,430.2 tok/s`（191.5%）・`pp4096` `3,742.9 tok/s`（`1,094.33 ms`, 初 1.10s 切り・180.8%!!）**、**1× `UD-IQ2_M` `pp2048` `2,723.2 tok/s`（`752.06 ms`, 単機初 2,700 超!!）** を達成 | `131-moe-reduce-vec4-mlp-and-gdn-chunk-uvec4-prefetch.md` | **Neon** |
| **29-4** | 完了（PR #204） | **グループ化小タイル MoE 6 行拡張（`smallThresh=6`）＆ フォーマット別最適閾値（Milestone 24）** | `moe_group_tiles_split.comp` 既存 32 B（8 `uint32`）レイアウトの余剰 2 行スロット（`r4, r5`）を解放し、`linear_kquant_grouped_gate_up_dp4a_2col.comp`（`Q4_K`/`Q5_K`/`IQ4_XS`）を 6 行（`rCount=1..6`）対応へ拡張（新規 SPIR-V 0・追加 VRAM 0 B）。全 7 段階 `smallThresh=0..6` A/B 実測に基づき K-Quant/`IQ4_XS`=`6`（GPU sum `-2.12 ms` vs `4`, `-16.17 ms` vs `0`）・IQ2/IQ3 LUT 系=`4`（`67.82 ms` 大域最小維持）をフォーマット別自動選択（`wU32` 単一 `xQ8` 読込・IQ 6 行化は A/B により不採用実証）。**2× `UD-Q4_K_M` `pp64` `1,070.8 tok/s`（`59.77 ms`, 初 60 ms 切り・137.5%!!）・`pp2048` `4,524.3 tok/s`（`452.66 ms`, 初 4,500 超・195.6%!!）・`pp4096` `3,746.7 tok/s`（`1,093.22 ms`, 181.0%!!）**、**1× `UD-IQ2_M` `pp64` `1,391.6 tok/s`（`45.99 ms`, 初 46 ms 切り）・`pp2048` `2,728.5 tok/s`（`750.61 ms`）** を達成 | `132-grouped-moe-6row-small-tile-and-format-aware-thresh.md` | **Neon** |

> **Milestone 24（Phase 29 完了）**: Dense K-Quant CoopMat の `BK=64` 統一・`TILE_N=32` 4 スレッド/行化・MMA 重複重み先発行、MoE K-Quant/IQ CoopMat の追加レジスタ 0 MMA 先発行＆`Q6_K` `ql` 半減、GDN Chunkwise Stage 2 128-bit `uvec4` 4 段先発行＆`moe_reduce_weighted_id_vec4` 9 並列 MLP、およびグループ化小タイル MoE 6 行拡張＋フォーマット別最適 `smallThresh`（K-Quant/`IQ4_XS`=`6`, IQ2/IQ3=`4`）を完遂。**2× `UD-Q4_K_M` `pp64` `1,070.8 tok/s`（`59.77 ms`・`llama.cpp` Vulkan 比 137.5%）・`pp2048` `4,524.3 tok/s`（`452.66 ms`・195.6%）・`pp4096` `3,746.7 tok/s`（`1,093.22 ms`・181.0%）**、**1× `UD-IQ2_M` `pp64` `1,391.6 tok/s`（`45.99 ms`）・`pp256` `2,527.8 tok/s`（`101.27 ms`）・`pp2048` `2,728.5 tok/s`（`750.61 ms`）** と Prefill 全領域で新記録を樹立。

---

## Phase 30: FlashAttention-2 レジスタ常駐化・MoE CoopMat 128-bit 書き出し・Decode/MTP MoE ピンポン先読み＆4-way MLP 刷新（完了・PR #205〜#209）

Phase 29 完了後の `AMATSUBAME_PROFILE=1 AMATSUBAME_GPU_TIMING=1` 実測プロファイルから特定した 4 つの残余ボトルネックを 1 項目 = 1 PR で完遂したフェーズです。

| 順序 | 状態 | 項目 | 内容・狙い | 学習教材 (`docs/learn/`) | 推奨モデル |
| --- | --- | --- | --- | --- | --- |
| **30-1** | 完了（PR #205） | **FlashAttention-2 CoopMat の `rowIdMat` レジスタ常駐 `accO0..3` ＆ 2-way MLP KV ロード** | `gqa_attention_gqa8_coopmat.comp`（Dense/Sparse × FP16/Q8_0 全 4 変種）で初期化時 1 回の `rowIdMat` 取得により出力 `accO0..3` を Tensor Core レジスタへ直接常駐（毎タイル `4×coopMatStore`/`32 SMEM 読込`/`7×subgroupBarrier` を全撤廃）し、フルタイル 2-way MLP KV ロード＋内部タイル因果マスク分岐撤廃＋Sparse パディング初期化ループ外移動を実装（新規 SPIR-V 0・追加 SMEM 0 B；`smallDown` 分離と `20/20` 分割はクリーン A/B により不採用実証）。`gqa_attention_gqa8_coopmat` **-20%**、**2× `UD-Q4_K_M` `pp4096` `3,970.9 tok/s`（`1,031.50 ms`, `-61.7 ms` / +6.0%・`q8`: `3,897.4`・191.8%!!）・`pp2048` `4,547.5 tok/s`（`450.36 ms`, 196.6%!!）**、**1× `UD-IQ2_M` `pp2048` `2,749.5 tok/s`（`744.87 ms`, 初 745 ms 切り!!）** を 8/8 ビット一致で達成 | `133-flash-attn-coopmat-in-register-accum-and-kv-mlp.md` | **Neon** |
| **30-2** | 完了（PR #206 / 修正 PR #207） | **MoE CoopMat 128-bit `vec4` エピローグ（`STG.E.128` 4× 削減）＆ `hc_stream_inject_rmsnorm` 128-bit `normWU4`** | `linear_moe_kquant_coopmat.comp` 全 11 形式の出力書き出しを 4 レーン/行 × 8 行並列 128-bit `vec4`（`8×STG.E.32 → 2×STG.E.128`＋`rCount<=8` 後半スキップ）へ刷新し、`hc_stream_inject_rmsnorm.comp` の正規化重みを 128-bit `normWU4`（`LDG.E.128`）化（新規 SPIR-V 0・`Q8_0` `sA` 2-way MLP と `ms4` `r0/r1` は占有率悪化 A/B により撤去実証、全経路の `outFeatures % 4 == 0` 統一ガードを PR #207 で補強）。全 6 MoE CoopMat カーネル短縮（`pp2048` GPU 0 `-0.68 ms` / GPU 1 `-0.83 ms`）、**2× `UD-Q4_K_M` `pp2048` `4,551.6 tok/s`（`449.95 ms`, 初 450 ms 切り・196.7%!!）・`pp4096` `3,976.8 tok/s`（`1,029.96 ms`, 初 1,030 ms 切り・192.1%!!）**、**1× `UD-IQ2_M` `pp2048` `2,755.3 tok/s`（`743.30 ms`, 単機初 2,755 超!!）** を達成 | `134-moe-coopmat-vec4-epilogue-and-hc-normw-uvec4.md` | **Neon** |
| **30-3** | 完了（PR #208） | **Decode / MTP MoE Gate+Up+SiLU Q8_1 のピンポン／1 ステップ先読み＆`IQ` `xQ8` 共有化（Blackwell レジスタ圧 A/B 実証）** | `linear_moe_gate_up_q81_dp4a.comp` の `Q4_K`/`Q5_K` を `col0↔col1` ピンポン先読み＋`pickComp` 即時圧縮（12 レジスタ削減）、`USE_IQ_GRID` を 1 ステップ 4-`uint` 先読み化。`linear_moe_gate_up_q81_dp4a_b4.comp` の `USE_IQ_GRID` を 1 ステップ先読み＋Gate/Up ペア `xQ8` 読込半減（4→2 回）化（新規 SPIR-V 0・追加 SMEM 0；`b4` K-Quant ピンポン、`hc_up_4warp` 256-WG、`[260×8192]` 1-step は実機 A/B によりレジスタスピル／MLP 低下を実証し排除）。**2× `UD-Q4_K_M` `q4_k` -5.6%・`q5_k` -11.9%・GPU 1 `7.16→7.08 ms`**、**1× `UD-IQ2_M` `iq3_xxs` -5.8%・`seq=1` `10.39→10.29 ms`・`b4 iq3_xxs+iq2_s` `2.95→2.67 ms` (-9.5%)・`pp64` `1,400.1 tok/s`（単機初の 1,400 超!!）** を達成 | `135-moe-gate-up-pingpong-prefetch-and-b4-ab.md` | **Neon** |
| **30-4** | 完了（PR #209） | **Decode / MTP MoE Down+Reduce の `numBlocks==2` 一括 4-way MLP ＆ `b4` `(col0, col1)` `xQ8` ペア共有（Milestone 25）** | `linear_moe_down_reduce_dp4a.comp` / `_b4.comp`（`Q4_K`/`Q5_K`/`Q6_K`/`IQ4_XS`/全 5 `USE_IQ_GRID`）へ `numBlocks==2`（`inFeatures==512`）直線一括 4-way MLP 先発行を導入し、`_b4` の `USE_IQ_GRID`/`Q6_K`/`IQ4_XS` へ `(col0, col1)` `xQ8` ペア共有（L1 読込 2×→1× 半減）を適用（新規 SPIR-V 0・追加 SMEM 0；動的 `b+1` ループ先読み・`seq=1` ピンポンの 2 ブロック退行は A/B 排除実証）。**2× `UD-Q4_K_M` `q5_k down_b4` GPU 0 -13.8% / GPU 1 -13.3%（`seq=2` -17〜-19%）・`q6_k down_b4` -18.9%・GPU 1 `seq=1 q5_k down` -15%（GPU 1 `7.04 ms`）・`pp64` `1,073.1 tok/s`（`59.64 ms`, 137.8%!!）**、**1× `UD-IQ2_M` `iq3_s down_b4` `2.15→1.88 ms` (-11.6%)・`seq=1` -6.2%・`seq=4` sum `-0.60+ ms`** を達成 | `136-moe-down-reduce-numblocks2-4way-mlp-and-b4-xq8-sharing.md` | **Neon** |

> **Milestone 25（Phase 30 完了）**: FlashAttention-2 CoopMat の `rowIdMat` レジスタ常駐化＆2-way MLP KV ロード、MoE CoopMat 128-bit `vec4` エピローグ＋`hc_stream_inject_rmsnorm` `normWU4`、Decode/MTP MoE Gate+Up ピンポン／1 ステップ先読み＋`b4` IQ `xQ8` 共有、および MoE Down+Reduce の `numBlocks==2` 直線一括 4-way MLP＋`b4` `(col0, col1)` `xQ8` ペア共有を完遂（全 4 PR 新規 SPIR-V 0・追加 SMEM 0 B）。**2× `UD-Q4_K_M` `pp64` `1,073.1 tok/s`（`59.64 ms`, 137.8%）・`pp2048` `4,551.6 tok/s`（`449.95 ms`, 196.7%）・`pp4096` `3,976.8 tok/s`（`1,029.96 ms`, 192.1%）・MoE `b4` Down -13%〜-19%（`-0.40+ ms/verify`）**、**1× `UD-IQ2_M` `pp64` `1,400.1 tok/s`（単機初 1,400 超）・`pp2048` `2,755.3 tok/s`（`743.30 ms`）・`b4` MoE Gate+Up/Down 計 `-0.88 ms/verify` 短縮** を達成。

---

## Phase 31: CoopMat 64-bit `uvec2` (`STS.64`) 共有メモリ横展開・`Q8_0 64×64` Split-K ＆ IQ2/IQ3 展開高速化（完了・Milestone 26）

Phase 30 完了後の全経路プロファイルと帯域分析に基づき、クロスベンダー `VK_KHR_cooperative_matrix` の 64-bit `uvec2`（`STS.64` + `packHalf2x16`）化、`64×64` Split-K による高 `K` 入力再読込削減、および IQ2/IQ3 CoopMat・`dp4a` 展開命令の削減を 4 本の PR で完遂したフェーズです。

| 順序 | 状態 | 項目 | 内容・狙い | 学習教材 (`docs/learn/`) | 推奨モデル |
| --- | --- | --- | --- | --- | --- |
| **31-1** | 完了（PR #210） | **`Q8_0` CoopMat 64-bit `uvec2` (`STS.64`) 共有メモリ化 ＆ `64×64` Split-K（`[260×8192]` 入力再読込 -44%）** | `linear_q8_0_coopmat.comp` / `linear_q8_0_coopmat32.comp` の `sA`/`sB` を `shared uvec2`（`packHalf2x16`＋`STS.64`・追加 SMEM 0）へ置換し、`64×64` CoopMat へ Z 軸 Split-K を導入して `rows>=128, K>=4096`（`[260×8192]`）を `64×64 sk4`（80 WG・X 読込 `9→5` 回）へ昇格（新規 SPIR-V 0、`sk8`・`sA` 4-way・IQ `sIqRaw`/`BK=64`/`f16vec4` LUT は実機 A/B 実証により不採用）。**`1× IQ2` `[260×8192]` `3.06→2.73 ms` (-10.8%・sum `-0.31 ms`)、`2× Q4` GPU 1 `[260×8192]` `2.55→2.28 ms` (-10.6%)・GPU 0 `[2048×4096]` `2.90→2.67 ms` (-7.9%)・`[8192×2048]` `3.88→3.80 ms` (-2.1%)** を達成 | `137-q80-coopmat-uvec2-sts64-and-splitk64.md` | **Neon** |
| **31-2** | 完了（PR #211） | **Dense & MoE K-Quant / IQ / FP4 CoopMat の 64-bit `uvec2` (`STS.64` + `packHalf2x16`) 共有メモリ横展開** | `linear_kquant_coopmat.comp`（`Q4_K`/`Q5_K`/`Q6_K`）および `linear_moe_kquant_coopmat.comp`（全 11 形式・`TILE_M16`/`32`/`64`・`FUSED_GATE_UP` 含む）の `sA`/`sB`/`sBUp` を `shared uvec2`（`STS.64` 4× 削減＋`packHalf2x16`・新規 SPIR-V 0・追加 SMEM 0 B）へ刷新。`1× IQ2` `Q4_K` `-4.0〜-4.4%`・`Q6_K` `-2.6%`・`IQ3_XXS`/`IQ3_S`/`IQ2_S` 全短縮（GPU sum `67.65→66.84 ms`, `-0.81 ms`）、`2× Q4` GPU 1 `Q5_K`/`Q4_K` 短縮（`54.61→54.37 ms`）。クリーン Release で **2× `UD-Q4_K_M` `pp4096` `4,002.06 tok/s`（`1,023.47 ms`, 初の 4,000 tok/s 突破・193.3%!!）・`pp64` `1,085.68 tok/s`（`58.95 ms`, 初 59 ms 切り・139.4%!!）・`pp2048` `4,542.08 tok/s`**、**1× `UD-IQ2_M` `pp2048` `2,768.60 tok/s`（`739.72 ms`, 単機初 740 ms 切り!!）・`pp256` `2,541.62 tok/s`（`100.72 ms`）** を達成 | `138-kquant-moe-coopmat-uvec2-sts64.md` | **Neon** |
| **31-3** | 完了（PR #212） | **IQ2/IQ3 CoopMat FP16 符号ビット XOR 化・`IQ3_S` `signs` 4 連読・`read4U32LE` ワープ収束ロード化** | `linear_moe_kquant_coopmat.comp`（全 5 IQ2/IQ3 形式）で `iqApplySign4x8`＋`bitfieldExtract` を IEEE-754 FP16 符号ビット直接 XOR（`store8IQUnsignedSign`）へ置換し、`IQ3_S` の毎 `sub` `readU16LE` を `qLane==0` `read4U32LE` 一括化。さらに `linear_kquant_coopmat.comp` / `linear_moe_kquant_coopmat.comp` の `read4U32LE` で先頭 4 ワードを分岐前へ収束ロード化し `blockBytes % 4 == 2`（`Q6_K`/`IQ3_XXS`/`IQ3_S`/`IQ2_S`）のワープ分岐直列化を一掃（新規 SPIR-V 0・追加 SMEM 0 B；`gqa_attention` `uvec4`/`uvec2`/`sShared` ＆ `IQ3` `sub==3` MMA 先読みは A/B 排除実証）。**`1× IQ2` `IQ3_S` -16.8%・`Q6_K[8192×256]` -10.2%・`IQ3_XXS` -6.7%・`GPU sum 66.84→64.07 ms` (-4.1%)、`2× Q4` GPU 1 `Q6_K MoE` `4.74→4.38 ms` (-7.6%, sum `54.07 ms`)；クリーン Release で `1× IQ2 pp64` `1,434.3 tok/s` (`44.62 ms`, 初 45 ms 切り)・`pp256` `2,652.6 tok/s` (`96.51 ms`, 初 100 ms 切り)・`pp2048` `2,875.6 tok/s` (`712.19 ms`, `-27.5 ms`!!)、`2× Q4 pp64` `1,088.9 tok/s` (`58.78 ms`, 139.8%)** を達成 | `139-iq-f16-sign-xor-and-convergent-read4u32.md` | **Neon** |
| **31-4** | 完了（PR #213） | **IQ2/IQ3 `dp4a` 分岐レス `subgroupShuffle` 展開 ＆ 乗算符号マスク化（Milestone 26）** | `common/iq_unpack.glsl`（Decode `seq=1`・MTP `b4`・Prefill `grouped_2col_id` 全 5 IQ2/IQ3 形式共通）で 2B 整列ブロック向けの分岐レス 1-`SHFL` `iqShflU16`・固定 16-bit 連結 `iqShflU32Align2`・`IQ2_XXS` 中間ワード共有・乗算符号マスク `neg * 0xFFu`・`FFMA` スケール化を実装し、`VulkanIndirectMoE.swift` に 2B 整列ガードを追加（新規 SPIR-V 0・追加 SMEM 0 B；6 件の代替案は A/B 排除実証）。**`1× IQ2` `IQ3_XXS gate_up` -14.4% (`0.97→0.83 ms`)・`IQ3_S down` -7.4%・`b4 IQ3_XXS` -9.5%・`b4 IQ3_S` -5.3%・`grouped IQ3_XXS` -9.8%・`grouped IQ2_S` -5.5%；クリーン Release で `1× IQ2 pp64` `1,482.9 tok/s` (`43.16 ms`, +3.4%)・`pp2048` `2,899.1 tok/s` (`706.44 ms`, `-5.75 ms`, 単機 ~2,900 tok/s!!)・`tg64` `107.89 tok/s` (`9.27 ms/tok`, 単機過去最速!!)** を達成 | `140-iq-dp4a-branchless-shfl-unpack.md` | **Neon** |

> **Milestone 26（Phase 31 完了）**: 全 CoopMat カーネル（`Q8_0`・Dense K-Quant・MoE 11 形式）の 64-bit `uvec2`（`STS.64`）共有メモリ化、`Q8_0 64×64` Split-K（`[260×8192]` `-10.8%`）、IQ2/IQ3 CoopMat FP16 符号ビット直接 XOR＋`IQ3_S` 4 連読＋`read4U32LE` ワープ収束ロード化、および IQ2/IQ3 `dp4a` 分岐レス 1-`SHFL`＋固定 16-bit 連結＋乗算符号マスク化を完遂（全 4 PR 新規 SPIR-V 0・追加 SMEM 0 B）。**2× `UD-Q4_K_M` `pp4096` `4,002.1 tok/s`（`1,023.47 ms`, 初の 4,000 tok/s 突破・193.3%）・`pp64` `1,088.9 tok/s`（`58.78 ms`, 139.8%）・`Q6_K MoE` `-7.6%`**、**1× `UD-IQ2_M` `pp64` `1,482.9 tok/s`（`43.16 ms`, 過去最速）・`pp256` `2,652.6 tok/s`（`96.51 ms`, GPU sum `63.42 ms`）・`pp2048` `2,899.1 tok/s`（`706.44 ms`, Phase 30 比 `-36.9 ms` / ~2,900 tok/s!!）・`tg64` `107.89 tok/s`（`9.27 ms/tok`, 単機過去最速!!）** を達成。

---

## Phase 32: ディスパッチ・バリア構造削減 ＆ CPU コマンド記録・カーネル融合高速化（完了・PR #214〜#217・Milestone 27）

Phase 31 完了後の `AMATSUBAME_PROFILE=1` / `AMATSUBAME_GPU_TIMING=1` 全体プロファイルで特定した「MTP 毎ステップの不要な `split_last_dim`（HC 80 回・GDN 30〜60 回）」「CPU コマンド記録＆バッファ管理（3–7 ms/step）」「GDN `conv1d + step` の 30 回分離バリア」の 4 大構造ボトルネックを 1 項目 = 1 PR で完遂したフェーズです。

| 順序 | 状態 | 項目 | 内容・狙い | 学習教材 (`docs/learn/`) | 推奨モデル |
| --- | --- | --- | --- | --- | --- |
| **32-1** | 完了（PR #214） | **Hyper-Connections `seq = 2..4` ゼロコピー結合出力（80 回 `split_last_dim` ＆ フルバリア完全撤廃）** | 既存 6 シェーダー（`hc_up_sigmoid_mul_mean_*` 4 種・`hc_stream_inject*` 2 種）へ `xRowStride4` / `injectRowStride` Push Constant を追加し、`HyperConnection.mix` の MTP 検証バッチ（`seq=2..4`）で `combined [seq, 260]` をゼロコピー直接参照化（新規 SPIR-V 0・追加 SMEM 0 B・全 6 カーネル `0.0` ビット一致；`gqa_attention` `shared uvec4` は A/B 排除実証）。**毎 MTP 検証ステップの `split_columns_vec4` 80 発火・80 フルバリア・160 一時バッファ確保を全廃し、`1× IQ2` `seq=4` `-1.0 ms/verify`（CPU `hc` -35%）・`2× Q4` GPU 1 `waitMs 10.46→9.15 ms`・`MTP d=3 tg64` `156.84–163.92 tok/s`（64/64 非投機完全一致・初 160 超!!）** を達成 | `141-hc-strided-zerocopy-mtp.md` | **Neon** |
| **32-2** | 完了（PR #215） | **Vulkan CPU コマンド記録・バッファプール管理オーバーヘッド削減** | `VulkanFastLock`（Win32 `SRWLOCK` / `pthread_mutex` / `os_unfair_lock`）・`FastUIntSet`（Fib ハッシュ開番地）・`AllocationSlotTable`（世代付き O(1) 配列）・16 要素固定 `freeBufferPoolBuckets`・事前初期化 `VkWriteDescriptorSet` テンプレート＆冗長 `vkCmdBindPipeline` スキップを実装（シェーダー変更 0・100% ビット完全一致）。`1× IQ2 pp64` CPU 記録 **`6.3→4.1 ms` (-35%)**・`2× Q4 pp4096 q8` チャンク 0 **`3.6→2.7 ms` (-25%)** へ短縮し、クリーン Release 7 項目すべて過去最速更新：**`1× IQ2 tg64` `114.28 tok/s`（`8.75 ms/tok`, +5.92%・初の 110 超 & 9 ms 切り!!）・`pp64` `1,504.7 tok/s`（初 1,500 超!!）・`pp256` `2,704.7 tok/s`（`94.65 ms`, 初 2,700 超 & 95 ms 切り!!）、`2× Q4 pp64` `1,089.2 tok/s`（139.8%）・`pp2048` `4,556.5 tok/s`（196.9%）・`pp4096` `4,014.4 tok/s`（193.9%）** を達成 | `142-vulkan-cpu-recording-fastpath.md` | **Neon** |
| **32-3** | 完了（PR #216） | **GDN `causal_conv1d_silu` ＋ `gated_deltanet_step_vec4` 融合（30 ディスパッチ＆30 フルバリア撤廃）** | ダブルバッファ `convHistoryAlt`（+2.81 MiB VRAM・レースフリー）と新規 `gated_deltanet_conv_step_vec4.comp`（通常 / `_snap`・追加バリア 0・Warp 0 V 担当＋Warp 1 decay/beta 並列・状態ロード完全重複・ストライド先行対応）により、`seq=1..4` の 30 層分 `causal_conv1d_silu`・30 フルバリア・30 `convOut` 確保／VRAM 往復を全廃（100% ビット完全一致）。**`1× IQ2 tg64` `116.67 tok/s`（`8.57 ms/tok`, +2.09%・初の 116 超 & 540 ms 切り!!）・`tg64 @ d=2048` `107.05 tok/s`（`9.34 ms/tok`, 単機 2K 初の 100/107 超!!）・`pp2048` `2,900.3 tok/s`（単機初 2,900 超!!）、`2× Q4 tg64` `87.16→88.27 tok/s`（`-9.05 ms`）・`pp64` `1,092.4 tok/s`（140.3%）・`pp2048` `4,582.3 tok/s`（198.1%!!）** を達成 | `143-gdn-conv1d-step-vec4-fusion.md` | **Neon** |
| **32-4** | 完了（PR #217） | **GDN `QKVZ+BA` `seq = 2..4` ゼロコピー結合出力化（30〜60 `split` ＆ バリア撤廃・Milestone 27）** | 既存 `gdn_rmsnorm_silu_mul.comp` 全 4 変種へ `zHeadsPerToken` / `zTokenStride` Push Constant を追加（新規 SPIR-V 0・追加 SMEM 0 B・FP32 & Q8_1 `0.0` ビット一致）し、`Qwen4GatedDeltaNet.forward` の `seq=2..4` で結合射影出力（`[seq, 12352]` / `[seq, 12288]+[seq, 64]`）を `gated_deltanet_conv_step_vec4` と `gdn_rmsnorm_silu_mul` へゼロコピー直結。毎 MTP 検証ステップの `split_columns*` 30 回（`2× Q4`）/ 60 回（`1× IQ2`）・30〜60 フルバリア・120 一時バッファ確保を全廃し、**`1× IQ2` `seq=4` GPU sum `-0.30〜-0.50 ms`（`18.33–18.47 ms`）・`MTP d=3 tg64` `113.76 tok/s`（`553.79 ms`, `-4.77 ms`）・`pp64` `1,507.9 tok/s`（`42.44 ms`）・`pp256` `2,705.8 tok/s`（`94.61 ms`）、`2× Q4` `seq=4` CPU `gdn` `0.5–0.6 ms`・`4K MTP d=3` `161.31 tok/s`（47/47 100% 受諾）** を達成 | `144-gdn-qkvzba-strided-zerocopy-mtp.md` | **Neon** |

> **Milestone 27（Phase 32 完了）**: HC `seq=2..4` ゼロコピー結合出力（-80 `split`/バリア）、Vulkan CPU 記録・バッファプール高速化（`VulkanFastLock`・`FastUIntSet`・`AllocationSlotTable`・16 バケット配列・事前初期化 `VkWriteDescriptorSet` ＆冗長バインドスキップ、CPU 記録 -25〜-35%）、GDN `causal_conv1d_silu` + `gated_deltanet_step_vec4` レースフリー融合（-30 発火/バリア/`convOut`）、および GDN `QKVZ+BA` `seq=2..4` ゼロコピー結合出力（-30〜60 `split`/バリア）を 4 PR で完遂。**`1× UD-IQ2_M` で `tg64` `107.89 → 116.67 tok/s`（+8.14%, `8.57 ms/tok`）・2K 長文 `tg64 @ d=2048` `107.05 tok/s`（`9.34 ms/tok`）・`pp64` `1,507.9 tok/s`・`pp256` `2,705.8 tok/s`・`pp2048` `2,900.3 tok/s`**、**`2× UD-Q4_K_M` で `pp64` `1,092.4 tok/s`（140.3%）・`pp2048` `4,582.3 tok/s`（198.1%）・`pp4096` `4,014.4 tok/s`（193.9%）・`MTP d=3 tg64` `159–164 tok/s`（64/64 完全一致）** と全主要領域で過去最速を更新。

---

## Phase 33: ホットパイプライン高速化・Dense / Grouped K-Quant `dp4a_2col` コアレス化・IQ CoopMat マジック `FFMA`（完了・Milestone 28）

Phase 32 完了後の `AMATSUBAME_PROFILE=1` / `AMATSUBAME_GPU_TIMING=1` 全体再プロファイルおよび GDDR7 ルーフライン帯域監査で特定した「毎ディスパッチのパイプライン辞書 SipHash・ヒープ配列確保」「Dense `Q4_K`/`Q5_K`/`Q6_K` `dp4a_2col` の R1/R4 レジスタ圧・`uvec4` 浪費（`1× IQ2` Decode 27%・MTP 31%）」「グループ化 MoE Prefill `Q4_K`/`Q5_K` `dp4a_2col` の `uvec4` レジスタ圧（`2× Q4 pp64` 22.9%）」「IQ2/IQ3 MoE CoopMat の XU/SFU `I2F`・符号マスク ALU・ヘッダ非収束ロード（`1× IQ2 pp2048` 36.8%）」の 4 項目を 1 PR = 1 概念で解消したフェーズです（当初候補の `linear_f32_vec4_dual` 1 ワープ/列化は SM 占有率低下 `0.38→0.44 ms`、Hyper-Connections `H_down` の `Q8_1` 量子化は 8-bit 誤差による生成反復劣化、`IQ3` `wHalf` `SHFL` 分担と `sIqGrid` 撤廃 L1 参照は MIO/L1 退行をそれぞれ実機検証で実証したため不採用）。

| 順序 | 状態 | 項目 | 内容・狙い | 学習教材 (`docs/learn/`) | 推奨モデル |
| --- | --- | --- | --- | --- | --- |
| **33-1** | 完了（PR #218） | **`FastASCIIStringMap` パイプライン探索・スタック `dispatch10/16`・`gated_deltanet_conv_step` Wave32 固定** | `VulkanPipelineCache` の `[String: VulkanComputePipeline]` を連続 UTF-8 アリーナ＋64-bit FNV-1a の `FastASCIIStringMap` へ置換し、単一ロック `lookupBuffers`（7/10/16）・ゼロ確保 `dispatch10`/`dispatch16`・非計測時 `label: nil` 省略・`requiresSubgroupSize32` の `gated_deltanet_conv_step` 修正を実装（シェーダー変更 0・100% ビット一致）。`1× IQ2 seq=1` 定常 CPU 記録 **`3.0→1.7–1.9 ms` (-37%!!)**、**`1× IQ2 MTP d=3 tg64` `114.48 tok/s`（`550.33 ms`, `-3.46 ms`）・`2× Q4 pp4096` `4,019.68 tok/s`（`1,018.99 ms`, 初の 1,020 ms 切り・194.1%!!）** を達成 | `145-vulkan-fast-pipeline-map-and-stack-dispatch.md` | **Neon** |
| **33-2** | 完了（PR #219） | **Dense K-Quant `dp4a_2col`（`Q4_K`/`Q5_K`/`Q6_K`）R1/R4 コンパイル時分離・コアレス `wU32`・1-LDG ヘッダシャッフル** | `linear_kquant_dp4a_2col.comp`（`Q4_K`/`Q5_K`）＆ `linear_q6_k_dp4a_2col.comp`（`Q6_K`）を `R1` 専用（最小レジスタ `uvec4`）と `-DBATCH4`（`_2col_r4`: 1 レジスタコアレス `wU32`＋1-LDG `subgroupShuffle` ヘッダ＋無分岐 `rCount==4`＋単一 `lWord==0` 集約）へ分離（`linear_f32_vec4` 1-warp ＆動的 `b+1` 先読みは A/B 排除実証）。**`seq=4` `Q4_K[12288×2048]` `1.71→1.59 ms` (-7.0%)・`Q5_K[248320×2048]` `1.15→1.02 ms` (-11.3%)・`Q6_K[2048×4096]` `0.83→0.80 ms` (-3.6%)・`1× IQ2 MTP d=3 tg64` `115.96 tok/s`（`543.30 ms`, `-7.03 ms`, 単機 MTP 歴代最高更新!!）** を達成 | `146-kquant-dp4a-2col-r1-r4-split-and-u32-coalescing.md` | **Neon** |
| **33-3** | 完了（PR #220） | **グループ化 MoE Prefill `Q4_K`/`Q5_K` `dp4a_2col` 1 レジスタコアレス `wU32`＋1-LDG ヘッダシャッフル** | `linear_kquant_grouped_gate_up_dp4a_2col.comp` の `Q4_K`/`Q5_K` を 1 レジスタ完全コアレス `wU32`＋1-LDG `subgroupShuffle` ヘッダ＋`col0`/`col1` 分離展開へ刷新（ライブ重みレジスタ `Q4_K 32→8`・`Q5_K 48→12`、`IQ4_XS` は `uvec2` 維持、HC `H_down` `Q8_1` 化は品質劣化検証により撤廃）。**`2× Q4` `pp64` `1,095.21 tok/s`（`58.44 ms`, 140.7%・過去最速!!）・`pp2048` `4,587.48 tok/s`（`446.43 ms`, 198.3%・過去最速!!）・`pp256` `Q4_K` grouped `-2.1〜-2.2%`** を達成（新規 SPIR-V 0・追加 VRAM 0 B） | `147-grouped-kquant-dp4a-coalesced-u32.md` | **Neon** |
| **33-4** | 完了（PR #221） | **IQ2/IQ3 MoE CoopMat `0x4B000000u` マジック `FFMA`・乗算符号マスク・収束ヘッダ連読 ＆ Milestone 28 完了** | `linear_moe_kquant_coopmat.comp` 全 5 IQ2/IQ3 の `store8IQUnsignedSign` へ `0x4B000000u` マジック `fma`（XU/SFU `I2F` 全廃・0 ULP 厳密）＋マジック乗算符号マスク（20→8 命令）を適用し、`IQ2_S` 連続ヘッダ `read4U32LE`（8→5 `LDG`）・`IQ3_S` `read2U32LE`・2 冪スケール巻き上げを統合（`wHalf` `SHFL` 分担と `sIqGrid` 撤廃 L1 参照は A/B 排除実証）。**`1× IQ2` `pp256` `2,721.46 tok/s`（`94.07 ms`, 初 2,720 超!!）・`pp2048` `2,912.65 tok/s`（`703.14 ms`, `-2.99 ms`・単機初 2,910 超!!）・`pp2048` 3 形式合計 `-2.40 ms`** を達成 | `148-iq-coopmat-magic-fma-and-sign-mul.md` | **Neon** |

> **Milestone 28（Phase 33 完了）**: `FastASCIIStringMap` ＆スタック `dispatch10/16`（CPU 記録 -37%）、Dense K-Quant `dp4a_2col` の R1/R4 分離＋コアレス `wU32`（`seq=4` `Q4_K` -7.0%・`Q5_K` -11.3%・`Q6_K` -3.6%）、Grouped MoE Prefill `Q4_K`/`Q5_K` `dp4a_2col` のコアレス `wU32`（ライブ重みレジスタ 1/4）、および IQ2/IQ3 MoE CoopMat の `0x4B000000u` マジック `FFMA`＋乗算符号マスク＋収束ヘッダ連読を 4 PR で完遂。**`1× UD-IQ2_M` で `MTP d=3 tg64` `115.96 tok/s`（`543.30 ms`・単機 MTP 歴代最高）・`pp256` `2,721.5 tok/s`（`94.07 ms`）・`pp2048` `2,912.7 tok/s`（`703.14 ms`）**、**`2× UD-Q4_K_M` で `pp64` `1,095.2 tok/s`（`58.44 ms`, 140.7%）・`pp2048` `4,587.5 tok/s`（`446.43 ms`, 198.3%）・`pp4096` `4,019.7 tok/s`（`1,018.99 ms`, 194.1%）** と全主要指標で過去最速を更新。

---

## Phase 34: 長文 Sparse Attention 無除算高速化・CoopMat 4 KiB `sC` 撤廃・残余 Prefill 最上位カーネル最適化（完了・Milestone 29）

Phase 33 完了後の `2× UD-Q4_K_M` (`pp2048` / `pp4096`) および `1× UD-IQ2_M` (`pp256` / `pp2048`) の全体再プロファイルで特定した「Sparse FlashAttention CoopMat の `compressRatio == 4` ミスマッチ（`pp4096` 計 `115.81 ms` で全タイルが整数除算へ転落）」「全量子化 CoopMat の常駐 4.0 KiB `sC[4][256]` による SM 占有率圧迫」「Dense `Q6_K` CoopMat の `ISUB + I2F`・`linear_iq_grouped_gate_up_dp4a_2col` の先読み未適用」「`hc_stream_inject_rmsnorm_vec4_ms4` の非インプレース 8 MiB 確保による L2 圧迫」の 4 項目を 1 PR = 1 概念・厳密 A/B 実証で解消したフェーズです（`Q4_K`/`Q5_K`/`Q8_0` マジック FP32、`F32`/`BF16`/`F16` スカラー入力の `shared uint`/`SHFL` 化、および `ms4` 512 スレッド案は A/B 排除実証）。

| 順序 | 状態 | 項目 | 内容・狙い | 学習教材 (`docs/learn/`) | 推奨モデル |
| --- | --- | --- | --- | --- | --- |
| **34-1** | 完了（PR #222） | **Sparse FlashAttention CoopMat `compressRatio == 4` 専用無除算 `fastGroup4`・8 グループ先読み・`KV_Q8` マジック FP32** | `gqa_attention_gqa8_coopmat.comp` の `compressRatio == 16` 固定高速経路を `Qwen4-35B-A3B` 実モデル（`compressRatio == 4`）専用無分岐 `fastGroup4`（`selectedGroups` 8 グループ `uvec4` 先読み・K/V 共有・除算 0）＋汎用 2 冪シフト化＋`KV_Q8` `0x4B000000u` マジック FP32 変換へ刷新。**`gqa_attention_gqa8_coopmat_sparse` GPU 0 `-18.8%`・GPU 1 `-19.2%`（計 `-22.0 ms`!!）・`sparse_q8` `-24.5%`、クリーン Release `2× Q4 pp4096 f16` `930.96 ms`（`4,399.77 tok/s`, 初の 1 秒切り・`llama.cpp` 比 212.5%!!）・`q8` `999.19 ms`（`4,099.33 tok/s`）** を達成 | `149-sparse-flash-attn-compress4-fastpath.md` | **Neon** |
| **34-2** | 完了（PR #223） | **全量子化 CoopMat 専用 4 KiB `sC` 撤廃・ループ後 `sA`/`sB`/`sBUp` 時分割再利用（SMEM 占有率 +25〜50%）** | `linear_q8_0_coopmat` / `coopmat32` / `linear_kquant_coopmat` / `linear_moe_kquant_coopmat` から `shared float sC[4][256]`（4.0 KiB）を完全撤廃し、ループ後の死んだ `sA`/`sB`/`sBUp`（`uvec2`）を時分割再利用＋`FUSED_GATE_UP` 同時 `coopMatStore`（バリア半減）を実装（`Q4_K`/`Q5_K`/`Q8_0` マジック FP32 退行は A/B 排除実証）。**`1× IQ2` `pp64` `42.15 ms` (`1,518.4 tok/s`)・`pp256` `93.58 ms` (`2,735.7 tok/s`)・`pp2048` `697.00 ms`（`2,938.3 tok/s`, 単機初の 700 ms 切り!!）・`2× Q4 pp4096` `924.59 ms`（`4,430.1 tok/s`, 214.0%・4 項目過去最速更新!!）** を達成 | `150-coopmat-zero-sc-smem-reuse.md` | **Neon** |
| **34-3** | 完了（PR #224） | **IQ Grouped MoE 1-Step 先読み ＆ `Q6_K`/`Q3_K` マジック FP32 ＆ `FP4` CoopMat `uvec2`/`sC` 撤廃** | `linear_iq_grouped_gate_up_dp4a_2col.comp` へ 1-Step 4 方向ソフトウェア先読み＆`rCount==1` 死除算・死分岐撤廃を適用し、`Q6_K`/`Q3_K` CoopMat へ `0x4B000000u` マジック FP32（0 ULP 厳密）、`linear_fp4_coopmat.comp` へ `shared uvec2` (`STS.64`)＋4 KiB `sC` 撤廃を実装（`F32`/`BF16`/`F16` スカラー入力の `shared uint`/`SHFL` 退行は A/B 排除実証）。**`1× IQ2` `iq3_xxs_grouped` -9.7%・`iq2_s_grouped` -6.7%、クリーン Release `1× IQ2` `pp64` `41.40 ms` (`1,545.9 tok/s`)・`pp256` `93.48 ms` (`2,738.5 tok/s`)・`pp2048` `692.79 ms` (`2,956.2 tok/s`, `-4.21 ms`)・`2× Q4 pp2048` `443.70 ms`（`4,615.7 tok/s`, 初の 4,600 超・199.5%!!）** の 4 項目過去最速を達成 | `151-iq-grouped-prefetch-and-q6k-magic-fp32.md` | **Neon** |
| **34-4** | 完了（PR #225） | **Hyper-Connections インプレース残差更新 ＆ `hc_stream_inject_rmsnorm_vec4_ms4` スカラ展開（Milestone 29 完了）** | `HyperConnection.combine` / `combineAndNorm` へ `inPlace: Bool` を追加し `Qwen4Model+Forward` の全 80 箇所で残差をインプレース更新化（L2 フットプリント `26→18 MiB` [-31%]・80 回×8 MiB 確保撤廃）＋`hc_stream_inject_rmsnorm.comp` の `MULTI_STREAM_4` スカラ展開・`normWDtypeMode` 分岐巻き上げ・SMEM `1,184→128 B`・`hidden>2048` 2 パス安全化を実装（512 スレッド案は A/B 排除実証）。**`1× IQ2` `pp64` `40.94 ms` (`1,563.4 tok/s`, 初 41 ms 切り)・`pp256` `92.27 ms` (`2,774.4 tok/s`, `-1.21 ms`)・`pp2048` `685.40 ms` (`2,988.0 tok/s`, `-7.39 ms`!!)・`2× Q4 pp64` `57.52 ms` (`1,112.8 tok/s`, 初 1,100 超・142.9%!!)・`pp4096` `923.27 ms`（`4,436.4 tok/s`, 214.3%!!）** の 5 項目過去最速を達成 | `152-hc-inject-inplace-and-ms4-unroll.md` | **Neon** |

> **Milestone 29（Phase 34 完了）**: Sparse FlashAttention CoopMat `compressRatio == 4` 専用無除算 `fastGroup4`＋8 グループ `uvec4` 先読み＋`KV_Q8` マジック FP32、全量子化 CoopMat（`Q8_0`/Dense K-Quant/MoE 11 形式/FP4）の専用 4 KiB `sC` 撤廃＆ループ後 `sA`/`sB`/`sBUp` 時分割再利用、IQ Grouped MoE 1-Step 4 方向先読み＆`Q6_K`/`Q3_K` マジック FP32、および Hyper-Connections インプレース残差更新（L2 -31%）＋`ms4` スカラ展開を 4 PR で完遂。**`2× UD-Q4_K_M` で `pp4096` `1,018.99 → 923.27 ms`（`-95.72 ms` / `4,436.4 tok/s`, `llama.cpp` 比 214.3%!!）・`pp2048` `443.70 ms`（`4,615.7 tok/s`, 199.5%）・`pp64` `57.52 ms`（`1,112.8 tok/s`, 142.9%!!）**、**`1× UD-IQ2_M` で `pp64` `40.94 ms`（`1,563.4 tok/s`）・`pp256` `92.27 ms`（`2,774.4 tok/s`）・`pp2048` `685.40 ms`（`2,988.0 tok/s`, Phase 33 比 `-17.74 ms`!!）** と全 Prefill 指標で新次元へ到達。

---

## Phase 35: Prefill 構造的ボトルネック解体（補助カーネル `vec4` 化・Split-K 融合・時間タイル `vec4` Conv1D）（完了・PR #226〜#228・Milestone 30 達成・`v0.1.6`）

Milestone 29 完了後の全体再プロファイルで特定した「高頻度 Prefill 補助カーネル（`hc_sigmoid_mul_reduce`・`silu_mul_tiles`・`split_q_gate`）のスカラー `float[]` 残存」「`HyperConnection.mix`＋`Qwen4GatedDeltaNet.inProjBAFused`（110 回/chunk）の `reduce_splitk`＋`split_columns` 分離によるフルバリア・中間バッファ往復」「`causal_conv1d_silu` の 32-WG 直列スカラー実行（`8.06 GB` on `pp4096`）および `attn_qkv_split_norm_rope` / PLE 非インプレース加算」の 3 本の構造的ボトルネックを 1 PR = 1 概念・厳密 A/B 実証で完遂したフェーズです。

| 順序 | 状態 | 項目 | 内容・狙い | 学習教材 (`docs/learn/`) | 推奨モデル |
| --- | --- | --- | --- | --- | --- |
| **35-1** | 完了（PR #226） | **Prefill 高頻度補助カーネル 128-bit `vec4` 化（`hc_sigmoid_mul_reduce`・`silu_mul_tiles`・`split_q_gate`）** | `hc_sigmoid_mul_reduce_vec4`（`hcCount == 4` 完全展開＋8 本 `LDG.E.128` 連続発行＋単一ロック）、`silu_mul_tiles_{16,32}_vec4`（12 スカラー→3 本 `LDG/STG.E.128`＋2 行アンロール MLP）、`split_q_gate_vec4` を実装（`Q8_0 w8 SHFL`・`sparse 25 KiB SMEM`・`grouped K-Quant ping-pong` 退行は A/B 排除実証）。**`1× IQ2` `pp256` `91.45 ms`（`2,799.3 tok/s`, 初 92 ms 切り!!）・`pp2048` `684.37 ms`（`2,992.5 tok/s`, 単機最速更新!!）** を達成 | `153-prefill-helper-vec4-vectorization.md` | **Neon** |
| **35-2** | 完了（PR #227） | **融合 `reduce_splitk_split_f32_vec4`（`HC`＋`GDN BA` Prefill -110 発火・-110 フルバリア・-110 バッファ削減）** | `reduce_splitk_split_f32_vec4.comp`（64 スレッド 2D グリッドストライド・整数除算 0・4 本単位 `LDG.E.128` バースト・`firstSiluScale` 融合）と `ComputeBackend.linearSplitLastDim` / `VulkanBackend.linearSplitLastDim` を実装し、`HyperConnection.mix`（80 回/chunk）＆ `Qwen4GatedDeltaNet.inProjBAFused`（30 回/chunk）へ配線（計 -110 発火・-110 フルバリア・-110 中間バッファ/chunk、`pp4096` で -1,760 バリア削減）。**`1× IQ2` `pp64` `40.77 ms`（`1,569.6 tok/s`, 過去最速!!）・`pp256` `91.36 ms`（`2,802.0 tok/s`, 単機初の 2,800 tok/s 突破!!）、`2× Q4` *(19/21 同条件)* `pp64` `47.63 ms`・`pp2048` `460.52 ms` (`-4.09 ms`)・`pp4096` `946.46 ms` (`-8.47 ms`)** を達成 | `154-fused-reduce-splitk-split-silu.md` | **Neon** |
| **35-3** | 完了（本 PR） | **2D 時間タイル `vec4` `causal_conv1d_silu`・Wave32 単一バリア `attn_qkv_split_norm_rope`・PLE インプレース加算（Milestone 30 完了）** | `causal_conv1d_silu_tiled_vec4`（16 tok 時間タイル×128-bit `vec4` 2 ステップアンロール・32→512 WG 16× 並列・`tileY==0` 単一所有による WAR 競合ゼロ履歴更新）、`attn_qkv_split_norm_rope` Wave32 単一バリア化（2→1・0 ULP 順序維持）＋単一ロック `dispatch7`、および PLE 8 MiB インプレース `elementwiseAdd` を実装。**`1× IQ2` `pp256` `90.57 ms`（`2,826.6 tok/s`, 初 91 ms 切り!!）・`pp2048` `680.30 ms`（`3,010.4 tok/s`, 単機 16 GB 初の 3,000 tok/s 突破!!）、`2× Q4` *(19/21)* `pp64` `47.23 ms`（`1,355.2 tok/s`）** を達成 | `155-conv1d-tiled-vec4-and-attn-prep-opt.md` | **Neon** |

> **Milestone 30（Phase 35 完了）**: 高頻度 Prefill 補助カーネル 3 本の 128-bit `vec4` 化、Split-K 集約＋列分割融合 `reduce_splitk_split_f32_vec4`（毎チャンク -110 発火・-110 フルバリア・-110 中間バッファ撤廃、`pp4096` で -1,760 バリア）、2D 時間タイル 128-bit `vec4` `causal_conv1d_silu`（32→512 WG 16× 並列・WAR 競合 0）、および Wave32 単一バリア `attn_qkv_split_norm_rope`＋`dispatch7`・PLE インプレース加算を 3 PR で完遂。**`1× UD-IQ2_M` で `pp64` `40.77 ms`（`1,569.6 tok/s`）・`pp256` `90.57 ms`（`2,826.6 tok/s`, 初 91 ms 切り!!）・`pp2048` `680.30 ms`（`3,010.4 tok/s`, 単機 16 GB 初の 3,000 tok/s 突破!!）** へ到達し、Decode（GDDR7 帯域 94–96%）と Prefill（全主要・補助カーネル 128-bit 化＆バリア最小化）の双方でハードウェア実効天井へ到達。

---

## Phase 36: macOS（Apple Silicon）ネイティブ対応 ＆ Metal バックエンド最適化（完了・Milestone 31）

専用統合ブランチ `feature/macos-support` で進めた macOS 完全対応・Apple Silicon Metal 最適化フェーズです（GitHub Actions `macos` ランナー節約のため中間 PR はローカル Apple M5 実機検証＋Ubuntu/Windows CI 確認で進め、`main` 統合時に全 3 OS ランナーで最終検証）。

| 順序 | 状態 | 項目 | 内容・狙い | 学習教材 (`docs/learn/`) | 推奨モデル |
| --- | --- | --- | --- | --- | --- |
| **36-1** | 完了（PR #231） | **macOS 開発ルール・CI `macos` ランナー節約制御・Xcode 26.5 ビルド修正** | `docs/macos-development.md` / `AGENTS.md` ルール明文化、`.github/workflows/ci.yml` `macos` ジョブの `if: github.base_ref == 'main'` 制御、`Package.swift` `platforms: [.macOS(.v14)]`、Xcode 26.5（Swift 6.3.2）SIL 修正、Apple M5 CPU 実モデル＋Unsloth `llama.cpp b13729` ベースライン確立 | — | **Neon** |
| **36-2** | 完了（PR #232） | **`AmatsubameMetal` コア実装・Unified Memory ゼロコピー `mmap`・全 18 量子化形式 MSL** | `MappedFile` / `WeightStore` / `WeightLoader` / `MetalDevice` による `mmap -> MTLBuffer(bytesNoCopy:)` ゼロコピーロード（0.3〜0.5 秒）、全 18 量子化形式 Linear・Hyper-Connections・PLE・GatedDeltaNet・Split-K / Sparse Attention・Indirect MoE・GPU Sampling・Vision MSL カーネル、CLI `--backend metal` / `auto` 優先選択、macOS テレメトリ、CPU 厳密一致テスト 6 件（Tiny Qwen4 E2E & MTP 含む） | `156-apple-silicon-metal-backend.md` | **Neon** |
| **36-3** | 完了（PR #233） | **Apple M5 Metal 高速化 v1（適応 SIMD GEMV・融合 HC/MoE・`simdgroup_half8x8` Dense & Grouped MoE Prefill・ゼロバリア GDN/Attention）** | 適応 32-lane スーパーブロック GEMV・2 列共有 `Q8_0`/`Q4_K`/`Q5_K`/`Q6_K`・融合 `hc_up_sigmoid_mul_mean`（`9.64→1.68 ms`）・融合 `forwardIndirectMoEDecode` / `Batch4`＋テンプレート特殊化・`BM=64×64` 256 スレッド並列ロード＋直接 `simdgroup_store` Dense Prefill GEMM・`BM=16` GPU タイル集約 Grouped MoE Prefill・ゼロバリア 1-SG GDN（`98.4→28.7 ms`）＆ FlashAttention・Blit KV リサイズ・32 GiB スクラッチプール上限調整を実装。**Apple M5 実測 `UD-IQ2_M` `tg64 = 38.14 tok/s`（+73%）・`pp2048 = 350.88 tok/s`、`UD-Q4_K_M` `tg64 = 30.91 tok/s`・MTP `draft=3` `42.33 tok/s`** | `156-apple-silicon-metal-backend.md` | **Neon** |
| **36-4** | 完了（PR #235） | **Apple M5+ Metal 4 Neural Accelerator（`mpp::tensor_ops::matmul2d`）最適化 v2** | Metal 4 `matmul2d` Dense GEMM（`devHalfA` FP16 入力キャッシュ・`BK=64`・小グリッド `BM=32` 切替）・融合 `hc_up_m4_devA_t`・`BM=16/32` `bsPair` Grouped MoE・`sIQ4`/`sGrid` threadgroup SRAM LUT・事前正規化 `dv8` GDN Prefill・32T ゼロバリア Router Top-K・2 列共有 GEMV・CB 単位パイプライン遅延解放回収を実装。**`UD-IQ2_M` `pp2048 = 653.69 tok/s` / `tg64 = 40.88 tok/s`、`UD-Q4_K_M` `pp2048 = 615.53 tok/s`（3.60×） / `tg64 = 31.75 tok/s` / MTP `46.80 tok/s`** | `156-apple-silicon-metal-backend.md` | **Neon** |
| **36-5** | 完了（PR #236・#234） | **Metal 4 FlashAttention・FP16/Atomic MoE・SWAR Decode・SLC プール・`MTLResidencySet` 最適化 v3 ＆ `main` 統合（Milestone 31 完了）** | Metal 4 GQA タイル化 FlashAttention（`gqa_attention_m4_f16kv_f32`）・FP16/ハードウェア `atomic_float` 融合 Grouped MoE Prefill（最大 5.1 GB `expOutBuf` 撤廃）・狭幅 `N` 専用 `gemm_m4_32x32`・FP16 シャドウ Norm 出力融合・SWAR `uchar4`/`packed_ushort4`/`uint4` ＆ `half4` 内積・並列 Expert MoE Down・128T Split-K `hc_down`・4 ストリーム展開 `hc_up_decode_256`・ゼロバリア 1-SG Split-K GQA（Stage 1/2）・SLC ホット同一 CB スクラッチプール再利用・macOS 15+ `MTLResidencySet` 常駐固定を実装し、Ubuntu/Windows/macOS 全 3 OS CI 通過後に `main` 統合。**Apple M5 実測 `UD-IQ2_M` `pp64=456.3` / `pp256=803.3` / `pp2048=923.5` / `tg64=44.22–44.83 tok/s`、`UD-Q4_K_M` `pp64=398.2` / `pp256=725.2` / `pp2048=872.0` / `tg64=33.49–33.52 tok/s` / MTP `draft=3` `61.69 tok/s`（全主要指標で `llama.cpp b13729` 同等以上を達成!!）** | `156-apple-silicon-metal-backend.md` | **Neon** |

---

## Phase 37: `v1.0.0` マルチプラットフォーム署名配布・ストア API 自動化（完了・Milestone 32・`v1.0.0`）

`v1.0.0` の正式配布に向けて、macOS（Direct 公証 `.dmg`＋CLI `.tar.gz`＋Homebrew と Mac App Store `.pkg` の 2 系統）、Windows（Microsoft Store 無料再署名 Full-Trust `.msix`＋`AppExecutionAlias` と Portable `.zip`＋`winget` の 2 系統）、Linux（Ubuntu `.deb`＋`.tar.gz`＋GPG 任意署名＋Homebrew）、および全成果物共通の GitHub Artifact Attestations（Sigstore）を整備したフェーズです（専用統合ブランチ `feature/phase37-v1-distribution-and-store-automation` で進行）。

| 順序 | 状態 | 項目 | 内容・狙い | 関連ドキュメント | 推奨モデル |
| --- | --- | --- | --- | --- | --- |
| **37-1** | 完了（PR #239） | **配布チャネル自動判定・App Sandbox パス切替・ストア版自己更新抑止・macOS プリビルド更新対応** | `AmatsubameDistribution`（`standalone` / `mac_app_store` / `microsoft_store`）を新設し、`-DMAC_APP_STORE`・`_MASReceipt`・`APP_SANDBOX_CONTAINER_ID`・Windows `GetCurrentPackageFullName` / `WindowsApps` を自動判定。ストア版ではアプリ内自己更新・CLI `update`/`uninstall` を安全に抑止し Studio UI でストア更新案内へ切替。macOS App Sandbox では `Application Support/amatsubame` を既定データパスとし、`PrebuiltReleaseUpdater` へ macOS `arm64` を追加 | — | **標準 / Neon** |
| **37-2** | 完了（PR #240） | **macOS Direct/MAS・Windows MSIX・Dual-OS Homebrew パッケージ基盤** | `.app` 起動時の Studio 自動起動対応、`Packaging/macos/`（`Info.plist.template`・Direct/MAS エンタイトルメント）・`Scripts/package-macos-release.sh`（`.tar.gz` / `.dmg` / MAS `.pkg`・署名・公証・Staple）、`Packaging/msix/AppxManifest.xml.template`・`Scripts/build-msix.ps1`（`runFullTrust`・`AppExecutionAlias`・`uap10:Parameters="app"`・`makeappx.exe`）、および macOS/Linux 両対応 Homebrew Formula 生成を実装 | `Packaging/README.md` | **標準 / Neon** |
| **37-3** | 完了（PR #241） | **リリースワークフロー全プラットフォーム自動化・Store API 連携・証明書セットアップ手順書** | `.github/workflows/release.yml` へ `build-macos`（Developer ID 署名・公証・Staple・`-DMAC_APP_STORE` `.pkg`）、`build-windows`（MSIX・`winget`）、`build-linux`（`.deb`）、`publish`（GPG 任意署名・`actions/attest-build-provenance` Sigstore 証明・Dual-OS Homebrew Formula）、`publish-microsoft-store`（`microsoft/microsoft-store-apppublisher` `msstore publish`）、`publish-mac-app-store`（`xcrun altool --upload-app`）を統合。作者向け設定手順書 `docs/release-signing-and-stores.md` を新設 | `docs/release-signing-and-stores.md`<br>`docs/release.md` | **Neon** |
| **37-4** | 完了（PR #243） | **Bundle ID 刷新（`app.amatsubame.studio`）＆ 日英公式サイト（GitHub Pages）構築（Milestone 32 完了）** | macOS Bundle ID を `app.amatsubame.studio` へ統一。日本語/英語切替対応の公式サイト（`site/index.html`：製品紹介・macOS/Windows/Linux OS 別インストール手順・署名検証・サポート、`site/privacy.html`：Mac App Store / Microsoft Store 審査対応プライバシーポリシー）と `.github/workflows/pages.yml` 自動デプロイを追加 | `site/index.html`<br>`site/privacy.html` | **標準 / Neon** |

---

## Phase 38: `v1.0.1` マルチプラットフォーム導入・起動体験改善（完了・`v1.0.1`）

`v1.0.0` 初回公開後の実機フィードバックを受け、macOS `.app`・Windows・Ubuntu の初回導入およびダブルクリック起動・アンインストール体験を全面的に改善したパッチリリースです（専用統合ブランチ `chore/release-1.0.1` で進行）。

| 順序 | 状態 | 項目 | 内容・狙い | 関連ドキュメント | 推奨モデル |
| --- | --- | --- | --- | --- | --- |
| **38-1** | 完了（PR #246） | **macOS `.app` バンドル内 Metal シェーダー探索修正 ＆ `1.0.1` バージョン更新** | `MetalPipeline.swift` で `Bundle.main.resourceURL`（`Contents/Resources/`）優先探索を追加し、macOS `.app` 起動時の `Bundle.module` `fatalError` を解消。`AmatsubameInfo.version` を `1.0.1` へ更新 | — | **Neon** |
| **38-2** | 完了（PR #247） | **Windows ダブルクリック自動 Studio 起動・Vulkan 遅延ロード安全化・SPIR-V バンドル探索堅牢化** | `StudioAutoLaunchPolicy` を新設し、Windows の独立コンソール起動（`GetConsoleProcessList <= 1`）で引数なしでも Studio ウィンドウを自動起動（既存ターミナルからの引数なし実行は従来どおりヘルプ表示・エラー時は `MessageBoxW` で表示）。`VulkanDevice` / `VulkanTelemetry` に `vulkan-1.dll` 存在確認を追加し、未導入環境でも CPU バックエンドへ安全フォールバック。`VulkanShaderBundleLocator` で実行ファイル実体隣接の SPIR-V を優先探索 | — | **Neon** |
| **38-3** | 完了（PR #248） | **Windows Inno Setup GUI インストーラー・`.exe` アイコン埋め込み・`/DELAYLOAD:vulkan-1.dll`** | `Packaging/windows/amatsubame.iss.template` と `Scripts/build-windows-installer.ps1` を追加し、管理者権限不要（`%LOCALAPPDATA%\amatsubame\bin`）でスタートメニュー（アプリ一覧）・Windows「インストールされているアプリ」・ユーザー `PATH`・完了時 Studio 起動を自動登録する `amatsubame-vX.Y.Z-windows-x86_64-setup.exe` を生成・公開。`amatsubame.rc` による `.exe` アイコン埋め込みと `/DELAYLOAD:vulkan-1.dll` を `release.yml` へ統合 | `Packaging/README.md`<br>`docs/release.md` | **標準 / Neon** |
| **38-4** | 完了（PR #249・#250） | **Ubuntu `.deb` 独立ウィンドウ起動化・`postinst`/`postrm`・Ubuntu 24.04 / 26.04 matrix 分岐** | `Packaging/deb/amatsubame.desktop` を `Exec=/usr/bin/amatsubame app` へ変更してウィンドウ閉鎖時のサーバー終了を保証し、`Scripts/build-deb.sh` に `DEBIAN/postinst`・`postrm` および `--distro` を追加。`release.yml` の `build-linux` を `ubuntu-24.04`（Swift 6.4.3 / glibc 2.39）と `ubuntu-26.04`（Swift 6.4.4 / glibc 2.43）の matrix へ分岐し、各 LTS 向け `.deb` と両 LTS 互換 `.tar.gz`（`publish` での 26.04 実機スモークテスト付き）を公開 | `docs/release.md`<br>`site/index.html` | **標準 / Neon** |
| **38-5** | 完了（PR #251・#252） | **Windows CLI `amatsubame uninstall` 連携・公式サイト / README / リリースルール最終整備** | Windows インストーラー単独導入環境で `amatsubame uninstall` から `unins000.exe` を起動できるよう対応（`--yes` でサイレント実行）。公式サイト（`site/`）・`README.md` の全 OS 導入・アンインストール手順を `v1.0.1` へ同期し、`AGENTS.md` / `docs/release.md` にリリース時のロードマップ更新ルールを明文化 | `README.md`<br>`docs/release.md`<br>`AGENTS.md` | **標準 / 軽量** |

---

## Phase 39: `v1.0.2` Windows Direct3D12（Mesa Dozen）重複 GPU 除外・LUID 重複排除（完了・`v1.0.2`）

Windows 11 等で Microsoft の「OpenCL、OpenGL、および Vulkan 互換パック」（Mesa Dozen: Vulkan-on-Direct3D12 変換レイヤー）が導入された単一 NVIDIA GPU 環境において、同一 GPU が `GPU 0`（ネイティブ ICD）と `GPU 1`（`Microsoft Direct3D12 (...)`・別 UUID）の 2 台として誤認識され、VRAM 二重確保および Dozen 側での推論異常（`Error: Invalid sampling parameter: topKResult must not be empty.`）が発生していた不具合を解消したパッチリリースです（専用統合ブランチ `chore/release-1.0.2` で進行）。

| 順序 | 状態 | 項目 | 内容・狙い | 関連ドキュメント | 推奨モデル |
| --- | --- | --- | --- | --- | --- |
| **39-1** | 完了（PR #255） | **Windows 互換パック Direct3D12 (Mesa Dozen) 変換レイヤー除外 ＆ `deviceLUID` 重複排除** | `VkPhysicalDeviceDriverProperties`（`VK_DRIVER_ID_MESA_DOZEN = 23` / `Dozen`）と `VkPhysicalDeviceIDProperties.deviceLUID` を取得し、`VulkanPhysicalDeviceTelemetry.selectHardwareDevices`・`VulkanDevice.selectDevice(.automatic)`・`SystemTelemetryCollector.mergeGPUDevices` から Direct3D12 変換レイヤーを除外。同一物理アダプタ（一致 `luid` / 非ゼロ `uuid`）の重複 ICD を優先度順に 1 件へ集約し、Tier 1 単体テストを追加 | — | **Neon** |

---

## Phase 40: `v1.0.3` Ubuntu `.deb` / `.tar.gz` 権限修正 ＆ 公式サイト OGP 対応（完了・`v1.0.3`）

`v1.0.2` 公開後の Ubuntu 実機検証で見つかった `.deb` 内の `/opt/amatsubame/` 権限不具合（`0700` による一般ユーザー実行不可・GNOME アプリ一覧非表示）を解消し、あわせて公式サイトの SNS / X カード共有体験を整備したパッチリリースです（専用統合ブランチ `chore/release-1.0.3` で進行）。

| 順序 | 状態 | 項目 | 内容・狙い | 関連ドキュメント | 推奨モデル |
| --- | --- | --- | --- | --- | --- |
| **40-1** | 完了（PR #257） | **公式サイト OGP / X Card（`summary_large_image`）サムネイル画像 ＆ メタタグ整備** | ライト＆エメラルド基調＋Studio ウィンドウプレビュー構成の `1200×630` PNG（`site/assets/og-image.png`）を追加し、`site/index.html`・`site/privacy.html` へ Open Graph / Twitter Card メタタグを整備 | `site/index.html` | **標準** |
| **40-2** | 完了（PR #258） | **Ubuntu `.deb` / `.tar.gz` の `/opt/amatsubame/` 権限 `0755` 正規化 ＆ 回帰テスト追加** | `Scripts/package-release.sh`（`mktemp -d` 由来の `0700` ルート）と `Scripts/build-deb.sh` の全ディレクトリを `755`・ファイルを `a+rX` へ正規化し、一般ユーザーからの `/usr/bin/amatsubame` 実行および Ubuntu アプリ一覧表示を修正。`Scripts/test-prebuilt-release.sh` に `.tar.gz`・`.deb` 権限回帰テストを追加 | `docs/release.md` | **標準** |

---

## Phase 41: `v1.0.4` Linux アンインストール時のアイコンキャッシュ自動掃除（完了・`v1.0.4`）

`Scripts/install.sh` 導入環境を `--uninstall` してから Ubuntu `.deb` パッケージへ移行した際に、残存したユーザー側の `~/.local/share/icons/hicolor/icon-theme.cache` がシステム側アイコンを隠して GNOME アプリ一覧・Dock が空白アイコンになる不具合を解消したパッチリリースです。

| 順序 | 状態 | 項目 | 内容・狙い | 関連ドキュメント | 推奨モデル |
| --- | --- | --- | --- | --- | --- |
| **41-1** | 完了（PR #260） | **`Scripts/install.sh --uninstall` のユーザー側 `icon-theme.cache` 自動掃除・再構築 ＆ 回帰テスト追加** | `--uninstall` 実行時に `~/.local/share/icons/hicolor/icon-theme.cache` を削除し、他アプリのユーザーアイコンが残る場合のみ `gtk-update-icon-cache -f -t` で再構築するとともに `update-desktop-database` でユーザー側 `.desktop` DB を更新。`Scripts/test-prebuilt-release.sh` に `icon-theme.cache` 削除の回帰テストを追加 | — | **軽量 / 標準** |

---

## Phase 42: `v1.0.5` Linux WebKitGTK / GTK3 終了時 SIGSEGV の解消（完了・`v1.0.5`）

Ubuntu 上で `amatsubame app` のウィンドウを閉じた終了処理中に、`defer { dlclose(...) }` でアンマップされた WebKitGTK / JavaScriptCore 共有ライブラリのコードを残存バックグラウンドスレッドが実行して `SIGSEGV (executing unknown VMA)` でクラッシュする不具合を解消したパッチリリースです。

| 順序 | 状態 | 項目 | 内容・狙い | 関連ドキュメント | 推奨モデル |
| --- | --- | --- | --- | --- | --- |
| **42-1** | 完了（PR #262） | **Linux 共有ライブラリの `RTLD_NODELETE` 永続保持統一（`dlclose` 除去）＆ ユニットテスト追加** | `DesktopWindowLauncher.PersistentDynamicLibraryCache`（`RTLD_NODELETE` 付き・プロセス寿命保持）を追加し、`probeDynamicLibrary`・`runLinuxWebKitGTKWindow`・`SystemTrayHost.runLinuxAppIndicatorTray` から `dlclose()` を除去。`OpenAIServerTests` にキャッシュ昇格・境界値・エラー時非キャッシュ・並行アクセス・実ライブラリ検証テストを追加 | — | **標準** |

---

## Phase 43: `v1.0.6` Ubuntu 署名付き APT リポジトリ自動公開と `.deb` への APT ソース同梱（完了・`v1.0.6`）

Ubuntu 24.04 LTS（`noble`）/ 26.04 LTS（`resolute`）で `.deb` 導入後に通常の `sudo apt update && sudo apt upgrade` で自動更新できるよう、GPG（Ed25519）署名付き APT リポジトリの自動生成・GitHub Pages 合流配信と `.deb` への DEB822 ソース＆キーリング同梱を整備・有効化したパッチリリースです。

| 順序 | 状態 | 項目 | 内容・狙い | 関連ドキュメント | 推奨モデル |
| --- | --- | --- | --- | --- | --- |
| **43-1** | 完了（PR #264） | **署名付き APT リポジトリ生成スクリプト・GitHub Pages 合流配信・`.deb` への APT ソース同梱 ＆ 回帰テスト追加** | `Scripts/build-apt-repo.sh`（`noble`/`resolute` 分離・SHA256 署名・`gpgv` 自己検証・公開鍵一致ガード）を追加、`Scripts/build-deb.sh` へ `/usr/share/keyrings/amatsubame.gpg` と DEB822 `/etc/apt/sources.list.d/amatsubame.sources` 同梱機能を追加、`.github/workflows/pages.yml`・`release.yml` で `apt-repo` 孤立ブランチ経由の自動合流デプロイを構築 | `docs/release.md`<br>`docs/release-signing-and-stores.md` | **標準** |
| **43-2** | 完了（PR #265） | **公式 APT リポジトリ・`.deb` 同梱用の Ed25519 公開鍵（`Packaging/deb/amatsubame-archive-keyring.asc`）を配置** | GitHub Environment `release` の `GPG_PRIVATE_KEY` に対応する公式公開鍵（フィンガープリント `14B09E886A36C3267F72849677D2B91A3FD3A9BA`）を配置し、`.deb` 自動同梱と署名鍵一致検証を有効化 | `docs/release-signing-and-stores.md` | **軽量 / 標準** |

---

## Phase X: 次期・将来開発プラン（未着手バックログ）

完了済み Phase 0〜43（Milestone 1〜32・`v1.0.6`）と明確に分離し、**未着手の候補のみ**を領域別に管理するバックログです。

> **`v0.1.6` 時点の天井到達状況と今後の高速化方針**:
> Phase 35 完了時点で、単一カーネル内部のマイクロ最適化余地はほぼ 0.5% 未満のハードウェア実効天井へ到達しています（Decode 主要 GEMV は GDDR7 448 GB/s の **94〜96%**、Prefill は全量子化 CoopMat `uvec2`/ゼロ `sC`＋全補助カーネル 128-bit `vec4` 化済み）。ここからさらに **+3〜30%+** の速度を引き出すには、単一シェーダー内の命令削減ではなく **「ディスパッチ間バリアバブルの解消」「複数カーネル・中間バッファの跨ぎ融合」「マルチ GPU 層分割の動的校正」「MTP ドラフト語彙圧縮」「Continuous Batching」** といった構造的な改善が有効です。

### X-0. Vulkan / 推論コアの構造的高速化バックログ（Phase 35 プロファイル由来・推奨: Neon）

1. **Prefill バリア粒度の細分化（Batch Barrier Coalescing）＆ 短文 Split-K 閾値再校正（`pp64` / `pp256` で `+5〜15%` 余地）**:
   - **計測根拠**: `1× IQ2 pp64` では `AMATSUBAME_GPU_TIMING` の純カーネル実行時間合計が `~27.8 ms` に対し、`vkWaitForFences`（`waitMs`）が `~36.9 ms` と **約 `9.1 ms`（~25%）のバリア／ディスパッチ間バブル** が残っている。
   - **施策**: 互いに独立した並列射影・前処理（Attention の `indexQ` / `indexK`、MoE の Shared Expert と Router / Routed 準備など）で現在ディスパッチ毎に発行している `VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT` フルバリアをフェーズ単位へ遅延統合し、小規模 WG を全 SM 上で同時オーバーラップ実行させる。あわせて `pp64` で `baseWGs >= 64` を満たす中規模行列の `sk2` 分割閾値（バリア＋`reduce_splitk` コストとの損益分岐）を再校正する。
2. **MoE Prefill 時分割 `sB` 融合 `Gate+Up+SiLU` CoopMat（`pp2048` / `pp4096` で `+2〜5%` 余地）**:
   - **計測根拠**: ハイブリッド分割経路（`useSplitGrouping == true`）の大タイル（`count > smallThresh`）は現在、非融合 Gate CoopMat → Up CoopMat → `silu_mul_tiles_vec4` の 3 ディスパッチに分かれ、`gateOut` + `upOut`（`pp256` で毎層 `8 MiB`）の VRAM 書込・再読込と 2 フルバリアが発生している。
   - **施策**: 単一の `shared uvec2 sB` を前半 Gate MMA・後半 Up MMA で時分割再利用（SMEM 増加 0 B＝SM 占有率維持）し、エピローグのレジスタ上で `silu(accGate) * accUp` を計算して `act` へ 1 回だけ `STG.E.128` 出力する。入力 `sA` のロードを半減しつつ、毎チャンク **-80 ディスパッチ・-80 フルバリア・8 MiB 中間往復** を撤廃する（レジスタ余裕のある `Q4_K`/`Q5_K`/`Q6_K`/`IQ4_XS` から段階適用）。
3. **マルチ GPU 層分割の Prefill / Decode 非対称コスト自動校正（短文 TTFT 最大 `-15%` 余地）**:
   - **計測根拠**: Phase 35 実測にて、空き VRAM の微小変動で `2× UD-Q4_K_M` の層配置が `22/18` から `19/21` へ変化した際、**短文 `pp64` が `57.52 → 47.23 ms`（-17.9%）へ大幅短縮**した一方、長文 `pp2048` は `22/18`（`443.70 ms`）が最速と、ワークロードにより最適分割比が逆転することを確認。
   - **施策**: `lm_head`（`[248320×2048]`）が「Prefill では最終 1 トークンのみ計算（軽量）」「Decode / MTP では毎ステップ全行計算（重量）」である非対称性を `GPUPlacement` のコストモデルへ反映し、短文 TTFT と長文 Prefill・Decode 双方の GPU 待ち時間差（パイプラインバブル）を最小化する分割比（`20/20`〜`21/19` 帯）を自動選択する。
4. **`attn_qkv_split_norm_rope` の 128-bit `vec4` 2 ワープ化 ＆ KV キャッシュ直接書込融合（Attention 10 層で -10 発火・-10 バリア/chunk）**:
   - **計測根拠**: Phase 35-3 で Wave32 単一バリア化（2→1）を完了したが、入出力はまだスカラー `float[]`（`local_size_x = 256`）であり、直後に別ディスパッチの `kv_cache_append_vec4` と一時 `kOut`/`vOut` バッファ往復が走っている。
   - **施策**: `headDim == 256` 向けに `local_size_x = 64`（2 ワープ × `vec4`）化して Q/K/V/Gate 全入出力を `LDG/STG.E.128` 化し、さらに正規化・RoPE 後の K と V を一時バッファを介さず直接 `FP16` / `Q8_0` KV キャッシュへ書き込む融合経路を追加する。
5. **MTP 投機的デコードのドラフト `lm_head` 短縮語彙高速化 / Tree Draft（MTP スループット `+8〜15%` 余地）**:
   - **計測根拠**: ドラフト生成ステップ（$K=3$）では毎回フル語彙 `lm_head`（`248,320 × 2,048`、`Q4_K` で `286 MB` ≒ `0.67 ms` × 3 回 = **`2.0 ms/verify`**、MTP 全体の約 10〜15%）を直列読込している。
   - **施策**: ドラフト層のみ頻出上位サブ語彙（例: Top-32K〜64K 短縮射影または粗密 2 段フィルタ）を用いてドラフト `lm_head` のメモリ帯域を 1/4〜1/8 へ圧縮する。最終出力分布は本体モデルのフル語彙 Verify で 100% 厳密検証されるため、**生成品質・数学的無損失性を一切損なわずに** MTP 検証サイクルを短縮できる。
6. **長文 Lightning Indexer（`4K〜128K`）の CoopMat スコア計算化（超長文 Prefill / Decode で `+3〜8%` 余地）**:
   - `full_attention` 10 層でコンテキスト長 $L$ に比例して増大する `indexer_score_groups_vec4` の複数クエリ行バッチ計算を CoopMat（Tensor Core）化し、4K〜32K+ 長文チャンク Prefill の Indexer オーバーヘッドを圧縮する。
7. **単機ハイブリッドオフロード（12 GB / 16 GB `UD-Q4_K_M`）の次層先読み DMA ＆ `AVX-512 VNNI` 対応**:
   - 前層隠れ状態からの軽量 Router 先行予測（Speculative Expert Prefetch）による Pinned DMA 転送隠蔽と、CPU フォールバック側の `AVX-512 VNNI`（Zen 4/5・対応 Intel CPU）拡張。

### X-0b. macOS / Apple Silicon（Metal 4 / Unified Memory）のさらなる高速化バックログ（Phase 36 実機プロファイル由来・推奨: Neon）

Phase 36（Milestone 31）完了時点で、Apple M5（32 GiB）の `UD-IQ2_M` / `UD-Q4_K_M` は Prefill（`pp64`〜`pp2048`）で `llama.cpp b13729` を **+4〜33% 超過**、Decode（`tg64`）でも **同等〜超過（`99.3–100.7%` / `100.0%`、MTP `draft=3` は `61.69 tok/s` = `184%`）** へ到達しています。ここからさらに Apple Silicon の理論帯域・演算性能を引き出すための次期施策です。

1. **`.concurrent` Compute Encoder（非直列ディスパッチ）＋依存ベース軽量バリア化（Decode `+3〜5%`・`pp64` `+5〜10%` 余地）**:
   - **計測根拠**: v3 実測で `UD-IQ2_M` Decode は純 GPU カーネル合計 `21.47 ms`（`46.58 tok/s` 相当）に対し壁時計 `22.31 ms/tok`、`UD-Q4_K_M` も純 GPU 合計 `28.94–29.29 ms` に対し壁時計 `29.83 ms/tok` と、**約 `0.6–0.8 ms/tok` のシリアルエンコーダ間ギャップ（~700 発火 × ~0.8 µs）** が残っている。
   - **施策**: `MTLDispatchType.concurrent` エンコーダを導入し、データ独立なディスパッチ群（MoE 層の `linear_F32_router_sgate` + `moe_router_topk` と Shared Expert `linear_gate_up_silu`、Attention の `Q`/`K`/`V`・Indexer 射影等）を GPU コア上で同時実行させ、依存境界のみ `memoryBarrier(scope: .buffers)` を発行する。
2. **Metal 4 ネイティブ Command Encoding（`MTL4CommandBuffer` / `MTL4ComputeCommandEncoder` / `MTL4ArgumentTable`, macOS 26+）＆ CPU ホットパス軽量化**:
   - **計測根拠**: 現状は macOS 14+ 互換の Metal 3 エンコーダから Metal 4 シェーダーを起動しており、毎トークン ~700 回のエンコードとロック／辞書ルックアップで CPU 側 `~0.6–0.75 ms/tok` を消費している。
   - **施策**: macOS 26+ 実行時に `MTL4CommandBuffer`・`MTL4CommandAllocator` 再利用・`MTL4ArgumentTable` バインディングへ切り替え、`MetalDevice` の `lookupAllocation`・`pipeline(named:)`・`touchedIDs` のロック回数と一時配列確保を削減する。
3. **長文コンテキスト Decode（`d >= 2048`）の GQA グループ共有 FlashDecoding ＆ `Q8_0` KV 最適化（`tg16 @ d=2048` `+8〜15%` 余地）**:
   - **計測根拠**: `UD-IQ2_M` で `d=64`（`44.83 tok/s`）は `llama.cpp`（`44.51 tok/s`）を上回る一方、`d=2048`（`36.22–37.68 tok/s`）は `llama.cpp`（`40.81 tok/s`）比 89–92% に留まる。
   - **施策**: `gqa_attention_splitk_stage1_f32` を 1 TG = 1 KV head × 8 Q heads 共有型（FlashDecoding）へ拡張して K/V 読込帯域を最大 8× 削減し、`f16` KV 経路の `half4` 内積化および `--kv-precision q8`（`Q8_0` KV）専用 1-SG Split-K 経路を最適化する。
4. **MTP 投機的デコード（`seq = 2..4` 検証バッチ）の Metal 4 `BM=8` / 専用 4 行共有 GEMV 化（`MTP draft=3` `+15〜25%` 余地）**:
   - **計測根拠**: `UD-Q4_K_M` の `MTP draft=3` は `61.69 tok/s`（`16.21 ms/tok`）に到達しているが、`seq = 2..4` の Dense / MoE 射影は非特化マルチ行 GEMV（`linear_q8_0_f32` / `linear_quant_f32`）へ落ちており、重み 1 回読込あたりの 4 トークン再利用効率に改善余地が大きい。
   - **施策**: `seq = 2..4` 専用の 4 行同時共有重み GEMV（`Q8_0`/`Q4_K`/`Q5_K`/`Q6_K`/`IQ*`）と Metal 4 `BM=8` タイル GEMM、さらにドラフト `lm_head` 短縮語彙フィルタ（X-0 #5 と共通）を導入する。
5. **Decode 主要 GEMV（`Q8_0` / `Q6_K` / `Q4_K` / `Q5_K`）の理論帯域天井詰め（実効 `120–129 GB/s → 138+ GB/s`, `+3〜6%` 余地）**:
   - **計測根拠**: Apple M5 理論帯域 ~153 GB/s（`gated_deltanet_step` で 140+ GB/s 実測）に対し、`linear_Q8_0[12352×2048]` / `[248320×2048]` は `121–123 GB/s`、`linear_Q8_0[2048×4096]`・`linear_Q6_K[2048×4096]` は `105–107 GB/s` に留まっている。
   - **施策**: オンザフライ `Q8_1` 入力量子化＋`int8` 内積経路や、行方向プリフェッチアンロール・TG サイズ適応調整を A/B 検証し、全主要量子化 GEMV を 135+ GB/s 圏へ引き上げる。
6. **Metal 3（M1〜M4 / macOS 14〜15）向け `simdgroup_half8x8` FlashAttention Prefill ＆ M1–M4 実機チューニング**:
   - Apple M5+ 専用 `gqa_attention_m4_f16kv_f32` の Metal 3 版（`simdgroup_half8x8` タイル化 GQA FlashAttention）を追加し、M1〜M4 環境でも長文 `pp2048` 以降の Prefill を大幅に高速化する。
7. **Unified Memory 16–32 GiB 環境での超長文（`4K〜128K`）・超大容量モデル向け動的 `MTLResidencySet` 予算制御＆ハイブリッドオフロード連携**:
   - 32 GiB Mac で 21+ GiB GPU 重み＋11.5 GiB Engram＋長文 KV を扱う際、`recommendedMaxWorkingSetSize` 超過による macOS VM 圧縮・スワップを防ぐため、コールド Expert の `MTLResidencySet` 動的除外・オンデマンド再常駐と階層オフロード連携を整備する。
8. **Apple Silicon NEON / Accelerate（`CAmatsubameSIMD` ARM64 経路）**:
   - CPU フォールバック・Engram / PLE 集計・量子化前処理の ARM64 NEON SIMD 最適化により、ホスト側前処理（`ple` 等）と CPU-only 推論を高速化する。

### X-1. 次世代アーキテクチャ・大規模構造拡張（中〜大テーマ・推奨: Neon）

- **Continuous Batching（マルチリクエスト並列スケジューラ / Paged KV）**:
  - 複数同時リクエスト（並列エージェント・同時 API クライアント）を 1 バッチへ束ね、Decode の `Q8_0` / K-Quant / MoE 重み読込を全リクエストで共有して総スループットを `2×〜4×` へ引き上げる（`Qwen4Cache` のスロット別ページ管理＋バッチ対応 GDN/Attention スケジューリングが必要）。
- **Blackwell ネイティブ `MXFP4` / `NVFP4` 実モデル（GGUF）実機チューニング**:
  - Phase 19-4 / 20-4 / 34-3 で整備済みの `MXFP4` / `NVFP4`（Decode 4-Wave 融合＋Prefill `uvec2`/ゼロ `sC` CoopMat16/32）について、公式 FP4 量子化 `Qwen4` モデル公開後に実モデル E2E 数値一致・帯域プロファイル・`VK_EXT_shader_ocp_microscaling_types` 組み込み命令（FP4 Tensor Core 直接乗算）最適化を実施する。
- **NVIDIA 専用 `VK_NV_cooperative_matrix2` / FP8 Tensor Core 実戦導入**:
  - 汎用 `VK_KHR_cooperative_matrix` で既に全項目 `llama.cpp` Vulkan（`NV_coopmat2v`）を大幅超過（Decode `113.4%`・`pp2048` `199.5%`・`pp4096` `214.3%`）しているが、さらに FP8 モデルや超大規模バッチ Prefill で Tensor Core レイアウト変換融合を行う場合の NVIDIA 固有拡張オプションとして検討する（クロスベンダー経路を常に維持）。

### X-2. ベンダー固有 GPU 最適化・研究項目（対象実機検証要 / 優先度低）

- **Intel Arc（Xe2 / XMX）向け Vulkan 最適化（[docs/performance.md](performance.md) §1.3 実機プロファイル由来・Arc 実機検証が必要・推奨: Neon）**:
  - **CoopMat `8×16×16` タイル対応**: 現状の `supportsCooperativeMatrix16x16x16F16F32` は `16×16×16` 固定のため Intel Xe2（XMX ネイティブ `8×16×16`）で CoopMat が 0 回となり、`pp256` GPU 時間の 52%（`300.5 ms`）を `linear_q8_0_dp4a` が占めている。Specialization Constant 等で `M=8` / `M=16` 双方へ対応し、Prefill 行列積（`Q8_0` / `BF16` / MoE K-Quant）を XMX 化する。
  - **Decode `gqa_attention` のレジスタ削減 / SIMD16 最適化**: Intel Arc B580 で Decode GPU 時間 `20.9 ms` の 22%（`4.63 ms / tok`、10 層）を `gqa_attention` が占めており、SIMD32 時の GRF 半減によるスピルを解消することで Decode `31.3 → 36+ tok/s` 圏を狙う。
  - **MTP `draft=2`（`seq=3` 検証バッチ）の微小丸め分岐調査**: Intel Arc B580 実測で非投機 `64/64` と `MTP draft=3` が完全一致する一方、`draft=2` のみ 15 トークン目で分岐（受諾率 `90.2% → 74.0%`）した要因を確認する。
- **AMD RDNA 4 固有の追加高速化（優先度低〜中・Phase 18/20 後の残余項目・推奨: Neon）**:
  - `gated_deltanet_step`（Phase 20-3 / 28-4 / 32-3 で `vec4`・Conv1D 融合済みだが RDNA 4 の 64 CU に対する 32 WG 半数遊休は残存）の並列度拡張、`VK_EXT_cooperative_matrix_maintenance1`（`KHR_coopmat_m1`）・`shaderFloat8CooperativeMatrix` / `shaderBFloat16CooperativeMatrix` 活用、単 GPU ロード（`9.5 s` ≒ `2.3 GB/s`）の並列ステージング／ReBAR 最適化、および `amatsubame bench` の AMD DPM ブースト立ち上がり安定化（短時間ウォームアップ）。
- **保留中（現ハードウェア・WDDM 下では費用対効果が低い）**:
  - **GPU 間 P2P 直接転送（Vulkan External Memory）**: 連続層分割後の Decode で GPU 間を跨ぐデータは 1 トークンあたり 32 KB × 1 回のみ（ホスト Pinned 経由でも 10 µs 未満）のため保留。
  - **Tensor Parallelism（層内分割）**: 1 層あたり AllReduce 2 回（計 80 同期/tok）が PCIe + Windows WDDM で逆効果になりやすいため、大規模バッチ向けとして後回し。

### X-3. 対応プラットフォーム・モデル・配布拡大

1. **他モデルアーキテクチャ対応（例: `deepseek41` / DeepSeek v4.1 Flash、Qwen3 等）**: `AmatsubameModel` にモデルグラフ抽象化を導入し、`ModelManager` で自動切替できるように拡張。
2. **`v1.0.0` 初回ストア審査・公開パッケージマネージャ登録（自動化基盤は Phase 37 で完了済み）**:
   - **Mac App Store / Microsoft Store 初回審査提出**: [docs/release-signing-and-stores.md](release-signing-and-stores.md) に沿って証明書・Partner Center / App Store Connect 初回登録を完了し、2 回目以降を `release.yml` から完全自動提出へ移行。
   - **Homebrew Tap / `winget-pkgs` / Ubuntu APT**: `v1.0.0` リリース生成物をもとに `mitsuharu/homebrew-tap`・`microsoft/winget-pkgs`・APT リポジトリ（PPA）へ公開。

> **継続的な保守メモ**: 残存モデル層への `OwnedTensor` / `ScratchScope` 展開などのリファクタリングは、今後の機能追加・最適化 PR のついでに随時段階適用します。
