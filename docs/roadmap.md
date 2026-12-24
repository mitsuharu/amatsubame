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

| PR | 状態 | タイトル / 目的 | 主な成果物 | 学習教材 (`docs/learn/`) | 推奨モデル |
| --- | --- | --- | --- | --- | --- |
| **PR #56〜#58** | 完了 | **マルチ GPU 連続層分割・GPU 完結 `mul_mat_id`（Step 1〜3）** | GPU 別同期・転送計測、連続層分割と KV/GDN 所有権、全 7 形式の GPU 完結間接 MoE（Decode `26.36 -> 44.30 tok/s`、同期 `84 -> 7 waits`） | `34-gpu-profile.md`, `35-gpu-stages.md`, `36-indirect-moe.md` | **Neon** |
| **PR #59〜#61** | 完了 | **GPU `expandStreams`/PLE・5 形式 `dp4a`・GDN128 レジスタ化・カーネル融合・`VK_KHR_push_descriptor`** | Decode 同期 `7 -> 2 waits`、5 形式 `dp4a` + 融合 Gate/Up/SiLU、GDN128 4-warp×32-col レジスタ化、融合 4 カーネル＋`kickPendingWork()`（2× RTX 5060 Ti で Prefill `220.4 tok/s` / Decode `59.2 tok/s`・定常 `63.5 tok/s`） | `37-dp4a-and-fused-moe.md`, `38-vulkan-overhead-and-kernel-fusion.md` | **Neon** |
| **PR #63〜#77** | 完了 | **Vulkan 徹底高速化シリーズ（CoopMat・Decode 融合・動的 22/18・256 チャンク・超長文 GPU Sparse Attention）** | 4 行 / 32×64×32 CoopMat MoE、`Q8_1` 直接出力 MoE、HC/RMSNorm 融合、Split-K FlashDecoding、動的マルチ GPU 層均衡配置（`22/18`）、256 チャンクパイプライン並列、4 パス IEEE-754 Radix Top-K GPU 完結長文 Sparse Attention（2× RTX 5060 Ti で Prefill `1,173 tok/s @ 2K` / `1,049 tok/s @ 4K`・Decode `66.8 tok/s`・MTP `87.9 tok/s`・超長文 Decode `67.8 tok/s` [8.55×]） | `39`〜`51`（[docs/performance.md](performance.md)） | **Neon** |
| **PR #78〜#79** | 完了 | **Prompt Caching（KV / SSM / PLE プレフィックス再利用）& `v0.1.2` リリース** | 単一 VRAM ライブキャッシュ + ホスト RAM 境界チェックポイント（pinned `systemBoundary` / `preGenerationBoundary` / 512 間隔）、`usage.prompt_tokens_details.cached_tokens`、2,200+ tok TTFT `3,344 ms → 296–313 ms`（9.7〜11.3×）、`v0.1.2` リリース | `52-prompt-prefix-caching.md` | **Neon** |

---

## Phase 8+: アプリ体験・UI・配布改善・マルチモーダル（次期開発プラン）

次の開発サイクルで効果が高い順に整理した改修候補です。

### 優先度 A（体験・安定性・運用基盤）

#### PR #39〜#49 フォローアップ小修正（次期 PR 候補・標準/軽量モデル可）
Windows 実機検証および PR #39〜#49 のコードレビューで洗い出した小さな修正項目です。

| 項目 | 状態 | 対象ファイル | 内容 |
|---|---|---|---|
| **Windows 再起動時のブラウザ重複起動防止 & OS 別文言** | 完了 | `Scripts/windows-self-update.ps1`, `Scripts/windows-replace.ps1`, `Sources/AmatsubameServer/WebUI.swift` | `amatsubame app` で起動中のプロセスを自己更新で再起動する際、`--no-open` を付けて新規タブが毎回増えるのを防止。更新確認ダイアログを Windows 自動再起動／Linux・macOS 手動再起動の両方を明示した文言へ改善 |
| **`--skip-build` 時の `amatsubame.commit` 保護** | 完了 | `Scripts/install.sh`, `Scripts/install.ps1` | `--skip-build` / `-SkipBuild` 指定時も `.git` があれば `HEAD` を記録し、40 桁コミットを取得できない場合は既存の `amatsubame.commit` を空上書きしないよう保護 |
| **マルチ GPU の CLI 指定（`--gpus`）** | 完了 | `Sources/amatsubame/AmatsubameCLI.swift`, `Sources/AmatsubameServer/GPUPlacement.swift` | `run` / `bench` / `serve` / `app` で `--gpus all\|<uuid1,uuid2>` を指定可能にし、CLI からマルチ GPU 検証を再現できるように対応（なお実空き VRAM の `vramUsedBytes` 差し引きは PR #46 時点で実装済み） |
| **非 NVIDIA GPU 向けの列挙拡張（将来）** | 未着手 | `Sources/AmatsubameServer/GPUPlacement.swift`, `Sources/AmatsubameVulkan/VulkanDevice.swift` | `nvidia-smi` に依存しないよう、Vulkan の物理デバイス列挙から直接 UUID / VRAM 容量を取得するフォールバック経路を用意する |

#### アップデートチャネル設計（`stable` リリース版 / `nightly` `main` 追従）
- **実装済み（ソースビルド方式）**: `~/.amatsubame/config.json`（`update_channel`）および `install.json` へのチャネル永続化、Studio「設定」タブでの `Stable` / `Nightly` 切替 UI、`amatsubame update --channel stable|nightly [--ref vX.Y.Z]`、`Scripts/install.sh` / `Scripts/install.ps1` / `Scripts/windows-self-update.ps1` のチャネル対応（`stable` = 安定版 SemVer タグの detached HEAD チェックアウト、`nightly` = `origin/main` 追従、Windows ロールバック共通利用）。
- **今後の拡張（中期）**: GitHub Actions で生成する Linux / Windows プリビルドバイナリ（`.tar.gz` / `.zip` + SHA-256）を `stable` チャネルで直接差し替えられるようにし、Swift 未導入環境でも更新可能にする。

#### その他の優先度 A 項目（次期 Phase 8: アプリ体験・UI・配布改善・マルチモーダル）
1. **プレフィックス KV / SSM キャッシュ再利用（Prompt Caching）** — **完了（PR #78）**: `Qwen4PromptCache`（単一 VRAM ライブキャッシュ + `systemBoundary` pinned / `preGenerationBoundary` / 512 トークン間隔のホスト RAM チェックポイント復元）、`Qwen4ChatEngine` の 256 チャンク Prefill / Greedy 4B argmax 化、OpenAI `usage.prompt_tokens_details.cached_tokens` および `/api/metrics` `prompt_cache` 連携を実装。2× RTX 5060 Ti 実機（2,200+ tok `f16` KV）で TTFT を **`3,344 ms → 296–313 ms`（9.7〜11.3× 高速化、コールド出力と 100% 一致）** へ短縮（[52-prompt-prefix-caching.md](learn/52-prompt-prefix-caching.md)）。
2. **会話セッション保存 & エクスポート / 推論プリセット / モニターレポート出力（Studio UI）** — **完了（PR #80〜#81）**: `~/.amatsubame/sessions/` への会話履歴永続化（`ChatSessionStore` + `/api/sessions` CRUD & `/export`）、送信ショートカット切替（`Ctrl+Enter` / `Shift+Enter` / `Enter`）、公式推奨パラメータ既定値とプリセット保存/切替/リセット、モニター診断レポート出力（`/api/monitor/report` Markdown/JSON、ホームパス自動マスク・異常自動診断）および X 共有向け 16:9 PNG カード書き出しを実装。
3. **Studio「モデル管理・DL」タブの探索フォルダ設定導線改善 + `amatsubame uninstall` 整備** — **完了（PR #82）**: 「モデル管理・DL」タブ上での探索フォルダチップ一覧・ワンクリック追加/削除・詳細設定ジャンプ・ダウンロード保存先インライン編集、および `amatsubame uninstall` コマンドと `README.md` アンインストール手順を整備。
4. **Windows / Linux プリビルドバイナリ配布（GitHub Releases・`v*` タグ限定）** — **完了（PR #84）**: `vX.Y.Z` タグ push 時および手動 dispatch 時のみ `.github/workflows/release.yml` で Linux (`x86_64`・Swift ランタイム同梱 `$ORIGIN/amatsubame.lib`) / Windows (`x86_64`・Vulkan 有効・Swift ランタイム DLL 同梱) アーカイブと `SHA256SUMS.txt` を生成・公開。`Scripts/install.sh --prebuilt` / `Scripts/install.ps1 -Prebuilt` で Swift 不要導入と SHA-256 検証・`AMATSUBAME_RELEASE_BASE_URL` 配布 URL 抽象化・CI 往復テストを整備。
5. **OpenAI Responses API（`POST /v1/responses`）対応** — **完了（PR #85）**: `POST /v1/responses`（非ストリーミング / 名前付き SSE ストリーミング・`reasoning` / `message` / `function_call` 出力・`function_call_output` 履歴再生・`previous_response_id` 連鎖・`usage.input_tokens_details.cached_tokens`）、`GET` / `DELETE /v1/responses/{id}`（有界 `ResponsesStore`）、および OpenAI Codex CLI（`wire_api = "responses"`）向け `harness-config codex` を実装（[53-openai-responses-api.md](learn/53-openai-responses-api.md)）。
6. **ネイティブデスクトップウィンドウ化（軽量 WebView ラッパー）** — **完了（PR #87）**: `amatsubame app` でブラウザタブではなく独立したデスクトップアプリウィンドウを起動（macOS: AppKit + `WKWebView`、Linux: `dlopen` 経由の `WebKitGTK` / Chromium `--app=`、Windows: Microsoft Edge / Chrome `--app=` 独立ウィンドウ＋PWA `/manifest.json`、未検出時は既定ブラウザへ安全フォールバック）。`--browser` / `--no-open` / `--window-width` / `--window-height` / `--keep-alive` オプション対応（[54-native-desktop-webview-wrapper.md](learn/54-native-desktop-webview-wrapper.md)）。
7. **マルチモーダル（Qwen4 Vision Encoder + 画像入力 UI）** — **完了（PR #88〜#89）**: 実物 `mmproj-F16.gguf`（334 テンソル / 27 層 ViT / 2D Vision RoPE / 2×2 空間マージャ）を検証し、外部依存ゼロの純 Swift 画像デコーダ（PNG / JPEG / BMP / PPM）・`Qwen4VisionEncoder`（[55-qwen4-vision-encoder.md](learn/55-qwen4-vision-encoder.md)）、`Qwen4Model` 埋め込み差し替え注入、OpenAI `image_url` / Responses API `input_image`、CLI `--image` / `--mmproj`、Studio チャットのドラッグ＆ドロップ・貼り付け・サムネイル添付 UI を実装。

#### Studio アプリ体験・UI 改善候補（Phase 8.5・完了／中長期アイデアを除く）

ライブ検証（PR #89）で見つかった細かな UI 改善点と、他ローカル LLM アプリ（LM Studio / Open WebUI / Cherry Studio 等）にある便利機能候補を優先度別に整理し、UI ポリッシュ・便利機能（高・中）をすべて完了しました（PR #90〜#94）。中長期アイデアは今後の検討候補として残します。

| 区分 | 項目 | 内容・狙い | 推奨モデル |
|---|---|---|---|
| **UI ポリッシュ** | **ツールバー「保存済み」バッジ折り返し修正** — **完了** | 長いセッションタイトル時に `#chatSavedBadge` が縦 2 行へ折り返される崩れを `white-space: nowrap; flex-shrink: 0;` で解消 | 標準/軽量 |
| **UI ポリッシュ** | **添付画像のセッション永続化 & 拡大プレビュー** — **完了** | リロード・別セッション切替後もユーザー吹き出しの添付画像を復元し、クリックで原寸ライトボックス表示に対応 | 標準/軽量 |
| **UI ポリッシュ** | **Vision 解析中フェーズ表示** — **完了** | 画像送信直後の ViT エンコード＋Prefill 待ちの間に「画像を解析中 (Vision)… → 思考中…」の進捗インジケータを表示 | 標準/軽量 |
| **UI ポリッシュ** | **狭幅ウィンドウ時のサイドバー開閉トグル** — **完了** | 画面幅 `860px` 以下（左右分割画面等）でも会話一覧・推論パラメータを開閉できるようにする | 標準/軽量 |
| **UI ポリッシュ** | **モデル管理タブの `Vision (mmproj)` バッジ & 手動指定** — **完了** | 近傍 `mmproj-*.gguf` を検出したモデルに `Vision 対応` タグを表示し、読み込み時に任意の `mmproj` パスも指定可能にする | 標準/軽量 |
| **UI ポリッシュ** | **モデル読み込み時の層単位プログレス表示** — **完了** | 2× GPU 22 GiB 読み込み中に進捗率・層読み込み状況をリアルタイム表示する | 標準/軽量 |
| **便利機能（高）** | **Markdown リッチ描画 & コードブロック個別コピー** — **完了** | 外部 CDN 不要の軽量純 JS パーサで見出し・表・リスト・コードブロック（言語名＋ワンクリックコピー）をオフライン描画 | 標準/軽量 |
| **便利機能（高）** | **コンテキスト使用率バー（Context / Prompt Cache メーター）** — **完了** | 入力欄付近に現在トークン数・上限割合・Prompt Cache 再利用率を表示し、スパース境界（2,048 tok）や上限到達を可視化 | 標準/軽量 |
| **便利機能（高）** | **途中メッセージの編集＆再送信・個別削除** — **完了** | 過去ターンのユーザー発言を編集して途中から再生成、不要なターンを個別削除できるようにする | 標準/軽量 |
| **便利機能（高）** | **テキスト・コードファイルのドラッグ＆ドロップ添付** — **完了** | 画像に加え `.md` / `.txt` / `.swift` / `.py` / `.json` / `.csv` / ログファイル等をドロップしてそのまま質問・レビュー依頼 | 標準/軽量 |
| **便利機能（高）** | **会話セッションの検索・ピン留め** — **完了** | サイドバー上部で会話履歴をインクリメンタル検索し、よく使う会話を上部に固定表示 | 標準/軽量 |
| **便利機能（高）** | **システムプロンプトテンプレート & 思考秒数表示** — **完了** | 「コードレビュー」「翻訳」「簡潔回答」等のテンプレート切替と、`<think>` 折りたたみ見出しへの思考所要時間表示 | 標準/軽量 |
| **便利機能（中）** | **API リクエスト・インスペクタ（Developer Logs）** — **完了** | Codex CLI / `dsh` / OpenCode 等からの `/v1/chat/completions`・`/v1/responses` 生ログ・`tool_calls`・Cache 率を Studio 上で可視化 | 標準/軽量 |
| **便利機能（中）** | **モデルごとの推奨設定自動記憶** — **完了** | モデルごとに前回使った `kv_precision` / GPU 構成 / `mmproj` / サンプリングプリセットを記憶して自動復元 | 標準/軽量 |
| **便利機能（中）** | **画像リサイズ解像度モード切替 & 送信前トークン概算** — **完了** | 画像添付時に `軽量 (512px)` / `標準 (1024px)` / `高精細 (1536px・文字読取)` を切替可能にし、コンポーザー上で送信前トークン概算をリアルタイム表示 | 標準/軽量 |
| **中長期アイデア** | **システムトレイ常駐＋クイック呼び出し** | ウィンドウを閉じても裏で API サーバーを維持し、トレイアイコンから再表示・アンロード・終了を操作 | **Neon** |
| **中長期アイデア** | **軽量ローカル RAG（ローカルフォルダ参照）** | 指定フォルダの Markdown / ドキュメントをローカル全文検索し、引用付きで回答 | **Neon** |

### 優先度 B（さらなる推論高速化）

#### マルチ GPU 推論の高速化

**実装済み**　[PR #45](https://github.com/mitsuharu/amatsubame/pull/45) で GPU 別の負荷と CPU フォールバックを可視化し、[PR #46](https://github.com/mitsuharu/amatsubame/pull/46) で使用する GPU の選択と [MoE 層の自動分散配置](learn/33-multi-gpu-placement.md) に対応しました。既定では全台を候補とし、1 台の VRAM 予算に収まる場合はその 1 台だけを使います。

**実測した課題と原因分析**　Windows で RTX 5060 Ti 16 GB（GDDR7 448 GB/s）を 2 枚使い、副 GPU に MoE 19 層を置くと、CPU フォールバック 44,561 回は完全に解消した一方、Decode 速度は横ばい（`31.98 -> 31.42 tok/s`）となり `llama.cpp` に届いていません。

| 構成 | Prefill（tok/s） | Decode（tok/s） | 初回トークンまで（ms） | CPU フォールバック（回） |
|---|---:|---:|---:|---:|
| 1 枚 | 123.54 | 31.98 | 570.3 | 44,561 |
| 2 枚 | 133.45 | 31.42 | 520.5 | 0 |

基準は `fa82872` の `Qwen4-35B-A3B-UD-Q4_K_M`、`hybrid-warmup`、KV は FP32 です。各構成でウォームアップ 1 回を除き、同一入力の反復 3 回と異なる話題の入力 3 回を各 160 トークン生成しました。速度と時間は 6 回の平均、フォールバックは合計です。

### Windows 実機比較

RTX 5060 Ti 16 GB × 2、Qwen4-35B-A3B-UD-Q4_K_M、FP32 KV。Unsloth Desktop 同梱の llama.cpp は b13171 (368fbb730)、CUDA、layer 分割、fit-target 1024 MiB。デスクトップ UI の通信・描画時間は含めない。

| 実装 | 枚数 | Prefill tok/s | Decode tok/s | Prefill ms | VRAM MiB | 電力 W | GPU 使用率 % |
|---|---:|---:|---:|---:|---:|---:|---:|
| amatsubame Vulkan | 1 | 170.67 | 33.60 | 375 | 14495 | 91.83 | 93 |
| amatsubame Vulkan | 2 | 164.10 | 44.30 | 390 | 10907 / 11837 | 59.53 / 63.49 | 76 / 86 |
| Unsloth llama-server | 1 | 211.30 | 58.89 | 303.11 | — | — | — |
| Unsloth llama-server | 2 | 602.93 | 94.42 | 106.15 | — | — | — |
| Unsloth llama-bench | 1 | 182.88 | 53.84 | 353.46 | 14222 | 80.28 | 98 |
| Unsloth llama-bench | 2 | 1215.88 | 94.39 | 52.85 | 10890 / 11304 | 69.57 / 82.18 | 100 / 100 |

- amatsubame bench は DMA、プロファイルと logits 保存あり、ウォームアップ1回後の単回。64入力＋64生成。1枚と2枚で先頭 logits 最大絶対差0、全生成 ID 一致。2枚の Decode は約1.32倍。別の2枚の単回では36.99 tok/s と振れがある。
- llama-server は同じ64入力 ID（1 + 17i）、greedy、キャッシュ再利用なし、64生成。初回を除く2回平均。先頭 ID は両実装とも82、2番目から amatsubame は11、llama.cpp は13。生成列が異なるため同一演算量の比較ではない。
- llama-bench は pp64 と tg64 を別々に3回測った平均。Prefill ms は入力処理時間で、ユーザーが観測する初回応答時間とは異なる。VRAM・電力・使用率は nvidia-smi で100 msごとにロードを含めて取得した GPU 別のピーク。各ピークは同時とは限らない。

### 旧方式での分析

- **Decode が伸びない主因（Windows WDDM での GPU-CPU 同期バブル爆増）**:
  - 現状は 1 枚構成でも全 40 層で毎層 `moeRouterTopK` の結果を CPU へダウンロード同期するため **41 回/tok** の `vkQueueSubmit` + `vkWaitForFences` が発生しています。
  - さらに 2 枚構成では副 GPU に置いた MoE 19 層ごとに「主 GPU ダウンロード → 副 GPU アップロード → 副 GPU `moeRouterTopK` 同期 → 副 GPU ダウンロード → 主 GPU アップロード」が加わり、**約 78 回/tok** まで同期回数が増加します。
  - Windows WDDM は 1 回のキュー提出・フェンス待機に約 150〜250 µs 要するため、追加された約 37 回の同期だけで **約 9〜10 ms/tok**（Decode 全体の約 3 割）を消費し、CPU フォールバック解消による短縮分をほぼ相殺しています。
- **1 枚 vs 2 枚の生成内容差の仮説**: Tiny モデルでは 2 GPU 間の数値一致（`VulkanQwen4ParityTests`）が通っているため、1 枚時の CPU フォールバック 44,561 回（CPU AVX2 `Q8_K` 入力量子化ドット積）と 2 枚時の全層 GPU Vulkan 実行の丸め誤差差が 160 トークン自己回帰中に僅差トークンで分岐している可能性が高いです（Step 1 で 1 ステップ目の logits 誤差を検証して切り分けます）。

**PR #56〜#61 の達成実績（2× RTX 5060 Ti 16 GB / `Qwen4-35B-A3B-UD-Q4_K_M` / 64 入力 + 64 生成）**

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
| **PR #77（現在 `main`）** | `seq=2048`: 1,033.7 / **`seq=4096`: 1,048.88 tok/s** (avg **`1,042.03`**) | **`2048/16 f16`: 67.80 tok/s** (**8.55×**) / **`4096/32 f16`: 50.73 tok/s** | 超長文でも `<= 2051` 選択トークンへ定数化・SMEM `<= 5.1 KiB`（全 GPU・Lavapipe 互換） | **2 waits (1 + 1)・長文でも同期増ゼロ** | `DeviceSparseAttentionBackend`＋GPU 完結 Lightning Indexer（増分プーリング＋並列スコア＋4 パス IEEE-754 Radix Top-K＋Bitonic Sort）＋スパース Split-K FlashDecoding（`docs/learn/51`） |

**Vulkan 高速化ロードマップ完了状況（PR #77 時点）**

> PR #70〜#77 の一連の最適化により、2× RTX 5060 Ti 環境で **短文 Decode（`66.8 tok/s`）・MTP 投機的デコード（`87.9 tok/s`）・長文 Prefill（`seq=2048`: `1,173 tok/s` / `seq=4096`: `1,049 tok/s`）・超長文スパース Decode（`2048+`: `67.8 tok/s` / `4096+`: `50.7 tok/s`）・動的マルチ GPU 均衡配置（`22/18`, VRAM 差 `0.09 GiB`）** の主要ボトルネックをすべて解消しました。今後は単 GPU 12 GB 環境の最適化および優先度 C（Apple Silicon `MetalBackend`・他モデル対応・ネイティブ FP4・マルチモーダル）へ移行します。

#### Phase 9: 2× RTX 5060 Ti Vulkan 高速化（完了・PR #95〜#100）

2026-12-23〜24 に実施した Phase 9（全 6 項目）により、**1× RTX 5060 Ti 16 GB Vulkan での全面勝利（`pp64` 5.08×・`pp256` 2.71×・`tg64` 1.11–1.16×）** に加え、**2× RTX 5060 Ti フルブースト条件統一比較でも Decode は `llama.cpp` Vulkan (`b13559`) と実質完全同等〜一部上回り（`tg64 @ d=64`: `83.78` vs `84.65 ± 1.05 tok/s` [99.0%]、`d=2048`: `65.9–71.8` vs `65.25 ± 23.04 tok/s`、`d=4096`: `77.94` vs `80.40 ± 2.90 tok/s` [96.9%]）、`pp4096` は `1,775.0 tok/s`（85.7%）、モデルロードは `4.15 s`（13.2× 短縮）** を達成しました（[docs/performance.md](performance.md)）。

| 順序 | 最適化・検証項目 | 状態 | 背景・狙い（実測根拠） | 推奨モデル |
|---|---|---|---|---|
| **1** | **モデルロードの大口径 Pinned Staging リング＋マルチ GPU 並列転送化** | **完了（PR #95）** | Win32 `MapViewOfFile`（32 GiB 全量ヒープコピー解消）＋64 MiB 永続ダブルバッファリング転送＋マルチ GPU 並列層ロードにより、2× GPU 全常駐（21.71 GiB）ロードを **`54.72 s → 4.15–4.22 s`（最大 13.2× 高速化）**・ヒープ RAM **-32 GiB** へ短縮（[56-win32-mmap-and-parallel-vram-upload.md](learn/56-win32-mmap-and-parallel-vram-upload.md)） | **Neon** |
| **2** | **長文 Prefill チャンク 256/512 検証 & 非 MoE Prefill 高速化** | **完了（PR #96）** | 3 KiB SMEM `moe_group_tiles_32`・FP32 / Q8_0 32×32 CoopMat・1-Warp `rmsnorm_warp`・vec4 `rmsnorm`/`hc_stream_inject_rmsnorm`/`elementwise` を実装。256 vs 512 実測（L2 32 MiB＋2 段パイプライン効率で 256 が +40% 優位）を反映し、**`pp256` `688 → 832` (+20.9%)・`pp2048` `1,047 → 1,301` (+24.3%)・`pp4096` `988 → 1,337 tok/s` (+35.3%)・`tg64` `60.4 → 70.6 tok/s`** を達成（[57-vulkan-prefill-coopmat32-and-vec4-kernels.md](learn/57-vulkan-prefill-coopmat32-and-vec4-kernels.md)） | **Neon** |
| **3** | **GQA 8-Head 共有 SMEM Prefill Attention（Dense / Sparse）＋真の `vec4` SSBO 化 ＆ CoopMat2 実測検証** | **完了（PR #97）** | Blackwell 実測で `VK_NV_cooperative_matrix2`（スカラー `decodeFunc` 5〜6× 遅・`gl_ScopeWorkgroup` SMEM 1.4〜3.4× 遅）および `BN=128`（占有率低下 +19〜54%）が不採用と判明した一方、`pp4096` の `597.6 ms` を占めていた Dense/Sparse Attention を `TILE_KV=16`・`uvec4` ゼロスピル GQA-8 共有 SMEM へ刷新し **2.6× 高速化（`597.6 → ~230 ms`）**。`pp4096` **`1,409.6 → 1,521.1–1,533.1 tok/s`（+8.8%）**・`pp64` **`487.7 → 507.2–550.3 tok/s`** を達成（[58-gqa8-shared-smem-attention-and-vec4-ssbo.md](learn/58-gqa8-shared-smem-attention-and-vec4-ssbo.md)） | **Neon** |
| **4** | **4K+ 長文スパース Decode（Lightning Indexer / Top-K・GQA-8 Split-K・永続スクラッチ）＆ マルチ GPU 非同期チャンク Prefill・3 層プール最適化** | **完了（PR #98）** | `indexer_score_groups_vec4`（128-bit 1-warp/group）・Subgroup `indexer_select_groups`（45→15 バリア）・GQA-8 共有 SMEM Split-K（Dense/Sparse）・永続スクラッチ・マルチ GPU 非同期チャンク Prefill ハンドオフ・3 層プール（`.state` 除外＋Tiny/Medium/Large 分離）＆`COMPUTE->TRANSFER` バリア修正により、**`pp256` `1,011 → 1,207` (+19.3%)・`pp2048` `1,330 → 1,708` (+28.4%)・`pp4096` `1,521 → 1,766.5 tok/s` (+16.1%)・`tg32 @ d4096` `59.9 → 76.45 tok/s` (+27.2%)** を達成（[59-vulkan-sparse-decode-gqa8-splitk-and-async-prefill.md](learn/59-vulkan-sparse-decode-gqa8-splitk-and-async-prefill.md)） | **Neon** |
| **5** | **Decode MoE 4 ウェーブ完全融合（Shared Gate+Up+SiLU & Routed Down+SharedSigmoid+Reduce）** | **完了（PR #99）** | `linear_q8_0_gate_up_silu_vec4`（Shared Expert 40 層 `~0.55 → 0.18 ms`, 3.1×・Wave 2 `sharedDownProj` 並列化）＋`linear_<fmt>_moe_down_reduce_dp4a`（全 4 形式・2 列同時先発行・`sigmoidScaleRows`+`moe_reduce_weighted_id`+64 KiB 往復撤廃・-160 ディスパッチ・-40 バリア/tok）により、**`tg64` `82.2 → 83.78 tok/s` (`11.94 ms/tok`, 12 ms 切り)・`d4096` `76.4 → 77.94 tok/s` (`12.83 ms/tok`)・`pp4096` `1,775.0 tok/s`** を達成（[60-vulkan-decode-moe-down-reduce-and-shared-gate-up-fusion.md](learn/60-vulkan-decode-moe-down-reduce-and-shared-gate-up-fusion.md)） | **Neon** |
| **6** | **GPU クロック条件統一ベンチマーク（両 GPU フルブーストでの `amatsubame` Vulkan vs `llama.cpp` Vulkan 比較）** | **完了（PR #100）** | 再起動後の両 GPU フルブースト（`2,835–2,857 MHz`）で `llama.cpp b13559` Vulkan (`NV_coopmat2v`) を同条件再計測し、WDDM `1,530 MHz` 制約時との比較を含めて [docs/performance.md](performance.md) へ記録。Decode は **`83.78` vs `84.65 ± 1.05 tok/s`（99.0%）**・`d=2048` **`65.9–71.8` vs `65.25 ± 23.04`**・`d=4096` **`77.94` vs `80.40 ± 2.90`（96.9%）**、`pp4096` は **`1,775.0` vs `2,070.5 ± 369.0`（85.7%）** を確認 | 標準/軽量 |

#### 単 GPU 12 GB VRAM（ハイブリッドオフロード）向け最適化（PR #84 RTX 4070 実測からの課題）

Ubuntu + RTX 4070 12 GB でのクリーン実測（[docs/performance.md](performance.md#12-ubuntu-linux--rtx-4070-12-gb-単機ハイブリッド最新-main-pr-84-時点)）では、`pp64`（`252.56 tok/s`・`llama.cpp` CUDA 比 **1.77×**）と `tg16`（`39.76 tok/s`・互角）で高い性能を確認できた一方、長文 Prefill（`pp256`: `181.2` vs `llama.cpp 461.1 tok/s`、`pp2048`: `177.4` vs `742.3 tok/s`）および `tg64`（`30.7–34.3` vs `39.6–40.0 tok/s`）に明確な伸びしろが見つかりました。

| 順序 | 最適化候補 | 背景・狙い | 推奨モデル |
|---|---|---|---|
| **1** | **単 GPU 層単位ハイブリッド配置（前方 N 層の全エキスパート GPU 常駐 ＋ 後方層オフロード）** | 現状は 12 GB 単 GPU で全 40 層が `offloadedSource != nil`（スラブ LRU 経路）を通るため、PR #64〜#74 の **CoopMat 32×64×32 グループ化 MoE / GPU 完結 `mul_mat_id`（`gate_up_q81_dp4a`）・同期削減が 1 層も発動しない**。空き VRAM に収まる約 10〜14 層を全エキスパート GPU 常駐（`offloadContext = nil`）とし、残り層のみハイブリッドオフロード（または CPU 実行）する混合モードを導入する | **Neon** |
| **2** | **CPU 側 MoE フォールバックのマルチトークン・バッチ GEMM タイル化（`pp256` / `pp2048` 改善）** | 長文 Prefill（`seq=256〜2048`）で CPU フォールバックするコールドエキスパートについて、同一エキスパートへ割り当てられた複数トークンをグルーピングし、AVX2 `Q8_K` 側でもマルチ行バッチ GEMM で重み読込を共有する（`llama.cpp` との長文 Prefill 差を直接縮小） | **Neon** |
| **3** | **`Qwen4MemoryProfile` の単 GPU 8〜16 GB 適用と `f16` KV 余剰 VRAM の動的配分** | PR #75 でマルチ GPU 向けに導入した `Qwen4MemoryProfile` を単 GPU オフロード構成へも適用し、固定予約値ではなく実モデル形状・`f16` KV 節約分に応じて常駐層数とスラブ数を自動最適化する | **Neon** |
| **4** | **mmap ページキャッシュ先行ウォームアップ（`madvise` / 非同期 2 段階先読み）** | 32.76 GiB GGUF の初回実行（`run 1`: `27–28 tok/s`）とページキャッシュ温まり後（`run 2`: `33–36 tok/s`）の速度差を縮めるため、ロード後のバックグラウンド先読みやルーター予測プリフェッチを検討する | 標準/軽量 |

> **引き続き優先度 C / 将来検討とする速度改善アイデア**:
> - **GPU 間 P2P 直接転送（Vulkan External Memory）**: 連続層分割後の Decode で GPU 間を跨ぐデータは 1 トークンあたり 32 KB × 1 回のみ（ホスト Pinned 経由でも 10 µs 未満）であり、Windows GeForce WDDM 上での複雑性に対して効果が小さいため保留。
> - **Tensor Parallelism（層内分割）**: 1 層あたり AllReduce 2 回（計 80 同期/tok）が PCIe + Windows WDDM で逆効果になりやすいため、大規模バッチ向けとして後回し。
> - **Prompt Caching 発展（マルチセッション Radix Tree + ディスク永続化）**: 複数エージェント並列接続時に複数セッションのプレフィックスを同時に保持し、サーバー再起動後もシステムプロンプトキャッシュを即時復元する拡張。
> - **マルチ GPU クロック制御 / サーマル実態に応じた重み再配分**: Windows WDDM 下の副 GPU クロック制約や異種 GPU の実測ステップ時間に応じて、起動後またはベンチ結果から層境界を自動微調整する拡張。

### 優先度 C（対応モデル・プラットフォーム拡大）
9. **macOS 完全対応（Apple Silicon / Metal）**:
   - **`MetalBackend` 実装**: `ComputeBackend` プロトコル準拠の Metal Compute シェーダー（RMSNorm / RoPE / GatedDeltaNet / Sparse Attention / 量子化 GEMV・GEMM / `simdgroup_matrix`）を実装し、Apple Silicon の Unified Memory（GPU/CPU ゼロコピー共有）を活かした高速推論に対応。
   - **Apple Silicon NEON / Accelerate（`CAmatsubameSIMD` ARM64 経路）**: CPU フォールバックや小規模演算の NEON SIMD 最適化。
   - **ネイティブ配布体験**: macOS `.app` バンドル（添付済みの `amatsubame-macOS-1024.png` / `AppIcon.icns` 適用）、メニューバー常駐または独立ウィンドウ起動、Homebrew Formula / `.dmg` 配布、macOS 向けシステム監視（メモリ・GPU テレメトリ）。
10. **他モデルアーキテクチャ対応（例: `deepseek41` / DeepSeek v4.1 Flash、Qwen3 等）**: `AmatsubameModel` にモデルグラフ抽象化を導入し、`ModelManager` で自動切替できるように拡張。
11. **ネイティブ FP4 経路（RTX 5000 Blackwell 等）**: `Capability` 判定による次世代量子化カーネル自動切替。
12. **将来の配布パッケージ・公式ストア展開（中期〜長期・希望含む）**:
    - **Ubuntu `.deb` パッケージ / APT リポジトリ（PPA）配布**: `dpkg` / `apt install amatsubame` でシステム標準のパッケージ管理・依存解決・デスクトップランチャー登録・更新を完結できるようにする（GitHub Releases の `.tar.gz` 配布からの次のステップ）。
    - **Windows 公式ストア / `winget` 配布（将来希望）**: まず `winget` 公式マニフェスト登録（`winget install amatsubame`）を検討し、コード署名・MSIX パッケージング体制が整った段階で **Microsoft Store** 公開も視野に入れる。
    - **macOS 公式ストア / Homebrew Cask 配布（将来希望）**: `MetalBackend` と `.app` バンドル・公証済み `.dmg` が整った段階で Homebrew Cask 配布を行い、将来的に **Mac App Store** 公開（サンドボックス制約下でのモデルフォルダ選択権 `NSOpenPanel` / Security-Scoped Bookmarks 設計を含む）も検討する。
