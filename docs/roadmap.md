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

## Phase 6: DeepSeek ハーネス対応・Studio アプリ UI・簡単導入（進行中）

> 既存 CLI（`inspect` / `run` / `bench` / `serve`）および他 PC から OpenAI 互換プロトコルで接続できるローカルサーバー機能（`--host 0.0.0.0` 等）はそのまま維持します。

| PR | 状態 | タイトル / 目的 | 主な成果物 | 学習教材 (`docs/learn/`) | 推奨モデル |
| --- | --- | --- | --- | --- | --- |
| **PR #31** | 完了 | **DeepSeek ハーネス（`dsh`）完全互換 & ツール呼び出し対応** | OpenAI `tools` / `tool_choice` / `tool_calls`（ストリーミング・非ストリーミング両対応）、`role: "tool"` / `tool_call_id` 順序整列、`content: null`・配列コンテンツ・`reasoning_content` 履歴再生、Qwen4 `<tool_call>` ストリームパーサ、`amatsubame dsh-config` と `GET /api/harness/dsh-config` | `30-deepseek-harness-and-tool-calling.md` | **Neon** |
| **PR #32** | 完了 | **Studio Web アプリ UI・モデルダウンロード＆動的読み込み・設定管理** | モデル未指定での待機起動（`amatsubame serve` / `amatsubame app --open`）、ローカルモデル一覧・Hugging Face GGUF 検索＆進捗付きダウンロード・動的 Load/Unload/切替、エンジン/サンプリング設定永続化（`~/.amatsubame/config.json`）、LAN OpenAI API & `dsh` YAML ワンクリックコピー（スクリーンショット添付必須） | `31-studio-webui-and-model-manager.md` | **Neon**（UI 細部は標準） |
| **PR #33** | 完了 | **ワンコマンドインストーラー & デスクトップランチャー（Linux / Windows）** | `Scripts/install.sh` / `Scripts/install.ps1`、Linux `.desktop` アプリランチャー（`amatsubame app --open`）、`PATH` 自動設定、README / `docs/setup.md` 更新 | — | 標準/軽量 |
| **PR #34** | 完了 | **マルチハーネス設定・`amatsubame update`・GGUF 互換自動判定** | `dsh` / OpenCode / Continue / Aider / Cline 設定生成（API・CLI・UI）、`amatsubame update`（GitHub 同期再ビルド）、GGUF `general.architecture` 判定バッジ | — | 標準/軽量 |
| **PR #35** | 完了 | **Studio リアルタイムパフォーマンスモニター** | `SystemTelemetryCollector`（`nvidia-smi` + `/proc/stat`・`/proc/meminfo`）、推論中ライブ速度・フェーズ計測、`GET /api/monitor`、3×2 KPI + 2×2 インライン SVG 時系列グラフ・リクエスト履歴 | `32-realtime-performance-monitor.md` | **Neon** |
| **PR #36** | 完了 | **アプリアイコン導入 & ライト／ダークテーマ対応** | `Assets/Icons/`（PNG / Windows `.ico`）、`GET /icon.png` / `/favicon.ico`、Studio ライト／ダークテーマ切替（`localStorage` 永続化・SVG グラフ連動）、Linux/Windows インストーラーアイコン適用 | — | 標準/軽量 |

---

## Phase 7+: 今後の改修プラン・優先度付きアイデア集

次の開発サイクルで効果が高い順に整理した改修候補です。

### 優先度 A（体験・実用インパクト大）
1. **プレフィックス KV / SSM キャッシュ再利用（Prompt Caching）**: OpenCode / `dsh` 等のエージェント運用では毎ターン長いシステムプロンプト＋ツール定義＋会話履歴の先頭が一致するため、共通プレフィックスの KV ページと GatedDeltaNet 再帰状態をスナップショット再利用すれば 2 ターン目以降の TTFT を数分の 1 へ短縮可能。
2. **Windows 実機での Vulkan ビルド・動作確認 & プリビルドバイナリ配布（GitHub Releases）**: GitHub Actions で Linux / Windows リリースバイナリを自動生成し、Swift 未導入環境でも 1 コマンドで導入・`amatsubame update` できるようにする。
3. **OpenAI Responses API（`POST /v1/responses`）対応**: OpenAI Codex CLI 等の次世代ハーネスからも直接接続可能にする。
4. **会話セッション保存 & エクスポート（Studio UI）**: ブラウザ側または `~/.amatsubame/sessions/` への履歴保存・Markdown エクスポート・再生成ボタン。

### 優先度 B（さらなる推論高速化）

#### マルチ GPU 推論の高速化

**実装済み**　[PR #45](https://github.com/mitsuharu/amatsubame/pull/45) で GPU 別の負荷と CPU フォールバックを可視化し、[PR #46](https://github.com/mitsuharu/amatsubame/pull/46) で使用する GPU の選択と [MoE 層の自動分散配置](learn/33-multi-gpu-placement.md) に対応しました。既定では全台を候補とし、1 台の VRAM 予算に収まる場合はその 1 台だけを使います。

**実測した課題**　Windows で RTX 5060 Ti 16 GB を 2 枚使い、副 GPU に MoE 19 層を置くと、CPU フォールバックは解消しましたが、Decode 速度はほぼ変わりませんでした。現状は副 GPU が担当する MoE 層ごとに活性値がホストを往復します。まず、転送と同期待ちが生成時間に占める割合を測ります。

| 構成 | Prefill（tok/s） | Decode（tok/s） | 初回トークンまで（ms） | CPU フォールバック（回） |
|---|---:|---:|---:|---:|
| 1 枚 | 123.54 | 31.98 | 570.3 | 44,561 |
| 2 枚 | 133.45 | 31.42 | 520.5 | 0 |

基準は `fa82872` の `Qwen4-35B-A3B-UD-Q4_K_M`、`hybrid-warmup`、KV は FP32 です。各構成でウォームアップ 1 回を除き、同一入力の反復 3 回と異なる話題の入力 3 回を各 160 トークン生成しました。速度と時間は 6 回の平均、フォールバックは合計です。生成内容には差があるため、数値一致は別途検証します。

| 順序 | 今後の PR 候補 | 検証内容 | 推奨モデル |
|---|---|---|---|
| 1 | GPU ごとの演算・転送・同期待ちを計測 | Prefill と Decode を分け、1 トークン当たりの転送量・往復回数・待ち時間を比較する | **Neon** |
| 2 | 連続する Transformer 層をまとめて配置 | Attention、MoE、KV・SSM 状態を同じ GPU に置き、層のグループ境界だけで活性値を渡せるか検証する | **Neon** |
| 3 | GPU 間のホスト経由転送を削減 | 直接転送が可能な構成を判定し、非対応時のホスト経由経路と転送時間・出力を比較する | **Neon** |
| 4 | 非同期転送と演算を重ねる | 依存関係のない処理を重ね、待ち時間の短縮とバッファ再利用時の正しさを確認する | **Neon** |
| 5 | Tensor Parallelism を試作 | 同一層の行列演算を複数 GPU で分担し、結果の集約コストを含めて層単位の配置と比較する | **Neon** |

各段階で 1 枚構成への性能影響を確認します。Tier 2・3 では Tiny モデルの Prefill と逐次 Decode のロジットを参照値と比較し、Tier 4 では同じ入力順で 1 枚と 2 枚の速度、VRAM、消費電力、CPU フォールバックを再計測します。

#### その他の高速化候補
5. **GPU KV キャッシュの FP16 / Q8_0 圧縮カーネル化**: GPU 上 KV を `f16` / `q8` 圧縮シェーダーで保持し、長コンテキスト時の Attention 帯域と VRAM 消費を 2〜4× 削減。
6. **実モデル MTP（Multi-Token Prediction）の GPU パス完全統合 & 並列検証**: GPU ゼロコピーの MTP ドラフト＋一括検証を `Qwen4ChatEngine` へ統合し、生成速度のさらなる上積み（目標 50〜60+ tok/s）を狙う。
7. **マルチトークン融合 MoE & Cooperative Matrix 量子化 GEMM**: Prefill（`M >= 16`）や MTP 検証で複数トークンを同一エキスパート重み読み出しで共有処理し、Prefill / 検証をさらに高速化。
8. **CPU 側 MoE 実行のマルチトークンバッチ化 & 非同期 2 段階先読みプリフェッチ**: コールドエキスパートの DDR4 帯域効率引き上げと、ルーター予測による先行 DMA 配置。

### 優先度 C（対応モデル・プラットフォーム拡大）
9. **macOS 完全対応（Apple Silicon / Metal）**:
   - **`MetalBackend` 実装**: `ComputeBackend` プロトコル準拠の Metal Compute シェーダー（RMSNorm / RoPE / GatedDeltaNet / Sparse Attention / 量子化 GEMV・GEMM / `simdgroup_matrix`）を実装し、Apple Silicon の Unified Memory（GPU/CPU ゼロコピー共有）を活かした高速推論に対応。
   - **Apple Silicon NEON / Accelerate（`CAmatsubameSIMD` ARM64 経路）**: CPU フォールバックや小規模演算の NEON SIMD 最適化。
   - **ネイティブ配布体験**: macOS `.app` バンドル（添付済みの `amatsubame-macOS-1024.png` / `AppIcon.icns` 適用）、メニューバー常駐または独立ウィンドウ起動、Homebrew Formula / `.dmg` 配布、macOS 向けシステム監視（メモリ・GPU テレメトリ）。
10. **他モデルアーキテクチャ対応（例: `deepseek41` / DeepSeek v4.1 Flash、Qwen3 等）**: `AmatsubameModel` にモデルグラフ抽象化を導入し、`ModelManager` で自動切替できるように拡張。
11. **ネイティブ FP4 経路（RTX 5000 Blackwell 等）**: `Capability` 判定による次世代量子化カーネル自動切替。
12. **マルチモーダル（Vision Encoder） & ネイティブデスクトップウィンドウ化**: 画像入力対応や、軽量 WebView ラッパーによる独立アプリウィンドウ起動。
