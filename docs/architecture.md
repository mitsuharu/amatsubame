# amatsubame アーキテクチャ設計（ドラフト）

このドキュメントは、Swift 6.x 製ローカル LLM 推論エンジン `amatsubame` の全体アーキテクチャ、実測確認済みの `Qwen4-35B-A3B` 仕様、`ComputeBackend` / `VulkanBackend`、および 64 GB RAM + 12 GB VRAM 向け階層オフロード設計を定義します。

---

## 1. 設計原則

1. **独自設計・学習教材としての明快さ**: llama.cpp のクローンや C++ ラッパーにはしない。データ構造、数式、メモリ配置、GPU カーネルの意図が Swift コードと `docs/learn/` から追える構造にする。
2. **バックエンド完全抽象化**: モデル推論グラフ（`AmatsubameModel`）は `ComputeBackend` プロトコルのみに依存する。`CPUBackend`（参照実装）と `VulkanBackend`（主軸）を同一のグラフで実行でき、将来の `MetalBackend` も差し替え可能にする。
3. **モデル実仕様への厳密準拠**: `Qwen/Qwen4-35B-A3B` の公式 `config.json` と Safetensors バイナリヘッダから確認したテンソル構造・形状に基づいて設計する。
4. **コンシューマ GPU + 大容量 RAM を活かす階層オフロード**: RTX 4070（12 GB VRAM）＋ 64 GB RAM ＋ NVMe SSD の 3 階層を前提に、Engram（PLE）テーブルと非アクティブ MoE エキスパートを賢く配置する。

---

## 2. `Qwen4-35B-A3B` 実仕様の確認結果

`Qwen/Qwen4-35B-A3B` の `config.json` および `model.safetensors.index.json`（＋各シャードの Safetensors ヘッダ）から直接確認した仕様を以下にまとめます。

### 2.1 モデル全体パラメータ（テキスト推論対象）

| 項目 | 確認値（`text_config`） | 備考 |
| --- | --- | --- |
| `architectures` | `Qwen4MoeForConditionalGeneration` | Vision Encoder (`model.visual.*`) は初期フェーズでスキップ |
| `hidden_size` | `2048` | |
| `num_hidden_layers` | `40` | 3:1 Hybrid（`linear_attention` 30 層 + `full_attention` 10 層） |
| `full_attention_interval` | `4` | 0-indexed で Layer `3, 7, 11, 15, 19, 23, 27, 31, 35, 39` が `full_attention` |
| `vocab_size` | `248320` | `tie_word_embeddings: false`（`embed_tokens` と `lm_head` は別テンソル） |
| `max_position_embeddings` | `1048576` (1M) | `rope_theta = 10,000,000` |
| `rms_norm_eps` | `1e-6` | |
| トークナイザ | `tiktoken.model` + `encoding_qwen4.py` | 互換用に `tokenizer-compat/tokenizer.json` と `chat_template.jinja` も同梱 |

### 2.2 Qwen4 固有の 5 大コンポーネント（実テンソル形状確認済み）

初期想定から新たに確認された重要構造（特に **Hyper-Connections** と **Lightning Indexer**）を含め、全 5 コンポーネントを正確にサポートします。

#### (1) Hyper-Connections（4 ストリーム残差接続）
標準の単一残差ストリーム（`input_layernorm` / `post_attention_layernorm` / 最終 `norm`）ではなく、**4 本の並列残差ストリーム（`hc_count = 4`, 展開幅 `4 × 2048 = 8192`）** を低ランク混合（`hc_lowrank = 256`）でやり取りします。
- 各層の Attention 前後・MLP 前後に `attn_hyper_connection` / `mlp_hyper_connection` を持つ:
  - `hc_norm.weight`: `[8192]`
  - `input_mix_weight_down.weight`: `[256, 8192]`
  - `input_mix_weight_up.weight`: `[8192, 256]`
  - `block_inject_weight.weight`: `[4, 8192]`
- 最終出力は `model.language_model.hyper_connection_mixer.{hc_norm, input_mix_weight_down, input_mix_weight_up}` で集約して `lm_head`（`[248320, 2048]`）へ渡す。

#### (2) GatedDeltaNet 線形アテンション（30 層: `layers.L.linear_attn.*`）
- `linear_num_key_heads = 16`, `linear_key_head_dim = 128`（Q/K 各 `2048`）
- `linear_num_value_heads = 32`, `linear_value_head_dim = 128`（V `4096`）
- `linear_conv_kernel_dim = 4`, `mamba_ssm_dtype = "float32"`（SSM 状態は FP32 保持必須）
- 実テンソル:
  - `in_proj_qkv.weight`: `[8192, 2048]`（Q `2048` + K `2048` + V `4096`）
  - `in_proj_z.weight`: `[4096, 2048]`（出力ゲート）
  - `in_proj_a.weight` / `in_proj_b.weight`: 各 `[32, 2048]`、`A_log` / `dt_bias`: 各 `[32]`
  - `conv1d.weight`: `[8192, 1, 4]`（depthwise causal Conv1D）
  - `norm.weight`: `[128]`、`out_proj.weight`: `[2048, 4096]`
- **メモリ上の利点**: 長文でも状態サイズは固定 `32 × 128 × 128 × 4 bytes = 2.0 MB / 層`（30 層合計わずか **60 MB**）。

#### (3) Qwen Sparse Attention（10 層: `layers.L.self_attn.*`）
- GQA 16:2（`num_attention_heads = 16`, `num_key_value_heads = 2`, `head_dim = 256`）
- **Partial RoPE**: `partial_rotary_factor = 0.25`（先頭 64 次元のみ回転）、Interleaved MRoPE（`mrope_section = [11, 11, 10]`、テキスト単体では 3 軸同位置）
- **Sigmoid 出力ゲート**: `output_gate_type = "sigmoid"` のため `q_proj.weight` は `[8192, 2048]`（`16 × 256 × 2` = Q と Gate の結合）
- **Lightning Indexer（長文スパース選択）**:
  - `indexer_n_heads = 4`, `indexer_kv_heads = 1`, `indexer_head_dim = 128`, `indexer_budget = 2048`, `indexer_compress_ratio = 4`
  - `indexer.index_qk_proj.weight`: `[640, 2048]`（`(4 + 1) × 128`）、`q_layernorm` / `k_layernorm`: `[128]`
  - シーケンス長が `indexer_budget`（2048）以下では通常の Dense Attention と同等になり、長文時は Indexer で上位ブロックを選択して KV 読み込み量を削減する。

#### (4) MoE（全 40 層: `layers.L.mlp.*`）
- 256 routed experts（Top-8 選択、`moe_intermediate_size = 512`）+ 1 shared expert（`shared_expert_intermediate_size = 512`, Sigmoid ゲート付き）
- 公式 Safetensors ではエキスパートが 3D テンソルとしてスタック格納されている:
  - `gate.weight`: `[256, 2048]`
  - `experts.gate_up_proj`: `[256, 1024, 2048]`（Gate + Up 結合）
  - `experts.down_proj`: `[256, 2048, 512]`
  - `shared_expert.{gate_proj, up_proj, down_proj}` + `shared_expert_gate.weight` (`[1, 2048]`)

#### (5) Engram / PLE（Per-Layer Embedding、`layers.1.ple.*` のみ）
- `config.json` では `ple_layer_ids: [2]`（1-based）、実重みでは **Layer 1（0-based）の 1 層だけ** に配置。
- `ngram_size = 3`（2-gram / 3-gram）、`heads_per_ngram = 8`（計 16 ヘッド）、`ngram_vocab_size_base = 10,000,000`、`split_ngram_parts = 128`（`shard_0..127.weight`）。
- 合計約 20.5B パラメータ（BF16 で約 40.96 GB、Q4 相当で約 **11.52 GB**）。
- トークン生成時はハッシュ計算で 16 行だけを O(1) で引き、`ple.{key_proj, value_proj, conv1d, norm_*}` を通して Layer 1 に注入する。**演算量は極小だが容量が巨大** なため、RAM / SSD mmap オフロードの最適対象となる。

#### (6) MTP（Multi-Token Prediction、`mtp.*`）
- 1 層の `full_attention` + MoE ドラフター層を内蔵（`mtp.fc_embedding`, `mtp.fc_hidden`, `mtp.layers.0.*`）。Phase 5 の投機的デコードで実装する。

---

## 3. モデル量子化フォーマット戦略（採用方針: ルート B）

**Phase 1〜3 は公式と同じ Safetensors 形式（Tiny Qwen4 互換モデル・数十 MB）** で全アーキテクチャと PyTorch Golden Parity を完成させ、**Phase 4 の実モデル Q4 では `unsloth/Qwen4-35B-A3B-GGUF`（`UD-Q4_K_XL` / `UD-Q4_K_M`）を読み込める Qwen4 限定 GGUF ローダー** を優先採用します。

フォーマット依存は `WeightStore` プロトコルに完全に閉じ込めるため、推論グラフ本体（`AmatsubameModel`）やオフロード管理は形式の違いを意識しません。将来 Safetensors 4-bit（`MLX-4bit`）や公式 FP8、独自パック形式を追加することも容易です。

```mermaid
flowchart LR
    ST["Safetensors\n(Phase 1-3 Tiny Qwen4 / 公式 BF16・FP8)"] --> WS["WeightStore プロトコル\n(論理テンソル名に正規化)"]
    GGUF["Qwen4 限定 GGUF ローダー\n(unsloth Qwen4-35B-A3B-GGUF: UD-Q4_K_XL / UD-Q4_K_M)"] --> WS
    CACHE["独自パックキャッシュ（任意）\n(.amatsubame / 統一 Q4 ブロック)"] -.-> WS
    WS --> OFFLOAD["OffloadManager\n(VRAM / RAM / mmap 3階層)"]
    OFFLOAD --> ENGINE["AmatsubameModel\n(ComputeBackend 経由)"]
```

### `unsloth/Qwen4-35B-A3B-GGUF` 実ヘッダ検査で判明した仕様と対策

実際の GGUF ヘッダを直接検査した結果、Unsloth Dynamic 3.1 の実ファイルには以下の特徴があることを確認しました（汎用 GGUF ランタイムにはせず、この実測セットだけに絞って実装します）。

- **推奨ターゲット: `UD-Q4_K_XL`**（本体 24.72 GB + Engram 11.52 GB = 36.24 GB）
  - 含まれる量子化型（計 5 種類）: `Q8_0` (412), `Q5_K` (65), `Q4_K` (48), `Q6_K` (25), `IQ4_NL` (1 + Engram 1)
  - 浮動小数点型: `F32` (335), `BF16` (24), `F16` (1)
  - ※`UD-Q4_K_M` は上記に加えて `IQ4_XS` (16) も混在するため、**対応型の少ない `UD-Q4_K_XL` を第 1 ターゲット** とすると実装が簡潔になる。
- **テンソル命名・形状の差異への対策**:
  - GGUF では `blk.0.hc_attn_down_inject.weight [8192, 260]` のように `input_mix_weight_down (256)` と `block_inject_weight (4)` が結合され、MoE の `gate_up_proj` は `ffn_gate_exps` / `ffn_up_exps` に分離されている。
  - Engram は 2 番目ファイル（`per_layer_token_embd.weight [128, 160003584]`, `IQ4_NL`）として単一テンソルにまとめられている。
  - これらは `GGUFWeightStore`（Qwen4 専用マッピング層）で吸収し、`AmatsubameModel` には影響させない。
- **Vulkan カーネル増加への緩和策**:
  - 実行時に 5 種類の GGML 型をすべて Vulkan シェーダーで直接処理することも、ロード／変換時（`amatsubame pack --from-gguf`）に自前の統一 Q4/Q8 形式へ揃えて Vulkan カーネルを 1〜2 種類に保つことも可能。Phase 2（PR #13）で CPU 参照実装と精度を検証したうえで最適な構成を採用する。

---

## 4. ディレクトリ・SwiftPM モジュール構成

```text
amatsubame/
├── AGENTS.md                       # 開発ルール（唯一の正）
├── CLAUDE.md                       # @AGENTS.md
├── README.md                       # 概要・クイックスタート
├── Package.swift                   # Swift 6.x パッケージ定義
├── .github/
│   ├── workflows/ci.yml            # Ubuntu / Windows / macOS ビルド + CPU & Lavapipe テスト
│   └── dependabot.yml              # GitHub Actions 等の月次更新
├── docs/
│   ├── setup.md                    # 必要パッケージ・環境構築ガイド
│   ├── architecture.md             # 本書（アーキテクチャ設計・利用言語・依存構成）
│   ├── performance.md              # 実機ベンチマーク履歴・llama.cpp 比較・標準計測手順
│   ├── roadmap.md                  # PR 分割ロードマップ
│   ├── release.md                  # リリース手順（バージョン一元管理・プリビルド配布）
│   └── learn/                      # PR と同期した学習教材（00〜）
├── Shaders/
│   ├── glsl/                       # GLSL Compute Shader ソース（.comp / .glsl）
│   ├── spv/                        # ビルド済み SPIR-V（.spv）
│   └── compile.sh                  # glslc による SPIR-V コンパイル & spirv-val 検証
├── Sources/
│   ├── CAmatsubameSIMD/            # x86_64 AVX2 + FMA CPU 量子化 GEMM カーネル（C 1 ファイル）
│   ├── AmatsubameCore/             # TensorShape, DType, QuantFormat, Qwen4Config, FastCPUQuantGEMM, Error
│   ├── AmatsubameWeights/          # WeightStore, Safetensors / GGUF (mmap), MmapPrefetchWarmup
│   ├── AmatsubameTokenizer/        # BPE (tiktoken / tokenizer.json), Qwen4ChatEncoder
│   ├── AmatsubameBackend/          # ComputeBackend プロトコル, DeviceCapabilities, OffloadManager, ExpertLRUCache
│   ├── AmatsubameCPU/              # 参照実装 CPUBackend（FP32 / BF16 / FP16 / 量子化 / AVX2）
│   ├── CVulkan/                    # systemLibrary（Linux/Windows 向け Vulkan C バインディング）
│   ├── AmatsubameVulkan/           # VulkanBackend（Device, Allocator, PipelineCache, Capability Dispatcher）
│   ├── AmatsubameModel/            # Qwen4Model（HC, GatedDeltaNet, SparseAttn+Indexer, MoE, PLE, MTP, Vision）, Cache, Sampler
│   ├── AmatsubameServer/           # OpenAI / Responses API 互換 HTTP サーバー, Studio WebUI, DesktopWindowLauncher
│   └── amatsubame/                 # CLI エントリポイント（inspect / run / serve / app / bench / update / uninstall）
├── Tests/
│   ├── AmatsubameCoreTests/        # Tier 1: Config, Tensor, Quant, AVX2 GEMM 単体テスト
│   ├── AmatsubameWeightsTests/     # Tier 1: Safetensors / GGUF / mmap 先読み境界値テスト
│   ├── AmatsubameTokenizerTests/   # Tier 1: BPE / Chat template テスト
│   ├── AmatsubameModelTests/       # Tier 1 & Tier 2: Tiny Qwen4 E2E + Golden Parity + Vision テスト
│   ├── AmatsubameVulkanTests/      # Tier 3: Lavapipe / 実機 GPU シェーダー・演算一致テスト
│   └── AmatsubameServerTests/      # Tier 1: OpenAI / Responses API・Studio・マルチ GPU 配置テスト
└── Tools/
    └── reference/                  # Python (PyTorch) リファレンス & Tiny モデル / Golden 生成スクリプト（テスト生成専用・実行時不使用）
```

### 4.1 実装言語と依存ライブラリ構成（外部依存ゼロ方針）

`amatsubame` は **推論コアから HTTP サーバー・画像デコーダ・Web UI まで外部サードパーティ製パッケージ依存ゼロ**（`Package.swift` の外部 SwiftPM 依存 0 個、`llama.cpp`・PyTorch・SwiftNIO・zlib・libpng・npm 等を一切使わない）で構成し、GPU 計算や CPU SIMD など Swift だけでは表現できない低レイヤーのみ最小限の他言語を併用しています。

#### 利用言語と役割

| 言語 | 主な配置場所 | 用途・採用理由 |
| --- | --- | --- |
| **Swift 6.x** | `Sources/`・`Tests/` | **本体すべて**。Qwen4 モデルグラフ（HC / GatedDeltaNet / Sparse Attention / MoE / Engram / MTP / Vision Encoder）、量子化・オフロード・マルチ GPU 層配分、Prompt Caching、純 Swift 画像デコーダ（PNG/JPEG/BMP/PPM・zlib 展開含む）、BPE トークナイザ、GGUF/Safetensors ローダー、HTTP / OpenAI / Responses API サーバー、CLI |
| **GLSL（→ SPIR-V）** | `Shaders/glsl/` → `Shaders/spv/` | **Vulkan Compute シェーダー**。RMSNorm、GatedDeltaNet、GQA / Sparse Attention、CoopMat / `dp4a` 量子化 GEMM・MoE 融合カーネルを GLSL で記述し、事前コンパイル済み SPIR-V（`.spv`）として同梱 |
| **C（+ ヘッダ）** | `Sources/CAmatsubameSIMD/`・`Sources/CVulkan/` | ① `amatsubame_simd.c`: Swift から直接呼び出せない **x86_64 AVX2 + FMA イントリンシック**（オフロード時の CPU バッチ MoE GEMM および `Q8_K` 量子化）<br>② `CVulkan/shim.h`: システムの Vulkan C API（`<vulkan/vulkan.h>`）を Swift から呼ぶための薄い橋渡し |
| **HTML / CSS / バニラ JS** | `Sources/AmatsubameServer/WebUI.swift` | **Studio Web アプリ UI**（チャット・オフライン Markdown 描画・Canvas PNG 書き出し・モニター・モデル管理）。フレームワークや CDN を使わず単一バイナリへ埋め込み |
| **Bash / PowerShell** | `Scripts/`・`Shaders/compile.sh` | インストーラ、自己更新、プリビルド配布アーカイブ生成、シェーダーコンパイル（推論実行時には不使用） |
| **Python（PyTorch）** | `Tools/reference/` | **Tier 2 数値一致テスト（Golden Parity）のフィクスチャ生成専用**。推論実行時・通常ビルド時には一切使用しない |

#### 依存ライブラリ（OS 標準＋システム API のみ）

- **外部パッケージ（SwiftPM / npm / 外部 C・C++ ライブラリ）**: **0 個**
- **GPU ランタイム**: システムの **Vulkan ローダー**（Linux: `libvulkan`、Windows: `vulkan-1.lib` / `vulkan-1.dll`）。シェーダー再コンパイル時のみ `glslc` / `spirv-tools` を使用。
- **OS 標準フレームワーク / C ランタイム**:
  - 共通: Swift 標準ライブラリ、`Foundation`、`Dispatch`（Linux は `FoundationNetworking`）
  - Linux: `Glibc`（`mmap` / `madvise` / POSIX ソケット / `dlopen`）。`amatsubame app` のネイティブウィンドウは環境にあれば実行時 `dlopen` で `libwebkit2gtk` を利用（ビルド時ヘッダ依存ゼロ）
  - Windows: `WinSDK` / `ucrt`（`MapViewOfFile` / `PrefetchVirtualMemory` / Winsock2 等）。`amatsubame app` は Edge / Chrome `--app=` モードを起動
  - macOS: `Darwin`、`AppKit` + `WebKit`（`WKWebView` による `amatsubame app` ネイティブウィンドウ）
- **実行時の補助外部コマンド（任意）**: `nvidia-smi`（GPU VRAM・温度・電力監視と UUID 取得）、`git`（ソースビルド版の `amatsubame update` 時）

---

## 5. `ComputeBackend` と `VulkanBackend` の設計

### 5.1 `ComputeBackend` プロトコル

モデル層はバックエンドの実装詳細を一切知らず、型安全なバッファハンドル `DeviceBuffer` と高水準プリミティブのみを操作します。

```swift
public enum KernelTier: Sendable, Comparable {
    case baselineCompute      // 標準 GLSL Compute Shader（FP32/FP16/Q4 展開）: 全 GPU + Lavapipe
    case cooperativeMatrix    // VK_KHR_cooperative_matrix + FP16/BF16/INT8
    case nativeFP8            // VK_EXT_shader_float8（RTX 4070 Ada / RX 9000 RDNA 4）
    case nativeFP4            // 将来拡張スロット（RTX 5000 Blackwell 等）
}

public struct DeviceCapabilities: Sendable {
    public let deviceName: String
    public let vramBytes: UInt64
    public let maxKernelTier: KernelTier
    public let subgroupSize: UInt32
    public let supportsFloat16: Bool
    public let supportsBFloat16: Bool
    public let supportsCooperativeMatrix: Bool
    public let supportsFloat8: Bool
    public let supportsFloat4: Bool
}

public protocol ComputeBackend: Sendable {
    var capabilities: DeviceCapabilities { get }

    // メモリ管理・転送
    func allocate(bytes: Int, usage: BufferUsage) throws -> DeviceBuffer
    func upload(_ data: UnsafeRawBufferPointer, to buffer: DeviceBuffer, offset: Int) throws
    func download(from buffer: DeviceBuffer, offset: Int, into dest: UnsafeMutableRawBufferPointer) throws

    // 基本プリミティブ
    func rmsNorm(input: TensorView, weight: TensorView, eps: Float, output: TensorView) throws
    func linear(input: TensorView, weight: QuantizedMatrixView, output: TensorView) throws
    func siluMul(gate: TensorView, up: TensorView, output: TensorView) throws
    func applyPartialMRoPE(q: TensorView, k: TensorView, positions: TensorView, config: RoPEConfig) throws

    // Qwen4 固有複合カーネル
    func hyperConnectionMix(...) throws
    func gatedDeltaNetStep(...) throws
    func sparseAttention(...) throws
    func moeTopKRoute(...) throws
}
```

### 5.2 `VulkanBackend` の Capability ディスパッチ

起動時に `vkEnumerateDeviceExtensionProperties` と `vkGetPhysicalDeviceFeatures2` を問い合わせ、`KernelDispatcher` が演算ごとに最適な SPIR-V パイプラインを選択します。

```mermaid
flowchart TD
    INIT["VulkanDevice 初期化\nCapability 判定"] --> CHECK{"拡張機能チェック"}
    CHECK -->|"全環境 / Lavapipe / iGPU"| BASE["Tier 0: Baseline Compute\nGLSL 4.50 + FP32/FP16 + Q4 register dequant"]
    CHECK -->|"VK_KHR_cooperative_matrix\n(RTX 4070 / RX 9000)"| COOP["Tier 1: Cooperative Matrix\nPrefill GEMM / バッチ MoE 行列積を Tensor Core 化"]
    CHECK -->|"VK_EXT_shader_float8\n(RTX 4070 / RX 9000)"| FP8["Tier 2: Native FP8\nE4M3 ブロック量子化 GEMM"]
    CHECK -->|"将来: FP4 拡張\n(RTX 5000 Blackwell)"| FP4["Tier 3: Native FP4 (拡張予約)"]
```

- **デコード時（batch=1, GEMV 律速）**: 演算よりも VRAM 帯域がボトルネックになるため、サブグループリダクション（`GL_KHR_shader_subgroup_arithmetic`）+ レジスタ内 Q4 デクォンタイズ GEMV カーネルが主戦力になる。
- **プリフィル時（prompt 処理, GEMM 律速）**: `VK_KHR_cooperative_matrix` 経路で RTX 4070 の Tensor Core を活用する。
- **メモリ管理**: Vulkan の `VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT`（VRAM）と `HOST_VISIBLE | HOST_COHERENT`（ステージング／ピン留め転送リング）を分離し、Transfer Queue が利用可能な場合は計算と非同期に重みを DMA 転送する。

---

## 6. 3 階層オフロード設計（64 GB RAM + 12 GB VRAM 向け）

`Qwen4-35B-A3B`（Q4 相当 約 35〜36 GB）を RTX 4070（12 GB VRAM）＋ 64 GB RAM に無理なく収めつつ速度を引き出すためのメモリ予算設計です。

### 6.1 メモリ配置マップ

```mermaid
flowchart TB
    subgraph VRAM["Tier 0: GPU VRAM (RTX 4070: 12 GB / 安全上限 10.0 GB)"]
        V1["常駐非エキスパート重み (~2.8 GB)\nAttention / GatedDeltaNet / HC / Shared Expert / Router / lm_head"]
        V2["推論状態キャッシュ (~0.8 GB @ 32K ctx)\nGatedDeltaNet SSM 状態 (60 MB) + 10層 GQA KV (670 MB)"]
        V3["Hot MoE Expert LRU プール (~5.5 GB)\n頻出エキスパートのスラブキャッシュ"]
        V4["ワークスペース / アクティベーション (~0.6 GB)"]
    end

    subgraph RAM["Tier 1: System RAM (64 GB / 利用可能 ~54 GB)"]
        R1["Cold MoE Experts (~19–22 GB)\n全 40 層 × 256 エキスパート（ピン留め / mmap）"]
        R2["Engram / PLE N-gram テーブル (~11.5 GB @ Q4)\nLayer 1 のみ使用・16行/token の O(1) ハッシュ参照"]
        R3["Pinned Staging Ring (~128 MB)\nPCIe 非同期 DMA 転送バッファ"]
    end

    subgraph SSD["Tier 2: NVMe SSD (mmap 任意フォールバック)"]
        S1["Engram 128 シャード / Cold 領域\n(RAM 16–32 GB 環境向けオプション)"]
    end

    R2 -->|"16行 gather → 4 KB のみ GPU へ"| V4
    R1 -->|"ミス時: PCIe DMA 転送 or CPU 並列フォールバック"| V3
    S1 -.->|"MADV_RANDOM page-cache"| R2
```

### 6.2 2 つの独自オフロード最適化

1. **Engram（PLE）ゼロ VRAM 戦略**:
   - Engram は Layer 1（`layers.1.ple`）で 1 トークンあたり 16 行（2-gram × 8 + 3-gram × 8）をハッシュ参照するだけ。
   - テーブル本体（11.52 GB）は **一切 VRAM に置かず RAM（または SSD mmap）に常駐** し、CPU 側で O(1) gather＋デクォンタイズした 1 ベクトル（`[2048]` = 4〜8 KB）だけを GPU に送る。これにより VRAM を 11.5 GB 丸ごと節約できる。
2. **MoE エキスパート 2 段階実行（VRAM LRU キャッシュ + ハイブリッド実行）**:
   - 全 40 層 × 256 エキスパート（計 10,240 エキスパート、Q4 で約 20〜22 GB）のうち、トークンあたり実際に動くのは各層 **8 エキスパート** のみ。
   - VRAM の 5.5 GB プールに **固定サイズスラブの LRU / LFU キャッシュ**（約 2,500〜2,800 エキスパート分）を常駐させる。
   - Router（`mlp.gate`）で Top-8 が決まった瞬間に、キャッシュヒットしたエキスパートは即座に GPU で実行し、ミスしたエキスパートは以下のいずれかで処理（起動オプションで切替・計測可能）:
     - **DMA モード**: 非同期 Transfer Queue で VRAM スラブへロードして GPU 実行（次トークン以降のヒット率向上）。
     - **ハイブリッド CPU モード**: PCIe 転送待ちを避け、Ryzen 7 5700X（16 スレッド AVX2）でミス分エキスパートを直接計算して結果ベクトル（`[2048]` = 4 KB）だけを GPU に戻して加算。

---

## 7. 4 層テスト戦略

| Tier | 実行タイミング | 必要な環境 | 検証内容 |
| --- | --- | --- | --- |
| **Tier 1** | 毎 PR（GitHub Actions CI） | CPU のみ（Ubuntu / Windows / macOS）、モデル DL 不要 | Tokenizer、Config、Safetensors パーサ、Quant 往復、MoE ルーター、LRU キャッシュ、OpenAI API/SSE の単体テスト + **Tiny Qwen4 互換モデル**（4 層: 3 linear + 1 full, `hidden=64`, `hc_count=4`, `experts=8/top2`, 小 Engram）の CPU E2E 推論テスト |
| **Tier 2** | モデル層 PR・ローカル随時 | `uv` Python 環境 + チェックイン済み小フィクスチャ（数 MB 以下） | 同じ Tiny Qwen4 を PyTorch リファレンスで実行した層別出力テンソル（Golden）と、Swift（CPU / Vulkan）出力の誤差（最大絶対誤差・コサイン類似度）を検証 |
| **Tier 3** | Vulkan PR（CI + ローカル） | Ubuntu CI の **Lavapipe** + ローカル **RTX 4070** | シェーダーコンパイル検証（`spirv-val`）、Validation Layer 有効下での全演算カーネル単体テスト、Tiny Qwen4 の CPU vs Vulkan 出力一致テスト |
| **Tier 4** | マイルストーン（Phase 4 / 5） | ローカル RTX 4070 + 64 GB RAM + 実モデル Q4 | 実モデル `Qwen4-35B-A3B` に対する固定プロンプト生成出力確認、TTFT、tokens/s、VRAM/RAM ピーク使用量の計測・記録 |

---

## 8. OpenAI API 互換サーバーと CLI

- **CLI サブコマンド（`amatsubame`）**:
  - `amatsubame inspect <model-path>`: モデル設定・テンソル構成・メモリ見積もりを表示
  - `amatsubame pack <input> -o <output>`: （必要に応じて）独自 Q4 パック形式への変換・検証
  - `amatsubame run <model-path> -p "..."`: 対話 / ワンショットのストリーミングテキスト生成
  - `amatsubame serve <model-path> --port 8080`: OpenAI 互換 API サーバー起動
  - `amatsubame bench <model-path>`: TTFT・Prefill/Decode tok/s・Expert キャッシュヒット率・VRAM/RAM 計測
- **OpenAI API エンドポイント（`AmatsubameServer`）**:
  - `GET /v1/models`
  - `POST /v1/chat/completions`（`stream: true` の SSE ストリーミング、`stream: false`、Qwen4 の `reasoning_content` / `<think>` 分離、`usage` 統計に対応）
  - `GET /health`
- Web GUI は Phase 5 以降で `serve` にぶら下げる最小限の静的ページとして追加する。
