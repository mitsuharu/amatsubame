# 156. Apple Silicon Metal バックエンドと `simdgroup_matrix`・ゼロコピー Unified Memory 最適化

Apple Silicon（M5・32 GiB Unified Memory）上で `Qwen4-35B-A3B`（`UD-IQ2_M` / `UD-Q4_K_M`）を 100% GPU 常駐かつ高速に推論するため、新設した `AmatsubameMetal`（`MetalBackend`）の設計と 4 段階の実機プロファイル駆動最適化を解説します。

---

## 1. Unified Memory とゼロコピー `mmap -> MTLBuffer(bytesNoCopy:)`

ディスクリート GPU（Vulkan / CUDA）では、モデルファイルからホストメモリへ読み込んだ重みを PCIe 経由で VRAM へ複製転送します。一方、Apple Silicon は CPU と GPU が同一の物理メモリ（Unified Memory）を共有しています。

`amatsubame` の Metal 経路では、`MappedFile` の読み取り専用 `mmap` ベースポインタを `WeightStore.hostMappedSlice(for:)` 経由で公開し、`MetalDevice.tryMapReadOnlyHostSlice` でページ境界整列（Apple Silicon は `pageSize = 16,384 B`）して `MTLDevice.makeBuffer(bytesNoCopy:length:options:.storageModeShared, deallocator:nil)` へ直接ラップします。

- **追加 RAM 複製ゼロ**: `UD-IQ2_M`（GPU 本体 ~13.3 GiB）および `UD-Q4_K_M`（GPU 本体 ~21.2 GiB）のどちらも 32 GiB Unified Memory（Metal working set 上限 24.96 GiB）へオフロード 0・追加物理メモリ複製ゼロで常駐可能。
- **モデルロード時間**:
  - CPU 参照実装（`UD-IQ2_M`）: `14,576 ms`
  - Metal ゼロコピー（`UD-IQ2_M`）: **`273–302 ms`**（約 **50× 高速**）
  - Metal ゼロコピー（`UD-Q4_K_M`, 34.5 GiB GGUF）: **`542–567 ms`**

> **補足（32 GiB 環境でのスクラッチプール上限管理）**: `UD-Q4_K_M` は GPU 本体 21.2 GiB に加えて Engram 11.5 GiB（ホスト mmap）を持つため、長文 `pp2048` 時に `.storage` スクラッチ再利用プールが過剰に滞留すると macOS の物理 RAM 境界へ達して VM ページスワップが発生します。`MetalDevice` のプール上限を `maxPoolBucketShift = 24`（16 MiB）× `maxBuffersPerBucket = 4` に抑えたことで、`UD-Q4_K_M pp2048` が `59.36 → 171.20 tok/s`（**2.88×**）へ回復しました。

---

## 2. Decode 最適化（メモリ帯域律速へのアプローチ）

Apple M5 上での初期 Metal ベースライン（`UD-IQ2_M`: `22.08 tok/s`、`UD-Q4_K_M`: `24.92 tok/s`）を `AMATSUBAME_GPU_TIMING=1` で実測したところ、以下の明確なボトルネックが特定できました。

### 2.1 適応レーン分割（32-Lane-Per-Superblock vs 1-Subpair-Per-Lane）

`Q4_K` / `Q5_K` / `Q6_K` / `IQ4_XS` / `IQ2_*` / `IQ3_*` は 1 スーパーブロック = 256 要素です。
従来の 1 サブブロック = 1 レーン方式では、`inFeatures = 256`（`HyperConnection.inputMixWeightUp` の `Q6_K [8192×256]`）で **32 レーン中 2 レーンしか稼働しない（6.25% 稼働率）**、`inFeatures = 512`（MoE Down の `Q5_K [2048×512]`）でも **8/32 レーン（25% 稼働率）** に留まりました。

一方、逆に `inFeatures = 2048` の大 `K`（8 スーパーブロック）に対して全 32 レーンを 1 スーパーブロックへ集約すると、全 32 レーンが毎ブロック `d` / `dmin` / スケールヘッダを重複復号して `+3.4 ms` の逆行が生じることも A/B 実測で判明しました。

そこで、入力次元 `inFeatures` に応じた **適応レーン分割** を採用しています。

| 量子化形式 | 小 `K`（`inFeatures = 256 / 512`） | 大 `K`（`inFeatures >= 1024 / 2048`） |
| --- | --- | --- |
| `Q8_0` | 4 レーン / ブロック（8 要素/レーン） | 1 ブロック / レーン＋2 列共有（`d` 重複 0） |
| `Q4_K` / `Q5_K` | 32 レーン / スーパーブロック（8 要素/レーン） | 1 サブペア / レーン＋`uint32_t` 4 バイト一括ロード＋2 列共有 |
| `Q6_K` | 32 レーン / スーパーブロック（16 レーン連続コアレス読出） | 同左＋2 列共有（`Q6_K[2048×4096]` `2.86 → 2.13 ms`） |
| `IQ4_XS` / `IQ2_*` / `IQ3_*` | 32 レーン / スーパーブロック（8 要素/レーン） | 1 sub32 / レーン（スケール・補助ヘッダ重複 0） |

### 2.2 融合 Hyper-Connections & 融合 Decode/MTP MoE

- **`hc_up_sigmoid_mul_mean_f32`**: `scaledSilu(down * 0.25)` を `threadgroup float sDown[512]` に 1 回キャッシュし、4 ストリーム分の `upWeight` 射影・`sigmoid * normed`・4 ストリーム平均を単一カーネルへ融合。`UD-IQ2_M` の `Q6_K [8192×256]` 80 層合計が **`9.64 ms → 1.68 ms`（5.7× 高速）** に短縮。
- **`moe_down_reduce_shared_f32`（`forwardIndirectMoEDecode` / `Batch4`）**: Routed Top-8 の Down 射影・重み付き和と Shared Expert の Down 射影・`sigmoid(sharedGateLogit)` 加算を単一カーネルへ融合し、中間 `[8, 2048]` バッファ往復と 4 回のディスパッチを層ごとに撤廃。さらにフォーマット別テンプレート特殊化（`moe_gu_dec_*` / `moe_dn_dec_*`）で 18 分岐レジスタスピルを排除。
- **ディスパッチ数と CPU 記録の軽量化**: 1 トークンあたりのディスパッチ数を `1,139 → 737–777` 回へ約 35% 削減し、`makeCommandBufferWithUnretainedReferences()` で Objective-C リテイン負荷を軽減。

---

## 3. Prefill 最適化（`simdgroup_half8x8` 行列エンジン＋ゼロバリア化）

初期ベースラインの Prefill はトークンごとに重みを再読込する GEMV 経路だったため、`pp64` が `11.8–50.2 tok/s` に留まりました。

### 3.1 テンプレート特殊化 `simdgroup_half8x8 -> simdgroup_float8x8` Dense GEMM

Apple Silicon GPU がネイティブに備える 8×8 行列乗算命令（`simdgroup_multiply_accumulate`）を用い、全 12 主要形式（`F32/F16/BF16/Q8_0/Q4_K/Q5_K/Q6_K/IQ4_NL/IQ4_XS/IQ2_S/IQ3_XXS/IQ3_S`）で `BM=64, BN=64, BK=32`（256 スレッド = 8 simdgroup）のタイル化 GEMM を実装しました。

- **A/B 完全並列ロード**: `tid 0..127` が入力 `A [64×32]` を `half` 変換ロードし、同時に `tid 128..255` が重み `B [64×32]` を 16 要素/スレッドで並列デクォンタイズ。
- **コンパイル時テンプレート特殊化（`[[host_name]]`）**: 単一カーネル内の 12 形式動的分岐を排除してレジスタスピルを解消。
- **直接 `simdgroup_store` & 共有メモリ再利用**: 内部タイルは共有メモリを介さず直接デバイスメモリへ `simdgroup_store` し、端タイルのみ `As+Bs`（9.2 KiB）を Epilogue で時分割再利用することでスレッドグループメモリを 9.2 KiB に抑えています。

### 3.2 GPU タイル集約 Grouped MoE Prefill（`BM=16, BN=64`）

Prefill の `seqLen * topK` 割当を GPU 単一スレッドグループ（`moe_build_expert_tiles_f32`）で Expert 単位に集計し、最大 16 トークンのタイル列と `MTLDispatchThreadgroupsIndirectArguments` を生成して `dispatchThreadgroups(indirectBuffer:)` で実行します。

- `pp256` では 1 Expert あたり平均 8 トークン（大半が 16 以下）のため、タイル高さを `BM=32 → BM=16` に最適化することでゼロパディング無駄と `accG + accU` レジスタ数を半減し、スピルゼロで `moe_grouped_gu_sg_Q4_K` を `170 → 123 ms`、`IQ3_XXS` を `202 → 166 ms` へ短縮しました。

### 3.3 ゼロバリア 1-Simdgroup GatedDeltaNet & FlashAttention

- **GatedDeltaNet（`gated_deltanet_step_f32`）**: 1 simdgroup（32 レーン）が 4 列の `dv` × 最大 128 の `k`（4 要素/レーン、`float4 s0..s3`）を完全レジスタ常駐で処理し、`for (t = 0..seqLen)` 内の `threadgroup_barrier` を **0 回** に削減（`pp256` で **`98.4 ms → 28.7 ms`（3.4× 高速）**、Decode で **`1.95 ms → 0.72 ms`**）。
- **FlashAttention（`gqa_attention_f32`）**: 1 simdgroup が 1 `(qHead, qi)` の `headDim <= 256`（2× `float4`/レーン）を完全レジスタ常駐し、KV ループ内の全リダクションをハードウェア `simd_sum` で完結させて `threadgroup_barrier` を 0 回化。

---

## 4. Apple M5 実測サマリー（Pass 0 → Pass 4 推移 & `llama.cpp` 比較）

詳細は [docs/performance.md](../performance.md) §1.0b を参照してください。

- **`UD-IQ2_M`（13.3 GiB GPU 本体・ゼロコピー常駐）**:
  - `load`: `399 ms → 273–302 ms`
  - `decode tg64 @ d=256`: **`22.08 → 38.14 tok/s`（+72.7%、CPU 比 12.7×、CPU Golden & MTP 64/64 完全一致）**
  - `pp256 / pp2048`: **`34.37 → 343.02 / 350.88 tok/s`（約 10× 高速）**
- **`UD-Q4_K_M`（21.2 GiB GPU 本体・ゼロコピー常駐）**:
  - `load`: `542–567 ms`
  - `decode tg64 @ d=64`: **`24.92 → 30.91 tok/s`（Unsloth `llama.cpp b13729` Metal `33.95 tok/s` の 91.0%）**
  - `MTP draft=3`: **`42.33 tok/s`（90.2% 受諾・`llama.cpp` 非 MTP 比 124.7%・64/64 完全一致）**
  - `pp64 / pp256`: **`50.15 → 192.66 / 307.46 tok/s`**
