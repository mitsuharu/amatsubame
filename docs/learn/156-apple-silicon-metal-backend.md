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

## 4. Metal 4 ハードウェア Neural Accelerator（`mpp::tensor_ops::matmul2d`）と Apple M5 最適化 v2

Apple M5（`MTLGPUFamilyApple10` / `MTLGPUFamilyMetal4`, macOS 26+）では、従来の `simdgroup_half8x8`（~3.0 TFLOPS）に加えて **Metal 4 ハードウェア Neural Accelerator**（`#include <metal_tensor>` + `mpp::tensor_ops::matmul2d`）が利用可能であり、同一 `half × half -> float` 行列積で **~13.0+ TFLOPS（約 4.3×）** の演算スループットを発揮します。

`AmatsubameMetal` では起動時の Capability 判定（`#available(macOS 26.0, *) && mtl.supportsFamily(.metal4)`）により、`metal_gemm_m4.metal` を `MTLLanguageVersion.version4_0` でオンラインコンパイルして自動切替し、M1〜M4 や macOS 14〜15 では既存の Metal 3 `simdgroup_half8x8` 経路へ透過的にフォールバックします。

### 4.1 `devHalfA` 直接入力 + `BK=64` Dense GEMM と FP16 入力キャッシュ

- **`cast_f32_to_f16_vec4` + `gemm_m4_devA_t<kFmt, kBM>`**: 入力 `A` を FP16 変換して `device half` テンソルとして直接 `matmul2d` へ渡すことで、共有メモリを `Bs [64×64]`（8 KiB）のみに圧縮しつつ `BK=64`（1 スレッド = 32 連続要素フルサブブロック）でバリア回数と量子化ヘッダ読出を半減しました。
- **FP16 入力キャッシュ（`cachedHalfCastKey`）**: 同じ入力バッファを連続参照する射影群（`Q/K/V`, `QKV/Z/A/B`, `Router/SharedGate/SharedUp`）で冗長な FP16 変換をスキップし、`writeIDs` で非破壊ディスパッチ（`moe_router_topk` 等）を跨いでも安全に維持します。
- **小グリッド `BM=32` 適応選択**: `((N+63)/64) * ((M+63)/64) < 36` の細長行列（`hc_down [260×8192]` 等）では `BM=32` を選んでスレッドグループ数を倍増し、GPU コア占有率を引き上げます（`18.96 → 14.83 ms`）。

### 4.2 融合 Prefill `hc_up_m4`・`bsPair` Grouped MoE・`sIQ4`/`sGrid` SRAM キャッシュ

- **融合 `hc_up_m4_devA_t`（`BM=32/64, BK=64`）**: Prefill 時の Hyper-Connections Up 射影（80 回/chunk）で発生していた中間 `logits [seqLen, 8192]`（`pp256` で 640 MB 往復）と `scaledSilu` / `hc_sigmoid_mul_mean` ディスパッチを完全統合し、`accT` レジスタ内 `cooperative_tensor` 累積で 1 パス完結します。
- **`moe_gu_m4_t` / `moe_dn_m4_t`（`BM=16` [pp64..384] / `BM=32` [pp512..2048+], `BK=32`, `bsPair` 2-barrier）**: `BsG + BsU` 同時ロードで K-step あたり 2 バリアに抑え、レジスタ内 SwiGLU と連続コアレス `Cs` 書き出しで実効帯域を最大化します。
- **Apple Silicon `constant` キャッシュ発散回避（`threadgroup` SRAM LUT）**: Apple GPU ではスレッド毎に発散するインデックスで `constant` メモリ（`kIQ4NLValues` 等）を引くと SIMD レーンがシリアライズされます。`IQ4_XS`/`IQ4_NL` の 16 要素 LUT（32 B）を `threadgroup half sIQ4[16]`、`IQ3_XXS`/`IQ3_S`/`IQ2_S` のグリッド LUT（1〜8 KiB）を `threadgroup uint32_t sGrid[...]` へ事前ロードすることで、発散ストールを完全解消しました（`moe_grouped_gu_m4_IQ4_XS`: `45.6 → 32.7 ms`）。

### 4.3 Decode・GDN・メモリ管理の追加最適化

- **2 列共有入力 SIMD GEMV（`Q4_K`/`Q5_K`/`Q6_K`/`IQ3_XXS`/`IQ4_XS`/`F32`）**: 1 simdgroup が 2 出力列（または MoE Gate+Up 2 行）で入力 `x` をレジスタ共有し、`Q6_K` は `uint32_t` + `packed_float4` ベクトル化でロード命令数を 1/4 に圧縮（`moe_gate_up_silu_IQ3_XXS`: `2.81 → 2.16 ms`）。
- **ゼロバリア Decode HC-Up（`inFeatures == 256`）＆ 32-thread ゼロバリア Router Top-K**: `hc_up_sigmoid_mul_mean_f32` は各レーンが担当 8 要素をレジスタへ 1 回ロード＋`scaledSilu` して 4 ストリームを再利用（`1.71 → 1.34 ms`）、`moe_router_topk_32_f32` は 1 simdgroup 完結（`0.84 → <0.15 ms`）。
- **事前正規化 `dv8` GDN Prefill**: `gdn_prep_qk_ab_f32` で Q/K L2 正規化と `decay/beta` を事前計算し、`gated_deltanet_prefill_f32` で 8 列 `dv`/simdgroup 処理して `q/k` 読出を半減（`28.6 → 18.5 ms`）。
- **CB 単位パイプライン遅延解放（`MetalDevice`）**: 解放バッファをコマンドバッファ単位で紐付け、`256 MiB` 滞留で非ブロッキング早期コミット・完了済み CB から即座にプール回収し、`1 GiB` 超過時も最古の CB のみ待つことで 32 GiB Unified Memory での `pp2048` スワップを完全解消しました（`UD-Q4_K_M pp2048`: `171.2 → 615.5 tok/s` [3.60×]）。

---

## 5. Metal 4 最適化 v3（`llama.cpp` 同等・超過へ導いた決定打）

v2 時点で `llama.cpp b13729` の 85〜95% へ到達していた残差をプロファイル分析し、Prefill・Decode・メモリ常駐の 3 軸からさらに踏み込んだ最適化を実装しました。

### 5.1 Metal 4 GQA タイル化 FlashAttention・FP16/Atomic MoE・狭幅 `32×32` GEMM

- **`gqa_attention_m4_f16kv_f32`（`M=16, BK_KV=32, D=256`, 15.2 KiB smem）**: 1 KV head あたり `gqaGroup` 個の Q head × `(16 / gqaGroup)` トークンを 16 行の `Q [16×256]` タイルへ束ね、Neural Accelerator の `matmul2d` で $Q K^\top$（4× `16×32×64`）と $P V$（4× `16×64×32`）を直接実行します。長文 `pp2048` の Attention 時間を `-552 ms` 以上削減し、`UD-IQ2_M pp2048` **`900.9–923.5 tok/s`**（`llama.cpp` 比 **+25–28%**）、`UD-Q4_K_M pp2048` **`851.5–872.0 tok/s`**（**+30–33%**）へ引き上げました。
- **FP16/ハードウェア `atomic_float` 融合 Grouped MoE Prefill（`moe_gu_m4_t` / `moe_dn_m4_t`）**: 中間活性化 `actBuf` を FP16 化して転送量を半減し、`moe_dn_m4_t` からハードウェア `atomic_fetch_add_explicit` で `accum` へ直接重み付き加算することで、最大 5.1 GB（`pp2048`）に達していた中間 `expOutBuf` と 40 回の `moe_reduce_weighted_id` ディスパッチを完全撤廃しました。併せて `Q5_K`/`IQ3_XXS`/`IQ3_S`/`IQ2_S` のスーパーブロックヘッダ復号を K ループ外へホイストしています。
- **狭幅 `N` 専用 `gemm_m4_32x32_devA_t`（`BM=32, BN=32, BK=64`）＆ FP16 シャドウ出力融合**: `hc_down [260×8192]`（80 回）や `sharedExpert [512×2048]`（80 回）の短文 Prefill グリッド数を `5 TG → 18 TG` へ増加させ、さらに `rmsnorm_f16shadow_f32` / `hc_stream_inject_rmsnorm_f16shadow_f32` で後続 GEMM 用の `gemm_m4_a_half` を同時生成して `cast_f32_to_f16` を削減しました。

### 5.2 Decode 帯域飽和（SWAR `uchar4`・並列 Expert MoE Down・Split-K `hc_down`・1-SG Split-K GQA）

- **SWAR `uchar4` / `packed_ushort4` / `uint4` ベクトル化 & `half4` 内積**: `Q4_K`/`Q5_K`/`Q6_K`/`IQ2_S`/`IQ3_XXS`/`IQ3_S`/`IQ4_XS` のビット抽出を 32-bit SWAR（`as_type<uchar4>`）と 128-bit `uint4` / 64-bit `packed_ushort4` / `uint2` ロードへ統一し、K-Quant・IQ 形式の積和に Apple M5 の 2× スループット FP16 `dot(half4, half4)`（FP32 累積）を活用しました。
- **専用 Decode カーネル群**:
  - `linear_q8_0_decode_f32`（64 threads = 2 SGs × 2 cols/SG, 4 lanes/block コアレス `packed_ushort4`）
  - `linear_q8_0_decode_1col_f32`（`hc_down [260×8192]` 向け 128 threads = 4 SGs の K 方向 Split-K 協調で 520 SGs 稼働：`2.18 → 1.56 ms`）
  - `hc_up_decode_256_f32`（`inFeatures == 256` ゼロバリア＋4 ストリーム展開で 4× MLP）
  - `linear_bf16_decode_f32`（`packed_ushort4`→`uint4 << 16` で 2× 高速化：`0.89 → 0.43 ms`）
  - `linear_f32_decode_router_sgate_f32`（`routerGate [256×2048]` + `sharedExpertGate [1×2048]` 融合＋2× アンロール）
  - `moe_down_reduce_shared_t`（`routedInterDim == 512` の `Q4_K`/`Q5_K` を 4 Expert/SG、`IQ3_S`/`IQ3_XXS` を 2 Expert/SG で並列処理し、`IQ2_S` には 8 KiB `sGrid[2048]` SRAM LUT を適用）
  - `gqa_attention_splitk_stage1_f32` / `stage2_f32`（`validKV >= 64` でゼロバリア 1-SG `half4`/`float4` Split-K 化、`gqa_attention` を `1.57 → 0.21 ms` へ短縮）

### 5.3 SLC ホット同一 CB スクラッチプール & macOS 15+ `MTLResidencySet`

- **SLC ホット同一 CB `inFlightStoragePools`（idle 優先 6 本 FIFO ローテーション）**: 1 コマンドバッファ内で解放されたスクラッチバッファを 6 本ローテーションで安全に再利用し（`>= 64 KiB` 再利用時のみ `memoryBarrier(scope: .buffers)`、CB コミット時に必ず回収キューへ移動して CB 跨ぎ共有を禁止）、作業セットを Apple M5 の L2 / SLC に留めて `pp256` を `-99 ms`・Decode を `-1.1 ms/tok` 短縮しました。
- **早期キック調整（`activeDispatchCount == 36`, 約 2 層 = GPU ~1.1 ms）＆ `MTLResidencySet`**: 先頭 36 ディスパッチの早期コミットで CB #1 → CB #2 間の GPU 飢餓バブルをゼロ化しつつ、`MTLResidencySet`（macOS 15+）でモデル重みを GPU ページテーブルへ常駐固定してページフォルトスパイクを排除しました。

---

## 6. Apple M5 実測サマリー（Pass 0 → Metal 4 最適化 v3 & `llama.cpp` 比較）

詳細は [docs/performance.md](../performance.md) §1.0b を参照してください。

- **`UD-IQ2_M`（13.3 GiB GPU 本体・ゼロコピー常駐）**:
  - `load`: **`131–288 ms`**（CPU 比 ~50–110× 高速）
  - `pp64 / pp256 / pp2048`: **`450.0–456.3 / 803.3 / 900.9–923.5 tok/s`**（`llama.cpp b13729` 比 **104–128% 超過**）
  - `decode tg64 @ d=64`: **`22.08 → 44.22–44.83 tok/s`**（+103%、`llama.cpp b13729` `44.51 tok/s` の **99.3–100.7%**）
- **`UD-Q4_K_M`（21.2 GiB GPU 本体・ゼロコピー常駐）**:
  - `load`: **`534–632 ms`**
  - `pp64 / pp256 / pp2048`: **`395.4–398.2 / 716.5–725.2 / 851.5–872.0 tok/s`**（`llama.cpp b13729` 比 **106–133% 超過**）
  - `decode tg64 @ d=64`: **`24.92 → 33.49–33.52 tok/s`**（`llama.cpp b13729` `33.53 tok/s` の **100.0% 完全同等**）
  - `MTP draft=3`: **`61.69 tok/s`**（`92.00%` 受諾・**`llama.cpp` 非 MTP 比 184.0% 圧勝**・通常生成と完全一致）
