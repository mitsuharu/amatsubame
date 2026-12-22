# 42. `VK_KHR_cooperative_matrix` による `Q8_0` / `BF16` Prefill Tensor Core GEMM

PR #64 で MoE の 4 行グルーピングタイリングを実装した後の 2× RTX 5060 Ti 実機プロファイル（`AMATSUBAME_GPU_TIMING=1`）では、Prefill GPU 時間の約 4 割を「非 MoE の密線形変換（Attention / GatedDeltaNet / Hyper-Connection / PLE の `Q8_0` および `BF16` 重み）」が占めていました。

- `seq=256`（PR #64 時点）: `linear_q8_0_dp4a = 231.39 ms` + `quantize_q8_1 = 14.79 ms` + `linear_bf16_f16 = 18.14 ms` = **`264.32 ms`**（全 GPU 時間 `569.01 ms` の **46.5%**）
- `seq=64`（PR #64 時点）: `linear_q8_0_dp4a = 59.09 ms` + `quantize_q8_1 = 6.90 ms` + `linear_bf16_f16 = 4.56 ms` = **`70.55 ms`**（全 GPU 時間 `154.73 ms` の **45.6%**）

本ドキュメントでは、これらの `Q8_0` / `BF16` Prefill GEMM を `VK_KHR_cooperative_matrix`（Tensor Core `16×16×16` `FP16×FP16→FP32` MMA）へ載せる設計・数式・共有メモリレイアウト・SM 占有率ゲートを解説します。

---

## 1. なぜ `dp4a` だけでは Prefill が頭打ちになるのか

### 1.1 `dp4a` 経路（`4×4` タイル）の限界

従来の `linear_q8_0_dp4a.comp` は 1 ワークグループ（`32×4 = 128` スレッド）で **4 行 × 4 出力列** のタイルを処理します。

- 算術強度（1 回の重み読み出しあたりの再利用回数）は最大 **4 行分**に留まります。
- 呼び出しごとに `quantize_q8_1` パス＋フルパイプラインバリアを挟む必要があり、`seq=64..256` では 200 回以上の量子化オーバーヘッドが積み上がります。
- `Q8_1` は入力 $X$ を 8-bit 整数（実効 7-bit 仮数、相対誤差 $\approx 4\times 10^{-3}$）へ丸めるため、内積長 $K = 8192$ 等の長大なドット積では誤差が累積しやすい側面もあります。

### 1.2 Tensor Core `64×64×32` タイル（4-Warp Cooperative Matrix）

`linear_q8_0_coopmat.comp` および `linear_bf16_coopmat.comp` では、1 ワークグループ（`local_size_x = 32, local_size_y = 4`、計 128 スレッド = 4 warps）で **$64 \times 64$ の出力タイル** と **$B_K = 32$ の K ブロック** を担当します。

$$
Y[M, N] = X_{\text{FP32}}[M, K] \cdot \text{dequant}(W[N, K])^T
$$

各 K ステップ（`kTile = 0, 32, 64, ...`）で以下を協調実行します。

1. **入力タイル $A$（$64 \times 32$）のロード**: 128 スレッドが 4 行ずつ 128B コアレスロードで `xData` を読み込み、`[-65504, 65504]` にクランプして `float16_t` で共有メモリ `sA[64 * 40]` に格納します。
2. **重みタイル $B$（$64 \times 32$）のオンザフライ展開**:
   - **`Q8_0`**: ブロックサイズがちょうど 32 要素（`2B FP16 scale + 32B int8 = 34B`）のため、1 K-tile = 1 Q8_0 ブロックに完全一致します。64 行 × 1 ブロックを 128 スレッド（2 スレッド/ブロック）で分担展開し、`sB[64 * 40]` に `float16_t` として書き込みます。
   - **`BF16`**: 64 行 × 16 `uint`（32 BF16 要素）を 2 スレッド/行（各 8 `uint`）で 32-bit ロードし、上位 16-bit シフト（`uintBitsToFloat`）で FP32 → `float16_t` 変換して `sB` へ書き込みます。
3. **4 Warp の `2×2` Tensor Core MMA**:
   - 各 warp は $32 \times 32$ サブタイル（$2 \times 2$ 個の `16×16` `coopmat<float, ..., gl_MatrixUseAccumulator>`）をレジスタに保持します。
   - `kOff = 0, 16` の 2 ステップで `coopMatLoad`（`sA` は `RowMajor`、`sB` は `ColumnMajor` 指定により転置コピーなしで $W^T$ としてロード）と `coopMatMulAdd` を計 8 回/warp 発行します。
4. **共有メモリ経由コアレスストア**:
   - 算術強度は重み 1 ロードあたり **64 行再利用**（`dp4a` の **16 倍**）へ跳ね上がり、さらに `quantize_q8_1` パスも不要になります。
   - 入力 $X$ も `FP16`（10-bit 仮数、相対誤差 $\approx 5\times 10^{-4}$）で保持されるため、`Q8_1` 入力量子化より高精度です。

---

## 2. 実装上の 3 つの重要な設計ポイント

### 2.1 `shaderInt16` 非依存の 32-bit パック読み出し

`VulkanDevice` では `shaderFloat16` と `storageBuffer16BitAccess` を有効化していますが、`shaderInt16` は要求していません。そのため両シェーダーとも重み SSBO は `uint wU32[]` として宣言し、32-bit ロードのみで展開します。

- `Q8_0` のブロック先頭バイト位置 `blkByte = wByteOffset + globalN * (numBlocks * 34) + blk * 34` は、`wByteOffset % 2 == 0` を保証すれば必ず偶数（`(blkByte & 3u)` は `0` または `2` のみ）になります。
  - `(blkByte & 2u) == 0u`: `u0` の下位 16-bit がスケール `d`、上位 16-bit と後続 4 ワードの連結から 16 個の `int8` を復元。
  - `(blkByte & 2u) == 2u`: `u0 >> 16` がスケール `d`、続く `wU32[wIdx + 1 .. +8]` がそのまま 4B 整列された 32 個の `int8`（シフト不要）。

### 2.2 バンクコンフリクト回避パディングとデッドロックフリーな境界書き出し

- 共有メモリは `TILE_STRIDE = 40`（`float16_t` × 40 = 80 バイト）でパディングしています。80B は Tensor Core `coopMatLoad` の 16B 整列要件を満たしつつ、32-bank 共有メモリ（128B 周期）のバンク衝突を避けます。
- 共有メモリ合計は `sA (5120B) + sB (5120B) + sC[4][256] (4096B) = 14 KiB / WG` に収まり、RTX 5060 Ti（SM あたり 100 KiB）で高いオキュパンシを維持できます。
- 出力ストアでは、各 warp 専用の `sC[warpId]`（`16×16` FP32、stride=16 で常に 16B 整列）へ `coopMatStore` し、workgroup `barrier()` ではなく `subgroupMemoryBarrierShared(); subgroupBarrier();` だけで同期します。これにより：
  - 一部の warp が範囲外・境界に掛かる任意の `rows` / `outFeatures` でも **絶対にデッドロックしません**。
  - `outFeatures % 4 != 0` の端数サイズで NVIDIA の direct `coopMatStore` 16B stride 制約を踏むリスクも完全に排除できます。

### 2.3 SM 占有率ゲート（`tileCount >= 32`）による `CoopMat` / `dp4a` ハイブリッド切替

実機（2× RTX 5060 Ti、36 SM / GPU）でのプロファイリングで、非常に重要な知見が得られました。

- `Hyper-Connection` の `inputMixWeightDown [256×8192]` は `seq=64` 時に `64×64` タイルだと **`groupCountX = 4, groupCountY = 1`（わずか 4 WG）** しか立たず、36 SM のうち 32 SM が遊んだ状態で $K = 8192$（256 ブロック）を直列に回すため大幅なボトルネックになります。
- さらに `inProjA / inProjB [32×2048]` や `injectWeight [4×8192]` のような超細長ゲーティング射影は、`64×64` タイルでは列の大半が無効パディングになり、かつ FP32 精度が重要なため `baselineQ80` に残す方が精度・速度の両面で優れます。
- そこで `VulkanKernelDispatcher.selectLinearKernel` に以下を導入しました。
  - **`.ggmlQ80`**: `cooperativeMatrixTile16Enabled && rows >= 16 && tileCount >= 32 && inFeatures >= 32 && inFeatures % 32 == 0 && byteOffset % 2 == 0`（ここで `tileCount = ceil(rows / 64) * ceil(outFeatures / 64)`）。32 WG 以上で SM を十分飽和できる大型投影は Tensor Core 経路、低占有率の細長行列は既存の `dp4a`（`4×4` タイルで高並列）へ自動委譲します。
  - **`.none(.bfloat16)`**: `dp4a` 経路が存在しないため `rows >= 16 && inFeatures >= 2 && inFeatures % 2 == 0 && byteOffset % 4 == 0` で全面的に `linear_bf16_coopmat` を使用します。

---

## 3. 2× RTX 5060 Ti 実機ベンチマーク結果

対象モデル: `Qwen4-35B-A3B` UD-Q4_K_M（`--backend vulkan --gpus all`、GPU 0: 層 `0..<20` / GPU 1: 層 `20..<40`、Validation Layer OFF）

| 条件 | PR #65（`dp4a` + `bf16_f16`） | PR #66（CoopMat + `tileCount >= 32`） | 変化 |
| --- | ---: | ---: | ---: |
| Prefill `seq=64`（3 回平均） | `344.78 tok/s` (`185.63 ms`) | **`431.17 tok/s`** (`148.44 ms`, peak `432.12`) | **+25.1%** (`-37.19 ms`) |
| Decode `64/64`（3 回平均） | `59.63 tok/s` (`16.77 ms/tok`) | **`59.80 tok/s`** (`16.72 ms/tok`, peak `60.00`) | **+0.3%**（リグレッションなし） |
| Prefill `seq=256`（2 回平均） | `354.74 tok/s` (`721.66 ms`) | **`514.65 tok/s`** (`497.44 ms`, peak `516.87`) | **+45.1%** (`-224.22 ms`) |
| Speculative `64/64` Prefill（`draft=3`、2 回平均） | `317.43 tok/s` (`201.62 ms`) | **`390.95 tok/s`** (`163.71 ms`, peak `393.29`) | **+23.2%** (`-37.91 ms`) |
| Speculative `64/64` Decode（`draft=3`、2 回平均） | `75.02 tok/s` (`13.33 ms/tok`) | **`98.63 tok/s`** (`10.14 ms/tok`, `35.5 ms/verify`) | 参考値（※） |

※ 全条件で同一設定内の複数回実行は 100% ビット一致。Speculative Decode はベンチマーク用合成プロンプトにおいて `FP16` 入力変換に伴う微小な丸め差から後半トークン列が反復傾向に入り受理率が `90.20%`（`46/51`, `3.56 tok/step`）となった影響を含みます。

### GPU タイミング内訳の変化（`AMATSUBAME_GPU_TIMING=1`）

- **`seq=64`（GPU 0 + GPU 1 合計）**:
  - GPU 合計時間: `155.00 ms`（`78.99 + 76.01`）→ **`117.58 ms`**（`58.28 + 59.30`、**-24.1%**）
  - `linear_bf16_f16`: `4.57 ms` → `linear_bf16_coopmat` `< 0.3 ms`（**15 倍以上高速化**）
  - `linear_q8_0_dp4a (205 calls/GPU) + quantize_q8_1`: `66.06 ms` → CoopMat（高占有率大型投影）+ `dp4a`（細長投影）ハイブリッドで **`~25 ms`**（約 **2.6 倍高速化**）
- **`seq=256`（GPU 0 + GPU 1 合計）**:
  - `linear_q8_0_dp4a (231.39 ms) + quantize_q8_1 (14.79 ms) + linear_bf16_f16 (18.14 ms) = 264.32 ms` が CoopMat 化により **`~35 ms`** へ大幅短縮（**7 倍以上の高速化**）。
  - 残る最大ボトルネックは MoE グループ化 `dp4a`（`241 ms`、`58%`）と `gqa_attention`（`27 ms`）へ完全に移行しました。
