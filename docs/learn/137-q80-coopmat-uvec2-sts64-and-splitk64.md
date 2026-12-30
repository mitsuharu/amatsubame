# 137. `Q8_0` CoopMat の 64-bit `uvec2` (`STS.64` + `packHalf2x16`) 共有メモリ化と `64×64` Split-K による `[260×8192]` 入力再読込 -44%（Phase 31-1）

## 1. 背景とプロファイル分析

Phase 30 完了後の `AMATSUBAME_PROFILE=1 AMATSUBAME_GPU_TIMING=1` フルスイープ（`2× RTX 5060 Ti 16 GB` `UD-Q4_K_M` および `1× RTX 5060 Ti 16 GB` `UD-IQ2_M`、`seq=256`）から、Dense `Q8_0` Cooperative Matrix カーネル群に 2 つの明確な改善余地が浮かび上がりました。

1. **`linear_q8_0_coopmat32_m64_sk4[260×8192]` の入力 `X` 過剰再読込（`2× Q4` 計 `4.68 ms` / `1× IQ2` `3.06 ms`）**:
   - Hyper-Connections 結合射影 `[260×8192]` は重み `W` がわずか `2.26 MiB` なのに対し、入力 `X[256, 8192]`（FP32）は **`8.39 MiB`** と重みの約 3.7 倍に達します。
   - 従来の `linear_q8_0_coopmat`（`64×64×64`）は Z 軸 Split-K 未対応だったため、`[260×8192]` は強制的に `64×32` タイル（`groupsX = ceil(260 / 32) = 9`）へ落ち、`8.39 MiB` の `X` を **9 回（計 `75.5 MiB`）** 読み込んでいました。
   - `64×64` タイル（`groupsX = ceil(260 / 64) = 5`）へ Split-K を導入すれば、`X` 読込回数を **9 回 → 5 回（-44.4%、`33.6 MiB/回` 削減）** へ圧縮しつつ、1 反復あたりの Tensor Core MMA 数を 8 発 → 16 発へ倍増できます。
2. **`shared float16_t sA / sB` への 16-bit スカラー書込（`STS.16` × 4）**:
   - `linear_q8_0_coopmat.comp` / `linear_q8_0_coopmat32.comp` は `sA`・`sB` を `shared float16_t` で宣言していたため、毎反復で入力 `vec4` 展開（32 発）と重み展開（32 発）の計 **64 発の 16-bit `STS.16`** とスカラー FP32→FP16 変換を発行していました。

---

## 2. 設計と実装（新規 SPIR-V 0・追加 SMEM 0 B）

### 2.1 `shared uvec2 sA / sB`（64-bit `STS.64` + `packHalf2x16`）

`GL_KHR_cooperative_matrix` の `coopMatLoad` は `float16_t` 配列だけでなく、64-bit ベクタ配列 `shared uvec2`（1 要素 = 4 × `float16_t` = 8 B）を直接受け付けます。

- `TILE_STRIDE = 72 float16_t (144 B)` を `TILE_STRIDE_U2 = 18 uvec2 (144 B)` へ再定義（物理バイトレイアウト・SMEM 消費量ともに完全不変）。
- 入力 `X` ロード:
  ```glsl
  sA[r * TILE_STRIDE_U2 + xVec4Col] = uvec2(packHalf2x16(xv.xy), packHalf2x16(xv.zw));
  ```
  4 発の `float16_t()`＋4 発の `STS.16` を、**2 発の `CVT.RN.F16x2`＋1 発の 64-bit `STS.64`** へ圧縮します。
- 重み `Q8_0` 展開（`storeI8x4Scaled`）:
  ```glsl
  vec2 v01 = vec2(float(bitfieldExtract(iw, 0, 8)), float(bitfieldExtract(iw, 8, 8))) * d;
  vec2 v23 = vec2(float(bitfieldExtract(iw, 16, 8)), float(bitfieldExtract(iw, 24, 8))) * d;
  sB[dstIdx4] = uvec2(packHalf2x16(v01), packHalf2x16(v23));
  ```
- `coopMatLoad` のオフセット・ストライドを `uvec2` 単位（`kOff4 = 0, 4, 8, 12`, `stride = 18`）へ変換。`spirv-val --target-env vulkan1.3`・NVIDIA Blackwell・Lavapipe の全環境で互換動作します。

### 2.2 `linear_q8_0_coopmat`（`64×64×64`）への Z 軸 Split-K 統合

- `linear_q8_0_coopmat.comp` の Push Constant を `linear_q8_0_coopmat32.comp` と共通の 28 B（`splitK` 追加）へ統一し、`gl_WorkGroupID.z` による `[blkBegin, blkEnd)` 分割と `baseOutOffset = pc.yOffset + splitIdx * pc.rows * pc.outFeatures` 出力を実装しました。
- `VulkanKernelDispatcher` で `rows >= 128 && outFeatures >= 192 && inFeatures >= 4096 && rows * outFeatures <= 262_144` を `.cooperativeMatrixQ80`（`64×64`）へ振り分け、`VulkanBackend` で既存の Split-K 計算（`baseWGs = 5 × 4 = 20` に対し `splitK = 4` = 80 WG）と `reduce_splitk_f32_vec4` をそのまま共有しました。

---

## 3. 実機 A/B 実証と不採用案の知見

`2× RTX 5060 Ti 16 GB`（`UD-Q4_K_M`）および `1× RTX 5060 Ti 16 GB`（`UD-IQ2_M`）で各候補を 1 つずつ A/B 実測しました。

### 3.1 採用した最適化の実測効果（`AMATSUBAME_GPU_TIMING=1`・ウォーム）

| 対象カーネル / 指標 | 変更前（`d664fe8`） | **変更後（Phase 31-1）** | 改善幅 |
| --- | ---: | ---: | ---: |
| `1× IQ2` `[260×8192]`（55 回） | `3.06 ms` (`64×32 sk4`) | **`2.73 ms`** (`64×64 sk4`) | **-10.8% (`-0.33 ms`)** |
| `2× Q4` GPU 1 `[260×8192]`（42 回） | `2.55 ms` (`64×32 sk4`) | **`2.28 ms`** (`64×64 sk4`) | **-10.6% (`-0.27 ms`)** |
| `2× Q4` GPU 0 `[2048×4096]`（19 回） | `2.90 ms` | **`2.67 ms`** (`uvec2 STS.64`) | **-7.9%** |
| `2× Q4` GPU 0 `[8192×2048]`（15 回） | `3.88 ms` | **`3.80 ms`** (`uvec2 STS.64`) | **-2.1%** |
| `1× IQ2 pp256` GPU sum | `67.96 ms` | **`67.65 ms`** | **`-0.31 ms/chunk`** |
| `2× Q4 pp256` GPU 1 sum | `54.83 ms` | **`54.61 ms`** | **`-0.22 ms/chunk`** |

### 3.2 実機 A/B により不採用とした 4 案（Blackwell SM120 固有知見）

1. **`64×64` Split-K の `sk8`（160 WG）化**: `1× IQ2` で `2.73 → 2.98 ms`、`2× Q4` GPU 1 で `2.28 → 2.46 ms` と悪化。`partialBuf` と `reduce_splitk` 帯域が 2 倍化し、L2 での `X` 局所性も薄れるため **`sk4`（80 WG）が最適** と実証。
2. **`linear_q8_0_coopmat` の `sA` 4-way 一括 `LDG.E.128`（`xv0..xv3`）**: 既に 12 本の重み先読みレジスタと 32 本の FP32 累積器を抱えるため、+16 レジスタ追加で占有率が低下し `[260×8192]` `2.73 → 3.30 ms`・`[8192×2048]` `3.90 → 4.16 ms` へ退行。単一 `vec4` ループを維持。
3. **非融合 IQ MoE CoopMat の `sIqRaw` SMEM ステージング＆`BK=64`＆`f16vec4` LUT**:
   - `sIqRaw` は 16 行シリアルロード待機と SMEM 占有率低下（7→4–5 WG/SM）で `IQ3_XXS` `13.44 → 21.43 ms` へ退行（※ 併せて NVIDIA `nvgpucomp64.dll` が共有メモリ隣接 2 ワード読込でクラッシュする現象も観測）。
   - 非融合 `Q4_K`/`Q5_K`/`IQ4_XS`/`IQ3_*` の `BK=64` 化は SMEM が `11.75–13.75 KiB`（7–8 WG/SM）から `17.8–20.2 KiB`（5 WG/SM）へ増え、`Q5_K` `8.54 → 9.90 ms` (+16%)・`Q4_K` `6.11 → 6.56 ms` (+7.4%)・`IQ2_S` `4.86 → 6.29 ms` (+29%) と悪化。実効帯域計算により `Q4_K`（401 GB/s = 90%）・`Q5_K`（391 GB/s = 87%）は既に `BK=32` 高占有率で GDDR7 天井圏であることを確認。
   - `IQ3_XXS`/`IQ3_S` の `sIqGrid16`（`f16vec4` 64-bit ランダム LUT）は 2-bank 衝突増で `+0.19〜+0.25 ms` 悪化し不採用。

---

## 4. 検証結果

- `Shaders/compile.sh`: 全 **379/379 SPIR-V** コンパイル＆`spirv-val` PASS（新規 SPIR-V 0）。
- Vulkan Validation Layer 有効テスト（`Phase20Q80SplitKCoopMatTests`・`Phase28Q80CoopMatPrefetchTests`・`VulkanFastPathTests`・`Phase16CoopMatAndSharedExpertFusionTests`）：全件 PASS（エラー 0）。
- クリーン Release 実測（`2× Q4` / `1× IQ2` `pp64`・`pp256`・`pp2048`・`pp4096`）：全出力トークン（`[82]`, `[220]`, `[987]`, `[11]`, `[42583]`）が 100% ビット一致。
