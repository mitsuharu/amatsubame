# 144. GatedDeltaNet `QKVZ+BA` `seq = 2..4` ゼロコピー結合出力化 ＆ Milestone 27 総括（Phase 32-4）

## 1. 背景と狙い

Phase 32-1 で Hyper-Connections の `seq = 2..4` 結合射影（`[seq, 260]`）から 80 回の `split_columns_vec4` とフルバリアを撤廃し、Phase 32-3 で GDN の `causal_conv1d_silu` + `gated_deltanet_step_vec4` を単一カーネルへ融合した結果、MTP 検証バッチ（`seq = 2..4`）に残っていた最大の不要コピー＆バリア源が **GatedDeltaNet の `QKVZ+BA` 結合射影出力の分割** でした。

- **`2× UD-Q4_K_M`（`inProjQKVZBAFused` `[seq, 12352]`）**: 30 層 × `split_columns4_vec4`（**30 ディスパッチ・30 フルバリア・120 一時バッファ確保／解放**）
- **`1× UD-IQ2_M`（`inProjQKVZFused` `[seq, 12288]` + `inProjBAFused` `[seq, 64]`）**: 30 層 × `split_columns_vec4` × 2（**60 ディスパッチ・60 フルバリア・120 一時バッファ確保／解放**）

Phase 32-3 の `gated_deltanet_conv_step_vec4.comp` にはすでに `qkvRowStride` / `rawARowStride` / `rawBRowStride` の Push Constant を先行組み込み済みだったため、残る唯一の消費側カーネル `gdn_rmsnorm_silu_mul.comp` へトークン毎ストライド参照を追加することで、MTP `seq = 2..4` の `QKVZ+BA` 結合出力を完全にゼロコピー化できます。

## 2. 設計と実装（新規 SPIR-V 0・追加 SMEM 0 B・追加バリア 0）

### 2.1 `gdn_rmsnorm_silu_mul.comp` 全 4 変種のストライド対応

既存 `Shaders/glsl/gdn_rmsnorm_silu_mul.comp`（`_vec4`, `_vec4_q81`, スカラー, `_q81` の全 4 変種・Lavapipe 互換）の Push Constant 末尾へ 2 個の `uint` を追加しました。

- `zHeadsPerToken`: `0` のときは従来の連続参照、非ゼロ時は `tok = row / zHeadsPerToken`, `head = row - tok * zHeadsPerToken` を算出。
- `zTokenStride`: トークン間の要素ストライド（`12352` または `12288`、いずれも 4 の倍数 = 16 B アライン維持）。
- `VEC4_WARP` 経路では `zRowVec = tok * (zTokenStride >> 2u) + head * 32u + lane` により 128-bit `vec4`（`LDG.E.128`）のまま結合バッファ内の `z` 列へ直接アクセスします。

### 2.2 `Qwen4GatedDeltaNet.swift` のゼロコピー配線と安全なフォールバック

- `ComputeBackend` へ `supportsStridedGatedDeltaNetConvStep`（`VulkanBackend` では `device.supportsWave32`）およびストライド対応の `rmsNormSiLUMul` / `rmsNormSigmoidMul` / `tryRMSNormSiLUMulLinear` オーバーロードを追加（既定実装は既存の連続経路へ安全フォールバック）。
- `Qwen4GatedDeltaNet.forward` にて `canUseStridedFused`（`(2...4).contains(seqLen)`・`deviceStateBox != nil`・`convKernelDim == 4`・`headKDim == 128`・`headVDim % 32 == 0`・Wave32 バックエンド）を満たす場合、`inProjQKVZBAFused`（`[seq, 12352]`）および `inProjQKVZFused`（`[seq, 12288]`）＋`inProjBAFused`（`[seq, 64]`）の出力を `splitLastDim*` せずそのまま `TensorView` スライス＋行ストライドとして `tryGatedDeltaNetConvRecurrence*` および `gdn_rmsnorm_silu_mul*` へ直結します。

## 3. 実測パフォーマンス（RTX 5060 Ti 16 GB・Windows Release）

### 3.1 `AMATSUBAME_GPU_TIMING=1` / `AMATSUBAME_PROFILE=1`（MTP `draft=3`）

| 構成・指標（`seq = 4`） | Phase 32-3 (`b8635de`) | **Phase 32-4（本 PR）** | 改善 |
| --- | ---: | ---: | ---: |
| `1× UD-IQ2_M` 毎検証 `split_columns_vec4` / フルバリア / 一時確保 | `60 発火 / 60 バリア / 120 確保` | **`0 / 0 / 0`** | **全廃!!** |
| `1× UD-IQ2_M` `seq=4` GPU sum / `waitMs` / CPU `gdn` | `18.62–18.98` / `14.53–14.87` / `0.8–0.9 ms` | **`18.33–18.47` / `14.20–14.24` / `0.5–0.6 ms`** | **GPU `-0.30〜-0.50 ms`・CPU `-0.3 ms`・計 `-0.7 ms/verify`** |
| `2× UD-Q4_K_M` 毎検証 `split_columns4_vec4` / フルバリア / 一時確保 | `30 発火 / 30 バリア / 120 確保` | **`0 / 0 / 0`** | **全廃!!** |
| `2× UD-Q4_K_M` `seq=4` CPU `gdn` / GPU 0 sum / `total` | `0.7–1.2 ms` / `10.18–10.64 ms` / `21.6–22.3 ms` | **`0.5–0.6 ms` / `6.79–6.97 ms` / `18.1–18.4 ms`** | **CPU `gdn` `-0.2〜-0.6 ms`（`tg16` `147.87→130.20 ms`）** |

### 3.2 Milestone 27（Phase 32 完了）クリーン Release 総合ベンチマーク（`f16` KV・出力 100% ビット完全一致）

| 構成・指標 | Phase 31-4 (`df047af`) | **Phase 32-4（Milestone 27 完了）** | Phase 32 累計改善・備考 |
| --- | ---: | ---: | --- |
| **`1× UD-IQ2_M` Prefill `pp64`** | `1,482.88 tok/s` (`43.16 ms`) | **`1,507.92 tok/s` (`42.44 ms`)** | **単機初の 1,500 tok/s 突破・過去最速!!** |
| **`1× UD-IQ2_M` Prefill `pp256`** | `2,652.64 tok/s` (`96.51 ms`) | **`2,705.79 tok/s` (`94.61 ms`)** | **`-1.90 ms`・単機初の 2,700 超 & 95 ms 切り!!** |
| **`1× UD-IQ2_M` Prefill `pp2048`** | `2,899.06 tok/s` (`706.44 ms`) | **`2,900.30 tok/s` (`706.13 ms`)** | **単機初の 2,900 tok/s 突破・過去最速!!** |
| **`1× UD-IQ2_M` Decode `tg64 @ d=64`** | `107.89 tok/s` (`9.27 ms/tok`, `583.93 ms`) | **`116.40–116.67 tok/s` (`8.57 ms/tok`, `539.96 ms`)** | **`+8.78 tok/s` (+8.14%・`-43.97 ms`・初の 116 超!!)** |
| **`1× UD-IQ2_M` 長文 `tg64 @ d=2048`** | *(旧最速 `97.44 tok/s`, `10.26 ms/tok`)* | **`107.05 tok/s` (`9.34 ms/tok`, `588.49 ms`)** | **`+9.61 tok/s` (+9.86%・単機 2K 初の 107 超!!)** |
| **`1× UD-IQ2_M` MTP `d=3 tg64 / tg128`** | `113.01 tok/s` (`557.45 ms`, Phase 32-1) | **`113.76 tok/s` (`553.79 ms`, `19.78 ms/verify`) / `tg128`: `124.41 tok/s`** | **Phase 32-3 比 `-4.77 ms`・64/64 ビット完全一致** |
| **`2× UD-Q4_K_M` Prefill `pp64`** | `1,088.86 tok/s` (`58.78 ms`) | **`1,092.43 tok/s` (`58.59 ms`)** | **`llama.cpp` Vulkan 比 140.3%・過去最速!!** |
| **`2× UD-Q4_K_M` Prefill `pp2048`** | `4,544.01 tok/s` (`450.70 ms`) | **`4,582.25 tok/s` (`446.94 ms`)** | **`llama.cpp` Vulkan 比 198.1%・過去最速!!** |
| **`2× UD-Q4_K_M` Prefill `pp4096`** | `4,002.06 tok/s` (`1,023.47 ms`) | **`4,014.42 tok/s` (`1,020.32 ms`)** | **`llama.cpp` Vulkan 比 193.9%・過去最速!!** |
| **`2× UD-Q4_K_M` MTP `d=3 tg64 / tg128 / 4K`** | `156.91 tok/s` (`401.50 ms`) | **`159.16–163.92` / `173.48` / `4K`: `161.31 tok/s` (47/47 100% 受諾)** | **64/64 非投機ビット完全一致!!** |

## 4. テスト・検証

- `Shaders/compile.sh` ＆ `Shaders/compile.sh --check`（381 SPIR-V `glslc -O`＋`spirv-val`＋SHA-256 マニフェスト一致、新規 SPIR-V 0）
- 新規 `Phase32GDNStridedZeroCopyTests`（`extraCols = 0, 2*numVHeads` × `seqLen = 2, 3, 4` × `SiLU / Sigmoid` × FP32 & Q8_1 融合 Linear）：全ケース **`0.0` ビット完全一致**（Vulkan Validation Layer エラー 0）
- `Phase32GDNConvStepFusionTests`・`VulkanQwen4ParityTests`・全 MTP / Speculative テスト通過（Validation エラー 0）
- `swift format lint --strict`・`git diff --check`
