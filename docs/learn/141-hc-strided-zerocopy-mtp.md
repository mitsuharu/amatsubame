# 141. Hyper-Connections `seq = 2..4` ゼロコピー結合出力による 80 回 `split_last_dim`・フルバリア撤廃（Phase 32-1 / Milestone 27）

## 1. 背景と狙い

Phase 31 完了後の `AMATSUBAME_PROFILE=1` プロファイルから、MTP 投機的デコードの検証バッチ（`seqLen = 2..4`）では、`HyperConnection.mix` の結合射影 `combined = normed @ W_down_inject`（形状 `[seqLen, 260]`、`hcLowrank = 256` + `hcCount = 4`）を後段カーネルへ渡すために、**1 検証ステップあたり 80 回（40 層 × Attn/MLP）の `split_columns_vec4` ディスパッチ・80 回のフルパイプラインバリア・160 回の一時バッファ確保／解放** が発生していることが判明しました。

- `seqLen == 1`（通常 Decode）では `combined` バッファの先頭 `[1, 256]` と末尾 `+1024 B` の `[1, 4]` をゼロコピー `TensorView` スライスで共有できていましたが、`seqLen = 2..4` では行間のストライドが `256` / `4` ではなく **`260` 要素（`65 × vec4`, 16B アライン維持）** になるため、`splitLastDim` で連続バッファ `dRaw [seq, 256]` と `iRaw [seq, 4]` へコピーしていました。

## 2. 設計と実装（新規 SPIR-V 0・追加 SMEM 0 B）

### 2.1 6 シェーダーへの行ストライド Push Constant 追加

`combined` の 1 行長 `260` 要素は 4 の倍数（`260 / 4 = 65`）であるため、全行の先頭（`t * 260`）も末尾インジェクト重み（`t * 260 + 256`）も **16 バイト（`vec4`）アラインを完全に維持** します。

そこで以下の既存 6 シェーダー（9 SPIR-V 変種）に各 1 個の `uint` Push Constant（`xRowStride4` または `injectRowStride`）を追加し、ゼロコピーで `combined [seqLen, 260]` を直接参照可能にしました。

- **`hc_up_sigmoid_mul_mean_q8_0_q81.comp` / `hc_up_sigmoid_mul_mean_q6_k_q81.comp` / `hc_up_sigmoid_mul_mean_q8_0.comp`（`_4warp` 含む）/ `hc_up_sigmoid_mul_mean_q6_k.comp`**:
  - `xRowStride4`（通常 `inFeatures / 4 = 64`、ゼロコピー結合時 `260 / 4 = 65`）を追加し、`row * xRowStride4` で `combined` の前半 256 列を直接読込・インライン `SiLU(x * 0.25)` 適用。
- **`hc_stream_inject_rmsnorm.comp`（`_vec4` / `_vec4_ms4` 含む）/ `hc_stream_inject.comp`**:
  - `injectRowStride`（通常 `hcCount = 4`、ゼロコピー結合時 `260`）を追加し、`injectWeightOffset (= 256) + t * injectRowStride + s` で `combined` の後半 4 列を直接読込。

### 2.2 `ComputeBackend` / `HyperConnection.swift` の安全なフォールバック配線

- `ComputeBackend` へ `hyperConnectionUpSigmoidMulMeanWithQ81Strided` / `tryHyperConnectionUpSigmoidMulMeanStrided`、および `injectionWeightRowStride` 付き `hyperConnectionStreamInject` / `hyperConnectionStreamInjectAndRMSNorm` を追加（既定実装は `nil` / `false` またはストライド参照へ安全フォールバック）。
- `HyperConnection.mix` は `(2...4).contains(seqLen) && deferInjectActivation` 時にまずゼロコピーストライド経路を試行し、成功時は `combined.buffer` の所有権を `HyperConnectionMixResult.injectionWeights`（`byteOffset = +256*4`, `injectionWeightRowStride = 260`）へ委譲して `splitLastDim` と 2 本の一時バッファ確保を完全スキップします。非 Wave32 環境（Lavapipe）や CPU バックエンドでは従来どおり `splitLastDim` 経路へ自動フォールバックします。

### 2.3 実機 A/B で排除した代替案（Why Not）

- **`gqa_attention_gqa8_coopmat.comp` の `shared uvec4 sKV[32 * 33]`（`STS.128` 化）**:
  - `2× UD-Q4_K_M pp4096` で `gqa_attention_gqa8_coopmat_sparse_q8`（`79.86 → 84.14 ms`, `+4.28 ms`）および `f16`（`69.77 → 70.99 ms`, `+1.22 ms`）の双方で退行。`uvec4` 構築に伴う同時生存レジスタ増（+4 レジスタ）と `coopMatLoad` の `uvec4` 要素型 lowering 負荷により占有率が低下するため不採用とし、Phase 30-1 の既存実装を維持しました。

## 3. 実測パフォーマンス（RTX 5060 Ti 16 GB・Windows Release）

| 対象・指標（`pp64`, `f16` KV, `MTP draft=3`） | Phase 31-4 (`df047af`) | **Phase 32-1（本 PR）** | 改善 |
| --- | ---: | ---: | ---: |
| 1 検証ステップあたり `split_columns_vec4` 発火／フルバリア | `80 回` | **`0 回`** | **`-80 発火・-80 バリア・-160 確保`** |
| `1× UD-IQ2_M` `seq=4` CPU `hc` 記録時間 | `1.4–1.5 ms` | **`0.8–1.0 ms`** | **`-0.5 ms` (-35%)** |
| `1× UD-IQ2_M` `seq=4` 定常ステップ合計 (`PROFILE`) | `18.2–19.5 ms` | **`17.2–17.9 ms`** | **`-1.0 ms/verify`** |
| `1× UD-IQ2_M` `tg64` (`MTP d=3`, クリーン Release) | *(28 verify)* | **`113.01 tok/s` (`557.45 ms`, `19.91 ms/verify`)** | **トークン 100% 一致** |
| `2× UD-Q4_K_M` `seq=4` CPU `hc` 記録時間 | `1.3–1.7 ms` | **`0.7–0.9 ms`** | **`-0.7 ms` (-45%)** |
| `2× UD-Q4_K_M` `seq=4` GPU 1 `waitMs` | `10.46 ms` | **`9.15 ms`** | **`-1.31 ms/verify`** |
| `2× UD-Q4_K_M` `tg64` (`MTP d=3`, クリーン Release) | `156.91 tok/s` (`401.50 ms`) | **`156.84–163.92 tok/s` (`384.34–401.68 ms`, `6.10 ms/tok` 最速!!)** | **64/64 非投機ビット完全一致・初 160 超!!** |

## 4. テスト・検証

- `Shaders/compile.sh` ＆ `Shaders/compile.sh --check`（379 SPIR-V `glslc -O`＋`spirv-val`＋SHA-256 マニフェスト一致）
- 新規 `Phase32HCStridedZeroCopyTests`（`hiddenSize=2048`, `rowStride=260`, `seqLen=2..4`, `Q8_0`/`Q6_K`）：全 6 カーネルの FP32 / Q8_1 / StreamInject / StreamInjectAndRMSNorm が `splitLastDim` 参照実装と **`0.0` ビット完全一致**（Vulkan Validation Layer エラー 0）
- 既存 `Phase28MTPHCUpQ81FusionTests`・`Phase22/24/27/28` MTP テスト群・`VulkanQwen4ParityTests`（計 30 テスト全通過・Validation エラー 0）
- `swift format lint --strict`（LF 正規化）・`git diff --check`
