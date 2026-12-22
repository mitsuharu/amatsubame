# 41. マルチ GPU MTP Speculative Decoding のゼロ同期・GPU 常駐パイプライン最適化

## 概要

Qwen4-35B-A3B には公式の 1 層 Multi-Token Prediction（MTP、`mtp.layers.0.*`）が組み込まれており、2× RTX 5060 Ti 実機では `--speculative --draft-tokens 3` で **受理率 63〜67%（`2.8〜2.9 tok/step`）** という高い的中率が得られます。
しかし PR #64 時点の計測では、1 回の「ドラフト 3 トークン＋検証 4 トークン」サイクルが **`48.3 ms`** かかっていたため、実効 Decode 速度は `59.24 tok/s` に留まり、通常 Decode（`59.76 tok/s`）を上回れていませんでした。

`AMATSUBAME_PROFILE=1 AMATSUBAME_GPU_TIMING=1` によるボトルネック分解の結果、GPU の純粋な演算時間ではなく **4 つの同期・転送・ディスパッチオーバーヘッド** が約半分の時間を占めていることが判明しました。本 PR ではこれらを一掃し、投機的デコードの理論ゲインを引き出します。

---

## 実機プロファイルで判明した 4 大ボトルネックと解決策

### 1. `Qwen4PLELayer` の検証時 CPU フォールバック（GPU 0 で毎ステップ 4 回の追加同期）

- **原因**: `Qwen4PLELayer.forward` は `stepCheckpoints != nil`（投機的検証バッチ）のとき GPU 常駐パスを諦めてホストへ `convHistory` とゲート計算中間値を読み戻しており、GPU 0 で `submits=5, waits=5`（通常 1 回のところ 5 回）のフェンス待機が発生していました。
- **解決**: `ple_dilated_conv_silu_add.comp` に `xOffset / rOffset / yOffset` を追加し、`PLEDeviceStateBox` に `DeltaNetDeviceStateBox` と同様の `captureSnapshot` / `restoreAllFromSnapshot`（GPU→GPU コピー）を実装。検証バッチ時も 1 トークンずつゼロコピービューで GPU 更新＋スナップショット採取を行い、棄却時のロールバックは CPU 側の `previousTokens`（2 要素）と GPU 側の `convHistory` を完全同期させます。

### 2. `Qwen4GatedDeltaNet` 検証バッチの `gatherRows` 308 回＋`copyTensorSlice` 120 回

- **原因**: 30 層の GatedDeltaNet 検証ループ（`seqLen = 4`）が、各トークン行を取り出すたびに `gatherRows` × 3（ステージングアップロード＋ディスパッチ、計 308 回）と出力書き戻し `copyTensorSlice`（計 120 回）を発行していました。
- **解決**: `causal_conv1d_silu.comp`（`xOffset / yOffset`）と `gated_deltanet_step.comp`（`convOffset / outOffset`）に要素オフセットを追加し、`TensorView(byteOffset:)` のゼロコピースライスを直接渡すことで、`gatherRows`・`stepCore` コピー・一時バッファ確保をすべてゼロにしました。

### 3. 全語彙ロジット転送（7.0 MB/step）と CPU argmax

- **原因**: Greedy 投機デコードでも `lm_head` の出力（語彙 248,320 × FP32 = 約 993 KB/行）を検証側 4 行（`4.0 MB`）＋ドラフト側 3 行（`3.0 MB`）= **合計 `7.0 MB/step`** PCIe 経由でホストへダウンロードし、さらに `Array(targetLogits[...])` のコピーと CPU 上の 100 万要素 argmax を実行していました。
- **解決**: `Shaders/glsl/argmax_rows.comp`（1 Workgroup = 1 行、同値時は最小インデックス採用で `TokenSampler.argmax` と厳密一致）と `ComputeBackend.argmaxRows` を実装。Greedy 時は **4 バイト/行（検証 16 B、ドラフト 4 B）** のみ転送します。

### 4. `Qwen4MTP` の `finalHyper` 毎ステップ往復と途中フラッシュ

- **原因**:
  - Prefill 後に `promptHidden`（`64 × 8192 × 4B = 2 MB`）を GPU 1 → CPU へダウンロードし、直後の `warmUp` で再度 GPU 1 へ `2 MB` アップロードしていました。
  - 各ドラフトステップで `lmHead` の前に `finalHyper`（`32 KB`）をダウンロード（同期 #1）し、`lmHead` 後に `logits`（`993 KB`）をダウンロード（同期 #2）する 2 段同期が発生していました。
  - MTP 層の `HyperConnection.mix` で `deferInjectActivation: true` が未指定でした。
- **解決**: `Qwen4MTPModule.forwardDevice` と `Qwen4MTPDrafter.{warmUpDevice, proposeDevice, commitAcceptedDevice}` を実装し、`hiddenStates` を GPU 1 に常駐させたままゼロコピースライスで Prefill ウォームアップ・連続ドラフト・検証・全受理補完を完結。加えて `kv_cache_append.comp` にも `srcKOffset / srcVOffset` を追加し、Prefill 末尾 1 行退避も GPU→GPU コピーのみで完結させました。

---

## 実機計測結果（2× RTX 5060 Ti 16 GB、`Qwen4-35B-A3B` UD-Q4_K_M）

| 条件 | PR #63 | PR #64 | PR #65（本 PR） | PR #64 比 |
| --- | ---: | ---: | ---: | ---: |
| Speculative `64/64` (`--draft-tokens 3`) Prefill（3 回平均） | `170.54 tok/s`（`375.29 ms`） | `195.77 tok/s`（`326.91 ms`） | **`317.43 tok/s`**（`201.62 ms`） | **+62.1%** |
| Speculative `64/64` (`--draft-tokens 3`) Decode（3 回平均） | `56.63 tok/s`（`17.66 ms/tok`） | `59.24 tok/s`（`16.88 ms/tok`） | **`75.02 tok/s`**（`13.33 ms/tok`、最高 `75.32`） | **+26.6%** |
| Speculative `64/64` (`--draft-tokens 1`) Decode | — | — | `68.75 tok/s`（`14.55 ms/tok`、受理率 `85.29%`） | — |
| Speculative `64/64` (`--draft-tokens 2`) Decode | — | — | `65.30 tok/s`（`15.31 ms/tok`、受理率 `67.92%`） | — |
| 通常 `64/64` Prefill / Decode（回帰確認） | `257.77` / `59.55 tok/s` | `343.84` / `59.76 tok/s` | `344.78` / `59.63 tok/s` | 回帰なし |

### プロファイル指標の変化（検証バッチ `seq=4`、`AMATSUBAME_PROFILE=1`）

- **1 検証ステップ時間（`[profile seq=4]`）**: `39.0 ms → 29.5 ms`（**-24.4%**）
- **PLE 時間**: `2.3〜4.1 ms → 0.1 ms`（GPU 0 同期回数 `5 → 2`、`downloadKB` `544 → 128 KB`）
- **GPU 1 ロジット転送量**: `4,008 KB → 0.016 KB`（16 バイト、**250,000 分の 1**）
- **`gather_scatter_rows` 呼び出し回数**: `308 回 → 0 回`
- **通常 Decode 比**: `59.63 tok/s → 75.02 tok/s`（**+25.8% の実効高速化**を達成）
