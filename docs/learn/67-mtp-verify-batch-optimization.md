# 67. MTP 投機的デコード検証バッチ（`seq = 2..4`）専用カーネル最適化

> 対象 PR: **PR #116（Phase 11-4）**
> 関連ファイル:
> [linear_q8_0_vec1_2col_vec4.comp](../../Shaders/glsl/linear_q8_0_vec1_2col_vec4.comp),
> [linear_q8_0.comp](../../Shaders/glsl/linear_q8_0.comp),
> [split_columns.comp](../../Shaders/glsl/split_columns.comp),
> [gated_deltanet_step.comp](../../Shaders/glsl/gated_deltanet_step.comp),
> [kv_cache_append.comp](../../Shaders/glsl/kv_cache_append.comp),
> [VulkanBackend.swift](../../Sources/AmatsubameVulkan/VulkanBackend.swift),
> [VulkanIndirectMoE.swift](../../Sources/AmatsubameVulkan/VulkanIndirectMoE.swift),
> [HyperConnection.swift](../../Sources/AmatsubameModel/HyperConnection.swift),
> [Qwen4Cache.swift](../../Sources/AmatsubameModel/Qwen4Cache.swift),
> [Qwen4GatedDeltaNet.swift](../../Sources/AmatsubameModel/Qwen4GatedDeltaNet.swift)

---

## 1. 背景: なぜ MTP 検証バッチ（`seq = 2..4`）は単発 Decode ほど効率が出ていなかったのか

`Qwen4-35B-A3B` は Multi-Token Prediction（MTP）ドラフト層を内蔵しており、`draft = K`（通常 `K = 2..3`）の投機的デコードでは 1 回の本体フォワードで `seqLen = K + 1`（`2..4` トークン）を一括検証します。

理論上、量子化重み（約 16 GiB の活性パラメータ）の読み込みを `seq = 4` トークン間で共有できるため、検証バッチ 1 回の所要時間は単発 Decode（`seq = 1`、`11.9 ms`）に近いはずでした。しかし Phase 11-3 時点（`main` `247dd8e`）では、2× RTX 5060 Ti で `seq = 4` 検証 1 ステップあたり **`29.99 ms/verify`**（多様・高棄却系列では **`39.55 ms/verify`**）を要していました。

`AMATSUBAME_GPU_TIMING=1` で GPU タイムスタンプを分解した結果、**Decode（`seq == 1`）専用高速経路と Prefill（`seq >= 16`）専用 CoopMat 経路の谷間（`seq = 2..4`）** に 5 つの明確なボトルネックが潜んでいることが判明しました。

| # | ボトルネック（`main` 時点・`seq = 4`） | 実測コスト | 根本原因 |
| --- | --- | ---: | --- |
| 1 | **`HyperConnection` 残差注入 `[4×8192]` の 1-WG 滞留** | **`~3.6 ms/verify`** | `downInjectFusedWeight [260×8192]` が `seqLen == 1` 限定だったため、`seq >= 2` で `[256×8192]`（64 WG）＋`[4×8192]`（**1 WG / 36 SM**）へ分離。直後の `hc_up` がデータ依存なしに先行起動し、1 SM 上で 50 µs 居残る `[4×8192]` の完了待ちが `hc_up` 側へ露呈していた |
| 2 | **GDN 再帰状態スナップショット採取＋棄却ロールバック** | **`1.6〜2.5 ms/verify`** | `for t in 0..<seqLen` で 30 層 × 4 回 `gated_deltanet_step` ＋ 30 層 × 3 回 `kv_cache_append`（32-bit スカラーコピー・各 2 MiB）を発行（**計 840 MiB/verify・210 ディスパッチ**）。さらに棄却時は 30 層 × 2 MiB の復元コピーが追加発生 |
| 3 | **非間接 `Q8_0` の `dp4a` + `quantize_q8_1` 過剰発行** | **`~0.8 ms/verify`** | `rows = 4` でも `dp4a` を選択し、`quantize_q8_1` を 420 回（`1.58 ms`）＋フルバリアを発行していた |
| 4 | **`hc_up` 融合カーネル `hc_up_4warp` の重み 4 回重複読込** | **`~1.4 ms/verify`** | `seq = 2..4` で `groupCountY = seqLen` 起動となり、81 箇所の `[8192×256]`（2.23 MiB）を最大 4 回重複読込していた |
| 5 | **MoE `dp4a_grouped_id` の `moe_group_tiles` 二重実行** | **`~0.3 ms/verify`** | `seq = 2..15` の `forwardIndirectMoERoutedPrefill` が Gate+Up と Down で `moe_group_tiles` を別々に 2 回実行（+40 ディスパッチ/verify） |

---

## 2. 設計と実装（5 本柱の最適化）

### 2.1 `linear_q8_0_vec1_2col_vec4_r4` ＋ `HyperConnection` 結合重み `[260×8192]` 全 `seqLen` 統合

1. **`HyperConnection.mix`（[HyperConnection.swift](../../Sources/AmatsubameModel/HyperConnection.swift)）**:
   - `downInjectFusedWeight [260, 8192]` を `seqLen == 1` 限定から **全 `seqLen`** へ拡張しました。
   - `seqLen == 1` は従来通りゼロコピー `byteOffset` スライス（ディスパッチ増ゼロ）、`seqLen >= 2` は 1 回の `linear` 後に軽量カーネル `split_columns`（[split_columns.comp](../../Shaders/glsl/split_columns.comp)、`4 KiB` 分割・`< 1 µs`）で `[seqLen, 256]` と `[seqLen, 4]` へ分離します。
   - これにより、MTP 検証（`seq = 2..4`）だけでなく **Prefill（`pp64` / `pp256` / `pp2048`）の 1-WG `[4×8192]` 滞留も同時に解消** されました。
2. **`linear_q8_0_vec1_2col_vec4_r4`（[linear_q8_0_vec1_2col_vec4.comp](../../Shaders/glsl/linear_q8_0_vec1_2col_vec4.comp) `-DBATCH4`）**:
   - `rows == 1` 専用カーネルを一切変更せず（`tg64` 回帰リスク 0）、`rows = 2..4`・`outFeatures <= 512` 向けの `#ifdef BATCH4` バリアントを追加しました。
   - 1 Workgroup = 256 スレッド（8 ワープ）で隣接 2 列の `Q8_0` 重みを `subgroupShuffle` 3 ロードで 1 回だけ読み込み、最大 4 行分の入力 `x` へ同時適用します。
   - 対象: `hc_down_inject [260×8192]`（130 WG × 8 ワープ = 1,040 ワープ）・`Shared Expert gate/up [512×2048]`・`Attn k/v [512×2048]`・`GDN in_proj_a/b [32×2048]`。

### 2.2 非間接 `Q8_0` の `rows = 2..7` 向け `linear_q8_0_vec4` 化＋`subgroupShuffle` 3 ロード導入

- [linear_q8_0.comp](../../Shaders/glsl/linear_q8_0.comp) の `rCount = 2..4` 経路へ `gl_SubgroupSize == 32u` 時の `subgroupShuffle` 共有を導入し、1 ペア（64 重み）あたりのグローバルロード回数を **5 回 → 3 回** へ削減しました（`rCount == 1u` と同等化）。
- [VulkanIndirectMoE.swift](../../Sources/AmatsubameVulkan/VulkanIndirectMoE.swift) の `dp4aLinearKernelName` で、非間接 `.baselineQ80` の `dp4a` 下限を `rows >= 4` から **`rows >= 8`** へ引き上げました。これにより `seq = 2..4` で `quantize_q8_1` 呼び出しが **420 回 → 44 回（MoE 入力のみ、9.5× 削減）** になりました。
- あわせて [VulkanBackend.swift](../../Sources/AmatsubameVulkan/VulkanBackend.swift) の `hyperConnectionUpSigmoidMulMean` は `seqLen == 1` のみ融合カーネルを使い、`seqLen >= 2` は 2,048 WG で飽和し重みを 1 回だけ読む `linear_q8_0_vec4` 経路へ委譲しました。

### 2.3 1 ディスパッチ多ステップ GDN スナップショット（`gated_deltanet_step_snap`）＋ O(1) スワップロールバック

GatedDeltaNet（30 層）の 1 層あたり再帰状態 $S \in \mathbb{R}^{32 \times 128 \times 128}$ は **2.00 MiB** です。従来の `seq = 4` 検証では 1 層あたり:

$$\text{従来トラフィック} = 4 \times (2\text{R} + 2\text{W}) + 3 \times (2\text{R} + 2\text{W}) = 28\text{ MiB / 層} \quad (30\text{ 層で } 840\text{ MiB})$$

を消費していました。PR #116 では [gated_deltanet_step.comp](../../Shaders/glsl/gated_deltanet_step.comp) に `#ifdef CAPTURE_SNAPSHOTS` バリアント（`gated_deltanet_step_snap`）を追加し、1 回のディスパッチで:

1. `state`（2 MiB）をレジスタ `s0..s7` へ **1 回だけ** ロード。
2. `t = 0 ..< seqLen` をレジスタ上で連続実行し、`t + 1 < seqLen` の直後にレジスタから直接 `snap0 / snap1 / snap2` へ書き出す。
3. ループ終了後に最終状態を `state` へ書き出す。

$$\text{最適化後トラフィック} = 2\text{R} + 4 \times 2\text{W} = 10\text{ MiB / 層} \quad (30\text{ 層で } 300\text{ MiB、}\mathbf{2.8\times\text{ 削減}})$$

さらに [Qwen4Cache.swift](../../Sources/AmatsubameModel/Qwen4Cache.swift) の `DeltaNetDeviceStateBox.restoreAllFromSnapshot(slotIndex:)` を、30 層 × 2 MiB の GPU コピーから **`states[layer]` と `snapshots[layer][slotIndex]` の O(1) バッファポインタ交換（コピー 0 バイト・`0.000 ms`）** へ刷新しました。残る `convHistory`（96 KiB）および KV キャッシュ追記には 128-bit `uvec4` コピー（`kv_cache_append_vec4`）を適用しています。

### 2.4 `forwardIndirectMoERoutedPrefill`（`seq = 2..15`）の `tilesBuf` 共有

[VulkanIndirectMoE.swift](../../Sources/AmatsubameVulkan/VulkanIndirectMoE.swift) の `forwardIndirectMoERoutedPrefill` において、`seqLen = 2..15`（`dp4a_grouped_id` 経路）でも PR #113 の CoopMat 経路と同様に `moe_group_tiles` を層あたり **1 回のみ** 実行し、生成した `tilesBuf` を Gate+Up 融合カーネルと Down カーネルで共有するよう統一しました（-40 `moe_group_tiles` ディスパッチ＋バリア/verify）。

---

## 3. 実測検証で不採用とした設計（学びの記録）

実装・プロファイル過程で以下 3 案も RTX 5060 Ti 実機で計測しましたが、いずれも逆効果だったため不採用としリポジトリへ残していません。

1. **`hc_up_sigmoid_mul_mean_q8_0_4warp_r4` / `_r4`（4 行ループ版融合 HC Up）**:
   - Workgroup 数が `1,024`（または `512`）へ減少し、ワープ内で `for r = 0..3` の直列 `subgroupAdd`＋`exp()`＋共有メモリバリアが律速。`linear_q8_0_vec4`（2,048 WG・バリア 0）に対し `-24.7 ms` 劣後。
2. **`hc_up_sigmoid_mul_mean_q8_0_4warp_batch`（4 KiB SMEM `sX[4][64]` 共有版）**:
   - 共有メモリへの `sX` ロード＋2 回バリアのオーバーヘッドが `draft=2` で `+22 ms` 悪化。実は `hc_up` が遅く見えていた主因は直前の 1-WG `[4×8192]` 滞留であり、それを解消した後は非融合 `linear_q8_0_vec4[8192×256]` が `5.59 → 1.94 ms`（2.9× 高速）まで短縮した。
3. **非間接 K-Quant（MTP ドラフト層 `Q5_K`）の `rows == 1` `dp4a` 有効化**:
   - `quantize_q8_1` 起動コストと相殺し `0.85 ms` vs `0.86 ms` で中立のため、`rows >= 4` を維持。

---

## 4. 実機クリーンベンチマーク（2× / 1× RTX 5060 Ti・`f16` KV・同日 A/B 比較）

- **環境**: Windows・2× / 1× RTX 5060 Ti 16 GB（フルブースト）・`unsloth/Qwen4-35B-A3B-GGUF` `UD-Q4_K_M`・Release ビルド・診断用環境変数すべて解除・`--kv-precision f16`

| シナリオ | `main` (`247dd8e`) | **PR #116** | **改善幅** |
| --- | ---: | ---: | ---: |
| **2× GPU `pp64` MTP `draft=3`** *(18 verify, 同一系列)* | `539.90 ms` (`116.69 tok/s`, `29.99 ms/verify`) | **`481.13 ms` (`130.94 tok/s`, `26.73 ms/verify`)** | **`-58.77 ms` / `-3.26 ms/verify` (+12.2%)** |
| **2× GPU `pp64` MTP `draft=2`** *(23 verify, 同一系列)* | `571.19 ms` (`110.30 tok/s`, `24.83 ms/verify`) | **`526.83 ms` (`119.58 tok/s`, `22.91 ms/verify`)** | **`-44.36 ms` / `-1.92 ms/verify` (+8.4%)** |
| **2× GPU `pp256` MTP `draft=3`** *(多様・高棄却系列)* | `39.55 ms/verify` (`1,423.6 ms / 36`) | **`34.51 ms/verify`** (`1,104.3 ms / 32`, `57.05 tok/s`) | **`-5.04 ms/verify` (-12.7%)** |
| **2× GPU `pp2048` Prefill** *(副次改善)* | `1,088.73 ms` (`1,881.09 tok/s`) | **`1,058.09 ms` (`1,935.57 tok/s`)** | **`-30.64 ms` (+2.9%)** |
| **1× GPU 16 GB `pp64` MTP `draft=3`** *(18 verify, 同一系列)* | `814.68 ms` (`77.33 tok/s`, `45.26 ms/verify`) | **`773.34 ms` (`81.46 tok/s`, `42.96 ms/verify`)** | **`-41.34 ms` / `-2.30 ms/verify` (+5.3%)** |

`AMATSUBAME_GPU_TIMING=1` での `seq = 4` 主要内訳変化:
- `hc_up` / `linear_q8_0_vec4[8192×256]`（直前 `[4×8192]` 滞留解消込み）: `5.59 ms → 1.94 ms`（**-3.65 ms**）
- `kv_cache_append`（GDN 2 MiB スナップショット撤廃＋128-bit 化）: `1.81 ms → < 0.13 ms`（**> 12× 削減**）、`gated_deltanet_step_snap`: `0.16 ms`（17 層）
- `quantize_q8_1`: `1.58 ms (420 回) → 0.14 ms (44 回)`（**11× 削減**）
- `moe_group_tiles`: top-12 圏外（`-40 ディスパッチ/verify`）
