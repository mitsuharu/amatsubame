# 96. GatedDeltaNet & Causal Conv1D の Prefill 最適化（レジスタ・スライディングウィンドウ & 実機 A/B 比較）

## 1. ボトルネックの分析

`Qwen4-35B-A3B` の 40 層のうち 30 層を占める GatedDeltaNet ブロックでは、`causal_conv1d_silu.comp`（計 `4.18 ms/chunk`）と `gated_deltanet_step.comp`（計 `7.08 ms/chunk`）の 2 カーネルが非 GEMM 時間の中心でした。

1. **`causal_conv1d_silu.comp`（`kernelSize = 4, histLen = 3`）の 8× 冗長グローバル読込＆動的配列スピル**:
   - 従来の汎用ループは `float prevHist[16]` の動的添字アクセスによるローカルメモリスピルを起こしつつ、毎トークン `t` で `xData[t-3..t]` を 4 回、`wData[0..3]` を 4 回の **計 8 回グローバルメモリから再読込**していました。
   - さらに終了時の `histData` 更新でも `xData` を再読込していました。
2. **`gated_deltanet_step.comp` のトークン毎 6 回 `barrier()` と 128 スレッド重複 SFU 演算**:
   - 1 トークンごとに 6 回のワークグループ `barrier()`（`seq=256` で 1,536 回）を実行し、さらに全 128 スレッドが同一ヘッドの `decay`/`beta`（`exp`/`log`）を重複計算していました。

## 2. 実装した最適化（汎用 Vulkan 1.2/1.3 準拠・全ベンダー有効）

1. **`causal_conv1d_silu.comp` の明示レジスタ・スライディングウィンドウ（通常 & `CAPTURE_SNAPSHOTS` 両対応）**:
   - `kernelSize == 4u && histLen == 3u` 時に重み `w0..w3` と直近履歴 `h0..h2` を明示レジスタへ常駐させ、ループ内では `xCur` を **1 回だけロード** して `h0 = h1; h1 = h2; h2 = xCur;` でシフト。
   - 毎トークンのグローバル読込を **8 回 → 1 回（1/8）** へ削減し、動的配列スピルと末尾の `xData` 再読込も完全排除しました。
2. **`gated_deltanet_step.comp` の 4 トークン先読み L2 正規化・共有 `decay/beta`・二重バッファ化**:
   - Wave32 高速経路で 4 トークン単位に `Q/K` L2 正規化を一括実行し、`decay/beta` を 4 スレッドのみで計算（SFU 演算 1/32）。
   - `sWarpKv[4][32]` とピンポン `sWarpOut[2][4][32]` の分離により、ワークグループ `barrier()` を **6 回 → 2.75 回/tok（-54%）** へ削減しました。

## 3. 実機 A/B 反証ログ（Warp-K 並列 2 案の不採用理由）

`gated_deltanet_step` で `barrier()` を完全ゼロ化するため、1 ワープが `K=128` 全域を `subgroupAdd` で処理する Warp-K 並列 2 案も実機（2× RTX 5060 Ti）で A/B 計測しましたが、以下の理由で明確に不採用としました。

| 方式 | `gated_deltanet_step` (GPU 0+1, `pp256`) | 不採用 / 採用理由 |
| --- | ---: | --- |
| **dv コアレス 32 列/WG ＋ 4 tok 先読み（採用）** | **`7.04 ms`** (`3.94 + 3.10`) | `Q/K` を 32 `dv` 列で共有読込し、SIMD 32 並列 FMA で高効率 |
| Warp-K 並列 8 列/warp（128 WG・不採用） | `16.95 ms` (`9.52 + 7.43`) | 16 回/tok の `subgroupAdd`（80 Shuffle/tok）＋`Q/K` 4× 重複読込が律速 |
| Warp-K 並列 1 列/warp（1,024 WG・不採用） | `29.38 ms` (`16.56 + 12.82`) | 4,096 ワープが `Q/K` を重複読込（1 GB/chunk 帯域増幅） |

## 4. 実測結果（Windows 2× RTX 5060 Ti 16 GB・Release・`f16` KV・クリーン条件・100% ビット一致）

| 指標 | Phase 20-2（PR #166） | **Phase 20-3（本 PR）** | 改善幅 | 対 `llama.cpp b13559` Vulkan |
| --- | ---: | ---: | ---: | ---: |
| `causal_conv1d_silu`（GPU 0+1, `pp256`） | `4.18 ms` (`2.32 + 1.86`) | **Top 12 から完全消滅** (`< 1.5 ms/GPU`) | **大幅短縮** | — |
| **Prefill `pp256`** | `151.1 ms` (`1,694.5 tok/s`) | **`142.6 ms` (`1,795.2 tok/s`)** | **+5.9% (`-8.5 ms`)** | **94.7%** |
| **Prefill `pp2048`** | `744.0 ms` (`2,752.6 tok/s`) | **`702.3 ms` (`2,916.2 tok/s`)** | **+5.9% (`-41.7 ms`)** | **126.1%（圧勝!!）** |
| **Prefill `pp4096`** | `1,639.3 ms` (`2,498.6 tok/s`) | **`1,407.2 ms` (`2,910.7 tok/s`)** | **+16.5% (`-232.1 ms`)** | **140.6%（圧勝!!）** |
