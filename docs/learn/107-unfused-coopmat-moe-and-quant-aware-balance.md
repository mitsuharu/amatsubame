# 107. 非融合 CoopMat MoE Gate/Up 並列化・分岐レス K-Quant・量子化コスト重み付き 2× GPU 層均衡（Phase 23-3）

> **対応 PR**: Phase 23-3（PR #179）
> **対象環境**: Windows + 2× / 1× NVIDIA GeForce RTX 5060 Ti 16 GB（Vulkan 1.4 / `VK_KHR_cooperative_matrix`）
> **前提知識**: [100-prefill-pipeline-balance-and-hc-inject.md](100-prefill-pipeline-balance-and-hc-inject.md), [103-moe-coopmat32-iq4xs-q6k-optimization.md](103-moe-coopmat32-iq4xs-q6k-optimization.md), [105-mtp-draft-q4k-lmhead-and-branchless-kquant.md](105-mtp-draft-q4k-lmhead-and-branchless-kquant.md)

---

## 1. 動機とボトルネック分析

Phase 23-2 完了後の `AMATSUBAME_GPU_TIMING=1` 実測で、`2× RTX 5060 Ti`（`Qwen4-35B-A3B-UD-Q4_K_M`）の Prefill には 2 つの構造的ボトルネックが残っていました。

1. **融合 `FUSED_GATE_UP` CoopMat32 の共有メモリ超過とレジスタ圧迫**:
   - `TILE_M32`（32×64 出力タイル）で Gate と Up を 1 カーネルに融合（`-DFUSED_GATE_UP`）すると、共有メモリ使用量が `sA (2.56 KiB) + sB (5.12 KiB) + sBUp (5.12 KiB) + sC (4.10 KiB) = 16.90 KiB` と 16 KiB 境界を超え、さらに 4 個の `coopmat` FP32 アキュムレータ（`accGate`, `accGate1`, `accUp`, `accUp1` = 32 レジスタ）＋ Gate/Up 両側の `cachedQv` / `qhV` ＋ `gReg[8]` が SM 占有率を半減させていました。
   - その結果、非融合の `Down`（`Q5_K`/`Q6_K`）が GDDR7 理論帯域 448 GB/s の **88〜89%（395〜399 GB/s）** を引き出しているのに対し、融合 `Gate+Up` は `Q4_K` で **55%（246 GB/s）**、`IQ4_XS` では **41.5%（186 GB/s）** に留まっていました。
   - 一方で、`[totalSlots, 512]` FP32 の中間テンソル `gateOut` / `upOut` は `seqLen=256` でも計 8 MiB に過ぎず（重み 300 MiB の 2.7%）、RTX 5060 Ti の **32 MiB L2 キャッシュ** に完全に収まります。
2. **異量子化混在モデル（`UD-Q4_K_M`）での 2× GPU パイプライン不均衡**:
   - `20/20` 層均等配置（Phase 21-4）では、`pp2048` で GPU 0（`0..<20`：`IQ4_XS` 8 層＋`Q4_K` 12 層）が **`517.7 ms`**、GPU 1（`20..<40`：`Q4_K` 12 層＋`Q5_K`/`Q6_K` 8 層）が **`477.9 ms`** と **8.1%（`+39.8 ms`）** の不均衡が残っていました。
   - 2 段パイプラインの定常スループットは $\max(T_{\text{GPU0}}, T_{\text{GPU1}})$ で律速されるため、前半の重い `IQ4_XS` 層を考慮した 1 層シフト（`19/21`）だけでボトルネック時間を直接削減できます。

---

## 2. 設計と実装

### 2.1 非融合 CoopMat MoE Gate / Up 並列ディスパッチ（`VulkanIndirectMoE.swift`）

`forwardIndirectMoERoutedPrefill` で、Gate と Up を単一の融合カーネル（`_gate_up_coopmat[32]`）ではなく、同一の `tilesBuf`（`indirectOffset: 4`）を共有する **2 本の非融合カーネル（`_coopmat[32]`）＋ `siluMul`** へ変更しました。

- **SMEM & レジスタ半減**: 非融合カーネルは `sB` 単独（`TILE_M32` で `11.78 KiB`、`TILE_M16` で `10.25 KiB`）かつアキュムレータ 2 個のみとなり、SM 占有率が回復します。
- **バリアなしのウェーブ末尾重複**: Gate は `gateOut`、Up は `upOut` へ書き出すため両ディスパッチ間にデータ依存（RAW/WAW）が存在せず、`VulkanCommandBuffer` は間にバリアを挿入しません。これにより Gate の末尾ウェーブと Up の先頭ウェーブが GPU 上で並列実行されます。
- **ピーク VRAM 増加ゼロ**: `gateOut` と `upOut` を `siluMul(gate: gateOut, up: upOut, output: act)` 直後に `defer` で解放してから `out`（`[totalSlots, 2048]`）を確保するため、ピーク消費量は従来の `act + out`（20 MiB）以下（`act + gateOut + upOut = 12 MiB`）に収まります。
- **副次メリット**: `gate.quantFormat != up.quantFormat` の混在量子化でも CoopMat 経路が動作します。

### 2.2 分岐レス `decodeScaleMinK4` ＆ `IQ4_XS` 2 サブブロック 32B セクタ読込

- `Shaders/glsl/linear_moe_kquant_coopmat.comp` および `Shaders/glsl/linear_kquant_coopmat.comp` の 4 分岐 `if/else if` `decodeScaleMinK4` を、Phase 23-1 で導入したビット演算ベースの分岐ゼロ実装へ統一しました。
- `FORMAT_IQ4_XS`（136 B = 8 B ヘッダ + 8×16 B）では、64 行 × 1,088 B = 70 KiB の行ストライドで毎サブブロック 16 B だけ読むと 32 B L2 セクタの半分が破棄されていました。偶数 `sub`（`0, 2, 4, 6`）で隣接 2 サブブロック分（`pairBase` と `pairBase + 2`、計 32 B 連続）を一括ロードして `cachedIq4Qv` へ保持し、奇数 `sub` で再利用することで L2 セクタ利用率を 50% → 100% へ引き上げました。

### 2.3 量子化形式別 Prefill コスト重み付きマルチ GPU 層配置（`Qwen4MemoryProfile` / `GPUPlacement`）

`Qwen4MemoryProfile.measure` で各層の Routed MoE エキスパート量子化形式から相対 Prefill コスト重み `layerPrefillCosts` を算出します（基準 `1.0`、`IQ4_XS` Gate/Up `+0.18`・Down `+0.08`、`IQ2_*`/`IQ3_*` Gate/Up `+0.22`・Down `+0.12`、`Q6_K` Gate/Up `+0.06`・Down `+0.04`）。

同クラス VRAM のマルチ GPU（`sameHardwareClass == true`）では、各ステージの VRAM 上限 `layerCap[k]` を厳守したうえで、層数均等ではなく累積コスト `costPrefix[end]` が目標比率に最も近い境界を選択します。

- `UD-Q4_K_M`（`0..<8`: `1.18`、`8..<32`: `1.00`、`32..<40`: `1.04`）では総コスト `41.76`（半分 `20.88`）に対し、`end = 19` の累積 `20.44`（誤差 `0.44`）が `end = 20`（`21.44`, 誤差 `0.56`）を上回り、自動的に **`19/21`（GPU 0: `0..<19`, 9.40 GiB / GPU 1: `19..<40`, 12.30 GiB）** を選択します。
- 均一量子化モデルでは全層 `1.0` となり従来の `20/20` を維持し、GPU 1 のデスクトップ VRAM 消費が多い場合も `layerCap[1]` 制約により自動的に `20/20` や `21/19` へ安全クランプされます。

---

## 3. A/B 実測で不採用とした案（Why not）

- **`IQ4_XS` の共有メモリ LUT `sIq4Lut[16]` 化**: `subgroupShuffle`（`11.78 ms`）に対し SMEM バンク競合により `12.52 ms`（`+0.74 ms` 悪化）となったため `subgroupShuffle` を維持しました。
- **マルチ GPU `pp256` の `chunkSize=128` 自動 2 分割**: クリーンウォームアップ統一比較（`--warmup 3`）で `chunk=128`（`141.70 ms`, `1,806.6 tok/s`）が `chunk=256`（`139.25 ms`, `1,838.5 tok/s`）より `+2.45 ms` 遅い結果となりました（256 エキスパート重みの 2 回読込と `Q8_0 [2048×4096]` の 2.1× 増による）。よって `defaultPrefillChunkSize = 256` を維持しました。
- **`TILE_M16` のみ `FUSED_GATE_UP` 維持のハイブリッド案**: `chunk=128` A/B 実測で非融合（`137.78 ms`）が融合（`140.37 ms`）を `-2.59 ms` 上回ったため、`TILE_M16`/`TILE_M32` 双方を非融合へ統一しました。

---

## 4. クリーン Release 実測結果（RTX 5060 Ti・`f16` KV）

| 条件・指標 | Phase 23-2 以前 (`main`) | **Phase 23-3（本 PR）** | 変化 / `llama.cpp` Vulkan 比 |
| --- | ---: | ---: | ---: |
| **2× `UD-Q4_K_M` `pp64`** | `827.4 tok/s` (`77.4 ms`) | **`848.39 tok/s`** (`75.44 ms`) | **+2.5%（`llama.cpp` 比 109.0%・過去最高!!）** |
| **2× `UD-Q4_K_M` `pp256`** | `1,824.1 tok/s` (`140.3 ms`) | **`1,837.02 tok/s`** (`139.36 ms`) | **140 ms 切り（`llama.cpp` 比 96.9%、残差 4.3 ms → Phase 23-4 で逆転予定）** |
| **2× `UD-Q4_K_M` `pp2048`** | `3,372.5 tok/s` (`607.3 ms`) | **`3,515.17 tok/s`** (`582.62 ms`) | **+4.2%（`-24.7 ms`・3,500 tok/s 突破・`llama.cpp` 比 151.9%!!）** |
| **2× `UD-Q4_K_M` GPU 0/1 不均衡 (`pp2048`)** | `517.7 / 477.9 ms` (`8.1%`) | **`492.0 / 505.6 ms`** (`2.7%`) | **不均衡を 1/3 へ圧縮（`19/21` 自動均衡）** |
| **1× `UD-IQ2_M` `pp256`** | `2,075.4 tok/s` (`123.35 ms`) | **`2,098.32 tok/s`** (`122.00 ms`) | **+1.1%（単機 2,100 tok/s 圏）** |
| **1× `UD-IQ2_M` `pp2048`** | `2,239.0 tok/s` (`914.69 ms`) | **`2,276.22 tok/s`** (`899.74 ms`) | **+1.7%（`-15.0 ms`・900 ms 切り!!）** |
