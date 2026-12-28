# 106. 低量子化（`IQ2`/`IQ3`/`Q6_K`）Prefill SMEM グリッドキャッシュ＆Decode 融合最適化（Phase 23-2）

## 1. 背景とボトルネック

1× RTX 5060 Ti 16 GB 単機にオフロード 0 で全 40 層＋MTP が常駐する `Qwen4-35B-A3B-UD-IQ2_M` を `AMATSUBAME_GPU_TIMING=1` で計測したところ、Prefill と Decode の両方に明確なボトルネックが残っていた。

1. **Prefill `pp2048`（GPU 合計 `833.2 ms`）**:
   - `IQ2_S`（`157.2 ms`）＋`IQ3_XXS`（`195.1 ms`）＋`IQ3_S`（`104.9 ms`）の 3 形式だけで **`457.2 ms`（全体の 55%）** を消費していた。
   - 原因は `iqDecode8` が 16 要素展開（`l0` と `l0+1`）ごとに `readU8` / `readU32LE` を重複発行し、さらに全グリッド参照をグローバルバッファ `iqGridU32[]` へ毎回ランダムアクセスしていた点にある。
   - なお 16 GB 単機での `chunkSize = 512` 拡張も事前 A/B 計測したが、`UD-IQ2_M`（常駐 13.3 GiB＋ドラフト head 273 MiB）上では `totalSlots = 4096` の一時バッファ増分で `vkAllocateMemory` OOM（`VkResult(-2)`）が発生するため、既存の `>= 20 GiB` 安全閾値を維持した。
2. **Decode `tg1`（GPU 合計 `12.15 ms`）**:
   - `UD-IQ2_M` は非 MoE 層に `Q4_K`/`Q5_K`/`Q6_K` が混在するため、**1 トークンあたり `quantize_q8_1` が 264 回（`0.95 ms` = 全体の 8%）** 発火していた。
   - 特に `HC Up`（`Q6_K [8192×256]`、81 回/tok）が `Q8_0` 専用融合に乗らず、`scaledSilu` → `quantize_q8_1` → `linear_q6_k_dp4a` → `sigmoidMulMean` の **4 ディスパッチ×81 = 324 ディスパッチ** に分裂していた。
   - さらに `forwardIndirectMoEDecode` / `forwardIndirectMoEBatch4` で非 `Q8_0` Shared Expert（`Q5_K`、40 層）が `hiddenStates` を `sharedGate`・`sharedUp`・`routed` で **三重に `quantize_q8_1`** していた。

## 2. 最適化内容

### 2.1 `linear_moe_kquant_coopmat.comp`: 共有メモリグリッドキャッシュ＋ヘッダ再利用＋ワイドロード
- Workgroup 先頭（既存 `barrier()` 直前・追加バリア 0）で各形式のグリッド LUT を共有メモリ `sIqGrid[]` へ協調ロード：
  - `IQ2_XXS`: `2 KiB`（`256 × uvec2`）、`IQ2_XS`: `4 KiB`（`512 × uvec2`）、`IQ2_S`: `8 KiB`（`1024 × uvec2`、総 SMEM `24.8 KiB < 32 KiB`）
  - `IQ3_XXS`: `1 KiB`（`256 × uint`）、`IQ3_S`: `2 KiB`（`512 × uint`）
- `IQ2_S` / `IQ3_S` はスーパーブロック先頭で `qh`（2×`u32`）・`scales`（1〜2×`u32`）を一括レジスタ保持し、各 `sub` のペイロード読込も `readU16LE` / `readU32LE` へ集約。
- これにより `IQ2_S` は **`157.2 → 67.4 ms`（2.33× 高速化!!）**、`IQ3_S` は **`104.9 → 68.7 ms`（1.53×）**、`IQ3_XXS` は **`156.7 → 133.8 ms`** へ短縮し、`pp2048` GPU 合計を **`833.2 → 678.6 ms`（`-154.6 ms`）** 削減した。

### 2.2 `hc_up_sigmoid_mul_mean_q6_k.comp`: `Q6_K` `HC Up` 4 ワープ単一カーネル融合
- `seqLen == 1, hcCount == 4, inDim == 256, Q6_K`（1 スーパーブロック `210 B`/行）を 1 WG（4 ワープ＝4 ストリーム）で隣接 2 出力次元 `(d0, d1)` 同時処理する専用融合カーネルを新設。
- 81 回分の `scaledSilu`・`quantize_q8_1`・中間 `[1, 8192]` バッファ・`sigmoidMulMean` を完全撤廃し、**324 → 81 ディスパッチ（-243 ディスパッチ・-243 バリア/tok）** へ削減。

### 2.3 `forwardIndirectMoEDecode` / `Batch4`: `qHidden` 再利用＋`quantize_to_q4_k` `Q5_K` 対応
- `tryLinearPreQuantizedQ81` を追加し、非 `Q8_0` Shared Expert でも Wave 1 で 1 回だけ量子化した `qHidden` を `sharedGateProj`・`sharedUpProj`・`routed` の 3 者で共有（-80 `quantize_q8_1`/tok）。
- `quantize_to_q4_k.comp` へ `mode == 4`（`Q5_K → Q4_K`）を追加し、`lm_head` が `Q5_K` である `UD-IQ2_M` でも Phase 23-1 のドラフト専用軽量 `Q4_K` `lm_head` を有効化。

## 3. 実測結果（Windows 11, 1× RTX 5060 Ti 16 GB, `UD-IQ2_M`, Release クリーン条件）

| 指標（`f16` KV・単機 16 GB・オフロード 0） | Phase 22-4 | **Phase 23-2** | 改善率 |
| --- | ---: | ---: | ---: |
| **Prefill `pp64`** | `560–778 tok/s` (`82.2 ms`) | **`1,033.17 tok/s`** (`61.95 ms`) | **+32.7%（単機 1,000 tok/s 突破!!）** |
| **Prefill `pp256`** | `1,673.7 tok/s` (`153.0 ms`) | **`2,075.44 tok/s`** (`123.35 ms`) | **+24.0%（単機 2,000 tok/s 突破!!）** |
| **Prefill `pp2048`** | `1,851.1 tok/s` (`1,106.4 ms`) | **`2,239.00 tok/s`** (`914.69 ms`) | **+21.0%（`-191.7 ms`・1 秒切り!!）** |
| **Decode `tg64 @ d=64`** | `78.7–81.6 tok/s` (`12.26 ms/tok`) | **`94.42 tok/s`** (`10.59 ms/tok`) | **+15.7〜20.0%（単機 94 tok/s!!）** |
| **長文 Decode `d=2048`** | `74.72–75.76 tok/s` (`13.20 ms/tok`) | **`82.33 tok/s`** (`12.15 ms/tok`) | **+8.7%（長文 82 tok/s 超え!!）** |
| **MTP `d=3`（多様英語列）** | `83.68 tok/s`（23-1: `98.14`） | **`101.11 tok/s`** (`623.07 ms`, `9.89 ms/tok`) | **64/64 ビット一致・100 tok/s 突破!!** |
| *(回帰確認)* `2× UD-Q4_K_M` `MTP d=3` | `165.65 tok/s` | **`165.01 tok/s`**（64/64 ビット一致） | **回帰なし** |
