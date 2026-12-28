# 114. GPU 0 1-Wait 統合 ＆ 大行列 `Q8_0` 2-Col 先読み GEMV 最適化（Phase 25-2）

## 概要

Phase 24-4 完了時点の `2× RTX 5060 Ti 16 GB`（`UD-Q4_K_M`、`f16` KV）Decode プロファイル（`AMATSUBAME_PROFILE=1` / `AMATSUBAME_GPU_TIMING=1`）を詳しく分析すると、2 つの大きな余地が残っていました。

1. **GPU 0（および 1× GPU）の毎トークン 2 回フェンス待機（`submits=2, waits=2`）**:
   - Windows WDDM のコマンド記録オーバーヘッドを GPU 実行と重ね合わせるため、`kickAfterLayer[4]` が Layer 0..4 を Slot 0 として先行投入し、残りの層を Slot 1 として投入しています（Phase 21-2 の A/B 計測で `submits=1` 化は `87.4 → 80.7 tok/s` と逆効果であることを実証済み）。
   - しかし末尾の `finishAsyncDownload` や `flushBatchLocked` では、Slot 1 と Slot 0 のそれぞれに対して **別々に `vkWaitForFences` を 2 回呼んでいた** ため、毎トークン不要なドライバ待機往復が発生していました。
2. **大行列 `Q8_0` GEMV（`[12352×2048]`・`[9216×2048]`・`[248320×2048]`）の帯域ロスと直列ロード**:
   - Decode 1 トークンの GPU 時間の約 50%（`6.27 ms / 12.57 ms`）を非 MoE の `Q8_0` GEMV が占めていました。
   - 特に最大ボトルネックだった `linear_q8_0_vec4[12352×2048]`（30 回・`2.15 ms`）と `[9216×2048]`（10 回・`0.55 ms`）は、`VulkanBackend.swift` の閾値が `rows == 1 ? 4096 : 16384` で頭打ちになっていたため 1 列/ワープの `linear_q8_0_vec4` へ落ちており、入力 `xData4` の 2 倍読込と MLP 不足で GDDR7 理論帯域の 77–80% に留まっていました。
   - また小行列向けの `linear_q8_0_vec1_2col_vec4`（`[260×8192]`・80 回）と `linear_q8_0_gate_up_silu_vec4`（`[512×2048]`・40 回）も、`if (hasCol1)` 分岐により列 0 と列 1 のロードが直列化されていました。

Phase 25-2 ではこれら 3 点をクロスベンダー Vulkan 1.3 のまま統合改善し、**`2× UD-Q4_K_M tg64` `93.95 tok/s`（`llama.cpp` Vulkan 比 111.0%・`llama.cpp` CUDA `94.39 tok/s` の 99.5%!!）**、**`1× UD-IQ2_M tg64` `99.18 tok/s`** まで押し上げました。

---

## 1. 2 スロット同時飛行の単一 `vkWaitForFences` 統合（`waitSlotsLocked`）

`VulkanDevice+Commands.swift` に `waitSlotsLocked(_ primary: Int, _ secondary: Int)` を導入し、Slot 0 と Slot 1 が同時に飛行中である場合は `vkWaitForFences(device, 2, fencePtr, VK_TRUE, UInt64.max)` の **単一呼び出し** で両スロットの完了を同時に待機したうえ、タイムスタンプ回収と `slotPendingReleases` のプール返却をまとめて実行する構成へ刷新しました。

- **WDDM コマンド記録重複の維持**: `kickAfterLayer[4]` による `submits=2` パイプラインはそのまま温存しつつ、ホスト側の待機コールを **`waits=2 → waits=1`** へ削減しています。
- **Vulkan 仕様厳密準拠**: 両フェンスを `waitAll = VK_TRUE` で確実に待機するため、Validation Layer エラー 0・非 NVIDIA ドライバでも安全です。
- **適用範囲**: `flushBatchLocked()`・`finishAsyncDownload()`・`cancelAsyncDownload()` のすべてに適用されるため、`2× GPU` の GPU 0 だけでなく `1× GPU`（`1× UD-IQ2_M` 等）の毎トークン同期も同様に 1-wait 化されます。

---

## 2. 大行列 `linear_q8_0_2col_vec4` 解放（`outFeatures <= 262144`）＋ 1 ステップ先読みソフトウェアパイプライン

### 閾値拡張の効果

`VulkanBackend.swift` で `linear_q8_0_2col_vec4` の `rows == 1` 上限を `4096 → 262144` へ引き上げ、`[12352×2048]`（GDN 結合 QKVZ+BA）・`[9216×2048]`（Attention 結合 QKV）・`[248320×2048]`（`lm_head`）をすべて 2 列/ワープ（8 列/WG）経路へ統合しました。

- 入力 `xData4`（8 KB）の読込回数が半減（`[12352×2048]` で `3,088 → 1,544 WG`）
- 2 列分の 6 ワード（`u0_0, w8_0, u2_0, u0_1, w8_1, u2_1`）を同時発行して Memory-Level Parallelism（MLP）を倍増
- `GPU_TIMING` 上で GPU 1 の `[12352×2048]` が `1.12 → 1.06 ms`（-5.4%）、`[9216×2048]` が `0.35 → 0.32 ms`（-8.6%）へ短縮し、`lm_head [248320×2048]` も `1.26 ms`（95.7% GDDR7 BW）を維持

### 1 ステップ先読みソフトウェアパイプライン（`rCount == 1u`）

`linear_q8_0_2col_vec4.comp` の単一トークン経路では、次反復（`lane + 32u`）の 6 ワード重みロードを現反復の `subgroupShuffle` / `unpackI8x4` / `dot` 演算の直前へ先読み発行するソフトウェアパイプラインを導入しました。追加レジスタを 6 本の `uint32` のみに抑えることで占有率を維持しながら GDDR7 レイテンシを演算裏へ隠蔽しています。

---

## 3. `linear_q8_0_vec1_2col_vec4` / `linear_q8_0_gate_up_silu_vec4` の分岐レス同時ロード先発行

両カーネルでは `uint wRow1 = wRow0 + (hasCol1 ? rowWords : 0u);`（`gRow1` / `uRow1` も同様）とすることで `if (hasCol1)` 分岐をロード部から撤廃しました（末尾奇数行では `col0` を重複読込し、書込側のみ `if (hasCol1)` で保護するため常に境界安全）。これにより列 0・列 1（および Gate・Up 計 4 行）のグローバルロードが直列化せず一括発行されます。

---

## 実機ベンチマーク結果（クリーン Release・`f16` KV・出力 100% ビット一致）

診断用環境変数すべて解除・Release ビルドでの実測結果です。

| 構成・指標（`f16` KV） | Phase 24-4 / 25-1（変更前） | **Phase 25-2（本 PR）** | 改善・`llama.cpp` 比 |
| --- | ---: | ---: | ---: |
| **2× `UD-Q4_K_M` `tg64 @ d=64`** | `88.53–89.89 tok/s` (`11.13–11.30 ms`) | **`91.65–93.95 tok/s`** (`10.64–10.91 ms/tok`) | **+4.5%（`llama.cpp` Vulkan 比 111.0%・CUDA `94.39` 比 99.5%!!）** |
| **2× `UD-Q4_K_M` `tg64 @ d=2048`** | `87.06 tok/s` (`11.49 ms/tok`) | **`88.82 tok/s`** (`11.26 ms/tok`) | **+2.0%（`llama.cpp` Vulkan 比 136.1%!!）** |
| **2× `UD-Q4_K_M` `tg32 @ d=4096`** | `85.90 tok/s` (`11.64 ms/tok`) | **`88.50 tok/s`** (`11.30 ms/tok`) | **+3.0%（`llama.cpp` Vulkan 比 110.1%!!）** |
| **1× `UD-IQ2_M` `tg64 @ d=64`** | `96.59–96.90 tok/s` (`10.32 ms/tok`) | **`98.88–99.18 tok/s`** (`10.08–10.11 ms/tok`) | **+2.4%（単機 16 GB で 100 tok/s 寸前!!）** |
| **GPU 0 Decode `waits`** | `2` / token | **`1`** / token | 毎トークン待機往復を半減 |

---

## テストと検証

- [Phase25GPU0SyncAndQ80GEMVTests.swift](../../Tests/AmatsubameVulkanTests/Phase25GPU0SyncAndQ80GEMVTests.swift):
  - `linear_q8_0_2col_vec4`: `outFeatures = 4097`（奇数末尾列）/ `9216`、`inFeatures = 256 / 512 / 768`（1〜3 反復のソフトウェアパイプライン境界）の CPU 参照一致
  - `linear_q8_0_vec1_2col_vec4`: `rows = 1 / 3 / 4`・奇数末尾列 `259` の同時ロード一致
  - 2 スロット同時飛行（`kickPendingWork()` + `beginAsyncStageDownload` → `finishAsyncStageDownload` 単一 2-fence 待機）のメモリ可視性・結果一致検証
- RTX 5060 Ti 実機で `AMATSUBAME_VULKAN_VALIDATION=1` を有効にしてエラー 0 を確認済み。
