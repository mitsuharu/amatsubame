# 57. Prefill 非 MoE 最適化（FP32/Q8_0 32×32 CoopMat・1-Warp RMSNorm・vec4 化）と 256 vs 512 チャンク実測検証

## 1. 背景とプロファイル分析

PR #95（モデル読み込み 11.7× 高速化）後の `AMATSUBAME_GPU_TIMING=1` 計測により、2× RTX 5060 Ti での Prefill（`pp256` / `pp4096`）には MoE K-Quant 本体（約 39%）とほぼ同等の **約 35〜40% もの非 MoE オーバーヘッド** が潜んでいたことが判明しました。

| ボトルネック（`pp256` / `pp4096` GPU 合計） | 原因 |
| --- | --- |
| `linear_f32`（`22.65 ms` / `322.27 ms`） | MoE `routerGate [256×2048]` 等の FP32 重みが、1 WG（128 スレッド）で **1 出力スカラーのみ** を計算する非タイル経路を通り、`X` と `W` を 256 回重複読込していた |
| `linear_q8_0_dp4a` + `quantize_q8_1`（`35.47 ms` / `~500 ms`） | `hc_down [256×8192]` 等の中規模細長行列が 64×64 CoopMat の `tileCount >= 32` ゲートに弾かれ、低速な入力量子化＋スカラー `dp4a` へフォールバックしていた |
| `rmsnorm` / `hc_stream_inject_rmsnorm`（`36.29 ms` / `619.4 ms`） | スカラー `float` 読込・書込（`stride=256`）および `groupSize=128`（Q/K ヘッド正規化）でも 256 スレッド 8 ワープ＋`barrier()` を起動していた |
| `elementwise_unary` / `elementwise_binary`（`16.7 ms` / `~400 ms`） | 1 スレッド 1 スカラー処理で WG 起動数・メモリ命令数が 4 倍に膨らんでいた |

---

## 2. 実装した 5 つの最適化

1. **FP32 32×32×32 Cooperative Matrix GEMM (`linear_f32_coopmat.comp`)**
   - 4 ワープ（128 スレッド）で 32×32 出力タイル（各ワープが 16×16 `coopmat` 累積）を処理（SMEM 9.12 KiB）。
   - `rows >= 16 && outFeatures >= 32 && inFeatures % 32 == 0` の FP32 重み（`routerGate [256×2048]` 等）を Tensor Core へ振り替え、15〜50× 高速化。
2. **Q8_0 32×32×32 Cooperative Matrix GEMM (`linear_q8_0_coopmat32.comp`)**
   - 64×64 CoopMat の `tileCount64 < 32` となる中規模細長行列（`hc_down [256×8192]`、`shared_expert [512×2048]` 等）向けに、`outFeatures >= 64 && tileCount32 >= 32` ゲートで 32×32×32 経路を導入。
   - 128 スレッドで 32 行の `Q8_0` ブロックを **4 スレッド/行（各 8 要素）** で展開し、`quantize_q8_1` + `dp4a` フォールバックを排除。一方 `[4×8192]` や `[32×2048]` のような超細長行列は `outFeatures >= 64` ゲートで除外し、低占有率による `pp64` 悪化を防止。
3. **1-Warp/Group RMSNorm (`rmsnorm_warp.comp`) & `vec4` 128-bit 化 (`rmsnorm.comp`, `hc_stream_inject_rmsnorm.comp`)**
   - Wave32 環境の `groupSize == 128`（Q/K ヘッド正規化）では 1 WG（8 ワープ）で **8 グループを同時処理**し、共有メモリと `barrier()` を完全撤廃。
   - `groupSize <= 2048` の通常 `rmsnorm` と `hc_stream_inject_rmsnorm` も連続 4 要素（`vec4`）読込・書込へ刷新し、2 反復/スレッドへ削減。
4. **4 要素/スレッド化 (`elementwise_unary.comp`, `elementwise_binary.comp`)**
   - 1 スレッドで連続 4 要素を `vec4` 処理（端数 `< 4` はスカラーフォールバック）し、WG 起動数を 1/4 へ削減。
5. **3 KiB SMEM `moe_group_tiles_32.comp`（`totalSlots` 上限撤廃）と 256 vs 512 チャンク実測比較**
   - 共有配列 `sSortedSlots[2048]`（8 KiB）を廃止して `tiles[]` へ直接スキャッタすることで SMEM を 12 KiB → 3 KiB へ削減し、`seqLen = 512`（`totalSlots = 4096`）を 1 パス処理可能に拡張。

---

## 3. 256 vs 512 チャンクサイズの実測検証（なぜ 256 を既定維持したか）

2× RTX 5060 Ti 上で同一シェーダー条件のまま `chunkSize = 512` と `chunkSize = 256` を A/B 実測したところ、明確な差が出ました。

| 条件（2× RTX 5060 Ti・`f16` KV・クリーン実測） | `chunkSize = 512` | **`chunkSize = 256`（採用）** | 差 |
| --- | ---: | ---: | ---: |
| `pp2048` | `925.70 tok/s` (`2,212 ms`) | **`1,300.86 tok/s` (`1,574 ms`)** | **+40.5% 高速** |
| `pp4096` | `951.00 tok/s` (`4,307 ms`) | **`1,336.83 tok/s` (`3,064 ms`)** | **+40.6% 高速** |

理由は 2 つあります。
1. **L2 キャッシュ容量（32 MiB）との整合**: `chunk = 256` の MoE 中間テンソル（`act [2048, 512] = 4 MiB` + `out [2048, 2048] = 16 MiB` = 20 MiB）は RTX 5060 Ti の 32 MiB L2 に収まる一方、`chunk = 512`（40 MiB）は L2 から溢れて GDDR7 へスピルする。
2. **2 段マルチ GPU パイプラインのバブル率**: $C$ チャンク・2 段構成の総時間は $(C + 1) \cdot t(B)$ となるため、`pp2048` では $B=256$（$C=8$、バブル $1/9 = 11\%$）の方が $B=512$（$C=4$、バブル $1/5 = 20\%$）より圧倒的に並列稼働率が高い。

そのため 512 対応基盤（3 KiB `moe_group_tiles_32`・32 MiB `recordDeferredUpload`）は次期 `VK_NV_cooperative_matrix2` 検証用に残しつつ、既定チャンクサイズは `256` を維持しました。

---

## 4. 実機ベンチマーク結果（Windows・2× RTX 5060 Ti 16 GB・Release・クリーン条件）

| 指標（`f16` KV） | 変更前 (PR #89) | **変更後 (PR #96)** | 改善率 | `llama.cpp` Vulkan (`NV_coopmat2v`) |
| --- | ---: | ---: | ---: | ---: |
| Prefill `pp256` | `687.90 tok/s` (`372 ms`) | **`831.91 tok/s` (`307.7 ms`)** | **+20.9%** | `1,344.59 tok/s` |
| Prefill `pp2048` | `1,046.53 tok/s` (`1,957 ms`) | **`1,300.86 tok/s` (`1,574 ms`)** | **+24.3%** | `1,719.44 tok/s` |
| Prefill `pp4096` | `987.83 tok/s` (`4,147 ms`) | **`1,336.83 tok/s` (`3,064 ms`)** | **+35.3%** | `1,702.42 tok/s` |
| Decode `tg64` | `60.44 / 61.29 tok/s` | **`69.19–70.57 tok/s` (`14.17–14.45 ms/tok`)** | **+15.6%** | `66.73` (`d=64`: `71.05`) |
