# 154: 融合 `reduce_splitk_split_f32_vec4`（Prefill -110 発火・-110 フルバリア・-110 中間バッファ撤廃）

Phase 35-2（Milestone 30 第 2 弾）では、Prefill（`seqLen > 4`）で高頻度実行される **Split-K CoopMat 結合射影＋最終次元 2 分割** の 2 箇所（`HyperConnection.mix` 80 回/chunk・`Qwen4GatedDeltaNet.inProjBAFused` 30 回/chunk）を単一カーネル `reduce_splitk_split_f32_vec4` へ融合し、**1 チャンクあたり -110 ディスパッチ・-110 フルバリア・-110 中間 `combined` バッファ確保**（`pp4096` で **-1,760 バリア**）を撤廃しました。

---

## 1. 背景とボトルネック構造

Prefill 時、細長・高 $K$ の結合射影 2 種は SM 飽和のため Z 軸 Split-K CoopMat で実行されます。

| 箇所 | 形状・Split-K | 呼出頻度 / chunk | 旧パイプライン |
| --- | --- | ---: | --- |
| `HyperConnection.mix` (`downInjectFusedWeight`) | `[seq, 260]` (`256 + 4`, `Q8_0`, `K=8192`, `sk4`/`sk8`) | **80 回** | `coopmat` → **Barrier** → `reduce_splitk_f32_vec4` → **Barrier** → `split_columns_vec4(scaledSilu)` → **Barrier** |
| `Qwen4GatedDeltaNet` (`inProjBAFused`) | `[seq, 64]` (`32 + 32`, `Q8_0`, `K=2048`, `sk8`) | **30 回** | `coopmat32` → **Barrier** → `reduce_splitk_f32_vec4` → **Barrier** → `split_columns_vec4` → **Barrier** |

旧経路では次の 3 つの構造的ムダが発生していました。

1. **余剰フルバリア**: `reduce_splitk_f32_vec4` が `combined` を書き終えた直後に `vkCmdPipelineBarrier` で全 GPU パイプラインを同期し、直後の `split_columns_vec4` が同じデータを即座に読み直していた。
2. **中間 `combined` バッファ往復**: 毎チャンク 110 回の `allocateTensor` / `release` と約 `23 MiB`/chunk（`pp4096` で `~370 MiB`）の VRAM 書き戻し・再読込が発生していた。
3. **遊休スレッド**: `split_columns_vec4` は `local_size_x = 256` 固定のため、`HC`（`totalCols4 = 65`）で 75%、`BA`（`totalCols4 = 16`）で 93.75% のスレッドが即リターンしていた。

---

## 2. 設計：`ComputeBackend.linearSplitLastDim` と `reduce_splitk_split_f32_vec4`

### 2.1 `ComputeBackend` 抽象化

`ComputeBackend` に `linearSplitLastDim(input:weight:firstCols:firstSiluScale:first:second:)` を追加し、`ComputeBackend+Defaults.swift` に既定実装（`linear` + `splitLastDim`）を置くことで `CPUBackend` や将来の `MetalBackend` の互換性を 100% 維持しました。

`VulkanBackend.linearSplitLastDim` は 16B 整列済み Split-K CoopMat（`Q8_0` / `F32` / `Q4_K` / `Q5_K` / `Q6_K`、`splitK > 1`）を検出すると、一時 `combined` を一切確保せず `partialBuf` から直接 `first`・`second` へ書き出します（`splitK == 1` や非整列時は既定フォールバック）。

### 2.2 64 スレッド 2D グリッドストライドの A/B 選定

`reduce_splitk_split_f32_vec4.comp` のグリッド設計は実機 A/B で 3 案を比較しました。

1. **1D 256 スレッド展開**（不採用）: `idx / totalCols4` の整数除算が入り、`pp64` の `inProjBA`（`totalVec4 = 1024`）で **4 WG しか起動せず 36 SM の 89% が遊休**、`HC` でもワープが `col4 = 64` 境界を跨いで分岐するため `pp64` が `41.51 ms` へ微増。
2. **2D 32 スレッド展開**（中間）: 整数除算は消えて `pp64` `40.81 ms` へ改善した一方、`HC`（`totalCols4 = 65`）で `groupCountX = 3` となり、`wgX = 2` の 256 WG が **1 スレッドだけ稼働・31 レーン遊休**の端数 WG 膨張（`768 WG/call`）を起こし `pp2048` が `691.5 ms` へ増加。
3. **2D 64 スレッド・グリッドストライド（採用）**: `totalCols4 <= 96` で `groupCountX = 1, groupCountY = rows` とし、1 周目で 64 スレッド全員が `col4 = 0..63`（`dstA` + `scaledSilu`）を完全均一ワープで処理し、残り 1 `vec4`（`col4 = 64` = `inject`）を同一 WG のスレッド 0 が追処理する。端数 WG 膨張が 1/3 へ消滅し（`pp2048` で **-327,680 端数 WG 削減**）、`pp64` / `pp256` / `pp2048` / `2× Q4` すべてで最速を達成。

また `splitK == 4` / `8` では左から右への IEEE-754 加算順序（`((p0 + p1) + p2) + p3`）を厳密維持した 4 本単位バースト `LDG.E.128` により、非融合 `linear + splitLastDim` と `< 1e-5`（実質ビット同等）の一致と低レジスタ圧を両立しています。

---

## 3. 実測結果（Windows 11 + 2× RTX 5060 Ti 16 GB・Release クリーン計測）

| 条件 | Phase 35-1 (`326131b`) | Phase 35-2（本 PR） | 差分 |
| --- | ---: | ---: | --- |
| **`1× UD-IQ2_M` `pp64`** | `40.97 ms` (`1,562.3 tok/s`) | **`40.77 ms` (`1,569.6 tok/s`)** | **`-0.20 ms`・過去最速更新!!** |
| **`1× UD-IQ2_M` `pp256`** | `91.45 ms` (`2,799.3 tok/s`) | **`91.36 ms` (`2,802.0 tok/s`)** | **`-0.09 ms`・単機初の 2,800 tok/s 突破!!** |
| **`2× UD-Q4_K_M` `pp64`** *(19/21)* | `47.98 ms` (`1,333.8 tok/s`) | **`47.63 ms` (`1,343.8 tok/s`)** | **`-0.35 ms`!!** |
| **`2× UD-Q4_K_M` `pp2048`** *(19/21)* | `464.61–466.58 ms` | **`460.52–462.67 ms` (`4,447.1 tok/s`)** | **`-3.9〜-6.1 ms`!!** |
| **`2× UD-Q4_K_M` `pp4096`** *(19/21)* | `954.93–964.00 ms` | **`946.46–949.40 ms` (`4,327.7 tok/s`)** | **`-5.5〜-17.5 ms`!!** |

- 全 6 条件で `generated_tokens` は 100% ビット一致。
- Vulkan Validation Layer 有効化テスト（`Q8_0` `sk8`/`sk4`/非整列フォールバック、`Q4_K` マルチ WG グリッドストライド＋非ゼロ 16B オフセット）すべて 0 エラーで通過。
