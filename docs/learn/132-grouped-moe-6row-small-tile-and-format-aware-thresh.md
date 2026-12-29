# 132. グループ化小タイル MoE 6 行拡張 (`smallThresh = 6`) とフォーマット別最適閾値（Phase 29-4）

## 概要

Phase 29-4 では、`2× UD-Q4_K_M` の Prefill で小トークン Expert 群（`rCount <= smallThresh`）を担うグループ化小タイル MoE 経路（`moe_group_tiles_split.comp` + `linear_kquant_grouped_gate_up_dp4a_2col.comp` + `VulkanIndirectMoE.swift`）を実測プロファイルと体系的 A/B 計測に基づいて最適化しました。

1. **既存 32 B（8 `uint32`）`smallTiles` レイアウトの余剰スロット完全活用（新規 SPIR-V 0・追加 VRAM 0 B）**:
   - `moe_group_tiles_split.comp` の小タイル出力バッファ `smallTiles` は、Phase 26-2 導入時から 1 タイルあたり 32 B（`uint32[8] = [eid, rCount, r0, r1, r2, r3, r4, r5]`）の領域を確保していました。
   - 従来は `smallThresh = 4` のため末尾 2 スロット（`r4, r5`）が常にゼロ埋めのまま遊休していました。これを `r < 6u` へ解放し、`linear_kquant_grouped_gate_up_dp4a_2col.comp`（`Q4_K` / `Q5_K` / `IQ4_XS`）を 6 行（`rCount = 1..6`）まで直接処理できるように拡張しました。
2. **量子化フォーマット別の最適 `smallThresh` 自動選択（K-Quant / `IQ4_XS` は `6`、IQ2 / IQ3 LUT 系は `4`）**:
   - 全 7 段階（`smallThresh = 0, 2, 3, 4, 5, 6`）の実機 A/B 計測により、帯域律速な K-Quant / `IQ4_XS` と LUT-ALU 律速な IQ2 / IQ3 では **CoopMat と `dp4a` の損益分岐点が明確に異なる** ことを実証しました。
   - `VulkanIndirectMoE.swift` で `!Self.usesIQGridBuffer(gw.quantFormat)`（`Q4_K` / `Q5_K` / `IQ4_XS`）に `smallThresh = 6`、IQ2 / IQ3（`usesIQGridBuffer == true`）に `smallThresh = 4` を割り当てることで、両モデルで最小実行時間を同時達成しました。

---

## なぜフォーマット別に最適 `smallThresh` が異なるのか？

MoE Prefill（例: `seqLen = 256`, `topK = 8`, 256 Experts → 1 Expert あたり平均 `8` トークン）では、各 Expert へ割り当てられるトークン数 $r$ がポアソン分布的にばらつき、$r \in \{1, 2, 3, 4, 5, 6\}$ の「小タイル」が全体の相当数を占めます。

この小タイルを **(A) Tensor Core CoopMat（`TILE_M = 32`）** で処理するか **(B) `Q8_1` 入力 2 列 `dp4a`（`linear_*_grouped_gate_up_dp4a_2col`）** で処理するかのトレードオフは、次のように分解できます。

| 軸 | Tensor Core CoopMat (`TILE_M = 32`) | グループ化 2 列 `dp4a` (`rCount = 1..6`) |
| --- | --- | --- |
| **重み帯域** | `Gate` と `Up` を別ディスパッチ＋`silu_mul_tiles` 後置（さらに `r = 5, 6` は 32 行タイルの 81〜84% がゼロパディング） | `Gate + Up + SiLU` を 1 ディスパッチで融合（重み読込は同じ 1 回、中間 `Gate/Up` 書き戻しゼロ、`silu_mul_tiles` ゼロ） |
| **入力読込** | FP16 を `sA`（SMEM）へロード | 事前量子化済み `Q8_1` を L1 キャッシュから `rCount` 行分ロード |
| **IQ2/IQ3 の LUT 展開** | 共有メモリ `sIqGrid`（SMEM）にキャッシュし 32 行で償却 | グローバル `iqGridU32`（L1/L2）を各 `dp4a` ステップで参照 |

- **`Q4_K` / `Q5_K` / `IQ4_XS`（136〜176 B / Super-Block、帯域律速）**:
  - `r = 5, 6` でも CoopMat は `TILE_M = 32` のうち 26〜27 行が空打ちとなり、さらに `Gate` / `Up` 別カーネル + `silu_mul_tiles` のオーバーヘッドが乗ります。
  - `dp4a_2col` 側へ `r = 5, 6` を移すと、`rCount` 行すべてで 1 回読んだ 128-bit `uvec4` / 64-bit `uvec2` 重みを 5〜6 回再利用しつつ、FP32 中間書き込みと `silu_mul_tiles` を完全省略できるため **単調に高速化** します。
- **`IQ3_XXS` / `IQ3_S` / `IQ2_S`（66〜98 B / Super-Block、LUT-ALU 律速）**:
  - 重みサイズが約半分で帯域余裕がある一方、デクォンタイズ時の LUT 参照コストが支配的です。
  - $r \le 4$ までは融合 `dp4a` の起動・中間削減効果が勝ちますが、$r \ge 5$ では CoopMat の SMEM `sIqGrid` 共有と Tensor Core 並列度が一気に逆転するため **`smallThresh = 4` が厳密な大域最小点** になります。

---

## `smallThresh` 全段階 A/B 計測結果（`AMATSUBAME_GPU_TIMING=1`・`pp256`）

### 1. `2× RTX 5060 Ti` (`UD-Q4_K_M`: `Q4_K` / `Q5_K` / `IQ4_XS`)

| `smallThresh` | GPU 0 (`ms`) | GPU 1 (`ms`) | GPU 合計 (`ms`) | `smallThresh = 4` 比 |
| ---: | ---: | ---: | ---: | ---: |
| `0`（全 CoopMat） | `79.64` | `59.54` | `139.18` | `+14.05 ms` |
| `2` | `73.16` | `56.03` | `129.19` | `+4.06 ms` |
| `4`（Phase 29-3 基準） | `70.23` | `54.90` | `125.13` | `0.00 ms` |
| `5` | `69.12` | `54.71` | `123.83` | `-1.30 ms` |
| **`6`（採用・既存 32 B 上限）** | **`68.38`** | **`54.63`** | **`123.01`** | **`-2.12 ms` (`-16.17 ms` vs `0`)** |

### 2. `1× RTX 5060 Ti` (`UD-IQ2_M`: `IQ3_XXS` / `IQ3_S` / `IQ2_S`)

| `smallThresh` | GPU 0 合計 (`ms`) | `smallThresh = 4` 比 | 備考 |
| ---: | ---: | ---: | --- |
| `0`（全 CoopMat） | `72.18` | `+4.36 ms` | 小タイル空打ち過多 |
| `2` | `68.21` | `+0.39 ms` | — |
| `3` | `67.94` | `+0.12 ms` | — |
| **`4`（採用・大域最小）** | **`67.82`** | **`0.00 ms`** | **4 行シェーダー維持** |
| `5` | `67.99` | `+0.17 ms` | LUT 負荷が CoopMat SMEM を上回り開始 |
| `6` | `68.34` | `+0.52 ms` | さらに悪化のため IQ 6 行化は撤去 |

---

## 不採用とした A/B 実験の記録

1. **`linear_kquant_grouped_gate_up_dp4a_2col.comp` の 32 レーン `wU32` 連読＋`col0`/`col1` 統合単一 `xQ8` 読込**:
   - `col0` と `col1` の `xQ8` ロードを統合すれば L1 帯域を半減できる仮説を検証しましたが、`Q4_K` で GPU 0 `4.79 → 4.85 ms`・GPU 1 `2.75 → 2.84 ms` と悪化しました。
   - 原因は、1 回の 128-bit `uvec4` (`LDG.E.128`) を 4 回のスカラーヘッダ読込へ分解したことと、`col0`/`col1` のライブレジスタが同時生存して占有率が低下したためです。現行の「`col0`/`col1` 分離展開＋128-bit `uvec4`」を維持しました。
2. **`linear_iq_grouped_gate_up_dp4a_2col.comp` の 6 行拡張 (`smallThresh = 5..6`)**:
   - 上記 A/B の通り `1× UD-IQ2_M` で `67.82 → 67.99 / 68.34 ms` と悪化したため、`linear_iq_grouped_gate_up_dp4a_2col.comp` は 4 行版へ差し戻し、フォーマット別に `smallThresh` を切り替える設計としました。

---

## クリーン Release 実測結果（`f16` KV・診断用環境変数すべて解除）

### `2× RTX 5060 Ti 16 GB` (`Qwen4-35B-A3B-UD-Q4_K_M`)

| 指標 | Phase 29-3（PR #203） | **Phase 29-4（本 PR）** | 改善幅 | `llama.cpp` Vulkan (`b13559`) 比 |
| --- | ---: | ---: | ---: | ---: |
| **Prefill `pp64`** | `1,044.81 tok/s` (`61.26 ms`) | **`1,070.79 tok/s` (`59.77 ms`)** | **`+2.5%`（初の 60 ms 切り & 1,070 tok/s 超!!）** | **`137.5%`** (`778.65`) |
| **Prefill `pp2048`** | `4,430.17 tok/s` (`462.28 ms`) | **`4,524.34 tok/s` (`452.66 ms`)** | **`+2.1%`（`-9.62 ms`・初の 4,500 tok/s 突破!!）** | **`195.6%`** (`2,313.48`) |
| **Prefill `pp4096`** | `3,742.94 tok/s` (`1,094.33 ms`) | **`3,746.71 tok/s` (`1,093.22 ms`)** | **`-1.11 ms`（過去最速更新!!）** | **`181.0%`** (`2,070.53`) |

> **数値精度に関する注記**: `rCount = 5, 6` の Expert が FP16 入力 Tensor Core CoopMat から `Q8_1` 入力 `dp4a`（Decode と同一の量子化形式）へ移行するため、中間ロジットに $O(10^{-3})$ の通常の量子化丸め差が生じます。新規ユニットテスト `Phase29SmallTile6RowTests`（Vulkan Validation 有効）で、`rCount = [1, 2, 3, 4, 5, 6, 7, 12]` を exact に構成し `Q4_K` / `Q5_K` / `IQ4_XS`（`smallThresh = 6`）および `IQ3_XXS`（`smallThresh = 4`）の全境界で CPU 参照との数値一致（`maxAbs < 3e-2`）を確認済みです。

### `1× RTX 5060 Ti 16 GB` (`Qwen4-35B-A3B-UD-IQ2_M`)

| 指標 | Phase 29-3（PR #203） | **Phase 29-4（本 PR）** | 備考 |
| --- | ---: | ---: | --- |
| **Prefill `pp64`** | `1,381.14 tok/s` (`46.34 ms`) | **`1,391.62 tok/s` (`45.99 ms`)** | **初の 46 ms 切り・8/8 ビット完全一致** |
| **Prefill `pp2048`** | `2,723.19 tok/s` (`752.06 ms`) | **`2,728.45 tok/s` (`750.61 ms`)** | **単機最速更新・8/8 ビット完全一致** |

---

## 変更ファイル

- `Shaders/glsl/moe_group_tiles_split.comp` — `smallTiles` ゼロパディング上限を `r < 4u` → `r < 6u` へ拡張（既存 32 B レイアウト内）
- `Shaders/glsl/linear_kquant_grouped_gate_up_dp4a_2col.comp` — `Q4_K` / `Q5_K` / `IQ4_XS` の `rCount = 5, 6` 対応（`yRow4..5`, `xBase4..5`, `g0_4..u1_5`）
- `Sources/AmatsubameVulkan/VulkanIndirectMoE.swift` — フォーマット別 `smallThresh` 選択（K-Quant / `IQ4_XS` = `6`、IQ2 / IQ3 LUT 系 = `4`）
- `Tests/AmatsubameVulkanTests/Phase29SmallTile6RowTests.swift` — exact `rCount = [1, 2, 3, 4, 5, 6, 7, 12]` 境界・全 4 形式 CPU 数値一致テスト
