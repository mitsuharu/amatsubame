# 134. MoE CoopMat 128-bit `vec4` エピローグ（`STG.E.128` 4× 削減）＆ `hc_stream_inject_rmsnorm` 128-bit `normWU4`（Phase 30-2）

## 概要

Phase 30-2 では、全 11 量子化形式の MoE CoopMat カーネル（`Shaders/glsl/linear_moe_kquant_coopmat.comp`）の出力エピローグを 128-bit `vec4` 化（`STG.E.128` 命令数 1/4）し、あわせて `hc_stream_inject_rmsnorm.comp` の正規化重みロードを 128-bit `uvec4`（`LDG.E.128`）へ昇格しました。新規 SPIR-V 0・追加 SMEM 0 B で Prefill 全領域の過去最速を更新しています。

---

## 変更内容と設計意図

### 1. `linear_moe_kquant_coopmat.comp` の 128-bit `vec4` エピローグ（4 レーン/行 × 8 行並列）

従来の出力エピローグでは、ワープ専用共有メモリ `sC[warpId][256]`（16×16 タイル）から 32 スレッドが 8 回ループし、1 スレッドあたり **8 回のスカラー 32-bit ストア（`STG.E.32` × 8）** で `yData[sYRow[lr] * outFeatures + c]` へ書き出していました。

本 PR では、`OutputBuf` を `vec4 yData4[]` とし（`VulkanIndirectMoE.swift` 側で `(gw.outFeatures & 3) == 0 && (dw.outFeatures & 3) == 0` を保証）、16 列 = 4 `vec4` を 4 レーンで並列分担（`lr0 = laneId >> 2u` [0..7]、`lc4 = laneId & 3u` [0..3]）する **2 反復 128-bit `STG.E.128` 書き出し** へ刷新しました。

- **ストア命令数 4× 削減**: 1 サブタイルあたり `8 × STG.E.32 → 2 × STG.E.128`。
- **小タイル後半スキップ**: `rCount <= 8` のタイル（`seq=256` で全体の過半数）では 2 発目の `if ((ROW_BASE + 8 + lr0) < rCount)` がワープ全体でスキップされ、実効ストア命令は **1 発のみ**。
- 非融合 Gate/Up/Down（`TILE_M16` / `TILE_M32` / `TILE_M64`）および `FUSED_GATE_UP` の全経路へ統一適用。

### 2. `hc_stream_inject_rmsnorm.comp` の 128-bit `normWU4`（`LDG.E.128`）化

`VEC4_IO` 経路（`hc_stream_inject_rmsnorm_vec4` / `hc_stream_inject_rmsnorm_vec4_ms4`）の `normWeight` 読込は、従来 `uint normWU32[]` に対して F32 時 **4 回のスカラー `LDG.E.32`**（`MULTI_STREAM_4` では 1 スレッド計 32 ロード）を発行していました。

`VulkanBackend+Qwen4Ops.swift` で `normWeight.byteOffset & 15 == 0`（および BF16/F16 時は `(hcCount * hiddenSize) & 7 == 0`）をガード条件へ加え、`uvec4 normWU4[]` による真の 128-bit `LDG.E.128` 読込へ昇格しました。

### 3. 不採用とした A/B 実験の記録

本 PR で併せて検証し、レジスタ圧迫による占有率悪化を確認して差し戻した 2 件を記録します：

1. **`linear_q8_0_coopmat.comp` の `sA` 2 行同時ロード（2-way MLP）**: 既存の 12 本の重み先読みレジスタ（`p0a..p3c`）＋16 本のアキュムレータ上に `xv0`/`xv1`（+4 レジスタ）を重ねた結果、占有率崖を踏んで `Q8_0` 合計 **`+3.1 ms/GPU`** 悪化。即座に差し戻し。
2. **`hc_stream_inject_rmsnorm_vec4_ms4` の `r0`/`r1` 事前同時ロード**: 既存の `c0[4]`/`c1[4]`（32 レジスタ）へ追加レジスタが乗って `10.70 → 11.05 ms`（`+0.35 ms`）悪化。`normWU4` のみ残し差し戻し。

---

## 実機計測結果（RTX 5060 Ti 16 GB・Release クリーン条件）

### カーネル内訳（`AMATSUBAME_GPU_TIMING=1`・`2× UD-Q4_K_M pp2048`）

| カーネル | Phase 30-1 (`PR #205`) | **Phase 30-2（本 PR）** | 改善幅 |
| --- | ---: | ---: | ---: |
| GPU 0 `linear_q5_k_moe_coopmat32(152)` | `59.09 ms` | **`58.62 ms`** | `-0.47 ms` |
| GPU 0 `linear_q4_k_moe_coopmat32(176)` | `40.52 ms` | **`40.35 ms`** | `-0.17 ms` |
| GPU 0 合計（8 チャンク） | `377.33 ms` | **`376.65 ms`** | **`-0.68 ms`** |
| GPU 1 `linear_q5_k_moe_coopmat32(232)` | `60.35 ms` | **`59.95 ms`** | `-0.40 ms` |
| GPU 1 `linear_q6_k_moe_coopmat64(64)` | `33.39 ms` | **`33.13 ms`** | `-0.26 ms` |
| GPU 1 合計（8 チャンク） | `407.25 ms` | **`406.42 ms`** | **`-0.83 ms`** |

### エンドツーエンド実モデル（診断用環境変数すべて解除・`f16` KV）

| モデル / 指標 | Phase 30-1 (`PR #205`) | **Phase 30-2（本 PR）** | `llama.cpp` Vulkan 比 | 備考 |
| --- | ---: | ---: | ---: | --- |
| **`2× UD-Q4_K_M pp2048`** | `4,547.48 tok/s` (`450.36 ms`) | **`4,551.60 tok/s` (`449.95 ms`)** | **`196.7%`** (`2,313.48`) | **初の 450 ms 切り & 4,550 tok/s 超!!** |
| **`2× UD-Q4_K_M pp4096`** | `3,970.93 tok/s` (`1,031.50 ms`) | **`3,976.84 tok/s` (`1,029.96 ms`)** | **`192.1%`** (`2,070.53`) | **初の 1,030 ms 切り・8/8 ビット一致!!** |
| **`1× UD-IQ2_M pp2048`** | `2,749.47 tok/s` (`744.87 ms`) | **`2,755.27 tok/s` (`743.30 ms`)** | — | **単機初の 2,755 tok/s 超・8/8 ビット一致!!** |
