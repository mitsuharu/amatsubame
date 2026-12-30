# 138. Dense & MoE K-Quant / IQ / FP4 CoopMat の 64-bit `uvec2`（`STS.64` + `packHalf2x16`）共有メモリ横展開（Phase 31-2）

## 1. 背景と目的

Phase 31-1（[137-q80-coopmat-uvec2-sts64-and-splitk64.md](137-q80-coopmat-uvec2-sts64-and-splitk64.md)）では、`Q8_0` Cooperative Matrix カーネル（`linear_q8_0_coopmat.comp` / `linear_q8_0_coopmat32.comp`）の共有メモリ `sA` / `sB` を `shared float16_t` から `shared uvec2`（64-bit = 4 要素の `float16_t` パック）へ置換することで、追加 SMEM 0 B・新規 SPIR-V 0 本のまま `STS.16` 4 命令を `STS.64` 1 命令、`F2F` 4 命令を `packHalf2x16` 2 命令へ圧縮できることを実証しました。

本 PR（Phase 31-2）では、同一の 64-bit `uvec2` 共有メモリ設計を **Dense K-Quant CoopMat**（`linear_kquant_coopmat.comp`: `Q4_K` / `Q5_K` / `Q6_K` × `64×64` / `64×32`）および **MoE K-Quant / IQ / FP4 CoopMat**（`linear_moe_kquant_coopmat.comp`: `Q4_K` / `Q5_K` / `Q6_K` / `Q2_K` / `Q3_K` / `IQ4_XS` / `IQ3_XXS` / `IQ3_S` / `IQ2_S` / `IQ2_XS` / `IQ2_XXS` / `MXFP4` / `NVFP4` 全 11 形式・`TILE_M16`/`32`/`64`・`FUSED_GATE_UP` 含む）へ全面横展開します。

---

## 2. メモリレイアウトと数式（追加 SMEM 0 B・バンク競合ゼロ維持）

`VK_KHR_cooperative_matrix` の `coopMatLoad(m, buf, elementOffset, stride, layout)` は、要素型が 64-bit `uvec2`（＝連続 4 要素の `float16_t`）であっても、SPIR-V 仕様（`OpCooperativeMatrixLoadKHR`）および Vulkan 1.3 `spirv-val` / NVIDIA Blackwell / Lavapipe のすべてで完全に合法です。

- **`BK = 64` タイル（Dense 全 3 形式および MoE `Q6_K` / `FUSED_GATE_UP`）**:
  - 従来: `TILE_STRIDE = 72u`（`float16_t` 単位 = `144 B/行`、+8 `f16` = 16 B パディング）
  - 変更後: `TILE_STRIDE_U2 = 18u`（`uvec2` 単位 = `18 × 8 B = 144 B/行`、**バイト完全一致・SMEM 増加 0 B**）
  - `coopMatLoad` の `elementOffset`: `rowBase * TILE_STRIDE_U2 + kOff4`（`kOff4 ∈ {0, 4, 8, 12}` が `K = 0, 16, 32, 48` に対応）
- **`BK = 32` タイル（MoE 非融合 `Q4_K` / `Q5_K` / `IQ4_XS` / `IQ2` / `IQ3` 等）**:
  - 従来: `TILE_STRIDE = 40u`（`float16_t` 単位 = `80 B/行`、+8 `f16` = 16 B パディング）
  - 変更後: `TILE_STRIDE_U2 = 10u`（`uvec2` 単位 = `10 × 8 B = 80 B/行`、**バイト完全一致・SMEM 増加 0 B**）
  - `coopMatLoad` の `elementOffset`: `rowBase * TILE_STRIDE_U2 + kOff4`（`kOff4 ∈ {0, 4}` が `K = 0, 16` に対応）

各フォーマットの 4 要素展開ヘルパー（`store4NibblesScaled` / `store4Q5Scaled` / `store4Q6Scaled` / `store4Q4KMoe` / `store4Q5KMoe` / `store4IQ4XSMoe` / `store4Q2KMoe` / `store4MXFP4Moe` / `store4NVFP4Moe` / `store4IQGridMoe` / `store4Q3KMoe` / `store4Q6KMoe`）および入力 `sA` の 4 要素コピーを次式へ統一しました：

$$\text{sMem}[\text{base}_4] = \text{uvec2}\!\left(\text{packHalf2x16}(\text{vec2}(v_0, v_1)),\; \text{packHalf2x16}(\text{vec2}(v_2, v_3))\right)$$

1 回の 4 要素書込あたり：
- **共有メモリ書込命令**: `4× STS.16` → **`1× STS.64`**（4× 削減、LSU パイプ負荷と `sB` 展開レイテンシを直接圧縮）
- **FP32→FP16 変換命令**: `4× F2F.F16.F32` → **`2× F2FP.F16.F32`（`packHalf2x16`）**（2× 削減）
- **パディングゼロ埋め（`!validN` / `!validM`）**: `4× STS.16(0)` → `1× STS.64(uvec2(0u))`

---

## 3. 実測パフォーマンス（RTX 5060 Ti 16 GB × 1 / × 2、Windows Release）

### 3.1 `AMATSUBAME_GPU_TIMING=1` マイクロベンチ（ウォーム `pp256`、Phase 31-1 `af92787` 比）

| モデル・カーネル | Phase 31-1 (`af92787`) | **Phase 31-2 (`uvec2 STS.64`)** | 差分 |
| --- | ---: | ---: | ---: |
| **`1× IQ2` GPU sum (`pp256`)** | `67.65 ms` | **`66.84 ms`** | **`-0.81 ms` (-1.2%)** |
| `linear_q4_k_coopmat[8192×2048]` (21 回) | `5.01 ms` | **`4.81 ms`** | **`-0.20 ms` (-4.0%)** |
| `linear_q4_k_coopmat[4096×2048]` (21 回) | `2.72 ms` | **`2.60 ms`** | **`-0.12 ms` (-4.4%)** |
| `linear_q6_k_coopmat[2048×4096]` (21 回) | `3.48 ms` | **`3.39 ms`** | **`-0.09 ms` (-2.6%)** |
| `linear_iq3_xxs_moe_coopmat32` (46 回) | `13.47 ms` | **`13.33 ms`** | **`-0.14 ms` (-1.0%)** |
| `linear_iq3_s_moe_coopmat32` (19 回) | `8.93 ms` | **`8.82 ms`** | **`-0.11 ms` (-1.2%)** |
| `linear_iq2_s_moe_coopmat32` (16 回) | `4.85 ms` | **`4.77 ms`** | **`-0.08 ms` (-1.6%)** |
| **`2× Q4` GPU 1 sum (`pp256`)** | `54.61 ms` | **`54.37 ms`** | **`-0.24 ms`** |
| `linear_q5_k_moe_coopmat32` (GPU 1, 29 回) | `8.55 ms` | **`8.45 ms`** | **`-0.10 ms` (-1.2%)** |
| `linear_q4_k_moe_coopmat32` (GPU 1, 26 回) | `6.10 ms` | **`6.03 ms`** | **`-0.07 ms` (-1.1%)** |
| `linear_q6_k_moe_coopmat64` (GPU 1, 8 回) | `4.75 ms` | **`4.74 ms`** | `-0.01 ms` |

特に演算＋展開密度が高い Dense K-Quant（`Q4_K` `-4.0%〜-4.4%`、`Q6_K` `-2.6%`）で効果が顕著であり、すでに GDDR7 帯域の 87〜90% に張り付いていた MoE `Q4_K`/`Q5_K` や LUT 展開の重い `IQ3_XXS`/`IQ3_S`/`IQ2_S` でも一切の回帰なく全形式が一貫して短縮しました。

### 3.2 クリーン Release ベンチマーク（診断用環境変数すべて解除、`f16` KV）

| 条件 | Phase 31-1 (`af92787`) | **Phase 31-2** | 備考（トークン完全一致） |
| --- | ---: | ---: | --- |
| **2× `UD-Q4_K_M` `pp4096`** | `3,972.51 tok/s` (`1,031.09 ms`) | **`4,002.06 tok/s` (`1,023.47 ms`)** | **`-7.62 ms`・初の 4,000 tok/s 突破（`llama.cpp` Vulkan 比 193.3%!!）** `[42583, 220, 16, 15]` |
| **2× `UD-Q4_K_M` `pp2048`** | `4,532.24 tok/s` (`451.87 ms`) | **`4,542.08 tok/s` (`450.90 ms`)** | `llama.cpp` Vulkan 比 196.3% `[11, 987, 1, 271]` |
| **2× `UD-Q4_K_M` `pp64`** | `1,073.12 tok/s` (`59.64 ms`) | **`1,085.68 tok/s` (`58.95 ms`)** | **過去最速・初の 59 ms 切り（`llama.cpp` Vulkan 比 139.4%!!）** `[82, 13, 198, 760]` |
| **1× `UD-IQ2_M` `pp2048`** | `2,740.69 tok/s` (`747.26 ms`) | **`2,768.60 tok/s` (`739.72 ms`)** | **`-7.54 ms` (+1.02%)・単機初の 740 ms 切り!!** `[11, 220, 17, 15]` |
| **1× `UD-IQ2_M` `pp256`** | `2,522.48 tok/s` (`101.49 ms`) | **`2,541.62 tok/s` (`100.72 ms`)** | **`-0.77 ms`・単機過去最速!!** `[220, 16, 15, 15]` |

---

## 4. まとめと次のステップ

- `linear_kquant_coopmat.comp` および `linear_moe_kquant_coopmat.comp` の全フォーマットで `shared uvec2`（`STS.64` + `packHalf2x16`）を適用し、新規 SPIR-V 0 本・追加 SMEM 0 B・レジスタ増 0 のまま全対象カーネルの一貫短縮を達成しました。
- 特に **`2× Q4 pp4096` 4,002.06 tok/s（初の 4,000 tok/s 突破）・`2× Q4 pp64` 1,085.68 tok/s（初の 59 ms 切り）・`1× IQ2 pp2048` 2,768.60 tok/s（初の 740 ms 切り）** と 3 つの新記録を樹立しました。
- 続く Phase 31-3 では、`1× IQ2` 最大ホットスポットである `IQ3_XXS`/`IQ3_S`/`IQ2_S` MoE CoopMat（計 `26.92 ms`、全 GPU 時間の 40%）のビット演算展開（`iqApplySign4x8` 撤廃・`TILE_M16` 閾値等）および残余ホットスポット（`quantize_to_q4_k`・`gqa_attention` 等）を A/B 実証します。
