# 150. 全量子化 CoopMat の専用 4 KiB `sC` 撤廃・ループ後 `sA`/`sB`/`sBUp` 時分割再利用による SMEM 占有率 +25〜50% 引き上げ（Phase 34-2）

> **関連 PR**: PR #223（Phase 34-2）
> **対象ファイル**: `Shaders/glsl/linear_q8_0_coopmat.comp`, `Shaders/glsl/linear_q8_0_coopmat32.comp`, `Shaders/glsl/linear_kquant_coopmat.comp`, `Shaders/glsl/linear_moe_kquant_coopmat.comp`

---

## 1. 背景とプロファイル根拠

Phase 34-1 完了後、主要な Prefill 量子化 CoopMat カーネル群（`linear_q8_0_coopmat` / `coopmat32`・`linear_kquant_coopmat`・`linear_moe_kquant_coopmat`）の共有メモリ構成を精査したところ、すべてのカーネルが **メインループ完了後のエピローグでしか使われない `shared float sC[4][256]`（`4,096 B = 4.0 KiB`）** を常時確保し続けていました。

特に `linear_q8_0_coopmat` と `linear_kquant_coopmat` では、実モデルの通常形状（16 の倍数かつ 16 B アライン）において `coopMatStore` がグローバルメモリへ直接書き出すため **`sC` は実行時に 1 度も参照されない** にもかかわらず、毎 Workgroup 4.0 KiB の SMEM を消費して NVIDIA Blackwell（100 KiB SMEM / SM）の同時常駐 Workgroup 数（SM 占有率）を一段階落としていました。

---

## 2. 設計: 死んだ `sA` / `sB` / `sBUp` の時分割再利用と同時エピローグ

全 4 シェーダーともメインループ末尾に `barrier()` が存在するため、ループ脱出時点で `sA` / `sB` / `sBUp` は完全に死んでおり、全ワープ同期済みです。また `GL_KHR_cooperative_matrix` の `coopMatStore(coopmat<float>, shared uvec2[], offset, stride, RowMajor)` は 64-bit `uvec2` 配列への直接書き出し（`stride = 8u` `uvec2` = 16 floats、`128 uvec2 / warp` × 4 warps = `512 uvec2 = 4,096 B`）を仕様上サポートします。

| シェーダー | 再利用対象（容量） | 旧 SMEM → 新 SMEM | Blackwell 100 KiB SM 占有率 |
| --- | --- | ---: | ---: |
| `linear_q8_0_coopmat` (`64×64`) | `sA` (`9.0 KiB`) | `22.0 → 18.0 KiB` | **`4 → 5 WG/SM` (+25%)** |
| `linear_q8_0_coopmat32_m64` (`64×32`) | `sB` (`4.5 KiB`) | `17.5 → 13.5 KiB` | **`5 → 7 WG/SM` (+40%)** |
| `linear_kquant_coopmat` (`Q4_K`/`Q5_K`/`Q6_K` `64×64`) | `sA` (`9.0 KiB`) | `22.0 → 18.0 KiB` | **`4 → 5 WG/SM` (+25%)** |
| `linear_moe_kquant_coopmat` (`TILE_M32` `FUSED_GATE_UP` `Q4_K`/`Q5_K`/`IQ4_XS`) | `sB` + `sBUp` (`各 5.0 KiB`) | `16.75 → 12.75 KiB` | **`5 → 7 WG/SM` (+40%)** |
| `linear_moe_kquant_coopmat` (`TILE_M32` 非融合 `Q5_K`/`Q4_K`/`IQ4_XS`) | `sB` (`5.0 KiB`) | `11.75 → 7.75 KiB` | **`8 → 12 WG/SM` (+50%)** |
| `linear_moe_kquant_coopmat` (`TILE_M64` `Q6_K`) | `sB` (`9.0 KiB`) | `22.4 → 18.4 KiB` | **`4 → 5 WG/SM` (+25%)** |
| `linear_moe_kquant_coopmat` (`TILE_M32` `FUSED_GATE_UP` `IQ3_XXS`) | `sB` + `sBUp` (`各 5.0 KiB`) | `17.75 → 13.75 KiB` | **`5 → 7 WG/SM` (+40%)** |

さらに `linear_moe_kquant_coopmat.comp` の `FUSED_GATE_UP` エピローグでは、`sB` と `sBUp` の双方を同時に利用できるため、`accGate` と `accUp` を一括 `coopMatStore` して **エピローグ内の `subgroupBarrier()` 回数も半減** させ、64-bit `uvec2`（`LDS.64` × 2）による高速読込へ移行しました。

---

## 3. 実機 A/B 検証で排除した不採用案（`0x4B000000u` 横展開の境界条件）

併せて `0x4B000000u` マジック FP32 変換を `Q4_K` / `Q5_K` / `Q8_0` へ横展開する A/B 検証も実施しました。

- **`Q4_K` / `Q5_K`（$d_{\min} \neq 0$）**: `fma` へ `-8388608.0 * dSc` と `-dMin` を合算できないため要素ごとに余分な `FADD(-8388608.0)` が増え、Dense `Q4_K` `+0.20 ms`・MoE `Q5_K` `+0.25〜0.28 ms` 悪化 → **不採用**。
- **`Q8_0`（`storeI8x4Scaled`）**: 同様に `- 8388736.0` の追加 `FADD` により `[260×8192]` `18.38 → 22.45 ms`（+22%）悪化 → **不採用**。
- **`Q6_K`（$d_{\min} = 0$, `int(q) - 32`）**: `ISUB(-32)` と `I2F` の双方を 1 発の `FADD(-8388640.0)` で置換できるため Dense `Q6_K` は `-0.42 ms` 改善することを確認（次 PR で単独検討可能）。

---

## 4. 実測結果（RTX 5060 Ti 16 GB・`f16` KV）

### カーネル単体（`AMATSUBAME_GPU_TIMING=1`、`pp2048`）

| モデル・カーネル | Phase 34-1 (`main`) | Phase 34-2 (本 PR) | 変化 |
| --- | ---: | ---: | ---: |
| `2× Q4` GPU 0 `linear_q4_k_moe_coopmat32` (176 回) | `39.93 ms` | **`37.56 ms`** | **`-2.37 ms` (-5.9%!!)** |
| `2× Q4` GPU 1 `linear_q4_k_moe_coopmat32` (208 回) | `42.84 ms` | **`40.36 ms`** | **`-2.48 ms` (-5.8%!!)** |
| `2× Q4` GPU 1 `linear_q5_k_moe_coopmat32` (232 回) | `59.19 ms` | **`57.38 ms`** | **`-1.81 ms` (-3.1%!!)** |
| `2× Q4` GPU 1 `pp2048` 合計 | `398.77 ms` | **`393.07 ms`** | **`-5.70 ms`!!** |
| `1× IQ2` `linear_iq3_xxs_moe_coopmat32` (348 回) | `90.26 ms` | **`87.22 ms`** | **`-3.04 ms` (-3.4%!!)** |
| `1× IQ2` `linear_iq2_s_moe_coopmat32` (128 回) | `35.94 ms` | **`34.15 ms`** | **`-1.79 ms` (-5.0%!!)** |
| `1× IQ2` `pp2048` 合計 | `476.62 ms` | **`469.80 ms`** | **`-6.82 ms`（初の 470 ms 切り!!）** |

### クリーン Release 総合ベンチマーク（診断用環境変数すべて解除・全出力ビット一致）

| 条件（`f16` KV） | 従来最速 | Phase 34-2 (本 PR) | 備考 |
| --- | ---: | ---: | --- |
| **1× `UD-IQ2_M` `pp64`** | `42.44 ms` (`1,507.92 tok/s`) | **`42.15 ms` (`1,518.37 tok/s`)** | **単機初の 1,515 超・過去最速!!** |
| **1× `UD-IQ2_M` `pp256`** | `94.07 ms` (`2,721.46 tok/s`) | **`93.58 ms` (`2,735.72 tok/s`)** | **過去最速更新!!** |
| **1× `UD-IQ2_M` `pp2048`** | `703.14 ms` (`2,912.65 tok/s`) | **`697.00 ms` (`2,938.30 tok/s`)** | **単機初の 700 ms 切り & 2,938 tok/s!!** |
| **2× `UD-Q4_K_M` `pp4096`** | `930.96 ms` (`4,399.77 tok/s`) | **`924.59 ms` (`4,430.09 tok/s`)** | **`llama.cpp` 比 214.0%・過去最速更新!!** |
| **新規 SPIR-V / 追加 VRAM / Swift 変更** | — | **`0` / `0 B` / `0 行`** | 全 14 Vulkan Validation テスト PASS |
