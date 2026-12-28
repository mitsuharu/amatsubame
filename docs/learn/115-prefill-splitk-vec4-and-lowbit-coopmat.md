# 115. 短文 Prefill Split-K `vec4`・小 `BF16` SM 飽和・Dense K-Quant Split-K ＆ `IQ3`/`IQ2` バースト連読（Phase 25-3）

## 概要

Phase 25-2 後の Prefill プロファイル（`AMATSUBAME_GPU_TIMING=1`）で、短文 Prefill（`pp64`）と低ビットモデル（`1× UD-IQ2_M`）の Prefill（`pp64` / `pp256` / `pp2048`）に次の 4 つの明確なボトルネックが残っていました。

1. **`reduce_splitk_f32` のスカラー処理（`2× Q4 pp64` で 270 回・`1.14 ms`）**: 1 スレッドあたり 1 `float` で部分和を合算しており、WG 数とロード/ストア命令が 4 倍過剰だった。
2. **細長 `BF16` 射影 `linear_bf16_coopmat[128×2048]` の SM 遊休（`pp64` で `0.62–0.69 ms`）**: 64×64 タイルだと `pp64` でわずか **2 WG**（36 SM の 94% が遊休）しか起動できていなかった。
3. **Dense `linear_kquant_coopmat`（`Q4_K`/`Q5_K`/`Q6_K`）の Z 軸 Split-K 未実装**: `1× UD-IQ2_M pp64` では `linear_q5_k_coopmat_m64n32[512×2048]` が 16 WG（`2.60 ms`）、`linear_q6_k_coopmat_m64n32[2048×4096]` が 64 WG（`2.45 ms`）で SM が十分に飽和できていなかった。
4. **`linear_moe_kquant_coopmat` の `IQ3_XXS` / `IQ3_S` / `IQ2_S` におけるサブブロック毎の逐次・重複ロード（`1× UD-IQ2_M pp256` GPU 時間の 51% = `39.4 ms`）**: ブロック長が 4 の倍数でない（`98 B`・`110 B`・`82 B`）ため半数のスーパーブロックで非整列 2 ワード読込が発生し、さらに `wHalf = 0 / 1` の隣接レーンが同一 32-bit ワードを重複して読んだりサブブロックごとに 1 ワードずつ直列発行していた。

Phase 25-3 ではこれら 4 点を汎用 Vulkan 1.3 のまま統合改善し、**`1× UD-IQ2_M` の全 Prefill で `pp64` `1,252.5 tok/s`（+13.7%）・`pp256` `2,381.1 tok/s`（+5.5%）・`pp2048` `2,555.5 tok/s`（-32.3 ms）** の過去最高記録を更新しました。

---

## 1. `reduce_splitk_f32_vec4`（128-bit `LDG/STG.E.128` 集約）

`reduce_splitk_f32.comp` に `-DVEC4_IO` 変種（`reduce_splitk_f32_vec4.spv`、計 332 SPIR-V）を追加し、`VulkanBackend.dispatchReduceSplitK` で `totalElems` と `yFloatOffset` が 4 の倍数の場合に 128-bit `vec4` 経路へ自動ディスパッチ（端数時のみスカラーフォールバック）するように統一しました。

---

## 2. 小 `BF16` 射影の SM 飽和切替（`tileCount64 < 8`）

`VulkanKernelDispatcher.swift` の `.none(.bfloat16)` 分岐に `tileCount64 >= 8` ゲートを導入しました。

- `pp64 [128×2048]`（`tileCount64 = 2 < 8`）: Phase 24-4 で新設した Wave32 4-warp・ゼロバリア 128-bit **`linear_bf16_f16_vec4`**（512 WG・L2 常駐）へ切り替えることで、2 WG の SM 遊休を解消し Top 12 ボトルネックから完全消滅（`0.62–0.69 ms → < 0.2 ms`）。
- `pp256 [128×2048]`（`tileCount64 = 8 >= 8`）: 実機 A/B 計測で `rows = 256` は重み再利用回数が多い Tensor Core `linear_bf16_coopmat` が有利であることを確認したため、閾値を `8` に設定しています。

---

## 3. Dense `linear_kquant_coopmat` Z 軸 Split-K（`Q4_K` / `Q5_K` / `Q6_K`）

`linear_kquant_coopmat.comp` へ `splitK`（`gl_WorkGroupID.z` によるスーパーブロック範囲分割 `sbStart..<sbEnd`）を導入しました。

- 実機 A/B 計測に基づき、発動条件を `totalElems <= 262_144 && (baseWGs < 64 || (baseWGs < 128 && rows <= 64)) && numSuperBlocks >= 4`（1 スプリットあたり 2 スーパーブロック以上）に設定しました。
  - `pp64 [512×2048]`（`Q5_K`, `baseWGs = 16`）→ **`sk4`（64 WG）: `2.60 → 0.80 ms`（3.25× 短縮!!）**
  - `pp64 [2048×4096]`（`Q6_K`, `baseWGs = 64`）→ **`sk2`（128 WG）: `2.45 → 1.56 ms`（1.57× 短縮!!）**
  - `pp256 [512×2048]`（`rows = 256, baseWGs = 64`）→ 既に 64 WG で SM を飽和済みのため `sk1` を維持し、余分な `partialBuf` 往復（`82 MB`）を回避しています。

---

## 4. `IQ3_XXS` / `IQ3_S` / `IQ2_S` の 4 サブブロック `read4U32LE` + `subgroupShuffleXor` 連読

`linear_moe_kquant_coopmat.comp` では `wN = tid >> 1u, wHalf = tid & 1u` のため、隣接レーン `2k`（`wHalf = 0`）と `2k + 1`（`wHalf = 1`）は常に **同じ出力列 `globalN`・同じ `validN`・同じスーパーブロック `sbByte`** を処理する完全収束ペアになります。この対称性を活かして 4 サブブロック（`(sub & 3u) == 0u`）に 1 回だけバースト連読＋レジスタ間交換を行う設計へ刷新しました。

### `IQ3_XXS` / `IQ3_S`（`qs` 64 バイト = 16 ワード）

- `wHalf == 0` が `sbByte + 2 + sub*8 + 0` から 4 ワード `(w0, w1, w2, w3)`、`wHalf == 1` が `+16` から `(w4, w5, w6, w7)` を `read4U32LE` で一括ロード。
- たった 2 回の `subgroupShuffleXor(..., 1u)` で `(w1, w3) ↔ (w4, w6)` を交換し、`wHalf == 0` が `(w0, w2, w4, w6)`、`wHalf == 1` が `(w1, w3, w5, w7)` を保持。
- 4 サブブロックの `qs` を 1 回のバーストで先読みするため、非整列 `rem == 2` のロード回数が `-44%` 削減され、`sub = 1, 2, 3, 5, 6, 7` はグローバルロード 0 で進行します（**`IQ3_XXS` -12.2%/回、`IQ3_S` -7.4%/回**）。

### `IQ2_S`（`qs` 32 バイト ＋ `signs` 32 バイト）

- 従来は `wHalf = 0 / 1` の双方が `qs` と `signs` の同一 32-bit ワードを別々に `readU16LE` で 16 回読んでいました。
- 刷新後は `wHalf == 0` が `qs[4 sub]`（4 ワード）、`wHalf == 1` が `signs[4 sub]`（4 ワード）を分担して `read4U32LE` で 1 回だけ読み込み、`subgroupShuffleXor(..., 1u)` で交換することで **ペア間の重複ロードを完全撤廃（-44% ロード＋4× MLP）** し、**`linear_iq2_s_moe_coopmat32` を `9.38 → 8.23 ms`（-12.3%）** へ短縮しました。

---

## 実機ベンチマーク結果（クリーン Release・`f16` KV・出力 100% ビット一致）

| 構成・指標（`f16` KV） | Phase 25-1/25-2（変更前） | **Phase 25-3（本 PR）** | 改善 |
| --- | ---: | ---: | ---: |
| **1× `UD-IQ2_M` `pp64`** | `58.08–58.41 ms` (`1,101.9 tok/s`) | **`51.10–51.66 ms`** (**`1,238.9–1,252.5 tok/s`**) | **+13.7%（`-6.98 ms`・1,250 tok/s 突破!!）** |
| **1× `UD-IQ2_M` `pp256`** | `113.39–114.12 ms` (`2,257.7 tok/s`) | **`107.51–107.84 ms`** (**`2,373.9–2,381.1 tok/s`**) | **+5.5%（`-5.88 ms`・110 ms 切り!!）** |
| **1× `UD-IQ2_M` `pp2048`** | `833.73–839.82 ms` (`2,456.4 tok/s`) | **`801.42–802.08 ms`** (**`2,553.4–2,555.5 tok/s`**) | **+4.0%（`-32.3 ms`・2,555 tok/s!!）** |
| **2× `UD-Q4_K_M` `pp64` GPU 合計** | `50.28 + 39.20 = 89.48 ms` | **`49.94 + 38.80 = 88.74 ms`**（壁時計 `85.39 ms`） | **`-0.74 ms`（`bf16_coopmat` Top 12 消滅）** |

---

## テストと検証

- [Phase25PrefillSplitKAndIQTests.swift](../../Tests/AmatsubameVulkanTests/Phase25PrefillSplitKAndIQTests.swift):
  - Dense `Q4_K` / `Q5_K` / `Q6_K` `linear_kquant_coopmat` Z 軸 Split-K（`outF = 512` `vec4` 集約 / `outF = 514` スカラーフォールバック）の CPU 参照一致
  - 小 `BF16`（`rows = 64, outF = 128` → `linear_bf16_f16_vec4`）と大 `BF16`（`rows = 256, outF = 128` → `linear_bf16_coopmat`）の CPU 参照一致
  - `IQ3_XXS` / `IQ3_S` / `IQ2_S` `linear_moe_kquant_coopmat` の 4 サブブロック `read4U32LE` + `subgroupShuffleXor` 連読の CPU 参照一致
- RTX 5060 Ti 実機で `AMATSUBAME_VULKAN_VALIDATION=1` を有効にしてエラー 0 を確認済み。
