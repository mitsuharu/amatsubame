# 149. Sparse FlashAttention CoopMat の `compressRatio == 4` 専用無除算高速経路・`selectedGroups` 8 グループ先読み・`KV_Q8` マジック `FFMA`（Phase 34-1）

> **関連 PR**: PR #222（Phase 34-1）
> **対象ファイル**: `Shaders/glsl/gqa_attention_gqa8_coopmat.comp`, `Tests/AmatsubameVulkanTests/Phase22CoopMatAttentionTests.swift`

---

## 1. 背景とプロファイル根拠

Phase 33 完了後の `2× RTX 5060 Ti`（`UD-Q4_K_M`）`pp4096`（`f16` KV）再プロファイルでは、長文 2,048 トークン超過域で発動するスパース FlashAttention カーネル `gqa_attention_gqa8_coopmat_sparse` が **GPU 1 で `69.91 ms`（3 位）・GPU 0 で `45.90 ms`（計 `115.81 ms`）** を占める巨大ボトルネックとして残っていました。

コードを精査したところ、致命的なミスマッチが判明しました。

- 実モデル `Qwen4-35B-A3B` の Lightning Indexer 圧縮比は **`indexer_compress_ratio = 4`**（`groupBudget = 512` グループ = 2,048 トークン）です。
- しかし `gqa_attention_gqa8_coopmat.comp` の高速経路条件は **`bool fastGroup16 = (pc.compressRatio == 16u) && ...`** となっており、実モデルでは **100% 常に偽** となっていました。
- その結果、`pp4096` の全 2,621,440 タイルすべてが低速な `resolveSparseKeyIdx()` へ転落し、**1 タイルあたり 128 スレッド × 16 回 = 2,048 回の 32-bit ソフトウェア整数除算（`sIdx / pc.compressRatio`）と 2,048 回の `selectedGroups[]` グローバル読込** を K/V それぞれで毎回繰り返していました。

---

## 2. 最適化内容（新規 SPIR-V 0・追加 SMEM 0 B・追加 VRAM 0 B）

### 2.1 `compressRatio == 4` 専用無分岐高速経路（`fastGroup4`）と 8 グループ先読み

`Bc = 32` キーの 1 タイルは `compressRatio == 4` においてちょうど **8 グループ（`g0..g7`）** です。
しかも `loadKVTileK` / `loadKVTileV` の 2-way MLP ループ（`pair = 0..3`, `tkA = pair*8 + warpId`, `tkB = tkA + 4`）では、**各 `pair` 内で全 4 ワープ（`warpId = 0..3`）が同一の 2 グループ（`g_{2p}`, `g_{2p+1}`）の連続 4 トークンをちょうど 1 トークン/ワープで分担**します。

そこでループ先頭で 8 グループ番号を `uvec4 gLo, gHi` へ 1 回だけワープ一様先読みし、K と V の両タイルロードで再利用します。

```glsl
uint gBase = selBase + (tileStart >> 2u);
gLo = uvec4(selectedGroups[gBase + 0u], selectedGroups[gBase + 1u],
            selectedGroups[gBase + 2u], selectedGroups[gBase + 3u]);
gHi = uvec4(selectedGroups[gBase + 4u], selectedGroups[gBase + 5u],
            selectedGroups[gBase + 6u], selectedGroups[gBase + 7u]);
```

これにより `loadKVTileK` / `loadKVTileV` 内のキー解決は `kIdxA = (gA << 2u) | warpId`・`kIdxB = (gB << 2u) | warpId` の **シフト＋OR のみ（整数除算 0 回・`selectedGroups` 再読込 0 回）** へ劇的に簡素化されます。

### 2.2 汎用 2 冪 `compressRatio` のビットシフト無除算化

端数テールタイルや `compressRatio = 2 / 8 / 16` などのモデルに対しても、ループ前に `ratioIsPow2` / `ratioShift = findLSB(pc.compressRatio)` / `ratioMask` を算出し、`resolveSparseKeyIdx` 内の 32-bit 整数除算・乗算をビットシフト＆マスクへ置換しました。

### 2.3 `KV_Q8`（`unpackAndStoreKV8Q8`）の `0x4B000000u` マジック FP32 変換

`KV_Q8` 変種（`gqa_attention_gqa8_coopmat_q8` / `_sparse_q8`）の 8 要素量子化展開について、1/4 レート XU/SFU パイプの `bitfieldExtract`＋`I2F.S32.F32`（128 発/タイル）を `q ^ 0x80808080u`（`int8 → uint8(+128)`）＋`uintBitsToFloat(0x4B000000u | byte) - 8388736.0`（0 ULP 厳密）へ置換し、フルレート FP32 パイプへ移行しました。

---

## 3. 実測結果（2× RTX 5060 Ti 16 GB・`UD-Q4_K_M`・`pp4096`）

### カーネル単体（`AMATSUBAME_GPU_TIMING=1`、`pp4096`）

| 指標 | Phase 33-4 (`main`) | Phase 34-1 (本 PR) | 変化 |
| --- | ---: | ---: | ---: |
| GPU 0 `gqa_attention_gqa8_coopmat_sparse` (`f16`, 32 回) | `45.90 ms` | **`37.06–37.47 ms`** | **`-8.6 ms` (-18.8%!!)** |
| GPU 1 `gqa_attention_gqa8_coopmat_sparse` (`f16`, 48 回) | `69.91 ms` | **`56.47–56.59 ms`** | **`-13.4 ms` (-19.2%!!)** |
| GPU 0 + 1 `sparse` 合計 (`f16`) | `115.81 ms` | **`93.53–94.06 ms`** | **`-22.0 ms` (-19.0%!!)** |
| GPU 1 `gqa_attention_gqa8_coopmat_sparse_q8` (`q8`, 48 回) | `79.88 ms` *(Phase 31-3)* | **`60.14–60.36 ms`** | **`-19.5 ms` (-24.5%!!)** |

### クリーン Release 総合ベンチマーク（診断用環境変数すべて解除）

| 条件 | 従来最速 | Phase 34-1 (本 PR) | 備考 |
| --- | ---: | ---: | --- |
| **2× `UD-Q4_K_M` `pp4096` (`f16` KV)** | `1,018.99 ms` (`4,019.68 tok/s`) | **`930.96 ms` (`4,399.77 tok/s`)** | **初の 1 秒切り・`llama.cpp` 比 212.5%・過去最速!!** |
| **2× `UD-Q4_K_M` `pp4096` (`q8` KV)** | `1,050.96 ms` (`3,897.38 tok/s`) | **`999.19 ms` (`4,099.33 tok/s`)** | **`q8` KV でも初の 1 秒切り & 4,099 tok/s!!** |
| **1× `UD-IQ2_M` `pp4096` (`f16` KV)** | — | **`1,549.29 ms` (`2,643.80 tok/s`)** | `generated_tokens` 全 3 条件完全一致 |
| **テスト検証** | — | `Phase22CoopMatAttentionTests` 3/3 PASS | `compressRatio=4` (`fastGroup4`) & `16`、FP16/Q8_0、Vulkan Validation PASS |
