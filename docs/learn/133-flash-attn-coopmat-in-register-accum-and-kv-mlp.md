# 133. FlashAttention-2 CoopMat のレジスタ常駐 `accO`（`rowIdMat`）＆ 2-way MLP KV ロード（Phase 30-1）

## 概要

Phase 30-1 では、長文 Prefill（`pp2048` / `pp4096`）で大きな比重を占めていた Tensor Core 版 FlashAttention-2 カーネル（`Shaders/glsl/gqa_attention_gqa8_coopmat.comp`、Dense/Sparse × FP16/Q8_0 全 4 変種）を刷新し、**新規 SPIR-V 0・追加 SMEM 0 B・100% クロスベンダー準拠** のまま **`gqa_attention_gqa8_coopmat` を `-20%` 短縮、`2× UD-Q4_K_M pp4096` を `-61.7 ms`（`3,746.7 → 3,970.9 tok/s`, +6.0%）** へ引き上げました。

---

## 解決した 3 つのボトルネック

### 1. 出力 `O[16, 64]` の Tensor Core Accumulator 直接常駐（`rowIdMat` 技法）

従来の `gqa_attention_gqa8_coopmat.comp` では、Online Softmax の行別リスケール係数 `alpha[row]` を出力 `O` へ掛ける際、`VK_KHR_cooperative_matrix` の要素インデックス `i` と行番号 `row` の対応がベンダー実装依存であるため、毎 32 キータイルごとに 4 つの `dBlock` すべてで：

1. 一時アキュムレータ `dO = P * V` を算出
2. `coopMatStore(dO, sS[warpId], ...)` で共有メモリへ書き出し（1 KiB）
3. `subgroupMemoryBarrierShared() + subgroupBarrier()`
4. `sS[warpId]` から 32 要素を読み戻し `o = o * alpha + dO`
5. 次の `dBlock` の前に再び `subgroupMemoryBarrierShared() + subgroupBarrier()`

という **1 タイルあたり 4 回の `coopMatStore` + 32 SMEM 読込 + 7 回の `subgroupBarrier()`** を繰り返していました（`pp4096` の Sparse Attention では 1 WG あたり最大 **448〜896 回の `subgroupBarrier()`**）。

本 PR では、初期化時に 1 回だけ `sS[warpId][r * 16 + c] = float(r)`（追加バリア 0）を書き込み、`coopMatLoad(rowIdMat, sS[warpId], 0u, 16u, RowMajor)` を実行することで、**任意のベンダー・任意の Subgroup 実装において各要素 `i` が属する行番号 `uint(rowIdMat[i])` を完全に移植可能に取得**します。

```glsl
// 毎タイル: SMEM 往復 0 回・subgroupBarrier 0 回で 4 つの coopmat 出力を直接リスケール
if (tileStart > 0u) {
  for (int i = 0; i < accO0.length(); ++i) {
    float a = sAlpha[uint(rowIdMat[i])];
    accO0[i] *= a;
    accO1[i] *= a;
    accO2[i] *= a;
    accO3[i] *= a;
  }
}
// そのまま accO0..accO3 へ直接 Tensor Core 累積！
accO0 = coopMatMulAdd(matP0, matV0, accO0);
accO0 = coopMatMulAdd(matP1, matV1, accO0);
```

さらに最終出力（ループ外・1 回のみ）も、既存の 512-float `sS[warpId]` へ 2 タイル（`accO0+accO1`, `accO2+accO3`）ずつ同時展開することで、最終エピローグの `subgroupBarrier` も最小化しました。

### 2. フルタイル（`tileLen == 32`）の 2-way MLP KV ロード

`loadKVTileK` / `loadKVTileV` に `tileLen == 32u` 専用高速経路を設け、`tkA` と `tkB = tkA + 4` の 2 キー分の `uvec4`（FP16 KV / Q8_0 KV 双方）を同時先発行してからアンパック・格納することで、グローバルメモリ遅延の隠蔽度（MLP）を 2 倍化しつつ、毎ステップの境界分岐 `if (tk < tileLen)` を撤廃しました。

### 3. 内部タイル因果マスク分岐撤廃 ＆ Sparse パディング初期化のループ外移動

- Dense 経路では各ワープ担当 4 行の最小有効キー数 `minValidKeys` を事前算出し、`tileStart + 32u <= minValidKeys` を満たす大半の内部タイルから要素別因果マスク分岐と `-1e30` 選択を撤廃しました。
- Sparse 経路では、毎タイル実行していたパディング行 `8..15` の `sP` ゼロ埋めと、未初期化になり得る `sAlpha[8..15]` / `sLFinal[8..15]` の安全初期化をループ前の 1 回に集約しました。

---

## 実機計測結果（RTX 5060 Ti 16 GB・Release クリーン条件）

### カーネル単体（`AMATSUBAME_GPU_TIMING=1`・`2× UD-Q4_K_M pp2048`）

| カーネル | Phase 29-4 (`main`) | **Phase 30-1（本 PR）** | 改善幅 |
| --- | ---: | ---: | ---: |
| **GPU 0 `gqa_attention_gqa8_coopmat` (28 回)** | `11.75 ms` | **`9.39 ms`** | **`-20.1%` (`-2.36 ms`)** |
| **GPU 1 `gqa_attention_gqa8_coopmat` (42 回)** | `18.05 ms` | **`14.48 ms`** | **`-19.8%` (`-3.57 ms`)** |
| **2× GPU 合計** | `29.80 ms` | **`23.87 ms`** | **`-19.9%` (`-5.93 ms`)** |

### エンドツーエンド実モデル（診断用環境変数すべて解除）

| モデル / 条件 | Phase 29-4 (`PR #204`) | **Phase 30-1（本 PR）** | 改善幅 | `llama.cpp` Vulkan 比 |
| --- | ---: | ---: | ---: | ---: |
| **`2× UD-Q4_K_M pp4096` (`f16` KV)** | `3,746.71 tok/s` (`1,093.22 ms`) | **`3,970.93 tok/s` (`1,031.50 ms`)** *(2 回目 `3,968.81`)* | **`+6.0%` (`-61.72 ms`・8/8 ビット完全一致!!)** | **`191.8%`** (`2,070.53`) |
| **`2× UD-Q4_K_M pp4096` (`q8` KV)** | — | **`3,897.38 tok/s` (`1,050.96 ms`)** | **8/8 ビット完全一致** | **`188.2%`** |
| **`2× UD-Q4_K_M pp2048` (`f16` KV)** | `4,524.34 tok/s` (`452.66 ms`) | **`4,547.48 tok/s` (`450.36 ms`)** | **`-2.30 ms`（過去最速更新!!）** | **`196.6%`** (`2,313.48`) |
| **`1× UD-IQ2_M pp2048` (`f16` KV)** | `2,728.45 tok/s` (`750.61 ms`) | **`2,749.47 tok/s` (`744.87 ms`)** | **`-5.74 ms`（初の 745 ms 切り・8/8 ビット完全一致!!）** | — |

---

## 併せて実施した不採用 A/B 実験の記録

本フェーズ着手前に 2 つの仮説を実機クリーン計測で検証し、いずれも明確に悪化したため不採用としました（将来の再試行防止として記録）：

1. **MoE Prefill `Down`（`[2048×512]`）の小タイル `dp4a_2col` 分離**:
   - `Gate+Up` と異なり `Down` は単一カーネルで 3 カーネル融合の恩恵がなく、出力列が 4 倍（256 WG/tile vs CoopMat 32 WG/tile）＋`K = 512`（2 SB のみ）＋`quantize_q8_1_small_tiles`・WAW バリア追加コストが上回り、`2× Q4`（`downThresh=2/4/6` すべてで `+0.6〜+3.7 ms`）・`1× IQ2`（クリーン `pp2048` `750.6 → 769.9 ms`, `+19.3 ms`）の双方で悪化。
2. **`2× UD-Q4_K_M` の `19/21 → 20/20` 再分割**:
   - WDDM 主 GPU（GPU 0）へ Full Attention 層（Layer 19）を 1 層移したクリーン実測では、`pp2048` `452.7 → 473.0 ms`（`+20.3 ms`）・`pp4096` `1,093.2 → 1,119.1 ms`（`+25.9 ms`）・`pp64` `59.77 → 60.27 ms` と全指標で悪化。現行 `19/21` 分割が実測最適であることを再確認。
