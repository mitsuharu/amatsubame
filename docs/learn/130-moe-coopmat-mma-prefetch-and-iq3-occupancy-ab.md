# 130. MoE CoopMat の追加レジスタ 0 MMA 重複重み先発行・`Q6_K` `ql` 再利用 ＆ `IQ3` 占有率崖 A/B 実証（Phase 29-2）

## 1. 背景とプロファイル分析

Phase 29-1 完了後の `2× UD-Q4_K_M` `pp256` 実測プロファイル（`AMATSUBAME_GPU_TIMING=1`）では、MoE グループ化 CoopMat カーネル（`Shaders/glsl/linear_moe_kquant_coopmat.comp`）が **GPU 0 全体の 45.6%（`33.03 ms`）、GPU 1 全体の 38.0%（`22.43 ms`）** を占める最大ボトルネックでした。

`linear_moe_kquant_coopmat.comp` の既存実装を精査すると、以下の 2 つの無駄が残っていました。

1. **既存キャッシュレジスタの遊休（レイテンシ露出）**:
   - `Q4_K` / `Q5_K` は 2 サブブロック共有の `cachedQv`（`uvec4`）、`IQ4_XS` は `cachedIq4Qv`（`uvec2`）、`IQ2_S` は 4 サブブロック共有の `iq2Q0..3` / `iq2S0..3` をすでにレジスタ確保しているにもかかわらず、奇数サブブロック（`sub = 1, 3, 5, 7`）や 4 番目サブブロック（`sub = 3, 7`）で `sB` 展開が終わった後の **Tensor Core MMA 実行中にメモリユニットが完全遊休** し、次サブブロック冒頭の `barrier()` 前で同期的に次重みを読み込んでストールしていました。
2. **`Q6_K`（`USE_BK64`）の `ql` 2 重読込**:
   - `Q6_K` の `subPair = 1, 3`（高ニブル）は `subPair = 0, 2`（低ニブル）と同一の `ql[0..63]` / `qh[0..31]` を使用するにもかかわらず、毎 `subPair` で `read4U32LE` を 2 回ずつ再発行していました。

---

## 2. 追加レジスタ 0 のソフトウェアパイプライニング設計

新規 SPIR-V・追加 VRAM・追加バリアはいずれも **0** のまま、既に確保済みのキャッシュレジスタの寿命終了直後（`barrier()` 後・Tensor Core `coopMatMulAdd` 直前）へ次チャンク読込を前倒ししました。

- **`Q4_K` / `Q5_K`**:
  - 初回（`sb = 0, subPair = 0`）をループ前に事前ロード。
  - `sub = 1, 3, 5` の `barrier()` 直後、`cachedQv`（および `FUSED_GATE_UP` 時は `cachedQvU`）が死んだ直後に次 `subPair` の `wU32x4` を発行し、直後の 2〜8 回の `coopMatMulAdd` と完全重複。
  - `sub = 7`（`sb + 1 < numSuperBlocks`）では `dm / s0..s2 / qhV / cachedQv` がすべて死んだ直後に次スーパーブロックのヘッダ＋`qhV`＋先頭 `cachedQv` を先発行。
- **`IQ4_XS`**:
  - `sub = 1, 3, 5, 7` の `barrier()` 直後に次ペアの `curIq4Qv` + `cachedIq4Qv`（`sub == 7` では次 `sb` の `hdr` も）を 64-bit `uvec2` 連読で先発行。
- **`Q6_K`（`USE_BK64`・`TILE_M64` Down 含む）**:
  - `totalSteps = numSuperBlocks * 4` へ単一ループ化し、`nextSubPair = 0, 2`（`!nIsB`）のみで `qh` + `qlA` + `qlB` を 4 ステップ MMA 直前に先発行。`nextSubPair = 1, 3` は `ql` / `qh` をレジスタ再利用して 2 バイトの `scales` のみ更新（**`ql` グローバル読込を 50% 削減**）。
- **`IQ2_S`（遅延 `subgroupShuffleXor` 先発行）**:
  - `barrier()` 直後〜MMA 直前には純粋な `read4U32LE`（依存なし）のみを発行してストールを防ぎ、`subgroupShuffleXor(..., 1u)` と `unpackHalf2x16(dRaw)` は次チャンク冒頭（`iq2Lane == 0`）へ遅延させることで、`4.92 → 4.84 ms` の実測改善を達成。

---

## 3. 形式別 A/B 実測と `IQ3_XXS` / `IQ3_S` 占有率崖の発見（不採用実証）

全 7 形式へ一括適用して `AMATSUBAME_GPU_TIMING=1` で個別検証した結果、**`Q4_K` / `Q5_K` / `IQ4_XS` / `Q6_K` / `IQ2_S` の 5 形式はすべて明確な改善** を示した一方、`IQ3_XXS` と `IQ3_S` だけは逆効果になる現象が判明しました。

| 形式（`pp256`、`AMATSUBAME_GPU_TIMING=1`） | 変更前 | 試作 A（MMA 前 shuffle 込み） | 試作 B（遅延 shuffle） | 最終採用 | 変化 |
| --- | ---: | ---: | ---: | --- | ---: |
| `Q4_K` MoE CoopMat（2× Q4 GPU 0 + GPU 1） | `10.44 + 7.57 = 18.01 ms` | **`9.54 + 7.05 = 16.59 ms`** | 同左 | **採用** | **`-1.42 ms` (-7.9%!!)** |
| `Q5_K` MoE CoopMat（2× Q4 GPU 0 + GPU 1） | `13.24 + 9.80 = 23.04 ms` | **`13.04 + 9.06 = 22.10 ms`** | 同左 | **採用** | **`-0.94 ms` (-4.1%!!)** |
| `IQ4_XS` MoE CoopMat（2× Q4 GPU 0） | `9.35 ms` | **`8.78–8.91 ms`** | 同左 | **採用** | **`-0.50 ms` (-5.3%!!)** |
| `Q6_K` MoE CoopMat64（2× Q4 GPU 1） | `5.06 ms` | **`4.76–4.78 ms`** | 同左 | **採用** | **`-0.30 ms` (-5.9%!!)** |
| `IQ2_S` MoE CoopMat（1× IQ2 GPU 0） | `4.92 ms` | `4.95 ms` *(shuffle ストール)* | **`4.84 ms`** | **試作 B 採用** | **`-0.08 ms` (-1.6%)** |
| `IQ3_XXS` MoE CoopMat（1× IQ2 GPU 0） | **`13.45 ms`** | `13.91 ms` (+0.46 ms) | `14.92 ms` (+1.47 ms) | **不採用（既存維持）** | `0.00 ms`（回帰 0） |
| `IQ3_S` MoE CoopMat（1× IQ2 GPU 0） | **`8.95 ms`** | `9.18 ms` (+0.23 ms) | `9.88 ms` (+0.93 ms) | **不採用（既存維持）** | `0.00 ms`（回帰 0） |

### なぜ `IQ3_XXS` / `IQ3_S` だけが悪化したのか
1. **MMA 前 `subgroupShuffleXor` によるデータ依存ストール（試作 A）**: `read4U32LE` の直後に `subgroupShuffleXor` を置くと、ワープが `read4U32LE` 完了を待ってからでないと `coopMatMulAdd` へ進めないため、レイテンシ隠蔽が成立しません。
2. **外ループ跨ぎ生存区間拡大によるレジスタ占有率崖（試作 B）**: `IQ3_XXS` / `IQ3_S` の `FUSED_GATE_UP` は `iq3Aux0..3` / `iq3Q0..3`（Gate+Up で 16 ワード）を保持するため元々 64 レジスタ境界付近にあります。変数を外側の `sb` ループ外へ引き上げると生存区間が広がり、SM あたりアクティブワープ数が半減する「レジスタ占有率崖」を踏みました。一方、`IQ2_S` は `sIqGrid[1024]`（8 KiB）により元々 SMEM 律速だったためレジスタ増加の影響を受けず、遅延 shuffle による先発行が純粋に効きました。

---

## 4. クリーン Release エンドツーエンド実測（Windows RTX 5060 Ti 16 GB・`f16` KV・100% ビット一致）

| モデル / 指標 | Phase 28-4 / 29-1 時点 | Phase 29-2 | 改善・`llama.cpp` Vulkan 比 |
| --- | ---: | ---: | ---: |
| **2× `UD-Q4_K_M` `pp64`** | `1,020.01 tok/s` (`62.74 ms`) | **`1,035.26 tok/s`** (`61.82 ms`) | **+1.5%・`133.0%`（過去最速!!）** |
| **2× `UD-Q4_K_M` `pp2048`** | `4,329.06 tok/s` (`473.08 ms`) | **`4,415.68 tok/s`** (`463.80 ms`) | **`-9.28 ms` / 初の 4,400 超・`190.9%`!!** |
| **2× `UD-Q4_K_M` `pp4096`** | `3,641.8 tok/s` (`1,124.71 ms`) | **`3,692.40 tok/s`** (`1,109.31 ms`) | **`-15.40 ms`・`178.3%`（過去最速!!）** |
| **2× `UD-Q4_K_M` `pp256` GPU sum** | GPU 0 `72.40` / GPU 1 `59.08 ms` | **GPU 0 `70.69` / GPU 1 `55.66 ms`** | **計 `-5.13 ms` (-3.9%!!)** |
| 1× `UD-IQ2_M` `pp2048` | `2,688.20 tok/s` (`761.85 ms`) | `2,687.02 tok/s` (`762.18 ms`) | 同等維持・100% ビット一致 |
