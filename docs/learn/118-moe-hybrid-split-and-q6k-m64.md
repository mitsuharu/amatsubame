# 118. `rCount` 適応ハイブリッド MoE Prefill 分割（`dp4a` + CoopMat）と `Q6_K` `TILE_M64`（Phase 26-2）

## 1. 背景と実機プロファイル分析

`Qwen4-35B-A3B`（256 Expert, Top-8）の Prefill において、全 40 層のルーティング分布を実測すると、1 つの層の中に **トークン数が極端に偏った 2 種類の Expert** が同時に存在します。

| Prefill 長 | `1 <= rCount <= 4`（小タイル）の割合 | `rCount > 32`（ホット Expert）の出現数 |
| --- | --- | --- |
| `pp64`（512 スロット） | **65〜77%**（50〜114 / 80〜148 タイル） | 稀（0〜1 タイル） |
| `pp256`（2,048 スロット） | **42〜55%**（55〜109 / 140〜218 タイル） | **12〜20 Expert/層**（最大 180〜252 行、余剰分割 20〜53 タイル/層） |

従来の単一タイル戦略（全 Expert を `CoopMat16` または `CoopMat32` で処理）には、両端の偏りによる 2 つの構造的ボトルネックが残っていました。

1. **小タイル側（`1 <= rCount <= 4`）の Tensor Core ゼロパディング無駄**:
   - `CoopMat` の `16×16×16` MMA は行数が 1〜4 でも常に 16 行分の共有メモリ展開と 2 回（Gate / Up 別個）の重み展開・`siluMul` 往復が発生し、実測で **`~8.4 µs/tile`** を消費します。
   - 一方、4 行融合 `dp4a`（`linear_*_dp4a_gate_up_grouped_id`）は Gate + Up + SiLU を 1 発で完結して直接 `act` へ書き出すため、実測 **`~4.3 µs/tile`**（約 **2.0× 高速**）で完了します。
   - ただし `Down` 射影（`[2048×512]`・`numBlocks = 2`）では `CoopMat`（`~2.5 µs/tile`）が `dp4a`（`~3.9 µs/tile`＋`quantize_q8_1(act)`）を上回るため、`Down` は全 Expert を `CoopMat` に維持します。
2. **ホット Expert 側（`rCount > 32`）の重み再読込（特に `Q6_K` `Down`）**:
   - 長文 Prefill（`seqLen >= 128`）では、GPU 1 の末尾 8 層（`32..39` 層）に配置された `Q6_K` `Down`（既に `SMEM = 18.3 KiB` で 4 WG/SM 占有率）が 32 行ごとに同じ重みを何度も再読込していました。
   - `Q6_K` `Down` を `64×64`（`TILE_M64`、`SMEM = 22.5 KiB`）へ拡張しても 4 WG/SM 占有率は不変のまま、ホット Expert の重み読込回数を最大半減できます。
   - なお、`Q4_K`/`Q5_K`/`IQ4_XS`（6 WG/SM 占有）に `TILE_M64` を適用する A/B 実験では 4 アキュムレータによるレジスタ圧迫で 6 → 4 WG/SM へ低下し `+1.5 ms` 回帰したため、`TILE_M64` は `Q6_K` 非融合 `Down` 専用とします。

## 2. アーキテクチャと実装詳細

### 2.1 1 パス 3 系統グルーピング `moe_group_tiles_split.comp`

共有メモリ 5 KiB（`sCount` / `sSmallOff` / `sCoopOff` / `sDownOff` / `sCursor` × 256）のみを用い、1 回の Hillis-Steele スキャンで以下 3 本のタイル記述子兼 `vkCmdDispatchIndirect` 引数バッファを同時生成します。

- `smallTiles`（`1 <= count <= smallThresh`、stride = 8 u32）：`smallTiles[1..3]` が `dp4a_gate_up_grouped_id` の間接ディスパッチ引数。
- `coopTiles`（`count > smallThresh`、stride = 20 or 36 u32）：`coopTiles[1..3]` が非融合 CoopMat Gate/Up の引数、`coopTiles[4..6]` が `silu_mul_tiles` の引数。
- `downTiles`（全 `count > 0`、stride = 20 / 36 / 68 u32）：`downTiles[1..3]` が CoopMat Down（`Q6_K` 長文時は `TILE_M64`）の引数。

### 2.2 タイル限定活性化 `silu_mul_tiles.comp`

`silu_mul_tiles` は `coopTiles` に含まれる行だけに対して $\text{act}[r, c] = \text{SiLU}(\text{gate}[r, c]) \cdot \text{up}[r, c]$ を書き込みます。これにより、`smallTiles` が直接 `act` へ書き出す行と互いに素（disjoint）な書き込み領域を保ちつつ、不要な行の読み書き帯域も 40〜75% 削減します。

### 2.3 Blackwell での SMEM/L2 競合回避（実行順序の重要性）

実機 A/B 検証で非常に重要なハードウェア特性を発見しました。

- 当初、`smallPipe`（ゼロ SMEM・高占有 `dp4a`）と `gatePipe` / `upPipe`（15.4 KiB SMEM・Tensor Core CoopMat）を同一バリア区間で同時実行させたところ、クリーン実行の `2× Q4 pp256` が **`181.8 ms`**、`pp2048` が **`773.0 ms`** まで低下する一方、全ディスパッチ間にバリアが入る `AMATSUBAME_GPU_TIMING=1` の方が `132.2 ms` / `574.0 ms` と **28% も速い** 現象が発生しました。
- 原因は、ゼロ SMEM の大量 `dp4a` WG が SM と L2 を占有した状態で 15.4 KiB SMEM を要する CoopMat WG が並走することによる SMEM 割当・L2 キャッシュ競合です。
- 対策として `smallPipe` のディスパッチ位置を `siluMulTiles` の直後へ移動しました。`siluMulTiles` と `smallPipe` は同一 `act` バッファ（互いに素な行集合）へ書き込むため、`VulkanDevice` のハザード追跡が自動的に `COMPUTE → COMPUTE` バリアを 1 回挿入し、CoopMat フェーズと `dp4a` フェーズをクリーンに分離できます。結果、`2× Q4 pp256` は `181.8 → 122.3 ms`、`pp2048` は `773.0 → 527.5 ms` へ劇的に改善しました。

### 2.4 LUT 系量子化（IQ2/IQ3）に対する長文ガード

`UD-IQ2_M` で使われる `IQ3_XXS` / `IQ2_S` 等（`usesIQGridBuffer == true`）では、`linear_moe_kquant_coopmat` がグリッド LUT を共有メモリ `sIqGrid` へキャッシュする一方、`dp4a_gate_up_grouped_id` はグローバルメモリから直接参照します。実測では短文（`!useTile32`、`pp64`）で分割が `+3.5%` 優位な一方、長文（`useTile32`、`pp2048`）では `sIqGrid` キャッシュ付き CoopMat32 が `+8%` 優位だったため、LUT 系形式への `smallThresh = 4` 分割は `!useTile32` に限定しました。

## 3. 実測パフォーマンス（Windows・RTX 5060 Ti 16 GB・Release クリーン条件・100% ビット一致）

| ベンチマーク（`f16` KV） | 変更前（`main` 最高値） | **Phase 26-2** | 改善幅 | `llama.cpp` Vulkan 比 |
| --- | ---: | ---: | ---: | ---: |
| **2× `UD-Q4_K_M` `pp64`** | `913.4 tok/s` (`70.07 ms`) | **`947.53 tok/s` (`67.54 ms`)** | **+3.7% (`-2.53 ms`)** | **121.7%** |
| **2× `UD-Q4_K_M` `pp256`** | `1,924.9 tok/s` (`133.00 ms`) | **`2,093.56 tok/s` (`122.28 ms`)** | **+8.8% (`-10.72 ms`, 初 2,000 超)** | **110.4%** |
| **2× `UD-Q4_K_M` `pp2048`** | `3,659.2 tok/s` (`559.68 ms`) | **`3,882.73 tok/s` (`527.46 ms`)** | **+6.1% (`-32.22 ms`)** | **167.8%** |
| **2× `UD-Q4_K_M` `pp4096`** | `3,218.9 tok/s` (`1,272.5 ms`) | **`3,325.80 tok/s` (`1,231.58 ms`)** | **+3.3% (`-40.9 ms`)** | **160.6%** |
| **1× `UD-IQ2_M` `pp64`** | `1,252.5 tok/s` (`51.10 ms`) | **`1,296.70 tok/s` (`49.36 ms`)** | **+3.5% (初の 50 ms 切り)** | — |
| **1× `UD-IQ2_M` `pp256`** | `2,381.1 tok/s` (`107.51 ms`) | **`2,383.05 tok/s` (`107.43 ms`)** | **+0.1%（回帰なし）** | — |
| **1× `UD-IQ2_M` `pp2048`** | `2,562.7 tok/s` (`799.15 ms`) | `2,545.13 tok/s` (`804.67 ms`) | 同等（回帰なし） | — |
