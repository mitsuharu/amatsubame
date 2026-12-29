# 124. IQ2/IQ3 1-Load コアレス 2-col グループ化 Prefill ＆ `useTile32` 小タイル分割解放（`IQ3` `TILE_M64` A/B 実証）

## 背景と課題

Phase 26-2（PR #190）で導入した `rCount` 適応ハイブリッド MoE Prefill（`moe_group_tiles_split`：`1 <= rCount <= 4` を融合 `dp4a`、`rCount > 4` を非融合 CoopMat へ逃がす）と、Phase 27-1（PR #193）で導入した 2 列/ワープ・128-bit 先発行 `linear_kquant_grouped_gate_up_dp4a_2col` により、2× `UD-Q4_K_M` の Prefill は大幅に高速化されました。

一方、単機 16 GB VRAM へオフロード 0 で全層常駐する低量子化 `1× UD-IQ2_M`（MoE Expert に `IQ3_XXS`×72 / `IQ3_S`×32 / `IQ2_S`×16）では、以下の 2 つの未最適化領域が残っていました。

1. **短文 `pp64`（`sum = 30.46 ms`）**: 小トークン Expert 向け `linear_iq_dp4a_gate_up_grouped_id` が 1 列/ワープかつ非コアレススカラ `readU32LE`/`readU16LE`/`readU8` 読込のままで、`IQ3_XXS` `3.00 ms` + `IQ2_S` `2.24 ms` = **`5.24 ms`（全 GPU 時間の 17.2%）** を消費していた。
2. **中長文 `pp256` / `pp2048`（`useTile32`）**: 旧スカラ `linear_iq_dp4a` が遅かったため、`VulkanIndirectMoE` は `allowSmallSplit` を `!useTile32 || !usesIQGridBuffer` へ制限しており、`pp256`（平均 8 tok/expert で 20〜30% の Expert が `1..4` トークン）および `pp2048` の全チャンクで小トークン Expert も 32 行パディング付き `CoopMat32` へ落ちていた。

---

## 設計と実装

### 1. Wave32 1-Load コアレス 2-col `linear_iq_grouped_gate_up_dp4a_2col.comp`（全 5 形式）

`IQ2_XXS`（66 B）・`IQ2_XS`（74 B）・`IQ2_S`（82 B）・`IQ3_XXS`（98 B）・`IQ3_S`（110 B）の全 5 形式向けに、共有メモリ 0 / `barrier()` 0 の専用グループ化 2 列/ワープ融合カーネルを新設しました（`linear_<fmt>_dp4a_gate_up_grouped_2col_id.spv`×5、計 376 SPIR-V）。

- **1-Load コアレス `subgroupShuffle` × 4 方向先発行**:
  各 IQ ブロックは最大 110 B（3 バイトのオフセット端数を含めても最大 113 B <= 128 B = 32 レーン × 4 B）に収まるため、各ワープが `Gate col0` / `Up col0` / `Gate col1` / `Up col1` の 4 ブロックを 32 レーン連続 `wU32[(blk >> 2) + laneId]` で 1 命令ずつ先発行し、`common/iq_unpack.glsl` の `iqDecode8Shfl` でレジスタ上展開します。
  末尾ブロック境界でもバッファ超過を起こさないよう、`wordsNeeded = ((blk & 3) + IQ_BLOCK_BYTES + 3) >> 2` でレーン単位の厳密境界ガードを入れ、任意バイトオフセット（`align = 1`）を安全に処理します。
- **`rCount == 1` 専用高速経路 ＋ `rCount = 2..4` の `col0`/`col1` 分離展開**:
  `rCount == 1` はアキュムレータ 4 本（`g0, u0, g1, u1`）と L1 1 回読込の `xQ8` で最短実行し、`rCount = 2..4` は 4 ブロックを先発行ロードした後に `col0`（Gate+Up）と `col1`（Gate+Up）を分離展開＋インライン L1 `xQ8` 読込することで、レジスタスピルを抑えながら 4 射影の入力再利用を両立します。
- **出力列配置**: `local_size = (32, 4, 1)` = 8 出力列/WG（`guSmallGroups = (outFeatures + 7) / 8`）、非 8 倍数 `outFeatures` にも対応（`hasCol1 = col1 < outFeatures`）。

### 2. `useTile32` 時の IQ2/IQ3 小タイル分割（`allowSmallSplit`）解放

1-Load コアレス 2-col 化により `1 <= rCount <= 4` の実行単価が大幅に下がったため、`VulkanIndirectMoE.forwardIndirectMoERoutedPrefill` の IQ 除外ガードを撤去し、`useTile32`（`pp256` / `pp2048`）でも `smallThresh = 4` のハイブリッド分割を有効化しました。

### 3. 実機 A/B 実証で不採用とした案: `IQ3_S` / `IQ3_XXS` Down `TILE_M64`

`Q6_K Down` で大きく効いた 64 行タイル（`TILE_M64`）を `IQ3_S`（`sIqGrid` 2 KiB、計 16.5 KiB SMEM）および `IQ3_XXS`（`sIqGrid` 1 KiB、計 15.5 KiB SMEM）の非融合 Down にも試作し、実機プロファイル（`1× UD-IQ2_M`, RTX 5060 Ti 16 GB）で検証しました。

| 対象カーネル（`1× UD-IQ2_M`） | `TILE_M32` | `TILE_M64`（A/B 試作） | 判定 |
| --- | ---: | ---: | --- |
| `linear_iq3_s_moe_coopmat`（20 層 Down・`pp256`） | **`9.30 ms`** | `10.17 ms` (+9.4%) | **不採用** |
| `linear_iq3_xxs_moe_coopmat`（8 層 Down・`pp256`） | **`0.38 ms/call`** | `0.57 ms/call` (+50.0%) | **不採用** |
| `pp256` E2E / `pp2048` E2E | **`107.43 ms` / `799.15 ms`** | `111.11 ms` / `1,014.04 ms` | **不採用・完全撤去** |

**原因**: `Q5_K` `TILE_M64`（Phase 27-1）と同様、4 個の `coopmat` アキュムレータ（`accGate0..3`）と IQ3 4 ワード連読レジスタ（`iq3Q0..3` / `iq3Aux0..3`）の同時生存がレジスタ占有率を落とし、かつ `chunkSize = 256`（平均 8 tok/expert）では 32 行超過タイル自体が少ないため利得より占有率低下が上回りました。実測結果に基づき `TILE_M64` は `Q6_K` 専用を維持し、未使用の `iq3_*_coopmat64.spv` は撤去しました。

---

## 実機計測結果（Windows + 1× RTX 5060 Ti 16 GB・Release・診断環境変数すべて OFF・`f16` KV）

### カーネル単体（`pp64`、`AMATSUBAME_GPU_TIMING=1`）

| カーネル | Phase 27-3 以前（1-col スカラ） | **Phase 27-4（1-Load コアレス 2-col）** | 改善 |
| --- | ---: | ---: | ---: |
| `linear_iq3_xxs_dp4a_gate_up_grouped*_id` (16 層) | `3.00 ms` | **`2.72 ms`** | **-9.3% (`-0.28 ms`)** |
| `linear_iq2_s_dp4a_gate_up_grouped*_id` (8 層) | `2.24 ms` | **`2.16 ms`** | **-3.6% (`-0.08 ms`)** |
| `pp64` GPU 合計 | `30.46 ms` | **`30.11 ms`** | **`-0.35 ms`** |

### End-to-End クリーン Release（`1× UD-IQ2_M`・全 40 層常駐・100% ビット一致）

| ベンチマーク | Phase 27-3 以前 | **Phase 27-4** | 改善 |
| --- | ---: | ---: | --- |
| **`pp64`** | `1,296.7 tok/s` (`49.36 ms`) | **`1,296.94–1,304.16 tok/s`** (`49.07–49.35 ms`) | **単機初の 1,300 tok/s 突破!!** |
| **`pp256`** | `2,383.1 tok/s` (`107.43 ms`) | **`2,406.48 tok/s`** (`106.38 ms`) | **-1.05 ms・単機初の 2,400 tok/s 突破!!** |
| **`pp2048`** | `2,562.7 tok/s` (`799.15 ms`) | **`2,581.49 tok/s`** (`793.34 ms`) | **-5.81 ms（単機最速更新!!）** |

---

## 検証内容

- `Shaders/compile.sh --check`：全 376 SPIR-V シェーダーの `glslc` コンパイル・`spirv-val` 検証・`Shaders/glsl.sha256` 一致を確認。
- `Phase27IQCoalescedGroupedPrefillTests`（`AMATSUBAME_RUN_VULKAN_TESTS=1 AMATSUBAME_VULKAN_VALIDATION=1`）：全 5 種 IQ2/IQ3 形式の `rCount = 1..4` 混在グループ化 Prefill および `seqLen = 128`（`useTile32`）での小タイル分割＋CoopMat32 混在経路が `CPUBackend` と `cosSim > 0.998` で一致し、Vulkan Validation エラー 0 であることを確認（Lavapipe 非 Wave32 環境でも自動的にフォールバック検証が通過）。
- `1× UD-IQ2_M` Release クリーン計測で生成トークン列 100% ビット一致を確認。
