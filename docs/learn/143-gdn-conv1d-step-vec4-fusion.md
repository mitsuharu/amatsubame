# 143. GatedDeltaNet `causal_conv1d_silu` ＋ `gated_deltanet_step_vec4` 融合（Phase 32-3 / Milestone 27）

## 1. 背景と狙い

Qwen4-35B-A3B の 40 層中 **30 層** を占める `GatedDeltaNet` 層では、通常 Decode（`seqLen = 1`）および MTP 投機的デコード検証バッチ（`seqLen = 2..4`）の毎ステップで、以下の 2 カーネルが直列に実行されていました。

1. `causal_conv1d_silu`（または `_snap`・32 WG）: `rawQKV [seq, 8192]` と `convHistory [8192, 3]` を読み、Depthwise Causal Conv1D ($K=4$) + SiLU を計算して一時バッファ `convOut [seq, 8192]` へ書き出し、`convHistory`（＋MTP 時は `snap0..2`）をインプレース更新。
2. **フルパイプラインバリア**（Compute → Compute）。
3. `gated_deltanet_step_vec4`（または `_snap`・128 WG）: 2 MiB 再帰状態 $S$（`[32, 128, 128]`）と `convOut` を読み、L2 正規化＋Gated Delta Rule 更新＋出力書き出し。

この分離構造により、1 ステップあたり **30 回の小カーネルディスパッチ・30 回のフルパイプラインバリア・30 本の `convOut` 一時バッファ確保／解放・`30 × seq × 32 KiB` の VRAM 往復** が毎回発生していました。

## 2. 設計と実装（レースフリーダブルバッファ `convHistoryAlt` ＆ レジスタ重複融合）

### 2.1 なぜ単純インプレース融合は競合するのか（GVA 構造とレースフリー設計）

Qwen4 の GatedDeltaNet は GVA（Grouped Value Attention）構成（`numKHeads = 16`, `numVHeads = 32`, `gvaRepeat = 2`）を持ち、2 つの V ヘッド（さらに `headVDim = 128` を 4 タイルに分割するため計 8 個の Workgroup）が同一の K ヘッド（Q/K チャネル）を参照します。

もし `gated_deltanet_step_vec4` 内で `convHistory` をインプレース更新すると、ある WG が更新した直後の `convHistory` を別 WG が読み出す **WG 間データ競合（RAW/WAR ハザード）** が発生します。

そこで `DeltaNetDeviceStateBox` へ各層 1 本の軽量裏バッファ `convHistoryAlt`（`8192 × 3 × 4 B = 96 KiB/層`、30 層計わずか **`2.81 MiB` VRAM**）を追加し、完全レースフリーなピンポン設計を採用しました。

- **読込専用 `histIn`（binding 8）** と **書込専用 `histOut`（binding 9）** を分離。
- **Q / K チャネル書込権**: `isPrimaryKWriter = (dvTile4 == 0) && (tiledKeyHeads ? hv < numKHeads : hv % gvaRepeat == 0)` の Workgroup-uniform 条件で、各 `hk` につき **グリッド全体で厳密に 1 WG のみ** が `histOut`（および `_snap` 時は `snap0..2Hist`）へ書き出します。
- **V チャネル計算＆書込権**: 各 WG `(hv, dvTile4)` が担当する 32 個の V チャネルはグリッド全体で完全に素（disjoint）であり、**Warp 0 の 32 スレッド** が 128-bit `vec4` 重みロード `convWData4[cV]` と 32 連コアレス `qkvData` 読込で 1 対 1 に Conv1D + SiLU を計算し、`shared float sV4[4][32]`（512 B）と `histOut` へ出力します。同時に **Warp 1** が `decay` / `beta` を並列計算します。
- カーネル発行直後に CPU 側で `swapConvHistoryWithAlt(layerIndex:)` により `states[layerIndex].convHistory ↔ convHistoryAlts[layerIndex]` を O(1) ポインタ交換します。`restoreAllFromSnapshot` や `restoreAllFromHost` とは独立しているため既存のスナップショット復元ロジックへ一切干渉しません。

### 2.2 追加バリア 0・状態ロード完全重複・ピークレジスタ抑制

- シェーダー先頭で 8 個の 128-bit `vec4` 再帰状態ロード（`s0..s7`）を最初に発行し、そのメモリレイテンシの裏側で Q / K / V の Conv1D + SiLU・L2 ノルム・`decay`/`beta` 算出を完全に重ね合わせます。
- Q チャネル（128 スレッドが `hk * 128 + tid` を 1 対 1 担当）を完結してから K チャネルへ進むことで、重み `vec4`・履歴 3 要素の計 7 レジスタを再利用しピークレジスタ圧を抑えます。
- V の出力 `sV4[4][32]` は既存の先頭 `barrier()` の直前に書き込まれるため **追加バリアは 0 回** です。さらに再帰ループ内の V 読込がグローバル VRAM から共有メモリ `sV4` ヒットへ昇格します。
- 将来の Phase 32-4（GDN `QKVZ+BA` ストライドゼロコピー化）に備え、Push Constant へ `qkvRowStride` / `rawARowStride` / `rawBRowStride` を先行組み込み済みです。

## 3. 実測パフォーマンス（RTX 5060 Ti 16 GB・Windows Release）

### 3.1 `AMATSUBAME_GPU_TIMING=1` / `AMATSUBAME_PROFILE=1`（`1× UD-IQ2_M`）

| 指標 | Phase 32-2 (`b7ce3b7`) | **Phase 32-3（本 PR）** | 改善 |
| --- | ---: | ---: | ---: |
| `seq=1` 30 層 GDN カーネル | `step_vec4 0.35 ms` + `conv1d` + 30 バリア | **`conv_step_vec4 0.37 ms (30)`** | **+0.02 ms で 30 発火・30 バリア・30 確保を全廃!!** |
| `seq=1` GPU sum / `waitMs` / CPU `gdn` | `10.05–10.09 ms` / `9.85–9.89 ms` / `0.7–0.8 ms` | **`9.93–9.98 ms` / `9.68–9.75 ms` / `0.5–0.6 ms`** | **GPU `-0.12 ms`・`waitMs` `-0.14 ms`・CPU `-0.2 ms`** |
| `seq=4` (`MTP d=3`) 30 層 GDN | `step_vec4_snap 0.54 ms` + `conv1d_snap` + 30 バリア | **`conv_step_vec4_snap 0.57–0.58 ms (30)`** | **GPU sum `-0.16 ms`・`seq=3` `waitMs` `-0.18 ms`** |

### 3.2 クリーン Release ベンチマーク（`f16` KV・出力 100% ビット完全一致）

| 構成・指標 | Phase 32-2 (`b7ce3b7`) | **Phase 32-3（本 PR）** | 改善・備考 |
| --- | ---: | ---: | ---: |
| **`1× UD-IQ2_M` Decode `tg64 @ d=64`** | `114.28 tok/s` (`8.75 ms/tok`, `551.29 ms`) | **`116.67 tok/s` (`8.57 ms/tok`, `539.96 ms`)** | **`+2.39 tok/s` (+2.09%・`-11.33 ms`・初の 116 超 & 540 ms 切り!!)** |
| **`1× UD-IQ2_M` 長文 `tg64 @ d=2048`** | *(旧最速 `97.44 tok/s`, `10.26 ms/tok`)* | **`107.05 tok/s` (`9.34 ms/tok`, `588.49 ms`)** | **単機 2K 長文初の 100/107 超 & 10 ms 切り!!** |
| **`1× UD-IQ2_M` Prefill `pp2048`** | `2,897.80 tok/s` (`706.74 ms`) | **`2,900.30 tok/s` (`706.13 ms`)** | **単機初の 2,900 tok/s 突破!!** |
| **`2× UD-Q4_K_M` Decode `tg64 @ d=64`（同日 A/B）** | `87.16 tok/s` (`11.47 ms/tok`, `722.80 ms`) | **`88.27 tok/s` (`11.33 ms/tok`, `713.75 ms`)** | **`-9.05 ms` (`-0.14 ms/tok`, +1.3%)** |
| **`2× UD-Q4_K_M` MTP `d=3 tg64`** | `156.84–163.92 tok/s` | **`160.39 tok/s` (`392.80 ms`, `6.23 ms/tok`)** | **64/64 非投機ビット完全一致!!** |
| **`2× UD-Q4_K_M` Prefill `pp64`** | `1,089.15 tok/s` (`58.76 ms`) | **`1,092.43 tok/s` (`58.59 ms`)** | **`llama.cpp` Vulkan 比 140.3%・過去最速!!** |
| **`2× UD-Q4_K_M` Prefill `pp2048`** | `4,556.49 tok/s` (`449.47 ms`) | **`4,582.25 tok/s` (`446.94 ms`)** | **`llama.cpp` Vulkan 比 198.1%・過去最速!!** |

## 4. テスト・検証

- `Shaders/compile.sh` ＆ `Shaders/compile.sh --check`（381 SPIR-V `glslc -O`＋`spirv-val`＋SHA-256 マニフェスト一致）
- 新規 `Phase32GDNConvStepFusionTests`（`seq=1..4` 通常／`WithSnapshots` × `tiledKeyHeads=false/true` × ストライド `QKVZ+BA` 結合入力・`DeltaNetDeviceStateBox` ダブルバッファ交換＆スナップショットロールバック）：`convHistory` / `snapHist` **`0.0` ビット完全一致**、`output` / `recurrentState` / `snapState` `<= 1e-6`、非 Wave32 環境（Lavapipe）自動フォールバック検証
- `AMATSUBAME_RUN_VULKAN_TESTS=1 AMATSUBAME_VULKAN_VALIDATION=1` で全関連パリティ・MTP・投機的デコードテスト全通過（Vulkan Validation エラー 0）
- `swift format lint --strict`（変更 6 ファイル全通過）・`git diff --check`
