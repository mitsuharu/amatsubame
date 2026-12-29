# 123. MTP `seq=2..4` 重複 Expert 1 回読込統合 & 4 分割 `QKVZ+BA` 結合回復（Phase 27-3）

Phase 27-2 完了後の `AMATSUBAME_GPU_TIMING=1` プロファイルから、MTP 投機的デコードの検証バッチ（`seqLen = 2..4`）に潜んでいた 2 つの帯域・ディスパッチロスを特定し、重複 Expert 1 回読込統合（`moe_topk_dedup_batch4` + `linear_*_moe_gate_up_q81_dp4a_b4` + `linear_*_moe_down_reduce_dp4a_b4`）と 4 方向一括分割（`split_columns4_vec4`）による `QKVZ+BA` 結合回復で解消した設計・A/B 実証・実測結果をまとめます。

---

## 1. 実測プロファイルから見えた 2 つのボトルネック

### 課題 A：MTP `seq=2..4` MoE における同一 Expert 重みの最大 4 倍重複読込

従来の `forwardIndirectMoEBatch4`（Phase 24-1）では、`linear_*_moe_gate_up_q81_dp4a` と `linear_*_moe_down_reduce_dp4a` を `groupCountY = seqLen`（2..4）で起動していたため、連続トークンが同じ Expert を選択しても **各トークンが独立に GDDR7 から同じ Expert の重みを 2〜4 回読み直していました**。その結果、`seq=4` における MoE 時間は `seq=1` 比 **2.2〜3.3 倍**（`2× Q4` GPU 合計 `~7.4–8.1 ms`、`1× IQ2` `~6.1 ms` — 検証ステップ全体の約 30%）を占めていました。

### 課題 B：`seq=2..4` で分離していた `QKVZ+BA` 結合射影（+60 ディスパッチ/verify）

`Qwen4GatedDeltaNet` の 4 射影結合重み `inProjQKVZBAFused [12352×2048]` はゼロコピービューが使える `seqLen == 1` のみに限定されていたため、`seq = 2..4` では毎層 `inProjQKVZ [12288×2048]` ＋ `splitLastDim` ＋ 極小 `inProjBA [64×2048]` ＋ 2 回目の `splitLastDim` の 4 ディスパッチに分かれ、30 層分で **+60 ディスパッチ・+30 バリア/verify** が発生していました。

---

## 2. 設計と実装

### 2.1 `moe_topk_dedup_batch4.comp`（追加ディスパッチ 0・追加バリア 0 の重複圧縮）

- Wave32 専用・**1 WG × 4 ワープ（`local_size = (32, 4, 1)`）** 構成。
- 前半で各ワープ `r = 0..<seqLen` が `moe_topk_warp` と完全同一の Top-K 選択を並列実行し、`outPacked` と共有メモリ `sExp[32]` / `sWeight[32]` へ格納します。
- 単一 `barrier()` 後、ワープ 0 の 32 レーンが `totalSlots = seqLen * topK <= 32` に対して全レーン一様の `subgroupShuffle(myExp, j)` で同一 Expert ビットマスク `sameMask` を構築し、`findLSB(sameMask) == laneId` の代表レーンのみが `subgroupBallot`＋`bitCount` で **アトミック 0・ループ 15 命令** にて 32 B/エントリ（最大 1,040 B）の `dedupBuf` へ圧縮書き出しします。
- 1 トークン内の Top-K Expert は互いに相異なるため、1 つの一意 Expert に対する該当トークン数 `rCount` は常に `1..4`（各トークン高々 1 回）が保証されます。

### 2.2 `linear_moe_gate_up_q81_dp4a_b4.comp` & `linear_moe_down_reduce_dp4a_b4.comp`

- **対応フォーマット（全 9 形式・計 18 SPIR-V）**: `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`（`UD-Q4_K_M` および `UD-IQ2_M` の全 MoE 層を 100% カバー）。
- **Gate+Up+SiLU 直接 `Q8_1` 出力（`b4`）**:
  - `groupCountX = outFeatures / 32`, `groupCountY = totalSlots`, `groupCountZ = 1`（`u >= dedupBuf[0]` は即座に `return` することで `DRAW_INDIRECT_BIT` バリアを不要化）。
  - 2 列/ワープ × 16 ワープ（32 列 = 1 `Q8_1` ブロック）で Gate/Up × 2 列を並列先発行し、1 回の重み読込から `rCount = 1..4` トークンの `dp4a` を連続計算。
  - 末尾の単一 `barrier()` 後、`warpId < rCount` の最大 4 ワープが並列に各スロットの `Q8_1` ブロックを量子化・書き出しします。
- **Down + Shared Sigmoid + Reduce（`b4`）**:
  - `groupCountX = (outFeatures + 1) / 2`（`1,024 WG = 28.4 WG/SM`）, `groupCountY = 1`, `local_size = (32, 8, 1)`。
  - 1 WG が連続 2 列 × 全 `seqLen`（2..4）トークンを一括担当し、8 ワープが `for (u = warpId; u < uniqueCount; u += 8)` で一意 Expert を分担。
  - 累算器を動的配列ではなくスカラーレジスタ `wSum0_0..3, wSum1_0..3` に展開してローカルメモリスピルを防止。
- **実機 A/B で確立した 2 つの最適化知見**:
  1. **1-col 化は逆効果（不採用）**: 1 列/パス化・1 列/WG（2,048 WG）化を実機 A/B 検証したところ、`IQ3_S Down` が `1.81–1.89 → 2.17–2.38 ms`（+18% 悪化）となり、2 列並列先発行と 1,024 WG バリア集約の優位性を再確認して 2-col 構成を採用。
  2. **トークン `xQ8` のインライン L1 読込（採用）**: 4 トークン分の `xQ8`（計 10–20 KiB・100% L1 常駐）を事前レジスタ退避せず各 `if (rCount > k)` 内でインライン読込へ切り替えた結果、`Q6_K Down b4` のレジスタ圧が解消され `0.61 → 0.49 ms`（旧非重複 `0.57 ms` 比 **-14%**）へ高速化。

### 2.3 `split_columns4_vec4.comp` ＆ `seq = 2..4` `QKVZ+BA` 結合回復

- `ComputeBackend.splitLastDim4` と 128-bit `vec4` 4 分割カーネル `split_columns4_vec4.comp` を実装し、`Qwen4GatedDeltaNet` の `inProjQKVZBAFused [12352×2048]` 適用範囲を `(1...4).contains(seqLen)` へ拡大。
- `2× Q4` MTP で毎ステップ **-60 ディスパッチ（`inProjBA` 30 回 + `splitLastDim` 30 回）** を削減しました。

---

## 3. 実測結果（Windows・RTX 5060 Ti 16 GB・Release クリーン・100% ビット一致）

### カーネル単体（`AMATSUBAME_GPU_TIMING=1`・`seq = 4`）

| カーネル（モデル / GPU） | 変更前（非重複） | 変更後（`b4` 重複統合） | 改善幅 |
| --- | ---: | ---: | ---: |
| `2× Q4` GPU 1 `Q5_K Gate+Up`（8 層） | `1.01–1.03 ms` | **`0.61–0.68 ms`** | **-34〜-40.8%!!** |
| `2× Q4` GPU 1 `Q4_K Gate+Up`（13 層） | `1.04–1.12 ms` | **`0.88–1.01 ms`** | **-14〜-21.4%** |
| `2× Q4` GPU 1 `Q5_K Down`（13 層） | `1.05–1.06 ms` | **`0.87–0.96 ms`** | **-10〜-17.9%** |
| `2× Q4` GPU 1 `Q6_K Down`（8 層） | `0.56–0.57 ms` | **`0.49–0.53 ms`** | **-7〜-14.0%** |
| `2× Q4` GPU 0 / GPU 1 `seq=4` 合計 | `~8.4 / 13.67 ms` | **`7.21 / 13.15 ms`** | **計 `-1.7 ms/verify`** |
| `1× IQ2` `IQ3_XXS Gate+Up`（32 層） | `2.80–2.89 ms` | **`2.11–2.19 ms`** | **-24.6%!!** |
| `1× IQ2` `IQ2_S Gate+Up`（8 層） | `0.70–0.72 ms` | **`0.54–0.58 ms`** | **-22.9%!!** |
| `1× IQ2` `IQ3_S Down`（32 層） | `2.00–2.02 ms` | **`1.81–1.89 ms`** | **-7.5%** |
| `1× IQ2` GPU 0 `seq=4` 合計 | `20.09–20.80 ms` | **`19.11–19.24 ms`** | **`-1.0〜-1.5 ms/verify`** |

### クリーン Release エンドツーエンド（全条件 100% ビット一致）

| 構成・指標（`f16` KV） | 変更前 | 変更後（Phase 27-3） | 備考 |
| --- | ---: | ---: | --- |
| **2× `UD-Q4_K_M` `MTP d=3 tg128 @ d=64`** | — | **`193.74 tok/s`** (`5.16 ms/tok`, `19.28 ms/verify`) | **初の 190 tok/s 突破!!（128/128 完全一致）** |
| **2× `UD-Q4_K_M` `MTP d=3 tg64 @ d=4096`** | `169.95 tok/s` | **`171.28 tok/s`** (`367.82 ms`, `5.84 ms/tok`) | **4K 長文初の 170 tok/s 突破!!** |
| **2× `UD-Q4_K_M` `MTP d=2 tg64 @ d=64`** | `160.92 tok/s` | **`161.67 tok/s`** (`389.69 ms`) | **過去最高更新!!** |
| **1× `UD-IQ2_M` `MTP d=3 tg64 @ d=64`** | `133.70 tok/s` (`471.22 ms`) | **`135.90 tok/s`** (`463.58 ms`, `19.32 ms/verify`) | **`-7.64 ms`・単機過去最高更新!!** |
| **1× `UD-IQ2_M` `MTP d=3 tg128 @ d=64`** | — | **`160.74 tok/s`** (`6.22 ms/tok`, `19.75 ms/verify`) | **単機 16 GB 初の 160 tok/s 突破!!** |
| **1× `UD-IQ2_M` `MTP d=3 tg64 @ d=2048`** | `138.43 tok/s` | **`138.40 tok/s`** (`455.21 ms`, `20.69 ms/verify`) | **2K 長文 64/64 完全一致** |

---

## 4. 検証

- `Shaders/compile.sh --check`：全 371 本の SPIR-V バイナリ整合確認済み（新規 20 本追加）。
- `Tests/AmatsubameVulkanTests/Phase27MTPDedupMoEAndQKVZBATests.swift`：`AMATSUBAME_RUN_VULKAN_TESTS=1 AMATSUBAME_VULKAN_VALIDATION=1` で `splitLastDim4`（整列・非整列）の完全一致および 5 フォーマット組（`Q4_K`/`Q5_K`/`Q6_K`/`IQ4_XS`/`IQ3_XXS`/`IQ3_S`/`IQ2_S`）・`rCount=1..4` 全境界の `seq=1` GPU 厳密一致（`< 1e-4`）＆CPU `cosSim > 0.999`・Lavapipe 非 Wave32 フォールバックを検証。
