# 103. MoE Prefill CoopMat32（`Q6_K` `BK=64`・`IQ4_XS` シャッフル LUT・`Q4_K`/`Q5_K` レジスタキャッシュ）最適化

Phase 22-3（PR #175）では、2× RTX 5060 Ti の長文 Prefill（`pp256` / `pp2048`）で GPU 実行時間の約 48% を占めるグループ化 MoE K-Quant CoopMat カーネル（[linear_moe_kquant_coopmat.comp](../../Shaders/glsl/linear_moe_kquant_coopmat.comp)）を、**占有率（SMEM）・帯域・パイプ競合**の 3 軸から A/B 実測ベースで徹底的にチューニングしました。

---

## 1. 背景とボトルネック構造

`Qwen4-35B-A3B`（`UD-Q4_K_M`）の 40 層は MoE Expert に以下の 4 形式が混在しています。

| 層範囲 | 配置 GPU | Gate / Up 形式 | Down 形式 |
| --- | --- | --- | --- |
| `L00..L07`（8 層） | GPU 0 | `IQ4_XS`（136 B / 256 要素） | `Q5_K`（176 B） |
| `L08..L19`（12 層） | GPU 0 | `Q4_K`（144 B） | `Q5_K`（176 B） |
| `L20..L31`（12 層） | GPU 1 | `Q4_K`（144 B） | `Q5_K`（176 B） |
| `L32..L39`（8 層） | GPU 1 | `Q5_K`（176 B） | `Q6_K`（210 B） |

`pp2048`（`chunkSize=256` × 8 チャンク）時点での `AMATSUBAME_GPU_TIMING=1` 計測から、次の 3 点の非効率が明確になっていました。

1. **`Q6_K` Down（`210 B / sb`）の unaligned 二重ロードと `qh` 4 回再読込**:
   - `210 ≡ 2 (mod 4)` のため、奇数スーパーブロックの `readU32LE` が 1 ワードあたり 2 回のグローバル読込（計 8 回/16 B）を発行していました。
   - さらに 128 要素で共有される上位 2 bit 配列 `qh[32]` を、サブブロックごとに毎回グローバルから再読込していました。
2. **`IQ4_XS` Gate+Up の 16-way 共有メモリ bank conflict と非連続 `STS`**:
   - 非線形 16 値テーブル `sIQ4Lut[16]` を 4-bit ランダムインデックスで参照するため、ワープ内 32 レーンで共有メモリ bank conflict が多発していました（1 サブブロックあたり Gate+Up 計 32 回）。
   - さらに `dstLo` と `dstHi` を交互に書き出していたため、`STS.16` がベクトル化されにくい構造でした。
3. **`Q4_K` / `Q5_K` における `qs` `uvec4` とスケール復号の 2 回重複実行**:
   - 1 サブペア（64 要素 = 2 サブブロック）が同一の `uvec4`（下位ニブル / 上位ニブル）と `decodeScaleMinK4` を共有するにもかかわらず、`BK=32` ループ内で同じ `wU32x4` とスケールを 2 回ずつ読み込んでいました。

---

## 2. 設計判断と A/B 実測で分かった「SMEM 占有率の壁」

### 2.1 全 4 形式一括 `BK=64` 実験（A/B で明暗が分かれた理由）

最初に全 4 形式（`Q4_K` / `Q5_K` / `IQ4_XS` / `Q6_K`）へ一律に `BK=64`（`TILE_STRIDE = 72`）を適用して実機 A/B 計測を行いました。

| 対象 | `BK=32` 共有メモリ | `BK=64` 共有メモリ | RTX 5060 Ti 占有率 | 実測結果 |
| --- | ---: | ---: | --- | --- |
| 非融合 Down（`Q6_K`） | `10.4 KiB` | **`18.3 KiB`** | 4〜5 WG/SM 維持 | **`-19%〜-20%` 大幅高速化!!** |
| 融合 Gate+Up（`Q4_K`/`Q5_K`/`IQ4_XS`） | **`15.4 KiB`** | `27.3 KiB` | **6 → 3 WG/SM へ半減** | **`Q5_K`/`IQ4_XS` が悪化（不採用）** |

融合 Gate+Up は `sB` と `sBUp` の 2 枚を同時展開するため、`BK=64` では共有メモリが `27.3 KiB` へ膨らみ、RTX 5060 Ti（100 KiB SMEM / SM）上の同時常駐ワークグループ数が **6 → 3 WG/SM へ半減**して DRAM レイテンシ隠蔽能力が落ちました。

そこで、**形式の特性に応じて最適化戦略を分離**するハイブリッド設計を採用しました。

### 2.2 `Q6_K` 専用 `BK=64`＋5 ワード連読 `read4U32LE`＋`qh` 4× レジスタ再利用

- `FORMAT_Q6_K` に限定して `USE_BK64`（`TILE_STRIDE = 72`、非融合 Down は `18.3 KiB`）を有効化。
- `read4U32LE(byteIdx, r0, r1, r2, r3)` を導入し、`rem == 0` は 4 ワード、`rem == 2`（奇数スーパーブロック）は **5 ワード連読＋シフト合成**で 16 B を取得（旧 8 ワード読込から `-37.5%`）。
- 128 要素の半ブロック先頭（`!isB`）でのみ `qh[16 B]` を `read4U32LE` で読み込み、連続する 2 `subPair`（4 サブブロック）でレジスタ再利用。
- ループ反復・`barrier()` 回数も `8 → 4` 回へ半減。

結果、`linear_q6_k_moe_coopmat32`（`pp2048` 64 回）は **`~42.5 ms → 33.98 ms`（`-20.0%`、実効帯域 ~395 GB/s = GDDR7 理論帯域の 88%!!）** へ到達しました。

### 2.3 `Q4_K` / `Q5_K` の `BK=32` 維持＋`subPair` レジスタキャッシュ

- `BK=32`（融合 Gate+Up 総 SMEM `15.4 KiB` = 6 WG/SM フル占有率）を維持したまま、`sub = 2*p`（`!isHi`）でのみ `wU32x4` と `decodeScaleMinK4` を読み込んで `cachedQv`・`cachedDSc2`・`cachedDMin2` に保持し、`sub = 2*p+1` ではグローバル読込ゼロ・スケール展開ゼロでレジスタ再利用します。
- 占有率を一切落とさずに重みロード命令数とスケール復号を 1/2 化しました。

### 2.4 `IQ4_XS` の `subgroupShuffle` LUT 化＋連続 `STS` 書き出し（ゼロ SMEM フォールバック付き）

`IQ4_XS` の 16 値 LUT 参照について 3 方式を RTX 5060 Ti 実機 `pp2048`（GPU 0 64 回）で A/B 比較しました。

| `IQ4_XS` LUT 方式 | `linear_iq4_xs_moe_gate_up_coopmat32`（`pp2048` 64 回） | 特徴 |
| --- | ---: | --- |
| 旧 `shared float sIQ4Lut[16]` | `92.75 ms` | 16-way SMEM bank conflict |
| 純粋 ALU 4× `uint32` 即値パック（`iq4LutVal`） | `90.62 ms`（`-2.13 ms`） | SMEM 0・SHFL 0、全 GPU/Wave4 互換 |
| **`subgroupShuffle` レジスタ LUT（採用）** | **`89.05–89.10 ms`（`-3.70 ms`, `-4.0%`）** | **1 命令 `SHFL.IDX`・bank conflict 0** |

- `gl_SubgroupInvocationID & 15u` で各サブグループのレーン `0..15` に `kIQ4NLLut[0..15]` を常駐させ、ワークグループ一様条件 `useShuffleLut = (gl_SubgroupSize >= 16u) && ((tileCol + 63u) < pc.outFeatures)` が真の通常タイル（`outFeatures` が 64 倍数の全実モデルタイルで 100% 真）は `subgroupShuffle` 高速経路を実行。
- 非 64 倍数の末尾タイルや `gl_SubgroupSize < 16`（Lavapipe AVX2 等）では共有メモリを一切使わず `iq4LutVal`（4 個の `uint32` 定数＋`bitfieldExtract`）へ自動フォールバックし、未定義動作（非アクティブレーン参照）を構造的に排除しています。
- 併せて `sB[dstLo + 0..3]` → `sB[dstHi + 0..3]` の連続順書き出しに変更し、共有メモリストアのベクトル化を促進しました。

### 2.5 全 `BK=32` 形式の不要な `sA` `clamp` 撤廃

Phase 22-2（非 MoE `Q8_0` CoopMat）と同様に、RMSNorm 後の活性値に対する `clamp(xv, -65504.0, 65504.0)` を撤廃し、入力展開の ALU 命令数を削減しました。

---

## 3. 実機ベンチマーク結果（2× / 1× RTX 5060 Ti・Release クリーン計測）

- **ハードウェア**: NVIDIA GeForce RTX 5060 Ti 16 GB × 2（Windows WDDM、Vulkan 1.4）
- **対象モデル**: `Qwen4-35B-A3B-GGUF`（`UD-Q4_K_M` / 1× `UD-IQ2_M`、`f16` KV）
- **検証**: 全 321 SPIR-V `compile.sh --check` 通過、Tier 3 Vulkan Validation Layer 24/24 テスト通過（エラー 0）、実モデル全出力 100% ビット一致。

| 計測項目 | Phase 22-2（PR #174） | **Phase 22-3（本 PR）** | 改善・対 `llama.cpp` Vulkan 比 |
| --- | ---: | ---: | --- |
| `linear_q6_k_moe_coopmat32`（`pp2048` GPU 1, 64 回） | `~42.5 ms` | **`33.98 ms`** | **`-20.0%`（実効 ~395 GB/s = GDDR7 88%!!）** |
| `linear_iq4_xs_moe_gate_up_coopmat32`（`pp2048` GPU 0, 64 回） | `92.75 ms` | **`89.05–89.10 ms`** | **`-3.9%〜-4.0%`（`-3.7 ms`）** |
| **2× `UD-Q4_K_M` `pp256`**（クリーン） | `141.3 ms` (`1,811.5 tok/s`) | **`140.34–140.81 ms` (`1,818.0–1,824.1 tok/s`)** | **過去最高記録更新（`llama.cpp` 比 `96.2%`!!）** |
| **2× `UD-Q4_K_M` `pp2048`**（クリーン） | `611.0 ms` (`3,351.9 tok/s`) | **`607.27–610.84 ms` (`3,352.8–3,372.5 tok/s`)** | **過去最高記録更新（`llama.cpp` 比 `145.8%`!!）** |
| **1× `UD-IQ2_M` `pp2048`**（クリーン） | `1,107.6 ms` (`1,849.0 tok/s`) | **`1,106.40 ms` (`1,851.1 tok/s`)** | **過去最高記録更新（+0.1%）** |

---

## 4. まとめ（教訓）

- **「一律 `BK=64`」は常に正解ではない**: 非融合カーネル（`Q6_K Down`, `18.3 KiB`）では `-20%` の大勝となる一方、2 行列同時展開する融合 Gate+Up（`27.3 KiB`）では SM 常駐 WG 数が半減して逆効果になる。
- **SMEM ではなくレジスタで再利用する**: `Q4_K`/`Q5_K` は `BK=32`（`15.4 KiB` = 6 WG/SM）を守ったまま `cachedQv` をレジスタに保持することで、占有率ゼロ損失で重みロードを半減できる。
- **小テーブル LUT は `subgroupShuffle`＋ゼロ SMEM フォールバックが最速かつ安全**: `gl_SubgroupSize >= 16` かつ全レーン有効な一様タイルに限定すれば、NVIDIA/AMD/Intel で bank conflict ゼロの最速経路を取りつつ、Lavapipe や端数タイルでも未定義動作なく動作する。
