# 111. 低ビット（`UD-IQ2_M`）Dense K-Quant CoopMat 刷新・`IQ3_XXS` 先読み ＆ Shared Expert `dp4a` 融合（Phase 24-3）

## 1. 背景とボトルネック

`1× RTX 5060 Ti 16 GB` 上で全 40 層常駐する低量子化モデル `Qwen4-35B-A3B-UD-IQ2_M`（Routed Expert = `IQ3_XXS`/`IQ3_S`/`IQ2_S`、Dense 非 MoE 層 = `Q4_K`/`Q5_K`/`Q6_K`、Shared Expert = `Q5_K`）の GPU タイムスタンプを解析すると、次の 3 領域に明確な伸び代が残っていた。

1. **Dense K-Quant CoopMat（`linear_kquant_coopmat.comp`）の反復ロード＆バリア過多**:
   - `Q6_K` は 1 スーパーブロック（256 要素 = 210 B）が非 4B アラインなため、旧 `BK=32` 経路では 8 サブブロックごとに `ql`/`qh` の個別非アライン読込＋`barrier()` を繰り返していた。
   - `Q4_K`/`Q5_K` でも偶数・奇数サブブロック対（`subPair`）が同じ `uvec4` 量子化ワードと `(dSc2, dMin2)` スケールを 2 回読み込み直しており、さらに `sA` の不要な `clamp(-65504, 65504)` 命令が全要素に挿入されていた。
2. **`IQ3_XXS` MoE CoopMat（`linear_moe_kquant_coopmat.comp`）の `aux` 分断読込と Decode `IQ3` バイト読込**:
   - `UD-IQ2_M` の 72 層で多用される `IQ3_XXS` では、各スーパーブロックの `aux` 領域（66..97 B、8 サブブロック × 4 B）を 1 サブブロックずつ非アライン `readU32LE`（計 16 ワード読込）していた。
   - Decode の `common/iq_unpack.glsl` でも `IQ3_XXS`/`IQ3_S` の隣接グリッドインデックス `q0`/`q1` を `readU8` × 2 回で読んでいた。
3. **非 `Q8_0` Shared Expert（`Q4_K`/`Q5_K`）の 3 ディスパッチ分解**:
   - `Q8_0` Shared Expert は `linear_q8_0_gate_up_silu_vec4` により Wave 1 の 1 ディスパッチで `SiLU(Gate) * Up` を完結し Wave 2 で `sharedDownProj` を `moe_topk` と並列実行していた一方、`UD-IQ2_M` の `Q5_K` Shared Expert は `linear_q5_k_dp4a` × 2（80 回）+ `siluMul`（40 回）に分解され、Wave 2 にバリアが 1 段余分に発生していた（`0.53 ms (80)`）。

## 2. 設計意図と最適化内容

### 2.1 `linear_kquant_coopmat.comp` の `Q6_K BK=64` ＆ `Q4_K`/`Q5_K` `subPair` レジスタ再利用

- **`Q6_K`（`USE_BK64`、`TILE_STRIDE=72`）**: 64 要素（2 サブブロック）一括処理へ拡張し、8 → 4 反復へ `barrier()` を半減。`read4U32LE` により 16 B 境界の非アライン読込を最大 5 ワード連読へ統合し、128 要素で共有される `qh0..3` をレジスタ上で 4× 再利用する。
- **`Q4_K`/`Q5_K`（`BK=32`・高占有率維持）**: 2 サブブロック対 `subPair` で 128-bit `uvec4 cachedQv` と上位サブブロックの `(cachedDSc2, cachedDMin2)` をレジスタ保持し、重み `LDG.E.128` とスケール復号命令を半減。併せて不要な `sA` `clamp` を撤廃。

### 2.2 `IQ3_XXS` 4 サブブロック `aux` 先読み ＆ Decode `readU16LE` 統合

- `linear_moe_kquant_coopmat.comp` の `FORMAT_IQ3_XXS` で 4 サブブロック分（16 B）の `aux` を `read4U32LE` で先読みキャッシュ（16 → 10 ワード読込）し、`common/iq_unpack.glsl` の `IQ3_XXS`/`IQ3_S` で隣接 2 バイトを `readU16LE` 1 回へ統合した。

### 2.3 非 `Q8_0` Shared Expert（`Q4_K`/`Q5_K`）の `dp4a_gate_up` 融合（-80 ディスパッチ・-40 バリア/tok）

- `linear_expert_dp4a.glsl` / `linear_q4_k_dp4a.comp` / `linear_q5_k_dp4a.comp` / `Shaders/compile.sh` に非間接 `-DFUSED_GATE_UP` 変種（`linear_q4_k_dp4a_gate_up`、`linear_q5_k_dp4a_gate_up`、計 327 SPIR-V）を追加し、`rows = 1..4` の全行で `qHidden` を 1 度だけ読みつつ `SiLU(Gate) * Up` を単一ディスパッチ完結させた。
- `VulkanIndirectMoE.swift` の `tryFusedSharedGateUpDp4a` を `forwardIndirectMoEDecode`（`seq=1`）と `forwardIndirectMoEBatch4`（`seq=2..4`）の両方へ接続し、Wave 2 での `sharedDownProj` 並列実行を `Q4_K`/`Q5_K` Shared Expert でも有効化した（`sGate`/`sUp` 一時バッファ 80 本撤廃）。

> **A/B 不採用知見（Decode `IQ2`/`IQ3` SMEM LUT キャッシュ）**:
> `linear_moe_gate_up_q81_dp4a.comp` と `linear_moe_down_reduce_dp4a.comp` で `sIqGrid[]`（1〜8 KiB SMEM）へグリッド LUT を事前コピーする最適化を実機 A/B 検証したところ、Decode 時は `iqGridU32[]` がすでに L1 キャッシュへ常駐しているため、SMEM コピー・`barrier()`・バンク競合のコストが勝り `linear_iq3_xxs_moe_gate_up_q81_dp4a` が **`1.22 → 1.28 ms`（+0.06 ms 悪化）** となった。このため Decode `sIqGrid` は不採用とし、L1 直接参照＋`readU16LE` を維持した。

## 3. 実測結果（Windows 11, 1× / 2× RTX 5060 Ti 16 GB, Release クリーン条件・診断環境変数すべて解除）

| モデル / 指標（`f16` KV） | Phase 24-2 (`36282f6`) | **Phase 24-3** | 改善 |
| --- | ---: | ---: | ---: |
| `1× UD-IQ2_M` **Prefill `pp64`** | `61.95 ms` (`1,033.2 tok/s`) | **`58.71–59.26 ms` (`1,079.96–1,090.18 tok/s`)** | **+5.5%（-3.24 ms・過去最高!!）** |
| `1× UD-IQ2_M` **Prefill `pp256`** | `117.56 ms` (`2,177.6 tok/s`) | **`113.39–114.12 ms` (`2,243.3–2,257.7 tok/s`)** | **+3.7%（-4.17 ms・2,250 tok/s 突破!!）** |
| `1× UD-IQ2_M` **Prefill `pp2048`** | `869.79 ms` (`2,354.6 tok/s`) | **`838.02–839.25 ms` (`2,440.3–2,443.9 tok/s`)** | **+3.8%（-31.77 ms・2,440 tok/s 突破!!）** |
| `1× UD-IQ2_M` **Decode `tg64 @ d=64`** | `94.42 tok/s` (`10.59 ms/tok`) | **`96.53–96.89 tok/s` (`10.32–10.36 ms/tok`)** | **+2.6%（単機 96.9 tok/s 過去最高!!）** |
| `1× UD-IQ2_M` **長文 Decode `tg64 @ d=2048`** | `82.33 tok/s` *(`tg16`, Phase 23-2)* | **`88.76–90.08 tok/s` (`11.10–11.27 ms/tok`)** | **+9.4%（単機 90 tok/s 突破!!）** |
| `1× UD-IQ2_M` **MTP `d=3` (`pp64`)** | `21.83 ms/verify` *(Phase 24-1)* | **`21.43 ms/verify`** (`98.00 tok/s`, `verify_steps=30`) | **`-0.40 ms/verify`（-1.8%）** |
| `2× UD-Q4_K_M` 回帰確認（`pp256` / `tg64`） | `1,922.5` / `88.12 tok/s` | `1,918.8` / `87.82 tok/s` | **回帰ゼロ・出力完全一致** |
