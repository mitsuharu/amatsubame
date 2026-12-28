# 109. MTP 検証バッチ（`seq=2..4`）4-Wave 直接 Q8_1 MoE 融合・4 行共有 HC Up・分岐ゼロ K-Quant（Phase 24-1）

## 1. 背景とボトルネック

Phase 23 完了後（`main` `45bb812`）の `2× RTX 5060 Ti`（`Qwen4-35B-A3B UD-Q4_K_M`）で `MTP draft=3`（`seq=4` 検証バッチ）の GPU タイムスタンプを解析すると、次の 4 つのオーバーヘッドが残存していた。

1. **MoE `seq=2..4` の 6-Wave 間接グループ化経路**:
   - `seq=1` Decode は 4-Wave 直接 Q8_1 経路（`linear_*_moe_gate_up_q81_dp4a` → `linear_*_moe_down_reduce_dp4a`）で中間 FP32 バッファと `quantize_q8_1(act)` / `sigmoidScaleRows` / `moe_reduce_weighted_id` を全廃している一方、`seq=2..4` の `forwardIndirectMoEBatch4` は `moe_group_tiles` + FP32 `act[32, 512]` + `quantize_q8_1(act)` + FP32 `out[32, 2048]` + `sigmoidScaleRows` + `moe_reduce_weighted_id` という **毎層 4 個（計 160 ディスパッチ / verify・12.8 MB/verify）の余分なディスパッチとバリア**を抱えていた。
   - 256 エキスパート × Top-8 × 4 トークン（32 スロット）では、期待衝突数は $32 - 256(1 - (255/256)^{32}) \approx 1.9$ スロット（約 6%）に過ぎず、衝突エキスパートも 32 MB L2 キャッシュで高確率ヒットするため、タイル集約より **160 ディスパッチ・160 バリア・12.8 MB 中間トラフィック撤廃＋`seq=1` と同一の数値経路化** の方が圧倒的に有利だった。
2. **Hyper-Connection Up（`[8192×256]` × 81 回/verify）の非融合化**:
   - `hc_up_sigmoid_mul_mean_q8_0_4warp` が `seqLen == 1` 限定だったため、`seq=2..4` では 81 回の `scaledSilu` + `linear_q8_0_vec4` + `hc_sigmoid_mul_reduce`（計 243 ディスパッチ + 81 中間 `[4, 8192]` バッファ）に分解されていた。
3. **`linear_q8_0_2col_vec4` の `outFeatures <= 4096` 上限**:
   - GDN / Attention の大型 QKV 射影（`[12288×2048]` × 30 回、`[9216×2048]` × 10 回）が 1 列/ワープの `linear_q8_0_vec4` へ落ち、入力 `xData4` を 2 倍読み込んでいた。
4. **単発 Decode MoE カーネル内の旧 4 分岐 `decodeScaleMinK4` と `IQ4_XS` 算術 LUT**:
   - `linear_moe_gate_up_q81_dp4a.comp` と `linear_moe_down_reduce_dp4a.comp` に依然として 4 方向 `if / else if` 分岐と算術 LUT が残っていた。

## 2. 設計意図と最適化内容

### 2.1 `linear_moe_gate_up_q81_dp4a` & `linear_moe_down_reduce_dp4a` の `groupCountY = seqLen` 対応（Push Constant 変更ゼロ）

- **`linear_moe_gate_up_q81_dp4a.comp`**: `groupCountY = seqLen`, `groupCountZ = topK` でディスパッチし、GLSL 組み込みの `t = gl_WorkGroupID.y`, `kIdx = gl_WorkGroupID.z`, `topK = gl_NumWorkGroups.z` から `slotIdx = t * topK + kIdx`、`expertId = packedIds[t * (2 * topK) + kIdx]`、`xTokenBase = t * ((inFeatures >> 5) * 10)` を直接参照する。`seqLen == 1`（`t == 0`）では追加コストが完全にゼロになる。
- **`linear_moe_down_reduce_dp4a.comp`**: `groupCountY = seqLen` で `packedBase = t * (2 * topK)`, `xSlotBase = (t * topK + slot) * inputStride`, `sGateRaw[sharedGateOffset + t]`, `sOut[sharedOutOffset + t * outFeatures + col]` を処理し、`yData[yOffset + t * outFeatures + col]` へ直接出力する。
- **`forwardIndirectMoEBatch4`**: Wave32 かつ対象量子化（`Q4_K`/`Q5_K`/`Q6_K`/`IQ4_XS`/`IQ2`/`IQ3` 等）で 4-Wave 直接 Q8_1 経路を使用（**160 ディスパッチ + 160 バリア + 12.8 MB 中間 VRAM 削減**）。さらに **`seq=1` Decode と完全に同一の丸め順**になるため、MTP 検証と非投機 Decode の数値一致精度も向上する。
- 両シェーダーで `decodeScaleMinK4` を分岐ゼロ化（SASS `SEL`）し、`FORMAT_IQ4_XS` に `subgroupShuffle` LUT を適用した。

### 2.2 `hc_up_sigmoid_mul_mean_q8_0_4warp` の `seqLen = 1..4` 単一バリア重み共有

- `STREAM_PARALLEL` 経路で共有メモリを `sStreamVal0[4][4]`, `sStreamVal1[4][4]`（計 128 B）へ拡張し、`rCount == 1u` は従来の高速パスをそのまま維持しつつ、`rCount = 2..4` では 544 B/warp の Q8_0 重みを 1 度だけロード・展開して最大 4 トークン行で再利用する。
- 全行の `sStreamVal[r][s]` 書き込み後に **1 回だけ `barrier()`** し、4 ワープが `s < rCount` で 4 行を並列に 0.25 倍平均して書き出す。これにより **162 ディスパッチ + 81 中間バッファ**を撤廃し、81 回合計で `-0.54 ms/verify` を短縮した。

### 2.3 `linear_q8_0_2col_vec4` の MTP 向け `outFeatures <= 16384` 拡大

- `rows == 1` の上限 `4096` は維持しつつ、`rows = 2..4` では上限を `16384` まで拡大し、`[12288×2048]`（30 回）と `[9216×2048]`（10 回）で 2 列/ワープの入力再利用を有効化。`[12288×2048]` が GPU 0 で `1.20 → 1.08 ms`、GPU 1 で `1.26 → 1.15 ms`（計 `-0.23 ms/verify`）に短縮された。

> **A/B 不採用知見**: `linear_q4_k_dp4a` / `linear_q5_k_dp4a` の `FUSED_GATE_UP` で Gate+Up 10 ワード同時先発行を試行したところ、レジスタ圧増による占有率低下で `grouped_id` が `+0.04〜0.11 ms` 悪化したため破棄し、より根本的な 4-Wave 直接 Q8_1 統合へ切り替えた。

## 3. 実測結果（Windows 11, RTX 5060 Ti 16 GB, Release クリーン条件・診断環境変数すべて解除）

| モデル / 指標（`f16` KV） | Baseline (`45bb812`) | **Phase 24-1** | 改善 | 備考 |
| --- | ---: | ---: | ---: | --- |
| `2× UD-Q4_K_M` **MTP `d=3`** (`pp64`, 同一 `verify_steps=23`) | `514.38 ms` (`122.48 tok/s`, **`22.36 ms/verify`**) | **`474.59–483.96 ms`** (`130.18–132.75 tok/s`, **`20.63 ms/verify`**) | **`-1.73 ms/verify` (-7.7%, 1.084×)** | -322 ディスパッチ/verify（`3.84 tok/step` 換算 **`186 tok/s`** 相当） |
| `2× UD-Q4_K_M` **MTP `d=2`** (`pp64`) | `529.02 ms` (`119.09 tok/s`, `19.59 ms/verify`) | **`433.91 ms` (`145.19 tok/s`, `18.87 ms/verify`)** | **過去最高 `145.19 tok/s`** | Phase 23-1 記録 `143.65` を更新 |
| `2× UD-Q4_K_M` **非投機 `tg64 @ d=64`** | `738.11 ms` (`85.35 tok/s`, `11.72 ms/tok`) | **`712.62–714.95 ms` (`88.12–88.41 tok/s`, `11.31 ms/tok`)** | **+3.2〜3.6%（過去最高!!）** | `llama.cpp` `84.65` 比 **104.4%**・分岐ゼロ `decodeScaleMinK4` ＆ `IQ4_XS` shuffle LUT |
| `1× UD-IQ2_M` **MTP `d=3`** (`pp64`・自然英語出力) | `101.11 tok/s` (`9.89 ms/tok`, Phase 23-2) | **`611.37 ms` (`103.05 tok/s`, `9.70 ms/tok`)** | **+1.9%（過去最高!!）** | `verify_steps=28`, `21.83 ms/verify` |
