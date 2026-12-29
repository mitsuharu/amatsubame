# 119. 1-Load コアレス IQ2/IQ3・2-Load コアレス `Q6_K` MoE Decode と GDN `RMSNorm+Gate+Q8_1` 融合（Phase 26-3）

## 1. 背景とボトルネック分析

Phase 26-1 完了後の Decode プロファイルから、単機 `1× UD-IQ2_M`（`99.29 tok/s`）の `100 tok/s` 突破と `2× UD-Q4_K_M`（`94.26 tok/s`）の `llama.cpp` CUDA（`94.39 tok/s`）超えに向けた 3 つの残存ボトルネックが特定されました。

1. **IQ2/IQ3 MoE Decode のスカラー非整列読込（`1× UD-IQ2_M` で計 `1.99 ms/tok` = 全体の 17.5%）**:
   - `linear_iq3_xxs_moe_gate_up_q81_dp4a`（`1.13 ms`）と `linear_iq3_s_moe_down_reduce_dp4a`（`0.86 ms`）は、ブロック内で `d`・`aux32`・`qh`・`scByte`・`q16` を各レーンが独立に `readU16LE` / `readU32LE` / `readU8` で読んでおり、1 ブロックあたり 12〜24 回のスカラー非整列ロードと `c=0/1` 直列実行が発生していました。
2. **`Q6_K` MoE Down Reduce のスカラー非整列読込（`2× UD-Q4_K_M` ボトルネック GPU 1 で `0.30 ms/tok`）**:
   - GPU 1 末尾 8 層の `linear_q6_k_moe_down_reduce_dp4a` は 210 B ブロックあたり 10 回のスカラー非整列読込を残していました。
3. **`Qwen4-35B-A3B` GDN 出力ゲートの未融合（全 30 層）**:
   - 実モデルの GGUF は `outputGateType == "sigmoid"` であり、従来は `rmsNorm` ＋ `sigmoidMul`（＋ `1× IQ2` ではさらに `quantize_q8_1`）の 2〜3 ディスパッチ・1〜2 バリア・中間 FP32 往復が毎層発生していました。

## 2. 設計と実装詳細

### 2.1 全 5 IQ2/IQ3 形式の 1-Load コアレス `subgroupShuffle`（`iq_unpack.glsl` / `linear_moe_*_dp4a.comp`）

全 5 形式（`IQ2_XXS` 66 B / `IQ2_XS` 74 B / `IQ2_S` 82 B / `IQ3_XXS` 98 B / `IQ3_S` 110 B）のスーパーブロック長は、先頭バイトずれ `bOff = gb & 3`（0..3）を含めても最大 $\lceil (110 + 3) / 4 \rceil = 29 \le 32$ ワードに収まります。

- したがって 32 レーンのワープが `laneId < wordCount` の範囲で `wU32[(gb >> 2) + laneId]` を **1 回だけコアレス読込** すれば、ブロック全体がワープ内レジスタへ載ります（末尾越境なし）。
- `gate_up_q81_dp4a` では Gate/Up × 2 列の計 4 ブロック（`wG0, wU0, wG1, wU1`）を同時先発行し、`down_reduce_dp4a` では分岐レス `wBase1` で 2 列（`w0, w1`）を同時先発行してから、全 32 レーン一様の `iqShflU8` / `iqShflU16` / `iqShflU32` で復元します。
- 実測：`linear_iq3_s_moe_down_reduce_dp4a` **`0.86 → 0.65 ms`（-24.4%）**、`linear_iq3_xxs_moe_gate_up_q81_dp4a` **`1.13 → 1.03 ms`（-8.8%）**。

### 2.2 `Q6_K` MoE Decode の 2-Load コアレス化

Phase 26-1 の `linear_q6_k_dp4a_2col` と同じ `unpackQ6Block`（32 レーン × 2 ワードで 210 B 全体を一括読込し `ql`/`qh`/`sc`/`d` を無分岐シャッフル分配）を `linear_moe_down_reduce_dp4a` および `linear_moe_gate_up_q81_dp4a` の `FORMAT_Q6_K` へ適用しました。GPU 1 の `linear_q6_k_moe_down_reduce_dp4a` は **`0.29–0.30 → 0.21 ms`（-28%）** へ短縮されました。

### 2.3 1-Warp `vec4` ゼロバリア `gdn_rmsnorm_silu_mul_vec4` / `_vec4_q81`（SiLU・Sigmoid 両対応）

- `gdn_rmsnorm_silu_mul.comp` に `gateMode`（`0 = SiLU(z)`, `1 = Sigmoid(z)`）を追加し、`rowWidth == 128` かつ 16B アラインのホットパスに **1-Warp/Head（8 ヘッド/WG = 256 スレッド）・128-bit `vec4` LDG/STG・共有メモリ 0・`barrier()` 0** の `_vec4` / `_vec4_q81` 変種を導入しました。
- 演算式を `rmsnorm_warp`（`subgroupAdd(dot(v, v))`）＋ `elementwise_binary`（`normed / (1.0 + exp(-z))`）と完全に揃えたことで、数値ビット完全一致を保ちつつ 30 層分の `rmsNorm`＋`sigmoidMul`（さらに `1× IQ2` の `Q6_K outProj` では `quantize_q8_1` 30 回＋FP32 中間バッファ 30 本も同時撤廃：`quantize_q8_1` **`141 → 111 回`**）を 1 発へ統合しました。
- なお、`_vec4_q81` では 1 ワープ 32 レーンが 128 要素（4 Q8_1 ブロック）を持ち、8 連続レーン × `vec4` がちょうど 1 Q8_1 ブロックに一致するため、3 回の `subgroupShuffleXor(4, 2, 1)` のみで `maxAbs` / `sumQ` を算出し、各レーンが自身の `vec4` を直接 1 `uint32` へパックしてバイト詰めシャッフルすらゼロ化しています。

### 2.4 A/B 実測で不採用とした案

- **1-Warp `hc_stream_inject_rmsnorm_vec4_warp`（`seqLen <= 4`）**: 1 ストリーム 1 ワープ（計 4 ワープ）へ縮小すると 36 SM の大半が遊休化し 16 反復の直列鎖が支配的となったため、`0.45 → 0.96 ms`（2× 悪化）と判明し即時不採用・撤去しました。

## 3. 実測パフォーマンス（Windows・RTX 5060 Ti 16 GB・Release クリーン条件・100% ビット一致）

| ベンチマーク（`f16` KV） | 変更前（Phase 26-2 時点最高値） | **Phase 26-3** | 改善幅 | 備考 |
| --- | ---: | ---: | ---: | --- |
| **1× `UD-IQ2_M` `tg64 @ d=64`** | `99.29 tok/s` (`10.07 ms/tok`) | **`103.26 tok/s` (`9.68 ms/tok`)** | **+4.0%（単機初の 100 tok/s 突破!!）** | `tg128`: **`102.65 tok/s`** |
| **1× `UD-IQ2_M` `tg64 @ d=2048`** | `92.71 tok/s` (`10.79 ms/tok`) | **`96.68 tok/s` (`10.34 ms/tok`)** | **+4.3% (`-0.45 ms/tok`)** | 64/64 ビット一致 |
| **1× `UD-IQ2_M` `MTP d=3`** | `116.31 tok/s` (`20.83 ms/verify`) | **`132.22 tok/s` (`19.85 ms/verify`)** | **+13.7%（初の 20 ms/verify 切り!!）** | 64/64 ビット一致 |
| **2× `UD-Q4_K_M` `tg64 @ d=64`** | `94.26 tok/s` (`10.61 ms/tok`) | **`94.49 tok/s` (`10.58 ms/tok`)** | **+0.24%（`llama.cpp` CUDA `94.39` 超過!!）** | `llama.cpp` Vulkan 比 **111.6%** |
| **2× `UD-Q4_K_M` `tg64 @ d=2048`** | `90.66 tok/s` (`11.03 ms/tok`) | **`91.62 tok/s` (`10.91 ms/tok`)** | **+1.1%（2K 長文初の 11 ms 切り!!）** | `llama.cpp` Vulkan 比 **140.4%** |
| **2× `UD-Q4_K_M` `MTP d=3`** | `165.65 tok/s` (`380.3 ms`) | **`172.88 tok/s` (`364.41 ms`, `5.78 ms/tok`)** | **+4.4%（初の 170 tok/s 突破!!）** | 64/64 ビット一致 |
