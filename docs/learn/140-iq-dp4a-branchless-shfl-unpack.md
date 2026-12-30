# 140. IQ2/IQ3 `dp4a` 分岐レス `subgroupShuffle` 展開 ＆ 乗算符号マスク化（Phase 31-4 / Milestone 26）

## 1. 背景と狙い

Phase 31-3（PR #212）で CoopMat（Prefill 大タイル）側の IQ2/IQ3 展開を高速化した結果、`1× UD-IQ2_M` の Decode（`seq=1`）・MTP（`seq=4`）・Prefill 小タイル（`grouped_2col_id`）のすべてで共通利用している `Shaders/glsl/common/iq_unpack.glsl` の **`iqDecode8Shfl`（1-Load コアレス `subgroupShuffle` 展開）** と **`iqApplySign4x8`** が新たな上位ボトルネックとして浮上しました。

- Decode `seq=1`: `linear_iq3_xxs_moe_gate_up_q81_dp4a = 0.97 ms`、`linear_iq3_s_moe_down_reduce_dp4a = 0.61 ms`
- MTP `seq=4`: `linear_iq3_xxs_moe_gate_up_q81_dp4a_b4 = 1.79 ms`、`linear_iq3_s_moe_down_reduce_dp4a_b4 = 1.50 ms`
- Prefill `pp256`: `linear_iq3_xxs_dp4a_gate_up_grouped_2col_id = 3.67 ms`、`linear_iq2_s_dp4a_gate_up_grouped_2col_id = 2.37 ms`

## 2. 最適化の数式と設計

### 2.1 2 バイト整列ブロックにおける分岐レス 1-`SHFL` 16-bit 読出（`iqShflU16`）

GGML の全 IQ2/IQ3 スーパーブロック長は偶数（`66 / 74 / 82 / 98 / 110 B`）であり、2 バイト整列ガード（`byteOffset % 2 == 0` かつ `expertStride % 2 == 0`）の下ではブロック先頭の 4 バイト剰余 `bOff = byteAddr & 3` は常に `0` または `2` になります。また `d`（`localByte = 0`）や `q16`（`localByte = 2 + 8*ib32 + 2*l`）も常に偶数オフセットであるため、絶対バイト位置 `absB = bOff + localByte` は決して 32-bit ワード境界を跨ぎません。

従来の `iqShflU16` は境界跨ぎを想定して毎回 2 回の `subgroupShuffle`（`lo` と `hi`）＋`min(wIdx + 1, 31)`＋三項分岐を実行していました。これを分岐レス 1-`SHFL` へ置き換えることで、`IQ3_XXS` / `IQ3_S` で 1 ブロックあたり **2 発の `SHFL.IDX` とレジスタ 1 本** を削減します。

```glsl
uint iqShflU16(uint w, uint bOff, uint localByte) {
  uint absB = bOff + localByte;
  uint lo = subgroupShuffle(w, absB >> 2u);
  return ((absB & 2u) != 0u) ? (lo >> 16u) : (lo & 0xFFFFu);
}
```

さらに先頭スケール `d`（`localByte == 0`）は定数レーン `0` からの `subgroupShuffle(w, 0u)`（一様ブロードキャスト）へ簡略化しています。

### 2.2 固定 16-bit 連結（`iqShflU32Align2`）＆ `IQ2_XXS` 中間ワード共有

`IQ3_XXS` の `aux32`（`localByte = 66 + 4*ib32`）および `IQ2_XXS` の `aux0`/`aux1`（`2 + 8*ib32`, `6 + 8*ib32`）は常に `localByte & 3 == 2` を満たすため、`bOff == 0` 時は固定 16-bit 連結 `(lo >> 16u) | (hi << 16u)`（Blackwell SASS で 1 命令 `SHF.R.W.B32`）、`bOff == 2` 時は `lo` そのままとなります。可変シフト量 `sh`・`32u - sh`・`min(..., 31u)` を完全撤廃し、`IQ2_XXS` では `aux0`/`aux1` 間で中間ワード `wB` を共有して `SHFL.IDX` を 4→3 発へ削減しました。

### 2.3 乗算 1 命令の 4 バイト符号マスク化（`iqApplySign4x8`）＆ `FFMA` スケール化

各レーンの符号ビットマスク生成（`0x01 → 0xFF`）は、従来の 3 演算 `((neg << 7u) - neg) | (neg << 7u)` から `neg * 0xFFu`（1 乗算命令、各バイトが `0x00` または `0x01` のためバイト間キャリー 0）へ圧縮しました。あわせて `d * (0.5 + float(s)) * 0.5` を `d * (0.25 + 0.5 * float(s))`（`FFMA` 1 発＋`FMUL` 1 発、`IQ2_*` も同様に `0.125 + 0.25 * float(s)`）へ統合しました。

### 2.4 Blackwell 実機 A/B で排除した代替案（Why Not）

Phase 31-4 の探索で以下 6 案を実機 A/B 検証し、いずれも退行のため不採用としました。

1. **`if ((bOff & 1u) == 0u)` / `if (sh == 0u)` による条件付き `subgroupShuffle` 省略**: `seq=1` `IQ3_XXS` は `-6.2%` 改善した一方、レジスタ圧の高い `b4`（`1.79 → 1.94 ms`）と `grouped_2col_id`（`3.67 → 3.94 ms`）で分岐に伴うスケジューリング制約・レジスタ増加により退行。**完全分岐レス化**が全経路で最速でした。
2. **`linear_kquant_dp4a_2col` / `linear_q8_0_2col_vec4`（`rCount=2..4`）先読み**: 128-bit `uvec4` 生存延長で `Q4_K[12288×2048]` `1.20 → 1.26 ms` / `seq=4` `1.71 → 1.89 ms` へ退行。
3. **`hc_up_sigmoid_mul_mean_{q6_k,q8_0}_q81` 4 ストリーム先読み＋`s=0..3` ループ**: `seq=1` は不変（各呼び出し 9.7 µs のうち約半数がバリア／ディスパッチ起動遅延で律速）、`seq=4` は `sX` 再読込倍増で `1.13 → 1.55 ms` へ退行。
4. **`gqa_attention_gqa8_coopmat` `preV` 先読み＋`KV_Q8` `HMUL2` (`f16vec2`)**: `preV` の +8〜+16 レジスタで占有率低下（`f16` `69.77 → 70.89 ms`、`q8` `79.87 → 84.60 ms`）、Blackwell の半速 `I2F.F16` により `HMUL2` 単独でも `q8` `79.87 → 84.74 ms` へ退行。
5. **`Q5_K` / `IQ3_S` MoE Down `TILE_M64` 横展開**: `BK=32` 形式へ 4 アキュムレータ（32 レジスタ）を載せると 64-reg 崖で占有率が半減し、`Q5_K` GPU 0 `115.85 → 145.43 ms`・`IQ3_S` `7.34 → 9.11 ms` へ退行。`Q6_K`（`USE_BK64`）専用とする既存方針が最適であることを再実証しました。
6. **`2× Q4` `0..<20` / `20..<40` 層再分割**: ホスト駆動パイプラインでは GPU 0 が CPU コマンド記録＋転送約 10 ms/chunk を兼務するため、`0..<19` / `19..<40` が定常チャンクの実効壁時計で既に大域最適でした（`0..<20` は `q8 pp4096` `1,007 → 1,034 ms`）。

## 3. 実測パフォーマンス（RTX 5060 Ti 16 GB・Windows Release クリーン計測）

新規 SPIR-V 0 本・追加共有メモリ 0 B で、`1× UD-IQ2_M` の Prefill / Decode / MTP 全経路が過去最速を更新しました。

| 対象・指標（`1× UD-IQ2_M`, `f16` KV） | Phase 31-3 (`b9ccb51`) | **Phase 31-4（本 PR）** | 改善 |
| --- | ---: | ---: | ---: |
| `linear_iq3_xxs_moe_gate_up_q81_dp4a` (`seq=1`) | `0.97 ms` | **`0.83 ms`** | **`-14.4%`** |
| `linear_iq3_s_moe_down_reduce_dp4a` (`seq=1`) | `0.61 ms` | **`0.56–0.57 ms`** | **`-7.4%`** |
| `linear_iq3_xxs_moe_gate_up_q81_dp4a_b4` (`seq=4`) | `1.79 ms` | **`1.62 ms`** | **`-9.5%`** |
| `linear_iq3_s_moe_down_reduce_dp4a_b4` (`seq=4`) | `1.50 ms` | **`1.42 ms`** | **`-5.3%`** |
| `linear_iq3_xxs_dp4a_gate_up_grouped_2col_id` (`pp256`) | `3.67 ms` | **`3.31 ms`** | **`-9.8%`** |
| `linear_iq2_s_dp4a_gate_up_grouped_2col_id` (`pp256`) | `2.37 ms` | **`2.24 ms`** | **`-5.5%`** |
| **クリーン Release `pp64`** | `1,434.30 tok/s` (`44.62 ms`) | **`1,482.88 tok/s` (`43.16 ms`)** | **`+3.4%` (`-1.46 ms`)** |
| **クリーン Release `pp2048`** | `2,875.64 tok/s` (`712.19 ms`) | **`2,899.06 tok/s` (`706.44 ms`)** | **`-5.75 ms` (単機 ~2,900 tok/s!!)** |
| **クリーン Release `tg64 @ d=64`** | `107.19 tok/s` (`9.33 ms/tok`) | **`107.89 tok/s` (`9.27 ms/tok`)** | **単機過去最速更新!!** |

## 4. テスト・検証

- `Shaders/compile.sh` ＆ `Shaders/compile.sh --check`（全 379 SPIR-V `spirv-val`＋SHA-256 マニフェスト一致）
- `AMATSUBAME_RUN_VULKAN_TESTS=1 AMATSUBAME_VULKAN_VALIDATION=1 swift test --filter IQ`（全 5 IQ2/IQ3 形式の数値一致＋Vulkan Validation Layer エラー 0）
- `VulkanIndirectMoE.swift` で全 5 IQ2/IQ3 形式の `smallGrouped2ColAlign = 2` および `moeDecodeQ81FormatPrefix` の 2 バイト整列ガードを明示化
