# 122. `HC Up` + `Q8_1` 直接融合と小 `N` Decode GEMV の帯域解放（Phase 27-2）

Phase 27-1 完了時点の `AMATSUBAME_GPU_TIMING=1` 詳細プロファイルから、単発 Decode（`seq = 1`）に残っていた 2 つの構造的ボトルネックを特定し、4 本のカーネル改善（`hc_up_sigmoid_mul_mean_{q8_0,q6_k}_q81`・`linear_q8_0_vec1_1col_vec4`・`linear_q8_0_gate_up_silu_1warp`・`linear_f32_vec4` 4-way 先読み）で一括解消した設計と実測結果をまとめます。

---

## 1. 実測プロファイルから見えた 2 つのボトルネック

Phase 27-1 後の `AMATSUBAME_GPU_TIMING=1` 計測（RTX 5060 Ti 16 GB・36 SM・GDDR7 448 GB/s）では、Decode 1 トークンあたりに以下のロスが残っていました。

### 課題 A：低ビットモデルにおける `quantize_q8_1` 111 回（GPU 合計 `~0.50 ms/tok`）

`1× UD-IQ2_M` では、Phase 26-3（GDN `RMSNorm+Sigmoid+Q8_1` 融合）で 30 回を削減した後も、1 トークンあたり **111 回** の `quantize_q8_1` が残っていました。内訳は：

- **30 回**：GatedDeltaNet 入力 `inProjQKVZ`（`Q4_K [12288×2048]`）直前
- **40 回**：MoE 層入力 `hiddenStates`（ルーティング Expert + Shared Expert）直前
- **40 回**：Shared Expert `sharedDownProj`（`Q5_K`/`Q6_K`）直前
- **1 回**：`lm_head`（`Q5_K`）直前

このうち最初の **30 + 40 = 70 回** は、いずれも **直前が `HyperConnection.combineUp()`（`hc_up_sigmoid_mul_mean`）** です。つまり、FP32 出力 `y[hiddenSize]` を VRAM へ書き出し、直後にメモリバリアを張って別カーネル `quantize_q8_1` が同じ `y` を読み戻して 32 要素ごとに `Q8_1` ブロック（40 B）へ量子化していました。

### 課題 B：小 `N`（`outFeatures = 256〜512`）Decode GEMV の SM 飢餓とバリア損耗

GDDR7 448 GB/s に対する実効帯域を比較すると、大行列（`lm_head`・`[12352×2048]`）が 94〜96% を叩き出している一方で、以下の小 `N` 3 種は **48〜66% 程度** に留まっていました。

| カーネル・形状 | 呼出回数/tok | 従来の設計上の弱点 |
| --- | :---: | --- |
| `linear_q8_0_vec1_2col_vec4[260×8192]` | 80 | 2 列/WG → **130 WG**（36 SM に対し 3.61 WG/SM の半端な波数＋2 列目の分岐＆テール遊休） |
| `linear_q8_0_gate_up_silu_vec4[512×2048]` | 40 | 4 ワープ協同 1 列/WG（`local_size=128`）→ `K=2048` で各スレッドわずか 0.5 ブロックしか処理せず **SMEM + `barrier()` が支配的** |
| `linear_f32_vec4_dual[256×2048]` | 40 | 2-way 展開（`k4 += 256`）で `K=2048` に対し 2 反復ループ＋先読み深度不足 |

---

## 2. 設計と実装（4 カーネル）

### 2.1 `hc_up_sigmoid_mul_mean_{q8_0,q6_k}_q81.comp`（FP32 + `Q8_1` 同時出力融合）

- **1 WG = 32 出力次元（ちょうど 1 `Q8_1` ブロック）**、8 ワープ（`local_size = (32, 8, 1)` = 256 スレッド）構成とします。
  - `hiddenSize = 2048` で **64 WG**（36 SM に対し約 1.8 WG/SM、計 512 ワープ）を起動。
  - 入力 `downInput[256]`（および任意 `downScale * silu`）を WG 先頭で 1 回だけ `sX[256]` へキャッシュし、1 WG 内の 32 出力 × 4 HC ストリーム = **128 行で 16× 再利用**します。
  - 各ワープが 4 出力次元 × 4 ストリームを順次計算し、ループ内は **バリア 0 回**・`subgroupAdd` のみで集約して FP32 `y[h]` を算出し、同時に `sY[32]` へ格納します。
  - 末尾の **単一 `barrier()`** 後、ワープ 0 の 32 レーンが `sY[0..31]` をそのままレジスタへ取り込み、`subgroupMax(abs(v))`・`subgroupAdd(q)` だけで `Q8_1` ブロック（`d`, `s`, `qs[32]`）を生成・書き出します。
- **`seqLen == 1` 限定ガードの重要性**：
  - `seqLen = 2..4`（MTP 検証バッチ）では、既存の `hc_up_sigmoid_mul_mean_{q8_0,q6_k}` が 1 パスで重みを 4 行共有するのに対し、`groupCountY = seqLen` で実行すると重み読込が最大 4 倍になるため、`hyperConnectionUpSigmoidMulMeanWithQ81` は **`seqLen == 1` のみ**へ限定しています（MTP の 4 行重み共有と 100% ビット一致を両立）。
- **呼び出し側配線**：
  - `HyperConnection.combineUpWithQ81` → `Qwen4GatedDeltaNet`（`inProjQKVZ` が非 `Q8_0` 量子化のとき `tryLinearPreQuantized` へ直渡し）および `Qwen4SparseMoE`（`forwardIndirectMoEDecode(..., preQuantizedInputQ81:)` へ直渡し）。
  - これにより `1× UD-IQ2_M` で **`quantize_q8_1` が `111 → 41 回`（-70 回・-70 バリア/tok）** へ激減し、`2× UD-Q4_K_M` でも MoE 入力側の **40 回** が完全消滅しました。

### 2.2 `linear_q8_0_vec1_1col_vec4.comp`（4 ワープ / 1 列・260 WG SM 飽和）

- `rows == 1, 128 <= outFeatures <= 512, inFeatures >= 4096`（Qwen4 の `HyperConnection` `downProj [260×8192]`）専用に、1 WG = 1 出力列（4 ワープ = 128 スレッド）へ変更しました。
- WG 数が `130 → 260 WG`（36 SM で **7.22 WG/SM**）へ倍増して SM 末尾遊休が激減し、さらに `col1` 分岐の撤廃と **2 ペア先読みソフトウェアパイプライン** により GDDR7 帯域を引き出します。

### 2.3 `linear_q8_0_gate_up_silu_1warp.comp`（1 ワープ / 列 × 4 列 / WG・ゼロ SMEM・ゼロバリア）

- `rows == 1` の Shared Expert `gate+up+SiLU [512×2048]` 向け。`local_size = (32, 4, 1)` とし、1 ワープ（32 レーン）が独立して 1 出力列の全 `K=2048`（64 ブロック = 各レーン 2 ブロック）を 2 ペア先読みで完結します。
- 集約は `subgroupAdd` のみで **SMEM 0 B・`barrier()` 0 回**、WG 数も 128 WG（3.56 WG/SM）を確保でき、従来の 4 ワープ協同バリア損耗を完全撤廃しました。

### 2.4 `linear_f32_vec4.comp` 4-way 先読みバースト

- `rCount == 1` 経路（`linear_f32_vec4` / `linear_f32_vec4_dual`、MoE Router `[256×2048]` + Shared Gate `[1×2048]`）の K ループを 2-way（`k4 += 256`）から **4-way 先読み（`k4 += 512`）** へ拡張し、`K=2048`（`kVec4 = 512`）を **ループ反復 0 回の単一 4-way メモリバースト** で完結させました。

---

## 3. 実測結果（Windows・RTX 5060 Ti 16 GB・Release クリーン計測・100% ビット一致）

### カーネル単体（`AMATSUBAME_GPU_TIMING=1`）

| カーネル（モデル / GPU） | 変更前 | 変更後 | 改善幅 |
| --- | ---: | ---: | ---: |
| `1× IQ2` GPU 合計（1 トークン） | `10.71 ms` | **`10.20 ms`** | **`-0.51 ms` (-4.8%)** |
| `1× IQ2` `quantize_q8_1`（`111 → 41` 回） | `~0.49 ms` | **Top 12 消滅** | **-70 発火 / -70 バリア** |
| `1× IQ2` `Q8_0 [260×8192]`（80 回） | `0.80 ms` | **`0.74 ms`** | **-7.5%** |
| `1× IQ2` `F32 dual [256×2048]`（40 回） | `0.39 ms` | **`0.36 ms`** | **-7.7%** |
| `2× Q4` GPU 0 合計（1 トークン） | `5.14 ms` | **`4.93 ms`** | **`-0.21 ms`（初の 5 ms 切り!!）** |
| `2× Q4` GPU 1 合計（1 トークン） | `7.13 ms` | **`6.85 ms`** | **`-0.28 ms`（初の 7 ms 切り!!）** |
| `2× Q4` `Q8_0 [260×8192]`（GPU 0 / GPU 1） | `0.37 / 0.42 ms` | **`0.35 / 0.39 ms`** | **-5.4〜-7.1%** |
| `2× Q4` `Q8_0 gate_up_silu [512×2048]` | `0.20 / 0.21 ms` | **`0.18 ms / Top 12 消滅`** | **-10%+** |

### クリーン Release エンドツーエンド（診断環境変数すべて解除・全条件 100% ビット一致）

| 構成・指標（`f16` KV） | 変更前（Phase 27-1） | 変更後（Phase 27-2） | 改善 |
| --- | ---: | ---: | ---: |
| **2× `UD-Q4_K_M` `tg64 @ d=64`** | `94.49 tok/s` (`10.58 ms/tok`) | **`95.23 tok/s`** (`10.50 ms/tok`) | **初の 95 tok/s 突破・`llama.cpp` Vulkan 比 112.5%!!** |
| **2× `UD-Q4_K_M` `tg128 @ d=64`** | — | **`95.88 tok/s`** (`10.43 ms/tok`) | **96 tok/s 圏到達!!** |
| **2× `UD-Q4_K_M` `pp2048`** | `3,935.3 tok/s` (`520.41 ms`) | **`3,966.9 tok/s`** (`516.27 ms`) | **`llama.cpp` Vulkan 比 171.5%!!** |
| **1× `UD-IQ2_M` `tg64 @ d=64`** | `103.26 tok/s` (`9.68 ms/tok`) | **`104.38–105.04 tok/s`** (`9.52–9.58 ms/tok`) | **単機初の 105 tok/s 突破（600 ms 切り）!!** |
| **1× `UD-IQ2_M` `tg64 @ d=2048`** | `96.68 tok/s` (`10.34 ms/tok`) | **`97.44 tok/s`** (`10.26 ms/tok`) | **+0.76 tok/s・単機長文過去最高!!** |
| **1× `UD-IQ2_M` `MTP d=3 @ d=64`** | `133.70 tok/s` | `131.10 tok/s` *(64/64 完全一致)* | `seqLen==1` 限定で 4 行重み共有を維持 |

---

## 4. 検証

- `Shaders/compile.sh --check`：全 351 本の SPIR-V バイナリ整合確認済み（新規 4 本追加）。
- `Tests/AmatsubameVulkanTests/Phase27HCUpQ81AndSmallNGEMVTests.swift`：`AMATSUBAME_RUN_VULKAN_TESTS=1 AMATSUBAME_VULKAN_VALIDATION=1` で 4 カーネルの CPU 数値一致・`Q8_1` 直結整合・`seqLen=2` フォールバック境界・Validation Error 0 を検証。
