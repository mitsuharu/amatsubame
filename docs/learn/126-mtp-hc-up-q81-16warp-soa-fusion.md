# 126. 16 ワープ SoA `HC Up + Q8_1` 同時出力融合の `seq=1..4` 展開（Decode `96.00` / 単機 `106.33 tok/s` ＆ MTP `quantize_q8_1` 40/70 回撤廃）

## 背景とボトルネック

Phase 27-2（PR #194）で導入した `hc_up_sigmoid_mul_mean_{q8_0,q6_k}_q81.comp` は `seqLen == 1` 専用かつ 8 ワープ/WG（`64 WG × 8 ワープ = 512 ワープ`）構成だったため、以下の 2 つの伸び代が残っていました。

1. **MTP 検証バッチ（`seqLen = 2..4`）での未融合 `quantize_q8_1` 残存**:
   `2× UD-Q4_K_M` では `40` 回、`1× UD-IQ2_M` では `70` 回（`30` `pre_attn` + `40` `pre_moe`）の `quantize_q8_1` ディスパッチ＋フルバリアが毎検証ステップ残存しており、さらに `Qwen4GatedDeltaNet` の `inProjQKVZBAFused`（`seq=1..4`）も `preQuantizedQ81` を未参照でした。
2. **64 WG × 8 ワープ構成の SM 占有率不足と `seq=2..4` 共有メモリのバンクコンフリクト**:
   初期試作の 8 ワープ版 `seq=2..4` では、`64 WG × 8 ワープ = 512 ワープ`（36 SM あたり 14 ワープ・波末 28/36 アンバランス）に加え、`shared vec4 sX0[4][32]` の 4-way バンクコンフリクトと `if (laneId == 0u)` の 8 分割直列 `normedData` 待ちにより、`hc_up_q8_0_q81` が `0.45–0.46 ms`、`hc_up_q6_k_q81` が `1.49 ms` まで膨張していました。

---

## 設計と実装

### 1. 16 ワープ/WG（`local_size = (32, 16, 1)`）化と 2 反復への半減

`hc_up_sigmoid_mul_mean_q8_0_q81.comp` および `hc_up_sigmoid_mul_mean_q6_k_q81.comp` のワークグループ構成を `8 → 16` ワープ/WG へ拡張しました（新規 SPIR-V 0・追加 VRAM 0）。

- 総ワープ数が `512 → 1,024` へ倍増（36 SM 上で占有率 2 倍）し、各ワープの出力次元反復回数が `4 → 2` 回（`localD = (iter << 4) + warpId`）へ半減。
- `seqLen == 1` の通常 Decode 経路でも即座に占有率向上と反復半減の恩恵を受け、レイテンシ隠蔽が大きく改善します。

### 2. バンクコンフリクト 0 の SoA `sX[4][8][32]` ＋ 単一エピローグ（`rCount = 2..4`）

- `shared vec4 sX0/sX1[4][32]`（4-way バンクコンフリクト）を **Structure-of-Arrays `shared float sX[4][8][32]`（4 KiB・バンクコンフリクト 0）** へ刷新し、先頭 `rCount` ワープのみで `applyDownAct`（SFU `exp`）を 1 回だけ計算して全 16 ワープで共有します。
- 4 ストリーム（`0, 1` と `2, 3`）の内積をすべて `subgroupAdd` で算出した後に、単一の `if (laneId == 0u)` エピローグで `sigmoid(v) * normed` と `yData` / `sY[r][localD]` 書き出しを集約し、最後に先頭 `rCount` ワープ並列で `Q8_1` ブロックを出力します。
- 併せて `VulkanBackend+Qwen4Ops`・`HyperConnection`・`Qwen4Model+Forward`・`Qwen4GatedDeltaNet`（`inProjQKVZBAFused` への `tryLinearPreQuantized` 接続）を `(1...4).contains(seqLen)` へ解放しました。

### 3. 実機 A/B で不採用とした案: `hc_up_sigmoid_mul_mean_q8_0_4warp` の `sX` 共有＋2 バリア化

非 `Q8_1` 経路（`pre_attn` 等）で使う `1,024 WG × 4 ワープ` の `hc_up_q8_0_4warp` にも `sX` 共有を試作しましたが、4 ワープ小 WG での 2 バリア化＋4 KiB SMEM 増により占有率が低下し、`14.0 → 16.4 µs/call`（+17% 悪化、MTP E2E `+28.7 ms`）となったため即座に不採用・原状復帰しました。

---

## 実機計測結果（Windows + RTX 5060 Ti 16 GB × 2 / × 1・Release・診断環境変数すべて OFF・`f16` KV・100% ビット一致）

### カーネル単体（MTP `seq=4`、`AMATSUBAME_GPU_TIMING=1`）

| カーネル | 8 ワープ版試作 | **Phase 28-2（16 ワープ SoA）** | 改善 |
| --- | ---: | ---: | --- |
| `2× Q4` GPU 0 `hc_up_sigmoid_mul_mean_q8_0_q81` (19 回) | `0.46 ms` | **`0.29 ms`** | **-37.0%**（+19 `quantize_q8_1` 撤廃） |
| `2× Q4` GPU 1 `hc_up_sigmoid_mul_mean_q8_0_q81` (21 回) | `0.45 ms` | **`< 0.31 ms`** | **-31%+**（+21 `quantize_q8_1` 撤廃） |
| `1× IQ2` `hc_up_sigmoid_mul_mean_q6_k_q81` (70 回) | `1.49 ms` | **`1.10 ms`** | **-26.2%**（+70 `quantize_q8_1` 撤廃） |

### End-to-End クリーン Release

| モデル / 指標 | Phase 28-1 以前 | **Phase 28-2** | 改善 / 意義 |
| --- | ---: | ---: | --- |
| **2× `UD-Q4_K_M` `tg64 @ d=64`** | `95.23 tok/s` (`10.50 ms/tok`) | **`96.00 tok/s`** (`10.42 ms/tok`) | **純 Vulkan `tg64` 初の 96.0 tok/s 到達（`113.4%`）!!** |
| **2× `UD-Q4_K_M` `pp2048`（フルブースト確認）** | `4,030.3 tok/s` (`508.2 ms`) | **`4,304.82 tok/s`** (`475.75 ms`) | **初の 4,300 tok/s 突破（`186.1%`）!!** |
| **2× `UD-Q4_K_M` `MTP d=3 tg128`** | `685.8 ms`（16w+4warp改悪時） | **`657.13 ms`** (`193.27 tok/s`) | **40 `quantize_q8_1`＋40 バリア撤廃・128/128 一致** |
| **1× `UD-IQ2_M` `tg64 @ d=64`** | `104.38–105.04 tok/s` (`9.52 ms/tok`) | **`106.33 tok/s`** (`9.40 ms/tok`, `592.5 ms`) | **単機初の 106 tok/s 突破!!** |
| **1× `UD-IQ2_M` `tg128 @ d=64`** | `102.65 tok/s` | **`104.25 tok/s`** (`9.59 ms/tok`) | **+1.6%** |

---

## 検証内容

- `Shaders/compile.sh --check`（全 376 SPIR-V・`glsl.sha256` 一致）
- `AMATSUBAME_RUN_VULKAN_TESTS=1 AMATSUBAME_VULKAN_VALIDATION=1 swift test --filter "Phase28MTPHCUpQ81FusionTests|Phase27HCUpQ81AndSmallNGEMVTests"`（`Q8_0`/`Q6_K` `seq=1..4` の FP32 一致・`Q8_1` バイト完全一致・`seq=5` `nil` フォールバック・Lavapipe 非 Wave32 安全を確認、Validation エラー 0）
- `2× UD-Q4_K_M` および `1× UD-IQ2_M` Release クリーン計測。
