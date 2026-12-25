# 71. GPU `--kv-precision q8` バグ修正と本格 GPU `Q8_0` KV キャッシュ実装

本ドキュメントは **PR #125（Phase 13-2）** で実装した、GPU 常駐 KV キャッシュにおける `--kv-precision q8`（`KVStoragePrecision.int8Block32`）のサイレント FP32 フォールバック不具合の修正、16 バイトアライン単一バッファ `Q8_0` KV レイアウト（`Q8KVBlockLayout`）、GPU オンライン量子化カーネル `kv_cache_append_q8.comp`、および GQA / Split-K / Sparse Attention 全 8 カーネルでのオンザフライ展開の解説です。

---

## 1. 背景と修正したバグ

これまで `KVCache.swift` の CPU ページ化キャッシュには `q8`（`int8Block32`）が実装されていましたが、GPU 常駐 KV（`AttentionDeviceKVBox`）を構築する `Qwen4Model.makeCache` および `Qwen4MTP.makeCache` では以下の分岐になっていました。

```swift
// 修正前（バグ）: q8 指定時に .float16 ではないため .float32 にフォールバックしていた
let kvDType: DType = (kvPrecision == .float16) ? .float16 : .float32
```

その結果、CLI（`--kv-precision q8`）や Studio UI で省メモリ目的で `q8` を選択すると、逆に `f16` の **2 倍の VRAM（FP32）** が確保される状態になっていました。本 PR で `KVStoragePrecision.deviceStorageDType(headDim:)` を導入し、`headDim % 32 == 0` 時に GPU 上で真の `Q8_0`（`.int8`）KV キャッシュを使用するように修正しました。

---

## 2. `Q8_0` GPU KV キャッシュのメモリレイアウト設計

### 2.1 単一バッファ・16 バイト完全アライン構造（`Q8KVBlockLayout`）

GGML 標準の Q8_0 ブロック（`float16` スケール 2 B + `int8[32]` 32 B = 34 B）は 4 バイト境界にも 16 バイト境界にも揃わないため、GPU 上で 128-bit コアレスロード（`LDG.E.128`）を使う際にアンアラインシフトが発生します。

そこで GPU KV キャッシュでは、1 ヘッド行（$D = \text{headDim}$、$D \bmod 32 = 0$、ブロック数 $B = D / 32$）を次の **単一バッファ・ブロック内分離レイアウト** としました。

$$
\text{HeadRow}(D) = \bigl[\underbrace{q_0, q_1, \dots, q_{D-1}}_{\text{int8}\ (D\text{ B} = D/4\ \text{uint32})} \;\big|\; \underbrace{s_0, s_1, \dots, s_{B-1}}_{\text{float16}\ (\lceil B/2 \rceil\ \text{uint32})}\bigr]
$$

- **Qwen4 実モデル（$D = 256, B = 8$）**:
  - 量子化値: $256\text{ B} = 64\ \text{uint32} = 16\ \text{uvec4}$
  - `float16` スケール: $8 \times 2\text{ B} = 16\text{ B} = 4\ \text{uint32} = 1\ \text{uvec4}$
  - **1 ヘッド行合計 = $272\text{ B} = 68\ \text{uint32} = 17\ \text{uvec4}$（完全 16 バイトアライン）**
  - **圧縮率**: `f16`（$512\text{ B}$）比 **$53.125\%$（$-46.875\%$ 削減）**、`f32`（$1024\text{ B}$）比 **$26.56\%$（$-73.44\%$ 削減・$3.76\times$ 圧縮）**。
- **利点**:
  1. 追加のスケールバッファやバインディング増が不要（既存の `kBuffer` / `vBuffer` 2 本のまま）。
  2. GQA-8 共有メモリタイリングの SMEM 消費が `16 KiB → 8.7 KiB`（`sK[16][17]`, `sV[16][17]`）へほぼ半減し、1 キーあたりの `LDG.E.128` 発行数も `32 → 17` 回へ半減。
  3. 任意の $D \bmod 32 = 0$（Tiny モデル $D=32, 64$ 等）でも最低 4 バイトアラインが保証され、CPU 参照実装・Radix/Disk スナップショット（`AMPC0001` `dtypeCode = 2`）と完全に同一バイナリを共有可能。

### 2.2 量子化数式（`kv_cache_append_q8.comp`）

各 32 要素ブロック $b \in [0, B)$ に対して対称量子化を行います。

$$
s_b^{\text{raw}} = \text{clamp}\!\left(\frac{\max_{j \in [0,32)} |x_{32b+j}|}{127.0},\, 0,\, 65504\right), \quad
s_b = \text{fp16}\!\left(s_b^{\text{raw}}\right)
$$

$$
q_{32b+j} = \text{clamp}\!\left(\text{roundEven}\!\left(\frac{x_{32b+j}}{s_b}\right),\, -127,\, 127\right), \quad
\hat{x}_{32b+j} = q_{32b+j} \cdot s_b
$$

格納後の FP16 丸め済みスケール $s_b$ で除算してから `roundEven` することで、展開時のスケール誤差を最小化し、CPU 側 `Q8KVBlockLayout.quantizeHeadRows` とビット一致させています。また 1 Workgroup（`local_size_x = 64`）が 2 ブロック（64 要素）を担当し、2 個の `float16` スケールを `packHalf2x16` で 1 個の `uint32` へ書き込むためアトミック競合はゼロです。

### 2.3 全 8 本の Attention カーネルのオンザフライ展開と最適化

- **GQA-8 共有 SMEM 4 本**（`gqa_attention_gqa8_q8`, `gqa_attention_splitk_gqa8_stage1_q8`, `gqa_attention_sparse_gqa8_q8`, `gqa_attention_sparse_splitk_gqa8_stage1_q8`）:
  - 既存 4 本の GLSL ソースを `-DKV_Q8` マクロで派生コンパイル（コード重複ゼロ・`f16` 経路への影響ゼロ）。
  - 32 レーンの各レーン `lane` が連続 8 要素（同一 32 要素ブロック `blk = lane >> 2`）を担当するため、ブロック共通スケール乗算が **8 要素につき 1 回**（内積では `sc * (dot(q0,k0)+...+dot(q3,k3))`、Value 累積では `bs = beta * sc` を先に計算）で完結します。
- **汎用・非 GQA-8 4 本**（`gqa_attention`, `gqa_attention_splitk_stage1`, `gqa_attention_sparse`, `gqa_attention_sparse_splitk_stage1`）:
  - PushConstant `kvIsF16` を 3 値モード（`0 = FP32`, `1 = FP16`, `2 = Q8_0`）へ拡張。
  - 短文 Decode（`validKeyCount < 512`）の `gqa_attention.comp` では `headDim == 256 && Wave32` 向けに連続 8 要素/レーンのコアレスロード高速パスを実装し、当初 `71.66 tok/s`（`13.96 ms/tok`）だった短文 `q8` Decode を **`82.10 tok/s`（`12.18 ms/tok`, +14.6%・`f16` 完全同等）** へ引き上げました。

---

## 3. 実測パフォーマンス（クリーン Release・Windows + RTX 5060 Ti 16 GB・`Qwen4-35B-A3B-UD-Q4_K_M`）

| 条件 | 精度 | KV VRAM（active） | KV 削減率 (`f16` 比) | Prefill | Decode | 備考 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 2× GPU `pp64+tg64` | `f32` | `5.73 MiB` | — | `491.9 tok/s` | `81.83 tok/s` (`12.22 ms`) | — |
| 2× GPU `pp64+tg64` | `f16` | `3.25 MiB` | 基準 | `526.1 tok/s` | `80.41–82.06 tok/s` | — |
| **2× GPU `pp64+tg64`** | **`q8`** | **`2.09 MiB`** | **-35.7% 全体 (-46.9% KV 本体)** | **`489.1–527.2 tok/s`** | **`82.10 tok/s` (`12.18 ms`)** | `f16` と完全同等速度 |
| **2× GPU `MTP draft=3`** | **`q8`** | **`2.09 MiB`** | **-35.7% 全体 (-46.9% KV 本体)** | `451.6 tok/s` | **`128.42 tok/s` (`7.79 ms`)** | `f16` (`127.3–129.2`) 同等 |
| 2× GPU `pp2048+tg16` | `f16` | `52.88 MiB` | 基準 | `1,948.6 tok/s` | `75.95 tok/s` (`13.17 ms`) | — |
| **2× GPU `pp2048+tg16`** | **`q8`** | **`33.99 MiB`** | **-35.7% 全体 (-46.9% KV 本体)** | `1,878.8 tok/s` | **`74.37 tok/s` (`13.45 ms`)** | — |
| 2× GPU `pp4096+tg32` | `f16` | `105.79 MiB` | 基準 | `2,046.9 tok/s` | `73.37 tok/s` (`13.63 ms`) | — |
| **2× GPU `pp4096+tg32`** | **`q8`** | **`68.01 MiB`** | **-35.7% 全体 (-46.9% KV 本体)** | `1,974.6–1,976.1 tok/s` | **`75.84 tok/s` (`13.19 ms`, +3.4%!!)** | 32 tok `f16` 完全一致 |
| 1× GPU `pp2048+tg16` | `f16` | `52.88 MiB` | 基準 | `593.3 tok/s` | `44.18 tok/s` (`22.64 ms`) | — |
| **1× GPU `pp2048+tg16`** | **`q8`** | **`33.99 MiB`** | **-35.7% 全体 (-46.9% KV 本体)** | `578.9 tok/s` | **`45.10 tok/s` (`22.18 ms`, +2.1%!!)** | 1× GPU 長文も高速化 |

*(注: `active` バイト数には FP32 保持の Lightning Indexer Key 領域が含まれるため全体比 `-35.7%`、純粋な K/V テンソル本体は厳密に `272 / 512 = 53.125%`（`-46.875%` 削減）、旧バグの FP32 確保比では `-63.5%` 削減です。長コンテキスト Decode ではメモリ帯域削減効果がオンザフライ展開コストを上回り、`f16` より **+2.1〜+3.4% 高速** になります。)*

---

## 4. テスト・検証

- `Tests/AmatsubameVulkanTests/VulkanQwen4ParityTests.swift`: `testQ8KVCacheAppendAndAttentionParity`（Vulkan Validation Layer 有効・エラー 0 件）で `kv_cache_append_q8`、容量自動拡張（`> 512` トークン `Q8 -> Q8` コピー）、`PromptCacheDiskStore` 永続化往復、Dense / GQA-8 / Split-K / Sparse / 非 GQA-8（`headDim = 32`）の全経路を CPU 参照実装と数値一致検証。
- `Tests/AmatsubameModelTests/LongContextOptimizationTests.swift`: `q8DeviceKVBoxAndDiskStoreRoundTrip`（Tier 1 常時実行）で `Q8KVBlockLayout`、`deviceStorageDType` バグ修正リグレッション、`migrateLayerToHost`、`PromptCacheDiskStore` を検証。
- `Shaders/compile.sh --check`（全 140 本 SPIR-V 検証）および `AMATSUBAME_RUN_VULKAN_TESTS=1 AMATSUBAME_VULKAN_VALIDATION=1 swift test --no-parallel`（全 188 テスト）すべて通過。
