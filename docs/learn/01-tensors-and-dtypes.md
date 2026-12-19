# 01. テンソル形状・データ型・量子化ブロックと `Qwen4Config`

PR #2 で実装した `AmatsubameCore` は、推論エンジン全体が共通で使う「データの器（`TensorShape`, `DType`, `QuantFormat`）」と「モデルの設計図（`Qwen4Config`）」を定義しています。

---

## 1. 浮動小数点フォーマット（FP32 / BF16 / FP16 / FP8）のビット表現

LLM の重みやアクティベーションでは、精度とメモリ帯域のバランスを取るため複数の浮動小数点型を使い分けます。

| 型 | ビット数 | 符号 (S) | 指数部 (E) | 仮数部 (M) | 特徴・主な用途 |
| --- | --- | --- | --- | --- | --- |
| **FP32** | 32 bit | 1 | 8（bias 127） | 23 | 基準精度。GatedDeltaNet の SSM 再帰状態や Softmax / RMSNorm の累積に使用 |
| **BF16** | 16 bit | 1 | 8（bias 127） | 7 | FP32 の上位 16 bit をそのまま切り出した表現。ダイナミックレンジが広くオーバーフローしにくい（公式重みの標準） |
| **FP16** | 16 bit | 1 | 5（bias 15） | 10 | 最大有限値が $65504$ と狭いが仮数精度は BF16 より高い。量子化ブロックのスケール係数や GPU 演算で多用 |
| **FP8 E4M3** | 8 bit | 1 | 4（bias 7） | 3 | 1 byte / 要素。RTX 4070（Ada Lovelace）のネイティブ高速演算対象 |

### なぜ `BFloat16Bits` / `Float16Bits` をビット演算で自前実装したのか

- BF16 → FP32 は単純に左 16 ビットシフト（`UInt32(bits) << 16`）で済みます。
- 逆に FP32 → BF16 では、単純切り捨てだとバイアスが乗るため、**Round-to-Nearest-Even（最近接偶数丸め）** を行います。
  $$\text{bf16} = \left\lfloor \frac{\text{bits} + \text{0x7FFF} + ((\text{bits} \gg 16) \mathbin{\&} 1)}{2^{16}} \right\rfloor$$
- `Float16Bits` も IEEE 754 binary16 の正規化数・非正規化数（$2^{-24}$ 〜 $2^{-14}$）・オーバーフローを純粋な整数ビット演算で実装することで、Ubuntu / Windows / macOS の CPU 差やプラットフォーム条件分岐なしに完全に同一の数値結果を保証しています。

---

## 2. ブロック量子化（GGML K-quant / IQ4 / Affine Q4）の仕組み

4 bit 量子化は、重みを 1 つずつ丸めるのではなく **32 要素や 256 要素のブロック単位** で共通のスケール係数 $d$ を持たせます。

たとえば最も単純な `Q8_0`（32 要素 / ブロック）では、各要素 $w_i$ を次のように復元します。

$$w_i \approx d \cdot q_i \qquad (d \in \text{FP16},\; q_i \in [-127, 127])$$

ブロックあたりのサイズと 1 パラメータあたりの実効ビット数（bpw）は以下のとおりです。

| `QuantFormat` | 要素数 / ブロック | バイト数 / ブロック | 実効ビット数 (bpw) | `Qwen4-35B-A3B` (`UD-Q4_K_XL`) での主な対象 |
| --- | --- | --- | --- | --- |
| `Q8_0` | 32 | 34 B | 8.50 bit | Attention / GatedDeltaNet / HC 等の重要層 |
| `Q6_K` | 256 | 210 B | 6.56 bit | 一部の MoE `down_proj` |
| `Q5_K` | 256 | 176 B | 5.50 bit | 一部の MoE `gate_proj` / `up_proj` |
| `Q4_K` | 256 | 144 B | 4.50 bit | 大多数の MoE エキスパート |
| `IQ4_NL` | 32 | 18 B | 4.50 bit | **Engram テーブル**（`[128, 160003584]` → 約 **11.52 GB**） |

`QuantFormat.byteCount(forElementCount:)` は要素数がブロックサイズで割り切れない場合やオーバーフローを明示的にエラーにし、後続のファイルローダーや GPU バッファ確保時のメモリ破壊を防ぎます。

---

## 3. Row-Major ストライドと `-1` 推論 reshape

多次元テンソル $[d_0, d_1, \dots, d_{k-1}]$ はメモリ上では 1 次元の連続配列として並びます。Row-major（C 連続）では、インデックス $(i_0, i_1, \dots, i_{k-1})$ の線形オフセットはストライド $s_j = \prod_{m=j+1}^{k-1} d_m$ を使って次で表せます。

$$\text{offset} = \sum_{j=0}^{k-1} i_j \cdot s_j$$

たとえば `Qwen4-35B-A3B` の MoE 重み `experts.gate_up_proj` は形状 `[256, 1024, 2048]` なので、ストライドは `[2097152, 2048, 1]` です。つまりエキスパート $e$ の先頭オフセットは $e \times 2{,}097{,}152$ 要素目（BF16 なら 4 MB 単位）となり、オンデマンドで 1 エキスパート分だけを切り出して GPU へ転送できます。

---

## 4. `Qwen4Config` の派生寸法がそのままメモリ予算を決める

`Qwen4Config` には公式 `config.json` から自動導出されるプロパティを持たせ、実テンソル形状と 1 対 1 で対応させています。

- `hyperConnectionWidth = hcCount * hiddenSize = 4 * 2048 = 8192` → `hc_norm.weight [8192]`
- `linearQKVDim = 2 * (16 * 128) + (32 * 128) = 8192` → `in_proj_qkv.weight [8192, 2048]`
- `rotaryDim = headDim * partialRotaryFactor = 256 * 0.25 = 64`（`mrope_section [11, 11, 10]` の合計 $32 \times 2 = 64$ と一致）
- `ssmStateBytesPerLayer = 32 * 128 * 128 * 4 = 2,097,152 B`（2 MB / 層 → 30 層でもわずか **60 MB**）
- `zeroBasedPLELayerIndices = pleLayerIds.map { $0 - 1 } = [1]`（公式 `config.json` の 1-based 表記 `[2]` と実テンソル `layers.1.ple.*` のギャップを安全に吸収）
