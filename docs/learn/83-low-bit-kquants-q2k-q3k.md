# 83. 低量子化 K-Quant（Q2_K / Q3_K）の内部構造と CPU・AVX2・Vulkan 全経路実装

Phase 17-1 では、GGML の低ビットスーパーブロック量子化形式 **`Q2_K`（GGML type 10, 2.625 bpw）** および **`Q3_K`（GGML type 11, 3.4375 bpw）** を、`amatsubame` の全実行経路（GGUF ローダ、CPU 参照デクォンタイザ、Swift SIMD8 GEMM、C AVX2 `Q8_K` 融合バッチ、Vulkan Baseline / `dp4a` / Indirect MoE Decode 直接 `Q8_1` / Prefill Tensor Core CoopMat16・32 / GPU Embedding Lookup）へ一気通貫で追加しました。

## 1. なぜ Q2_K / Q3_K が重要なのか

`Qwen4-35B-A3B` のような 35B MoE モデルは `UD-Q4_K_M` でも約 20 GiB 強を要しますが、Unsloth Dynamic 量子化（`UD-Q2_K_XL` / `UD-Q3_K_XL` など）や標準 GGUF の 2–3 bit 量子化では、感度の低い MoE Expert 層を `Q2_K` / `Q3_K`（あるいは Phase 17-2 で対応する `IQ2_*` / `IQ3_*`）に落とすことで、モデル全体を **12〜16 GiB 級の単 GPU VRAM や 32 GB 統一メモリ機** に収められます。

| 形式 | GGML Type | ブロック要素数 | ブロックサイズ | 実効ビット幅 (bpw) | アラインメント |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Q2_K` | `10` | 256 | 84 B (`21 u32`) | 2.625 | 4 B |
| `Q3_K` | `11` | 256 | 110 B | 3.4375 | 2 B（`Q6_K` と同じく非 4 B） |
| `Q4_K`（参考） | `12` | 256 | 144 B | 4.500 | 16 B |

## 2. バイナリレイアウトと復元数式

すべてのレイアウトは公式 `ggml-org/llama.cpp`（`ggml/src/ggml-common.h`・`ggml-quants.c`）と 1 ビット単位で照合しています。

### 2.1 `Q2_K`（`block_q2_K`, 84 B / 256 要素）

- `[0..<16]`: `uint8_t scales[16]` — 各バイトの下位 4 bit がスケール $s_g \in [0, 15]$、上位 4 bit がオフセット $m_g \in [0, 15]$（16 要素ごとに 1 組）。
- `[16..<80]`: `uint8_t qs[64]` — 前半 32 B（要素 0..127）と後半 32 B（要素 128..255）に分かれ、各バイトに 4 個の 2-bit 量子化値 $q \in \{0, 1, 2, 3\}$ を格納。
- `[80..<82]`: `fp16 d`、`[82..<84]`: `fp16 dmin`。

復元式（グループ $g \in [0, 15]$、16 要素単位）:

$$
w_i = d \cdot (s_g) \cdot q_i - d_{\min} \cdot (m_g)
$$

### 2.2 `Q3_K`（`block_q3_K`, 110 B / 256 要素）

- `[0..<32]`: `uint8_t hmask[32]` — 各要素の最上位符号ビット（3 bit 目）。ビットが `0` なら $-4$ を加算し、$q \in [-4, +3]$ を表現する。
- `[32..<96]`: `uint8_t qs[64]` — 下位 2 bit を `Q2_K` と同じ 2 ハーフ × 4 シフト構造で格納。
- `[96..<108]`: `uint8_t scales[12]` — 16 個の 6-bit 符号なしスケール（0..63）を 12 B にパック。$s_g - 32 \in [-32, +31]$ として使用。
- `[108..<110]`: `fp16 d`。

復元式（グループ $g \in [0, 15]$）:

$$
q_i = \left((qs \gg 2j) \ \& \ 3\right) - \begin{cases} 0 & \text{if } (\text{hmask} \ \& \ 2^{4h+j}) \neq 0 \\ 4 & \text{otherwise} \end{cases}, \qquad
w_i = d \cdot (s_g - 32) \cdot q_i
$$

## 3. ハードウェア最適化の勘所（AVX2 `Q8_K` / Vulkan `dp4a` / CoopMat）

### 3.1 `Q2_K` × `Q8_1` (`dp4a`) における 16 要素 `dmin` 項の厳密化

`Q4_K` / `Q5_K` ではサブブロックが 32 要素単位のため、`quantize_q8_1` が事前計算した 32 要素和 $s = d_x \sum_{k=0}^{31} x_k$ をそのまま `dmin * m * s` に使えました。しかし `Q2_K` は **16 要素ごとに異なる $m_A, m_B$** を持ちます。

- **C AVX2（`Q8_K`）**: `amatsubame_q8_k_block` の `bsums[0..15]` は最初から 16 要素単位の和を保持しているため、そのまま `m * bsums[g]` で計算できます。
- **Vulkan `dp4a`（`Q8_1`）**: 32 要素の `s` ではなく、各レーンで `dotPacked4x8EXT(int(0x01010101u), xWord)` を 1 命令で評価して 4 要素ごとの整数和を求め、16 要素ごとの `sumXA` / `sumXB` に `dm.y * mA` / `dm.y * mB` を乗算することで、追加メモリ読み出しゼロかつ数値誤差ゼロで `Q2_K` のオフセット項を厳密計算します。

### 3.2 `Q3_K` のボローなし 4 要素同時 `int8x4` 展開（`unpackQ3x4`）

`Q3_K` の 3-bit 値 $q \in [-4, +3]$ を 4 要素並列で符号付き `int8x4` パックへ変換する際、`negMask * 0xFCu` のような乗算は 32-bit 内で上位バイトへ桁上がり（キャリー）を起こします。これを避けるため、以下のボローなしビット式を採用しました。

```glsl
uint q2  = (qWord >> shift) & 0x03030303u;
uint neg = (~(hmWord >> mBit)) & 0x01010101u;
int  q4  = int(q2 | (((neg << 6u) - neg) << 2u));
```

各バイトで `neg = 1` のとき `((1 << 6) - 1) << 2 = 63 << 2 = 0xFC`、`neg = 0` のとき `0x00` となり、バイト間の干渉なく即座に `dotPacked4x8EXT` へ投入できます。

### 3.3 `Q3_K` の 2B アライン対応と CoopMat `hmask` 再利用

`Q3_K` は 1 ブロック 110 B（4 の倍数ではない）であるため、`Q6_K`（210 B）と同じく `readU16LE` / `readU32LE` で非 4 B オフセット（`byteOffset % 4 == 2` 等）も安全に読み出します。また `linear_moe_kquant_coopmat.comp` では、`hmask[32]` が 1 スーパーブロック内の全 8 サブブロックで共通参照される性質を活かし、スーパーブロック先頭で各スレッド担当の `hm0..hm3`（16 B）を 1 回だけレジスタに常駐させてグローバルロードを 1/8 に削減しています。
