# 12. 量子化ブロック構造（Q8_0・K-quant・IQ4_NL）と GGUF v3 ローダー

PR #13 では、実モデル `unsloth/Qwen4-35B-A3B-GGUF`（`UD-Q4_K_XL`: 約 36.24 GB）を読み込んで推論するための **GGML 量子化デクォンタイズカーネル** と **Qwen4 限定 GGUF v3 ローダー** を実装しました。

---

## 1. なぜ 1 つの GGUF ファイルに 5 種類の量子化型が混在するのか

Unsloth Dynamic 3.1（`UD-Q4_K_XL`）は、モデルの精度劣化を抑えるため層やテンソルの重要度に応じてビット幅を動的に割り当てています。実ファイルヘッダの検査で確認された 5 種類の構成は以下のとおりです。

| 量子化型 | ブロック要素数 | バイト数 / ブロック | 実効 bpw | 主な適用先 | 復元式の概要 |
| --- | --- | --- | --- | --- | --- |
| **`Q8_0`** | 32 | 34 B | 8.50 | Attention・GatedDeltaNet・HC・Shared Expert | $y_i = d \cdot q_i$（$d \in \text{FP16},\; q_i \in [-127, 127]$） |
| **`Q4_K`** | 256 | 144 B | 4.50 | 大多数の MoE エキスパート | 8 個の 32 要素サブブロックごとに 6-bit スケール $s$・最小値 $m$ を持ち $y = d s q - d_{\min} m$ |
| **`Q5_K`** | 256 | 176 B | 5.50 | 重要層の MoE `down_proj` / `gate_proj` | `Q4_K` に 5 ビット目（`qh` 32 B）を追加して 0〜31 を表現 |
| **`Q6_K`** | 256 | 210 B | 6.56 | `lm_head`（`output.weight`）および重要 MoE | 下位 4 bit `ql` + 上位 2 bit `qh`（−32 オフセット）× 16 個の `int8` スケール × $d$ |
| **`IQ4_NL`** | 32 | 18 B | 4.50 | **Engram テーブル（11.52 GB）**・`token_embd` | 4-bit 値を等間隔ではなく正規分布に最適化した 16 値非線形 LUT（`kvalues_iq4nl`）で復元 |

### オンザフライ展開のメモリ上の意味

`CPUBackend.linear` は、量子化重み行列全体を FP32 へ一括展開しません。出力 1 行分（`inFeatures` 要素）だけをオンザフライでデクォンタイズして内積を取るため、35B モデルでも一時バッファはわずか数 KB に収まります。Phase 3 の `VulkanBackend` では、この行展開を GPU シェーダーのレジスタ内で直接行います。

---

## 2. GGUF v3 バイナリ形式と Qwen4 固有マッピング

GGUF v3 ファイルは次のレイアウトを持ち、Safetensors と同様に `MappedFile` によるゼロコピー `mmap` が可能です。

```text
[Magic "GGUF" (4B)] [Version (4B)] [tensor_count (8B)] [kv_count (8B)]
[Metadata KV Entries ...]
[Tensor Info Entries (name, ndims, dims[reversed], ggml_type, rel_offset) ...]
[Zero Padding to general.alignment (default 32B)]
[Raw Aligned Tensor Payloads ...]
```

`GGUFWeightStore` は以下を吸収して `WeightStore` プロトコルとして提供します。
- **次元反転**: GGUF の内側優先次元 `[inFeatures, outFeatures]` を `amatsubame` 標準の row-major `[outFeatures, inFeatures]` へ反転。
- **分割 GGUF / 別添 `--ple` Engram ファイル**: 複数ファイル（例: `UD-Q4_K_XL-00001-of-00002.gguf` + `engram-IQ4_NL.gguf_file`）を 1 つの `WeightStore` に統合。
- **Qwen4 テンソル名正規化**: `Qwen4GGUFNameMapper` が `blk.L.attn_q.weight` や `per_layer_token_embd.weight` を公式 Safetensors 準拠の論理名へ変換。
