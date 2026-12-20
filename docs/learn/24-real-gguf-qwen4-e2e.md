# 24. 実モデル `Qwen4-35B-A3B` GGUF（33 GB）End-to-End 実行と `qwen4exp` スキーマ対応

## 目的

これまでの PR #1〜#24 で構築してきた推論エンジン・量子化カーネル・階層オフロード・Vulkan SPIR-V パイプラインを用いて、実際に公開されている 33 GB の分割 GGUF モデル（`unsloth/Qwen4-35B-A3B-UD-Q4_K_M`、`1210` テンソル、40 層 + MTP 1 層）を **外部推論ランタイムに一切頼らず** NVIDIA GeForce RTX 4070（12 GB VRAM）上で End-to-End 実行できる状態へ到達させました。

このドキュメントでは、実モデル結合の過程で判明した **HF Safetensors と実モデル GGUF（`qwen4exp`）の 6 つの重要な差分** と、それを最小コスト（ゼロコピー mmap / ゼロ VRAM 浪費）で吸収する設計を記録します。

---

## 1. 実モデル `Qwen4-35B-A3B-UD-Q4_K_M` の構成

`amatsubame inspect /mnt/data/llm-models/Qwen4-35B-A3B-UD-Q4_K_M` で確認した実体は以下のとおりです。

| 項目 | 実測値 |
| --- | --- |
| 分割ファイル | 2 シャード（`00001-of-00002.gguf` 23 GB + `00002-of-00002.gguf` 11 GB） |
| アーキテクチャ名 | `qwen4exp` |
| 総ブロック数 | `block_count = 41`（本体 40 層 + `nextn_predict_layers = 1` の MTP 層） |
| ハイブリッド比率 | 30 層 `linear_attention`（GatedDeltaNet）+ 10 層 `full_attention`（QSA） |
| Hyper-Connections | `hc_count = 4`、`hc_lowrank = 256`、`hcWidth = 8192` |
| MoE | 256 エキスパート / Top-8、`moe_intermediate_size = 512`、共有エキスパートあり |
| Engram / PLE | Layer 1（`ple.layers = [1]`）、3-gram × 8 ヘッド = 16 ヘッド × 128 次元 = 2048 次元 |
| 使用量子化形式 | `IQ4_XS`（MoE 大半）, `IQ4_NL`（PLE）, `Q4_K`, `Q5_K`（`token_embd` 等）, `Q6_K`, `Q8_0`, `F16`/`BF16`/`F32` |

---

## 2. `IQ4_XS` 量子化（CPU + Vulkan SPIR-V）

Unsloth の `UD-Q4_K_M` では MoE エキスパート（`ffn_gate_exps` / `ffn_up_exps` / `ffn_down_exps`）の多くに **GGML `IQ4_XS`（type 23、136 バイト / 256 要素 = 4.25 bpw）** が採用されています。

### ブロック構造（136 バイト = 256 要素）

1. `d`（FP16、2 バイト）: スーパーブロック共通スケール
2. `scales_h`（UInt16、2 バイト）: 8 個のサブブロック（各 32 要素）の 6-bit スケールの上位 2 bit
3. `scales_l`（4 バイト）: 8 個のサブブロックの 6-bit スケールの下位 4 bit（2 サブブロック / バイト）
4. `qs`（128 バイト）: 4-bit 非線形 LUT インデックス（`IQ4_NL` と同じ `kvalues_iq4nl[16]` を参照）

サブブロック $ib \in \{0,\dots,7\}$ の実スケールは次式で復元します。

$$
ls_{ib} = \bigl((scales\_l[ib / 2] \gg (4 \cdot (ib \bmod 2))) \mathbin{\&} \text{0xF}\bigr) \;\Big|\; \bigl(((scales\_h \gg (2 \cdot ib)) \mathbin{\&} 3) \ll 4\bigr)
$$

$$
d_{ib} = d \cdot (ls_{ib} - 32), \qquad y_{32 \cdot ib + j} = d_{ib} \cdot \mathrm{LUT}[\text{lo}], \quad y_{32 \cdot ib + 16 + j} = d_{ib} \cdot \mathrm{LUT}[\text{hi}]
$$

`Sources/AmatsubameCore/QuantDequant.swift` と `Shaders/glsl/linear_iq4_xs.comp` に CPU / Vulkan 両経路を実装し、非アラインなオフセットを含む parity テストで一致を保証しています。

---

## 3. HF Safetensors vs `qwen4exp` GGUF の 6 つの重要な差分

実モデルを動かして検証した結果、次の 6 点を正確に吸収する必要がありました。

### (1) 融合射影テンソルのゼロコピー行スライス

Unsloth 版 `qwen4exp` GGUF では、いくつかの線形層が単一テンソルに連結保存されています。

- `blk.L.hc_attn_down_inject.weight` `[260, 8192]` → 行 `0..<256` が `input_mix_weight_down`、行 `256..<260` が `block_inject_weight`
- `blk.L.hc_ffn_down_inject.weight` `[260, 8192]` → 同上
- `blk.L.attn_qkv_gate.weight` `[12288, 2048]` → 行 `0..<8192` が `in_proj_qkv`、行 `8192..<12288` が `in_proj_z`
- `blk.L.ssm_beta_alpha.weight` `[64, 2048]` → 行 `0..<32` が `in_proj_b`（$\beta$）、行 `32..<64` が `in_proj_a`（$\alpha$）

`GGUFWeightStore` はこれらをメモリ複製せず、mmap された GGUF バッファ内の **行バイトオフセットだけを進めた `GGUFByteRange` ビュー** として公開することで、起動時間とホスト RAM を増やさずに既存モデルグラフへ接続しています。

### (2) 畳み込み済み（Folded）RMSNorm 重みと `ssm_a`

- HF Safetensors の RMSNorm（Hyper-Connections・Q/K Norm・Indexer・PLE）は $(1 + w)$ を乗算しますが、GGUF 変換時にすでに $1.0$ が加算（fold）されているため、`usesGGUFFoldedWeights == true` のときは `weightOffset = 0.0` とします。
- `blk.L.ssm_a` は HF の `A_log` ではなく $-\exp(A_{\log})$ が保存されているため、ロード時に $\log(-\text{val})$ で統一表現へ復元します。

### (3) GatedDeltaNet の Value ヘッド配置（最もクリティカルな発見）

30 層の GatedDeltaNet では $N_k = 16, N_v = 32$ ですが、実モデルの `blk.0.ssm_dt.bias` を HF Safetensors と要素比較したところ、**Value ヘッドの並び順が異なっていました**。

- **HF Safetensors**: `repeat_interleave` 順（$(h_k, r)$ → $h_k = \lfloor h_v / 2 \rfloor$）
- **GGUF（`qwen4exp`）**: `ggml_repeat_4d` タイル順（$(r, h_k)$ → $h_k = h_v \bmod N_k$）

`v_conv`・`z`・`beta`・`alpha`・`ssm_a`・`ssm_dt`・`ssm_out` のすべてが GGUF 側で一貫してタイル順で保存されているため、`ComputeBackend.gatedDeltaNetRecurrence`（CPU 参照実装 + `gated_deltanet_step.comp`）に `tiledKeyHeads: Bool` を追加し、GGUF 時は `hv % numKHeads` に切り替えるだけで 30 層すべての数値整合性が完全に回復しました。

### (4) PLE の符号なし 64-bit ハッシュ計算と仮想メタデータテンソル

実モデル GGUF では PLE ハッシュ定数（`layer_multipliers`, `head_vocab_sizes`, `head_offsets`）がテンソルではなく GGUF ヘッダメタデータ（`qwen4exp.ple.*`）に格納されています。`GGUFWeightStore` がこれらを仮想 `Int64` テンソルとして公開し、`Qwen4PLELayer` では `UInt64` のビット演算（`&*`, `^`, `%`）で符号反転を防いでいます。

### (5) 分割 MoE エキスパート（`ffn_gate_exps` / `ffn_up_exps`）とオフロード最適化

- GGUF では `ffn_gate_exps` と `ffn_up_exps` が別テンソルになっているため、`Qwen4SparseMoE` は結合形式（HF Safetensors）と分割形式（GGUF）の両方をサポートします。
- 248,320 語彙 × 2,048 次元の `token_embd.weight`（`Q5_K`）を FP32 で VRAM に展開すると約 2 GB を消費してしまうため、`TokenEmbeddingTable.hostQuantized` によりホスト側で必要トークン行のみ都度デクォンタイズする設計とし、RTX 4070（12 GB）の VRAM 圧迫を回避しました。
- Vulkan の `maxMemoryAllocationCount = 4096` 制限を超えないよう、`amatsubame` CLI では実モデルロード時の自動オフロードスラブ数を安全上限（2048 スラブ）内に収めています。

### (6) GGUF 埋め込み BPE トークナイザーの自動読み込み

モデルディレクトリに `tokenizer.json` や `qwen.tiktoken` がなくても、GGUF メタデータ内の `tokenizer.ggml.tokens` / `token_type` / `merges` から直接 `BPETokenizer.loadGGUF` で構築できるようになりました。

---

## 4. RTX 4070 実機での Tier 4 実測結果

対象モデル: `/mnt/data/llm-models/Qwen4-35B-A3B-UD-Q4_K_M`（33 GB、2 分割 GGUF）

### 推論出力検証（`--backend vulkan --kv-precision q8 --temp 0.0`）

- 英語補完: `"The capital of Japan is"` → `...\n(A) Tokyo (B) Beijing (C) Seoul (D)`
- 日本語 ChatML: `"日本の首都はどこですか？一言で答えてください。"` → `東京です。<|im_end|>`

### ベンチマーク実測値（`amatsubame bench --prompt-tokens 16 --decode-tokens 16 --warmup 0`）

| 指標 | 実測値 |
| --- | --- |
| デバイス | NVIDIA GeForce RTX 4070 (`native_fp8`, VRAM 12,282 MiB) |
| モデルロード時間 | **1,768.87 ms**（33 GB 分割 GGUF の mmap ロード） |
| TTFT（Prefill 16 tokens） | **9,891.34 ms**（1.62 tok/s） |
| Decode（16 tokens） | **40,486.89 ms**（0.37 tok/s, 2,699.13 ms/tok） |
| ホスト RAM（RSS） | **7,327.00 MiB** |
| KV キャッシュ | `precision=q8`, `active=0.33 MiB` |
| MoE オフロード | `slabs=2048`, `hits=7774`, `misses=2146`, `evictions=98`, `hit_rate=78.37%`, `dma=4024.38 MiB` |

### 次フェーズ（Phase 6）に向けたボトルネック分析

現状の `0.37 tok/s` は機能正しさ・VRAM 安全性優先の初動ベースラインであり、主なボトルネックは次の 3 点です。

1. **コマンドバッファの同期細分化**: 現在は演算 1 ディスパッチごとに Submit + `vkQueueWaitIdle` を行っており、1 トークンあたり数百回の CPU/GPU 同期待ちが発生している。
2. **Hyper-Connections / GatedDeltaNet のホスト往復**: `invHcCount` スケーリングや Depthwise Conv1D が一部 CPU 往復を含んでいる。
3. **MoE ミス時の同期 DMA**: オフロードキャッシュミス時の VRAM 転送が直列実行になっており、Async Transfer Queue による先読み・ダブルバッファリングの余地が大きい。

Phase 6 ではこれらを段階的に最適化し、Strata / `llama.cpp` とのベンチマーク比較を実施します。
