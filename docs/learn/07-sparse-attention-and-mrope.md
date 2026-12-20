# 07. Qwen Sparse Attention（GQA・Partial RoPE・Sigmoid ゲート・Lightning Indexer）

PR #8 では、`Qwen4-35B-A3B` の 40 層中 10 層（Layer `3, 7, 11, ..., 39`）に配置される `full_attention` 層と、逐次デコード用の `LayerKVCache` を実装しました。

---

## 1. `Qwen4-35B-A3B` の `full_attention` が持つ 4 つの工夫

### (1) GQA 16:2 とハイブリッド構成による KV キャッシュ圧縮
- Query は 16 ヘッド、Key / Value はわずか **2 ヘッド**（`head_dim = 256`）で共有します（GQA 比 8:1）。
- さらに `full_attention` 自体が 40 層中 10 層しかないため、32,768 トークンの長文でも FP16 KV キャッシュは次のように非常に小さく収まります。
  $$10\text{ 層} \times 2\text{ (K/V)} \times 2\text{ heads} \times 256\text{ dim} \times 32{,}768\text{ tokens} \times 2\text{ B} \approx 671\text{ MB}$$

### (2) ヘッド単位の Sigmoid 出力ゲート
`q_proj` は $16 \times 256 \times 2 = 8192$ 次元を出力し、各ヘッド $h$ ごとに前半 256 次元を Query $Q_h$、後半 256 次元をゲート $G_h$ に分割します。Attention 出力に対して要素積でゲーティングします。

$$O = W_O \left( \text{Attention}(Q, K, V) \odot \sigma(G) \right)$$

### (3) QK RMSNorm + Partial RoPE
- 回転前に $Q, K$ それぞれへヘッド次元単位の RMSNorm（`1.0 + weight`）を適用し、長文時のスコア発散を抑えます。
- `partial_rotary_factor = 0.25` により先頭 64 次元だけ RoPE を掛け、残り 192 次元は位置非依存の意味表現として保持します。

### (4) Lightning Indexer（長文スパース選択）
- シーケンス長が `indexer_budget`（実モデルでは 2,048 トークン）以下のときは通常の因果 Dense Attention と一致します。
- 長文時は KV を `indexer_compress_ratio = 4` トークン単位のグループへ圧縮してスコアリングし、上位グループ＋未完の末尾トークンのみに絞って KV 読み込み量を抑えます（`LightningIndexerSelector`）。

---

## 2. Prefill と KV キャッシュ付き Decode の等価性

推論エンジンの最重要テストの 1 つが **「8 トークン一括 Prefill の出力」と「1 トークンずつ 8 回 `LayerKVCache` を更新した Decode 出力」が一致すること** です。

PR #8 のテストでは、Layer 3 の一括 Prefill が PyTorch Golden と `< 1e-4` で一致することに加え、1 トークン逐次 Decode とも `< 1e-5` で一致することを保証しています。
