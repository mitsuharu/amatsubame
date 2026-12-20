# 09. Sparse MoE（256 エキスパート Top-8 + Shared Expert）

PR #10 では、`Qwen4-35B-A3B` の総パラメータ約 35B の大半を占める **Sparse Mixture-of-Experts（`Qwen4SparseMoE`）** を実装し、Layer 0 の PyTorch Golden と数値一致を確認しました。

---

## 1. なぜ「総 35B / アクティブ 3B」が速いのか

通常の Dense モデルでは、1 トークン生成するたびに全重みを読む必要があります。`Qwen4-35B-A3B` の各層 MLP は次の 2 系統で構成されています。

1. **Routed Experts（256 個のうち Top-8 のみ実行）**:
   - ルーター $p = \text{softmax}(W_{\text{gate}} x) \in \mathbb{R}^{256}$ から確率上位 $K = 8$ 個のエキスパート集合 $\mathcal{E}(x)$ を選び、確率を合計 1 に正規化します（`norm_topk_prob = true`）。
   - 選ばれた 8 個の SwiGLU MLP だけを計算して重み付き和を取ります。
     $$y_{\text{routed}} = \sum_{e \in \mathcal{E}(x)} \tilde{p}_e \cdot W_{\text{down}}^{(e)} \bigl(\text{SiLU}(W_{\text{gate}}^{(e)} x) \odot W_{\text{up}}^{(e)} x\bigr)$$
   - つまり 1 層で計算・読み込みされるのは全体の $8 / 256 = 3.125\%$ だけです。
2. **Shared Expert（常時 1 個実行＋Sigmoid ゲート）**:
   - すべてのトークンに共通する基本知識（文法・基本概念等）を 1 個の共有エキスパートが担い、スカラーゲート $\sigma(w_{\text{sg}}^\top x) \in (0, 1)$ を掛けて加算します。
     $$y = y_{\text{routed}} + \sigma(w_{\text{sg}}^\top x) \cdot \text{MLP}_{\text{shared}}(x)$$

---

## 2. 3D スタック格納と Phase 2 オフロード設計とのつながり

公式 Safetensors のエキスパート重みは `experts.gate_up_proj [256, 1024, 2048]` と `experts.down_proj [256, 2048, 512]` の 3D テンソルとして連続格納されています。

`Qwen4SparseMoE` はこれをエキスパート単位の `MatrixWeightView` スライス（`byteOffset = e * sliceBytes`）として保持します。
- 1 エキスパートあたりの容量は Q4 相当で約 **2 MB** です。
- Phase 2（PR #14）の `OffloadManager` / `ExpertLRUCache` では、このスライス単位をそのまま **VRAM LRU キャッシュのスラブ単位** として扱うことで、12 GB VRAM（RTX 4070）＋ 64 GB RAM 上で効率よく 256 エキスパートを動かします。
