# 08. GatedDeltaNet 線形アテンションと固定長 SSM 状態

PR #9 では、`Qwen4-35B-A3B` の 40 層中 **30 層**（3:1 ハイブリッドの 75%）を占める線形アテンション層 `Qwen4GatedDeltaNet` と、固定長状態キャッシュ `GatedDeltaNetState` を実装しました。

---

## 1. なぜ 30 層を線形アテンションにするのか

通常の Softmax Attention は過去全トークンの Key / Value を保持するため、メモリと計算量がコンテキスト長 $T$ に対して $O(T)$ で増加します。

一方、GatedDeltaNet は過去の文脈を **固定サイズの連想記憶行列 $S_t \in \mathbb{R}^{d_k \times d_v}$**（ヘッドごと）へ圧縮します。`Qwen4-35B-A3B` では `num_v_heads = 32`, `head_k_dim = 128`, `head_v_dim = 128`、かつ FP32（4 バイト）保持なので、100 万トークンを入力しても状態サイズは完全に固定です。

$$30\text{ 層} \times 32\text{ heads} \times 128 \times 128 \times 4\text{ B} = 62.9\text{ MB}$$

---

## 2. Gated Delta Rule の数式（公式 `modeling_qwen4_moe.py` 準拠）

1. **局所文脈の抽出（Depthwise Causal Conv1D + SiLU）**:
   入力を `in_proj_qkv` で `[Q, K, V]`（幅 8192）へ射影し、カーネル幅 4 の因果 Conv1D と SiLU で直近 4 トークンの局所特徴を取り込みます。
2. **減衰率と学習率の計算**:
   - 忘却ゲート（対数空間）: $g_t = -\exp(A_{\log}) \cdot \text{softplus}(a_t + b_{\text{dt}}) \le 0$
   - 書き込み学習率: $\beta_t = \sigma(b_t) \in (0, 1)$
3. **L2 正規化と再帰状態更新（FP32）**:
   $\hat{k}_t = \text{L2Norm}(k_t)$, $\hat{q}_t = \text{L2Norm}(q_t) / \sqrt{d_k}$ に対して、ステップごとに次を更新します。
   $$S'_t = e^{g_t} S_{t-1} \qquad\text{（古い記憶の減衰）}$$
   $$m_t = {S'_t}^\top \hat{k}_t \qquad\text{（現在の記憶からの読み出し）}$$
   $$S_t = S'_t + \hat{k}_t \bigl(\beta_t (v_t - m_t)\bigr)^\top \qquad\text{（誤差修正による上書き＝Delta Rule）}$$
   $$o_t = S_t^\top \hat{q}_t \qquad\text{（クエリによる取り出し）}$$
4. **Sigmoid ゲート付き RMSNorm と出力射影**:
   公式 `config.json` は `output_gate_type = "sigmoid"` のため、`RMSNorm(o_t; offset=0) * sigmoid(z_t)` を計算して `out_proj` へ渡します。

---

## 3. パフォーマンス上の意味

- **Decode 時（$B = 1$）**: 状態行列 $S_t$ の読み書きが 1 層わずか 2 MB に収まるため、RTX 4070 の L2 キャッシュ（36 MB）との相性が極めて良く、長コンテキストでもトークン生成速度がほとんど落ちません。
- **FP32 保持の必須性**: $S_t$ は毎トークン累積されるため、FP16/BF16 に落とすと誤差が蓄積します。公式仕様 `mamba_ssm_dtype = "float32"` に従い常に FP32 で保持します。
