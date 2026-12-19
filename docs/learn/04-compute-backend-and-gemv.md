# 04. `ComputeBackend` 抽象化と基本演算プリミティブ（`CPUBackend`）

PR #5 では、すべての演算バックエンド（`CPUBackend` / `VulkanBackend` / 将来の `MetalBackend`）が実装する共通プロトコル `ComputeBackend` と、その数値基準となる参照実装 `CPUBackend` を実装しました。

---

## 1. なぜ最初に `CPUBackend` を作るのか

GPU（Vulkan Compute Shader）で最初から推論グラフ全体を書くと、出力が狂ったときに「モデル数式のバグ」なのか「シェーダーのインデックス／同期バグ」なのか切り分けが非常に困難になります。

そこで `amatsubame` では **Oracle（正解基準）駆動開発** を採用します。

1. まず純 Swift の `CPUBackend`（FP32 累積・境界チェック付き）で全層を実装し、PyTorch リファレンスと数値一致（Tier 2 Golden Parity）させる。
2. 次に `VulkanBackend` の各シェーダーを実装する際、同じ `ComputeBackend` プロトコル越しに `CPUBackend` と出力を比較すれば、1 カーネル単位で即座に正しさを検証できる。

---

## 2. Qwen4 実仕様に合わせた 5 つの基本演算

公式 `transformers` の `modeling_qwen4_moe.py` を確認し、次の数式仕様を `ComputeBackend` に正確に反映しています。

### (1) RMSNorm（グループ分割・`weightOffset` 対応）

$$\text{RMSNorm}(x)_i = \frac{x_i}{\sqrt{\frac{1}{g}\sum_{j=1}^{g} x_j^2 + \varepsilon}} \cdot (\text{offset} + w_i)$$

- `Qwen4MoeTextRMSNorm`（`hc_norm`, `q_norm`, `k_norm`, `ple.norm_*`）は初期値 0 の重みに対して **`offset = 1.0`** を足します。さらに Hyper-Connections の `hc_norm` は幅 8192 を 4 ストリーム（`groupSize = 2048`）へ分割して各ストリーム独立に正規化します。
- 一方、GatedDeltaNet の出力正規化 `Qwen4MoeTextRMSNormGated` は **`offset = 0.0`**（初期値 1）です。両方を 1 つのプリミティブで表現できるよう `weightOffset` と `groupSize` を引数化しています。

### (2) Linear（$Y = X W^\top$）

- 入力 $X \in \mathbb{R}^{B \times K}$、重み $W \in \mathbb{R}^{N \times K}$ から $Y \in \mathbb{R}^{B \times N}$ を求めます。
- Decode 時（$B = 1$）は行列ベクトル積（GEMV）となり、算術強度（FLOPs / Byte）が極端に低いため **メモリ帯域が支配的** になります。`MatrixWeightView` を `QuantFormat` 対応にしておくことで、PR #13 以降の Q4 量子化カーネルも同じ `linear` API で透過的に呼び出せます。

### (3) SwiGLU（`siluMul`）と数値安定 Softmax

- MoE エキスパートおよび Shared Expert の MLP 活性化は SwiGLU です:
  $$\text{SwiGLU}(g, u) = \text{SiLU}(g) \odot u = \frac{g}{1 + e^{-g}} \odot u$$
- Softmax はオーバーフローを防ぐため行ごとの最大値 $m = \max_j x_j$ を引いて計算します:
  $$\text{softmax}(x)_i = \frac{e^{x_i - m}}{\sum_j e^{x_j - m}}$$

### (4) Partial RoPE（先頭 `rotaryDim` 次元のみの NeoX 回転）

`Qwen4-35B-A3B` の `full_attention` 層では `head_dim = 256`、`partial_rotary_factor = 0.25` のため、先頭 `rotaryDim = 64` 次元（前半 32 次元と後半 32 次元のペア）のみを角度 $\theta_{p,i} = p \cdot \text{base}^{-2i / d_{\text{rot}}}$ で回転させ、残り 192 次元はそのまま通過させます。

$$\begin{pmatrix} x'_i \\ x'_{i + d_{\text{rot}}/2} \end{pmatrix} = \begin{pmatrix} \cos\theta_{p,i} & -\sin\theta_{p,i} \\ \sin\theta_{p,i} & \cos\theta_{p,i} \end{pmatrix} \begin{pmatrix} x_i \\ x_{i + d_{\text{rot}}/2} \end{pmatrix}$$
