# 16. Qwen4 固有 GPU カーネル（Flash-style GQA / GatedDeltaNet / HC）と End-to-End 数値一致

PR #17 では、Qwen4 アーキテクチャを特徴づける 3 種類の複合演算（**Hyper-Connections ストリーム混合/注入**、**Flash-style Online Softmax GQA Attention**、**GatedDeltaNet FP32 再帰状態更新**）を専用の GLSL Compute Shader として実装し、Tiny Qwen4 全 4 層の推論グラフを `VulkanBackend` 上で完全に動作させて `CPUBackend` および PyTorch リファレンスとの数値一致（マイルストーン 2 の基礎）を達成しました。

---

## 1. Flash-style Online Softmax GQA Attention（`gqa_attention.comp`）

標準の Scaled Dot-Product Attention を素直に GPU 実装すると、スコア行列 $S = Q K^\top / \sqrt{d_k} \in \mathbb{R}^{T_q \times T_k}$ を VRAM に確保する必要があり、長コンテキストで $O(T^2)$ メモリを消費します。

`gqa_attention.comp` では **FlashAttention と同じ Online Softmax** を 1 Workgroup = `(qHead, qIdx)`（64 スレッド）で実装しています。

各キー位置 $k = 0, \dots, T_{\text{valid}} - 1$ に対して:

$$m_{\text{new}} = \max(m, s_k), \quad \alpha = e^{m - m_{\text{new}}}, \quad \beta = e^{s_k - m_{\text{new}}}$$
$$\ell_{\text{new}} = \ell \cdot \alpha + \beta, \quad O_{\text{new}} = O \cdot \alpha + \beta \cdot V_k$$

ループ終了後に $O / \ell$ で正規化することで、**スコア配列を一切 VRAM に確保せず**、Prefill（$T_q > 1$）と Decode（$T_q = 1, \text{pastLen} > 0$）の両方を因果マスク付き GQA（16:2）で正確に計算できます。

---

## 2. GatedDeltaNet FP32 再帰カーネル（`gated_deltanet_step.comp`）

Qwen4 の 40 層のうち 30 層を占める GatedDeltaNet は、各 Value Head ごとに固定サイズの状態行列 $S_h \in \mathbb{R}^{d_k \times d_v}$（実モデルでは $32 \times 128 \times 128$ FP32 = 2.0 MB/層）を時間ステップごとに更新します。

```text
Workgroup hv (0 ..< numVHeads = 32 並列)
  └─ 64 スレッドが列 dv (0 ..< headVDim) を独立並列担当
       1. Q/K を shared memory で L2 正規化（FLA 準拠: rsqrt(sum + 1e-6)）
       2. decay = exp(-exp(A_log) * softplus(a + dt_bias)), beta = sigmoid(b)
       3. S[dk, dv] *= decay かつ kv_mem = sum_dk S[dk, dv] * k[dk]
       4. delta = (v[dv] - kv_mem) * beta
       5. S[dk, dv] += k[dk] * delta かつ o[dv] = sum_dk S[dk, dv] * q[dk]
```

状態行列の列 `dv` 同士は完全に独立しているため、各スレッドがレジスタ上に `kvMem`・`delta`・`oVal` を保持したまま無競合で更新でき、時間ステップ境界のみ `barrier()` で同期します。さらに `ComputeBackend` のフック経由で `aView` / `bView` を直接 GPU 上で受け渡せるため、不要な CPU↔GPU 転送も削減されました。

---

## 3. Hyper-Connections ストリーム演算（`hc_stream_reduce.comp` / `hc_stream_inject.comp`）

4 ストリーム残差接続の集約（`mix`: 4 ストリーム平均）と注入（`combine`: $H_{\text{out}}[t, s, d] = H_{\text{in}}[t, s, d] + w_{t, s} \cdot B[t, d]$）を GPU カーネル化し、Attention / MLP 前後の `downloadFloat32` / `uploadFloat32` 往復を排除しました。

---

## 4. CPU vs Vulkan vs PyTorch Golden 一致と CLI `--backend vulkan`

`VulkanQwen4ParityTests` により、**Lavapipe（GitHub Actions CI）** と **NVIDIA GeForce RTX 4070（ローカル実機）** の双方で以下を検証しています。

- 全 4 層の Prefill ロジット誤差: `CPU vs Vulkan < 1e-4`、`Vulkan vs PyTorch Golden < 1e-4`
- 4 ステップ自己回帰 Decode: `CPUBackend` と `VulkanBackend` で生成トークン列（`[45, 169, 47, 135]`）が **完全一致**
- CLI から直接 Vulkan 実行可能:

```sh
swift run amatsubame run Tests/AmatsubameModelTests/Fixtures/tiny-qwen4 \
  --backend vulkan --tokens "1,17,42,7,128,2,19,88" --max-tokens 4
```
