# 108. Chunkwise Parallel GatedDeltaNet Prefill（WY 表現＋Tensor Core CoopMat・Phase 23-4）

> **対応 PR**: Phase 23-4（PR #180）
> **対象環境**: Windows + 2× / 1× NVIDIA GeForce RTX 5060 Ti 16 GB（Vulkan 1.4 / `VK_KHR_cooperative_matrix`）
> **前提知識**: [08-gated-deltanet.md](08-gated-deltanet.md), [96-gated-deltanet-prefill-optimization.md](96-gated-deltanet-prefill-optimization.md)

---

## 1. 動機と背景

Qwen4-35B-A3B の全 40 層のうち 30 層を占める `GatedDeltaNet`（線形アテンション）は、Phase 20-3 まで各トークン $t = 0 \dots T-1$ を逐次ループで更新する `gated_deltanet_step.comp` を使っていました。

- `seqLen = 256` では 1 ヘッドあたり 256 ステップの直列依存と約 704 回の `barrier()` が発生し、FP32 スカラー FMA のみで Tensor Core を使えていませんでした（`pp2048` で GPU 0: `28.5 ms` + GPU 1: `29.1 ms` = **`57.6 ms`**、`pp256` で **`7.1 ms`**）。
- さらに `2× RTX 5060 Ti` の `pp256` は Phase 23-3 時点で `139.36 ms`（`1,837.0 tok/s`）まで迫っており、`llama.cpp` Vulkan（`1,895.95 tok/s` = `135.02 ms`）逆転まで残り **`4.3 ms`** でした。

そこで Phase 23-4 では、GatedDeltaNet の線形再帰を **チャンクサイズ $C = 32$ の WY 表現（Chunkwise Parallel GatedDeltaNet）** へ代数変形し、逐次ステップを **32 分の 1**（`pp256`: `256 → 8` チャンク）へ削減しつつ、チャンク内・チャンク間計算のすべてを `VK_KHR_cooperative_matrix`（Tensor Core `16×16×16` FP16 → FP32 累積）で並列化しました。

---

## 2. 数学的導出（WY 表現とオーバーフロー回避）

ヘッドごとの正規化済みクエリ・キー・バリュー $q_t, k_t \in \mathbb{R}^{D_k}$, $v_t \in \mathbb{R}^{D_v}$、対数減衰 $g_t = -\exp(A_{\log}) \cdot \text{softplus}(a_t + b_{\text{dt}}) \le 0$（$\alpha_t = \exp(g_t) \in (0, 1]$）、学習率 $\beta_t = \sigma(b_t) \in (0, 1)$ に対し、状態行列 $S_t \in \mathbb{R}^{D_k \times D_v}$ の更新則は次式です。

$$u_t = \beta_t \left(v_t - \alpha_t S_{t-1}^T k_t\right), \qquad S_t = \alpha_t S_{t-1} + k_t u_t^T, \qquad o_t = S_t^T q_t$$

長さ $T$ の系列をチャンクサイズ $C = 32$（末尾チャンク長 $L = \min(C, T - cC) \le 32$）に分割し、チャンク内の累積対数減衰を $G_i = \sum_{r=0}^{i} g_r \le 0$ とおきます。任意の $i \ge j$ で $G_i - G_j \le 0$ となるため、**$\exp(G_i - G_j) \in (0, 1]$ は常にオーバーフローせず、除算によるアンダーフローも発生しません**。

入口状態 $S_{[c]}$ から帰納的に $S_i$ を展開し $u_i$ の定義へ代入すると、次の方程式が得られます。

$$u_i + \sum_{j=0}^{i-1} \underbrace{\left[\beta_i \exp(G_i - G_j)(k_i^T k_j)\right]}_{A_{ij} \text{（厳密下三角 } L \times L\text{）}} u_j = \beta_i v_i - \left(\beta_i \exp(G_i) k_i^T\right) S_{[c]}$$

単位下三角行列 $T_{\text{mat}} = (I + A)^{-1}$ を用い、チャンク独立の WY 行列を

$$W_c = T_{\text{mat}} \cdot \text{diag}(\beta_i \exp(G_i)) K_c \in \mathbb{R}^{L \times D_k}, \qquad U_c = T_{\text{mat}} \cdot \text{diag}(\beta_i) V_c \in \mathbb{R}^{L \times D_v}$$

と定義すると、チャンク内デルタ・チャンク間状態更新・出力は **すべて行列積（GEMM）** へ帰着します。

$$u_c = U_c - W_c S_{[c]}$$
$$S_{[c+1]} = \exp(G_{L-1}) S_{[c]} + \tilde{K}_c^T u_c \quad \left(\tilde{K}_c[j, :] = \exp(G_{L-1} - G_j) K_c[j, :]\right)$$
$$O_c = \left(\text{diag}(\exp(G_i)) Q_c\right) S_{[c]} + M_c u_c \quad \left(M_{ij} = \mathbb{1}_{i \ge j} \exp(G_i - G_j) (q_i^T k_j)\right)$$

---

## 3. 2 ステージ Vulkan Compute パイプライン設計

| ステージ | シェーダー名 | Grid（`pp256`） | 主な処理と工夫 |
| --- | --- | --- | --- |
| **Stage 1（前処理）** | `gated_deltanet_chunk_prep_coopmat.comp` | `(numVHeads, numChunks) = (32, 8)` = **256 WG** | 全 `(head, chunk)` 完全並列（RTX 5060 Ti 36 SM・AMD RDNA 4 64 CU 双方を飽和）。各 Warp が 8 行の Q/K L2 正規化をループ内 `barrier()` 0 回で完結し、CoopMat で $KK^T$・$QK^T$ を算出後、**32 列独立の厳密 FP32 前進代入（ループ内 `barrier()` 0 回）**で $T=(I+A)^{-1}$ を反転。続いて CoopMat で $W_c$・$U_c$ を算出し、FP16 パック済み `packedHalf`（6.5 MiB）＋FP32 `uOut`（4.0 MiB）＋`decayOut` へ出力（計 10.5 MiB が RTX 5060 Ti の 32 MiB L2 キャッシュへ完全収容）。 |
| **Stage 2（状態更新＆出力）** | `gated_deltanet_chunk_state_coopmat.comp` | `(numVHeads, headVDim/32) = (32, 4)` = **128 WG** | 各 WG が 1 ヘッドの $S[128, 32]$ を **4 Warp × 4 個の FP32 CoopMat アキュムレータ（`s00, s01, s10, s11`）へ完全常駐**。わずか `numChunks = 8` 回のループ内で $u_c = U_c - W_c S$、$O_c = Q_{\text{scaled}} S + M_c u_c$、$S \leftarrow \exp(G_{L-1}) S + \tilde{K}_c^T u_c$ をすべて Tensor Core MMA で実行し、最終状態 $S$ を 1 回だけ書き戻す。 |

- **端数長（`seqLen % 32 != 0`）のゼロパディング処理**: Stage 1 で $r \ge L$ の行を $g = 0, \beta = 0, q = k = v = 0$ とすることで、$W, U, \tilde{K}, Q_{\text{scaled}}, M$ のパディング行が自動的に 0 となり、Stage 2 の状態更新・出力算出が分岐なしで任意の `seqLen >= 32` に対応します。
- **フォールバックと適用境界**: `seqLen < 32`（Decode `seq=1`・MTP 検証 `seq=2..4`）、`headKDim != 128 || headVDim != 128`、または非 CoopMat / 非 Wave32 環境（Lavapipe CI 等）では自動的に既存の `gated_deltanet_step` 経路を使用します。

---

## 4. クリーン Release 実測結果（RTX 5060 Ti・`f16` KV）

| 条件・指標 | Phase 23-3 | **Phase 23-4（本 PR）** | 変化 / `llama.cpp` Vulkan 比 |
| --- | ---: | ---: | ---: |
| **2× `UD-Q4_K_M` `pp64`** | `848.4 tok/s` (`75.44 ms`) | **`913.38 tok/s`** (`70.07 ms`) | **+7.7%（900 tok/s 突破・`llama.cpp` 比 117.3%!!）** |
| **2× `UD-Q4_K_M` `pp256`** | `1,837.0 tok/s` (`139.36 ms`) | **`1,908.5–1,916.7 tok/s`** (`133.56–134.14 ms`) | **+4.3%（`-5.8 ms`・`llama.cpp` `1,895.95` 比 101.1% 完全逆転!!）** |
| **2× `UD-Q4_K_M` `pp2048`** | `3,515.2 tok/s` (`582.62 ms`) | **`3,606.53 tok/s`** (`567.86 ms`) | **+2.6%（`-14.8 ms`・3,600 tok/s 突破・`llama.cpp` 比 155.9%!!）** |
| **2× `UD-Q4_K_M` `pp4096`** | `2,928.3 tok/s` (`1,398.8 ms`) | **`3,218.88 tok/s`** (`1,272.49 ms`) | **+9.9%（`-126 ms`・3,200 tok/s 突破・`llama.cpp` 比 155.5%!!）** |
| **1× `UD-IQ2_M` `pp256`** | `2,098.3 tok/s` (`122.00 ms`) | **`2,144.60 tok/s`** (`119.37 ms`) | **+2.2%（単機 120 ms 切り!!）** |
| **1× `UD-IQ2_M` `pp2048`** | `2,276.2 tok/s` (`899.74 ms`) | **`2,346.36 tok/s`** (`872.84 ms`) | **+3.1%（`-26.9 ms`・2,340 tok/s 突破!!）** |
| **`pp2048` GDN カーネル時間（GPU 0）** | `28.47 ms` (`gated_deltanet_step`) | **`10.62 ms`** (`state`) + `< 10 ms` (`prep`) | **逐次 256 ステップ → 8 チャンク Tensor Core 化** |
