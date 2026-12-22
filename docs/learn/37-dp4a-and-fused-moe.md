# 37. `dp4a`（4×int8 内積）量子化 GEMV と MoE Gate/Up/SiLU 融合

## 目的と背景

`Qwen4-35B-A3B` の GGUF（`UD-Q4_K_M`）では、MoE エキスパートの重みが `Q4_K`・`Q5_K`・`Q6_K`・`IQ4_XS`、密射影が `Q8_0` で格納されています。従来のベースライン Vulkan カーネルでは、重みを `int8` / 4-bit から `float` へ逐一展開して FP32 FMA（`dot(vec4, vec4)`）を行っていました。

一方、`VK_KHR_shader_integer_dot_product`（GLSL `GL_EXT_integer_dot_product` の `dotPacked4x8EXT`、ハードウェア命令 `dp4a`）を使うと、4 要素の `int8 × int8` 積和を 1 命令で実行できます。さらに MoE の `gate_proj` と `up_proj`、および `SiLU(gate) * up` を単一シェーダーへ融合することで、入力ベクトルと量子化入力 `Q8_1` の読み出しを半減し、中間バッファ・ディスパッチ・パイプラインバリアを削減できます。

## 数式と `Q8_1` 入力量子化レイアウト

入力ベクトル $x \in \mathbb{R}^K$ を 32 要素ブロックごとに動的対称量子化します（`Shaders/glsl/quantize_q8_1.comp`）。

$$
d_x = \frac{\max_{i=0}^{31} |x_i|}{127}, \qquad
q_i = \operatorname{round}\!\left(\frac{x_i}{d_x}\right) \in [-127, 127], \qquad
s_x = d_x \sum_{i=0}^{31} q_i
$$

GPU の 4 バイト整列アクセスを維持するため、1 ブロック（32 要素）を 10 個の `uint32`（40 バイト）に格納します。

- word 0: `floatBitsToUint(d_x)`
- word 1: `floatBitsToUint(s_x)`（`Q4_K` / `Q5_K` の非対称最小値項 $-m \sum x_i$ を $-m \cdot s_x$ で一括計算するために保持）
- word 2..9: 4 要素ずつパックした 8 個の `int8x4`

### 非対称 K-Quant（`Q4_K` / `Q5_K`）での内積分解

重みブロックが $w_i = d \cdot sc \cdot u_i - d_{\min} \cdot m$（$u_i \in [0, 15]$ または $[0, 31]$）で表されるとき、32 要素ブロックの内積は次の通り整数内積と事前計算済み和 $s_x$ に分離できます。

$$
\sum_{i=0}^{31} w_i x_i
= (d \cdot sc \cdot d_x) \sum_{g=0}^{7} \operatorname{dp4a}(u^{(g)}, q^{(g)})
- (d_{\min} \cdot m) \cdot s_x
$$

これにより、重みを `float` へ展開する命令と、入力の総和を取り直すループを完全に排除できます。対称量子化（`Q8_0`・`Q6_K`・`IQ4_XS`）では $s_x$ を用いず $(d \cdot d_x)\sum \operatorname{dp4a}(w^{(g)}, q^{(g)})$ を直接累積します。

## 融合 MoE `linearIndirectGateUpSiLU`

Decode（`seqLen == 1`）では、Top-8 エキスパートに対して従来 3 回のディスパッチと 2 つの中間バッファ（`gateOut`, `upOut`）が必要でした。

1. `linearIndirectExperts(gate)` → バリア
2. `linearIndirectExperts(up)` → バリア
3. `siluMul(gate, up, out)` → バリア

新設した `IndirectMoEBackend.linearIndirectGateUpSiLU` と `_gate_up_id` 融合シェーダー（`#ifdef FUSED_GATE_UP`）では、量子化済み `Q8_1` 入力を 1 回だけ読みながら `accGate` と `accUp` を同時に累積し、Subgroup リダクション直後に $\operatorname{SiLU}(\text{gate}) \cdot \text{up}$ を計算して出力バッファへ 1 回だけ書き込みます。

## 適用条件のトレードオフ（`rows >= 4 || isIndirect`）

`quantize_q8_1` の起動には 1 回の追加ディスパッチとフルパイプラインバリアが必要です。実機（2× RTX 5060 Ti）の `AMATSUBAME_GPU_TIMING=1` 計測により以下が判明しました。

- **Decode の非 MoE `Q8_0`（約 300 テンソル）**: 完全に帯域律速であり、毎回 `quantize_q8_1` とバリアを挟むオーバーヘッドが `dp4a` の ALU 利得を上回る。
- **Prefill の 1〜3 行エキスパートスライス**: 64 トークンを 256 エキスパートへ分配すると多くのエキスパートが 1〜3 行となり、11,000 回以上の `quantize_q8_1` 起動が発生する。

そのため `VulkanBackend.dp4aLinearKernelName` は「間接 MoE（`isIndirect == true`）または `rows >= 4` のバッチ行列積」に限定して `dp4a` を選択します。

## GPU タイムスタンプ計測（`AMATSUBAME_GPU_TIMING=1`）

オプトイン環境変数 `AMATSUBAME_GPU_TIMING=1` を有効にすると、`VulkanDevice` が `VkQueryPool`（`VK_QUERY_TYPE_TIMESTAMP`）を用いてカーネル種別ごとの実 GPU 実行時間を集計し、`[gpu-timing gpu=<id> seq=<n> sum=<ms>]` として出力します。通常実行（未設定時）はクエリプール自体を作成せずゼロオーバーヘッドです。
