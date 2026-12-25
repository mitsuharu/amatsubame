# 68. 2 段階並列 GPU Top-K + Online Safe-Softmax サンプリング（`PR #118`）

## 1. 発見されたボトルネック：ベンチマークは 84 tok/s なのに実用チャットが 22 tok/s だった理由

Phase 11 完了時点（PR #116）で、`amatsubame bench`（Greedy: `temperature = 0`）は 2× RTX 5060 Ti で **`83.84 tok/s`（`11.93 ms/tok`）**、MTP `draft=3` で **`130.94 tok/s`** へ到達していました。ところが、Studio チャットや OpenAI 互換 API（既定 `temperature = 0.6` / `1.0`, `top_k = 20`, `top_p = 0.95`）の実用推論では **`22.44 tok/s`（`44.56 ms/tok`）** まで落ち込んでいました。

原因は推論モデルの本体ではなく、**1 トークンごとの確率的サンプリング経路**にありました。

- **Greedy 経路（PR #71 実装済み）**: GPU 上の 2 段階並列 `argmaxRows` で 1 インデックス（`4 B`）のみをダウンロードし、サンプリング負荷はほぼ `0 ms`。
- **確率的サンプリング経路（PR #118 以前）**:
  1. `lm_head` の出力ロジット全語彙分（Qwen4: $V = 248{,}320$、`float32` で **`993 KB / tok`**）を毎トークン PCIe 経由で CPU へダウンロード。
  2. `TokenSampler.filteredCandidates` が CPU 上で $248{,}320$ 要素の `expf()`、タプル配列生成、および全語彙 $O(V \log V)$ ソートを実行し、最後に **上位わずか $K = 20$ 件だけを残して残り 99.99% を破棄**。
  3. 結果として **GPU 順伝播 `~12.9 ms/tok` に対して CPU サンプリングが `~31.6 ms/tok`** を消費し、実用速度が `1 / 3.5` に低下していました。

---

## 2. 設計方針と数式

### 2.1 2 段階並列 GPU Top-K + Online Safe-Softmax

全語彙 $z_0, \dots, z_{V-1}$ に対し、温度 $T > 0$（$\beta = 1/T$）の Softmax 確率は次式で定義されます。

$$
m = \max_{0 \le i < V} (\beta z_i), \qquad
S = \sum_{i=0}^{V-1} \exp(\beta z_i - m), \qquad
p_i = \frac{\exp(\beta z_i - m)}{S}
$$

ここで重要な性質は、**上位 $K$ 個のトークン $(i_1, z_{i_1}), \dots, (i_K, z_{i_K})$ と、全語彙に対するスカラー統計量 $(m, S)$ さえ GPU で求めて返せば、CPU 側で厳密な確率 $p_{i_r}$ を復元し `min_p`・`top_p`・乱数抽出（SplitMix64 `SeededGenerator`）を 100% 厳密一致させられる**点です。

転送データ量は $K = 20$ のときわずか **$(2 + 2K) \times 4 = 168\text{ bytes}$**（従来の `993,280 bytes` から **5,912 分の 1**）になります。

### 2.2 Online Safe-Softmax のブロック結合則

2 つの部分集合 $A, B$ がそれぞれ $(m_A, S_A)$、$(m_B, S_B)$ を持つとき、和集合 $A \cup B$ の $(m, S)$ は 1 パスで数値安定に結合できます。

$$
m = \max(m_A, m_B), \qquad
S = S_A \exp(m_A - m) + S_B \exp(m_B - m)
$$

- **Stage 1（`Shaders/glsl/topk_rows_stage1.comp`）**:
  - 各行を最大 `numBlocks = 64` 個の Workgroup（256 スレッド）で分割走査。
  - 各ブロックで $(m_b, S_b)$ を Online Safe-Softmax で集約しつつ、ブロック内の厳密上位 $K$ 件（$K \le 128$）を抽出。
- **Stage 2（`Shaders/glsl/topk_rows_stage2.comp`）**:
  - 1 Workgroup（256 スレッド）で全ブロックの $(m_b, S_b)$ をグローバル $(m, S)$ へ集約。
  - `numBlocks * K` 候補からグローバル厳密上位 $K$ 件を抽出し、Bitonic Sort で `(logit 降順, tokenId 昇順)` に整列。
  - 出力を **単一パックバッファ `outPacked[]`**（`[maxScaledBits, sumExpBits, id_0, logitBits_0, ...]`）へ書き出し、ホスト転送を **1 回の `device.download`（1 フェンス待機・168 B）** に一本化。

### 2.3 符号付き IEEE-754 順序保存ビット変換 + 4 パス 8-bit Radix Top-K

比較ソートではなく、32-bit `float` を単調増加な `uint` へ全単射変換し、上位バイトから 4 パス × 256 バケットの Radix 選択を行います（PR #77 の Lightning Indexer Top-K と同系の手法を負値・`-0.0`/`+0.0`・NaN・厳密タイブレーク対応へ拡張）。

```glsl
uint floatToOrderedUint(float v) {
  float norm = (v == 0.0) ? 0.0 : v; // -0.0 と +0.0 を同一キーへ正規化
  uint bits = floatBitsToUint(norm);
  return ((bits & 0x80000000u) != 0u) ? ~bits : (bits | 0x80000000u);
}
```

- `NaN` は `v == v` でスキップ。
- 同値（`bits == thresholdBits`）は `tokenId` 昇順で決定論的に採用（Stage 2 ではブロック順序非依存にするため、`thresholdBits` 同値候補の最小 `tokenId` 優先を維持）。
- NVIDIA Wave32 環境では `subgroupInclusiveAdd` を使い、Lavapipe など非 Wave32 環境では共有メモリのフォールバック走査で同一結果を保証。

### 2.4 `top_k == 0`（`top_p` / `min_p` のみ指定）時の自動高速経路

OpenAI API クライアントでは `top_k` を指定せず `top_p = 0.95` や `min_p = 0.05` のみを使うケースも多くあります。この場合も GPU で `K = 128` を先行抽出し、`TokenSampler.coversFilterBounds` で次を判定します。

- `min_p > 0` で 128 位の確率 $p_{128} < p_1 \cdot \text{min\_p}$、または
- `top_p < 1` で上位 128 件の累積確率 $\sum_{r=1}^{128} p_r \ge \text{top\_p}$

いずれかを満たせば、129 位以降のトークンはフィルタ結果に一切影響しないことが数学的に保証されるため、**全語彙ダウンロードを完全に省略して GPU 経路だけで厳密サンプリングを完結**できます。万一フラット分布で未到達だった場合のみ安全に全語彙フォールバックします。

### 2.5 CPU フォールバックの $O(V)$ 部分選択化（`Sampler.swift`）

`top_k > 128` や `CPUBackend` 利用時でも高速に動作するよう、`TokenSampler.filteredCandidates` を全語彙 $O(V \log V)$ ソートから **1 パス部分 Top-K 選択（最小ヒープ不要の挿入維持 + `min_p` 事前枝刈り、248K タプル配列確保ゼロ）** へ刷新しました。

さらに、次期 PR #119（サーバー MTP 投機的デコードの `temperature > 0` 対応）に向けて、GPU Top-K 結果から正規化疎分布を直接生成する `TokenSampler.filteredSparseDistribution(topKResult:parameters:)` も併せて整備しています。

---

## 3. 実測パフォーマンス（2× RTX 5060 Ti 16 GB・`f16` KV・クリーン Release）

`amatsubame serve`（`/v1/chat/completions`、同一日本語プロンプト・128 トークン生成・`enable_thinking = false`・診断用環境変数すべて解除）での実測結果です。

| 条件 | Decode 速度 | 1 トークン時間 | 備考 |
| --- | ---: | ---: | --- |
| **PR #118 以前（`main` `bd109ab`・`temp=0.6, top_k=20`）** | `22.44 tok/s` | `44.56 ms/tok` | 全語彙 `993 KB` 転送 + CPU 248K 全ソート |
| **PR #118（`temp=0.6, top_k=20, top_p=0.95`）** | **`77.44–78.93 tok/s`** | **`12.67–12.91 ms/tok`** | **3.52× 高速化（Greedy と完全同等!!）** |
| **PR #118（`temp=1.0, top_k=20, top_p=0.95`）** | **`71.27 tok/s`** | **`14.03 ms/tok`** | GPU Top-K 経路 |
| **PR #118（`temp=0.7, top_k=0, top_p=0.95`）** | **`70.09 tok/s`** | **`14.27 ms/tok`** | `K=128` + `coversFilterBounds` 高速経路 |
| **PR #118（`temp=0.6, top_k=200`・CPU 部分選択）** | **`74.57 tok/s`** | **`13.41 ms/tok`** | $O(V \log V)$ 撤廃だけで **3.3× 高速化** |
| *(参照)* PR #118（`temp=0.0` Greedy・同一プロンプト） | `77.44 tok/s` | `12.91 ms/tok` | GPU `argmaxRows`（`4 B` 転送） |

---

## 4. 変更ファイルと検証

- **シェーダー**: `Shaders/glsl/topk_rows_stage1.comp`, `Shaders/glsl/topk_rows_stage2.comp`, コンパイル済み `.spv`, `Shaders/glsl.sha256`
- **バックエンド**: `ComputeBackend.topKRows` + `TopKRowResult`、`VulkanBackend.topKRows`
- **モデル・サンプラー・サーバー**: `Sampler.swift`（`sample(topKResult:)`, `coversFilterBounds`, `filteredSparseDistribution`, CPU 部分選択）、`Qwen4Model.swift`（`forwardLastTokenSampled`, `forwardPrefillSuffix(..., samplingParameters:)`）、`InferenceEngine.swift`
- **テスト**:
  - Tier 1 (`Qwen4EndToEndTests.topKRowSamplingAndSparseDistributionMatchFullVocabPath`): `CPUBackend.topKRows`、同値・負値・NaN、`cols < k`、`coversFilterBounds`、`filteredSparseDistribution`、Tiny Qwen4 `forwardLastTokenSampled` の全語彙経路との完全一致。
  - Tier 3 (`VulkanQwen4ParityTests.testPhase12_1GPUTopKRowsAndSamplingExactParity`): 実モデル規模 `248,320` 語彙 × 2 行（`K=20, 64`、ブロック跨ぎ同値、`-0.0`/`+0.0`、NaN、`topK == 0`）で Validation Layer ON 下での CPU 完全一致。
