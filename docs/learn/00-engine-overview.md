# 00. LLM 推論エンジンの全体像と `amatsubame` の設計思想

このシリーズ（`docs/learn/`）では、`amatsubame` を 1 PR ずつ実装しながら、ローカル LLM 推論エンジンの内部構造を数式・メモリ・GPU 実行の観点から学びます。

---

## 1. テキストから次の 1 トークンが出るまでの流れ

LLM 推論エンジンが行う処理は、大きく 5 つの段階に分かれます。

```mermaid
flowchart LR
    T["1. 入力テキスト\n(プロンプト)"] --> TOK["2. トークナイザ\n(BPE → トークンID列)"]
    TOK --> EMB["3. 埋め込み\n(ID → ベクトル列)"]
    EMB --> LAYERS["4. 40層デコーダ\n(HC + Attention/SSM + MoE + PLE)"]
    LAYERS --> HEAD["5. LM Head + サンプラー\n(ロジット → 次トークンID)"]
    HEAD -->|"生成ループ (Decode)"| EMB
```

1. **トークナイズ（`AmatsubameTokenizer`）**: 文字列を語彙 ID（`Qwen4-35B-A3B` では `0 ..< 248320`）の配列へ変換します。
2. **埋め込み（Embedding）**: トークン ID $t$ を `embed_tokens` テーブルから引き、次元 $d = 2048$ のベクトル $x \in \mathbb{R}^{d}$ を取り出します。
3. **デコーダ層（`AmatsubameModel`）**: 40 層を順に通過させます。`Qwen4-35B-A3B` では次の 4 要素が組み合わさります。
   - **Hyper-Connections**: 残差接続を 1 本ではなく 4 ストリーム（幅 $4 \times 2048 = 8192$）に拡張し、層間で情報を柔軟に混合します。
   - **Hybrid Attention（30 層 GatedDeltaNet + 10 層 Qwen Sparse Attention）**: 過去の文脈を統合します。
   - **MoE（256 エキスパートのうち Top-8 + Shared Expert）**: トークンごとに必要な重みだけを選んで計算します。
   - **Engram / PLE（Layer 1 のみ）**: 2-gram / 3-gram のハッシュ参照で巨大な知識テーブル（約 20.5B）から O(1) で特徴を引き出します。
4. **LM Head**: 最終ベクトル $h \in \mathbb{R}^{2048}$ と出力重み $W_{\text{lm}} \in \mathbb{R}^{248320 \times 2048}$ の積 $z = W_{\text{lm}} h$ を計算し、各語彙のスコア（ロジット）を得ます。
5. **サンプラー**: ロジットから確率分布 $p_i = \text{softmax}(z / T)_i$ を作り、次の 1 トークンを選びます。

---

## 2. なぜ Prefill と Decode でボトルネックが真逆になるのか

ローカル推論エンジンの性能設計で最も重要なのが、**Prefill（プロンプト処理）** と **Decode（1 トークンずつ生成）** の性質の違いです。

| フェーズ | 入力トークン数 $B$ | 行列積の形 | ボトルネック | 効く最適化 |
| --- | --- | --- | --- | --- |
| **Prefill** | 数百〜数万 | 行列 × 行列（**GEMM**） | **計算量（FLOPS）** | `VK_KHR_cooperative_matrix`（Tensor Core）、FP8 |
| **Decode** | 1（逐次生成） | 行列 × ベクトル（**GEMV**） | **メモリ帯域（GB/s）** | **量子化（Q4）**、レジスタ内展開、Subgroup Reduction、MTP 投機的デコード |

Decode 時に 1 トークン生成するには、アクティブな重み（約 3B パラメータ）をメモリから読み切る必要があります。
- BF16（2 bytes/param）だと約 **6 GB / token** の読み込みが必要。
- Q4 相当（約 0.5 bytes/param）に圧縮すると約 **1.5 GB / token** まで減り、RTX 4070 の VRAM 帯域（約 504 GB/s）では理論上 4 倍近い高速化につながります。

---

## 3. なぜ `amatsubame` は 3 階層オフロードを軸にするのか

`Qwen4-35B-A3B` はアクティブ約 3B ですが、**総パラメータ数は Decoder 約 35B + Engram 約 20.5B = 約 55.5B** に達します。Q4 量子化しても合計約 **36 GB** あり、RTX 4070 の **12 GB VRAM** にはそのまま入りません。

しかし、構造をよく見るとすべてを VRAM に置く必要はありません。

1. **Engram（11.52 GB）**: 1 トークンあたり 16 行しか読まないため、**System RAM（または SSD mmap）に置いたまま CPU で 4 KB だけ引いて GPU に渡せば VRAM 消費ゼロ**。
2. **GatedDeltaNet の状態（60 MB）**: 30 層が線形アテンションなので、長文でも KV キャッシュが爆発しない。
3. **MoE エキスパート（約 20〜22 GB）**: 256 個のうち毎トークン動くのは 8 個だけ。頻出エキスパートを VRAM の LRU キャッシュ（約 5.5 GB）に常駐させ、ミス時のみ RAM から非同期 DMA または CPU 並列実行で補う。

この「**モデルの構造を理解してメモリ階層に最適配置する**」ことこそ、`amatsubame` を一から設計する最大の醍醐味です。
