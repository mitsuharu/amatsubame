# 11. 自己回帰デコード（Prefill / Decode・統合キャッシュ・サンプラー）

PR #12 で Qwen4 の全コンポーネントを 1 つの `Qwen4Model` へ統合し、**マイルストーン 1（Tiny Qwen4 互換モデルの Swift CPU End-to-End 推論および PyTorch Golden Parity）** を達成しました。

---

## 1. End-to-End 順伝播グラフと `Qwen4Cache`

1 回の推論（Prefill または 1 トークン Decode）では、トークン ID 列が次の順序で流れます。

```mermaid
flowchart TD
    IN["input_ids [T]"] --> EMB["embed_tokens → [T, H]"]
    EMB --> EXP["HyperConnection.expandStreams → [T, 4*H]"]
    EXP --> LOOP["Layer 0 ..< N"]
    subgraph LAYER["各デコーダ層"]
      PLE["Layer 1 のみ: + Qwen4PLELayer (ゼロVRAM gather)"]
      AHC["attn_hyper_connection.mix"]
      ATTN["GatedDeltaNet (30層) / Qwen Sparse Attention (10層)"]
      ACOMB["attn_hyper_connection.combine"]
      MHC["mlp_hyper_connection.mix"]
      MOE["Qwen4SparseMoE (256 experts Top-8 + Shared)"]
      MCOMB["mlp_hyper_connection.combine"]
      PLE --> AHC --> ATTN --> ACOMB --> MHC --> MOE --> MCOMB
    end
    LOOP --> MIX["hyper_connection_mixer → [T, H]"]
    MIX --> HEAD["lm_head → logits [T, V]"]
    HEAD --> SAMP["TokenSampler → next_token_id"]
```

`Qwen4Cache` はハイブリッド構成に固有の 3 種類の状態を 1 箇所で管理します。

- `kvCaches`（10 層）: `full_attention` 層の過去 Key / Value
- `deltaNetStates`（30 層）: `linear_attention` 層の Conv1D 履歴＋FP32 状態行列 $S$
- `pleStates`（Layer 1）: 直前 2 トークン履歴（EOS 境界管理）＋Dilated Conv1D 履歴

---

## 2. Prefill + 逐次 Decode の等価性

`Qwen4EndToEndTests` では以下を毎 PR の CI で自動検証しています。

1. **一括 Prefill Golden Parity**: 8 トークン（EOS 境界含む）の `forward` 出力ロジット全体が、PyTorch リファレンスの `golden.safetensors` と `maxAbsError < 1e-4`、`cosineSimilarity > 0.99999`、かつ次トークン `argmax` 完全一致すること。
2. **分割 Prefill + 逐次 Decode 等価性**: 前半 4 トークンを Prefill し、後半 4 トークンを 1 トークンずつ `Qwen4Cache` 更新で Decode した最終ロジットが、8 トークン一括 Prefill と一致すること。

---

## 3. サンプリング戦略（`TokenSampler`）

ロジット $z \in \mathbb{R}^{V}$ から次のトークンを選ぶ処理は、次の順でフィルタリングします。

1. **Greedy（$T = 0$ または `topK = 1`）**: $\arg\max_i z_i$ を決定論的に返す。
2. **Temperature スケーリング**: $p_i = \text{softmax}(z / T)_i$。$T < 1$ で鋭く、$T > 1$ で多様な分布になる。
3. **Top-K**: 確率上位 $K$ 語彙に絞る。
4. **Min-P**: 最大確率 $p_{\max}$ に対して $p_i \ge \text{minP} \cdot p_{\max}$ を満たす語彙だけ残す（確率分布の鋭さに応じて候補数が自動調整されるため、思考モデルで特に有効）。
5. **Top-P（Nucleus）**: 累積確率が `topP` に達する最小集合だけ残して再正規化し、決定論的 PRNG（`SplitMix64`）で 1 トークン抽出する。
