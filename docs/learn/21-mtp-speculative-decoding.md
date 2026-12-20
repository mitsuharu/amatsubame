# 21. MTP（Multi-Token Prediction）と投機的デコード

## なぜ投機的デコードが速いのか

LLM の通常デコード（`batch = 1`）は、1 トークン生成するたびに 35B モデル全体の重み（アクティブ 3B）をメモリから読み込み直す **メモリ帯域律速（GEMV）** です。
一方、$K + 1$ トークンをまとめて 1 回の順伝播で検証する操作は **行列積（GEMM）** になり、重み読み込みコストはほぼ 1 回分のまま $K + 1$ 位置のロジットを同時に得られます。

**投機的デコード（Speculative Decoding）** はこの性質を利用します：

1. 軽量なドラフター（Qwen4 では内蔵の 1 層 **MTP モジュール**）で 2〜3 トークン先まで高速にドラフト列 $(d_0, \dots, d_{K-1})$ を生成する。
2. メインモデル（40 層）で $[x_t, d_0, \dots, d_{K-1}]$ の $K + 1$ トークンを **1 回のバッチ順伝播** で一括検証する。
3. 受理されたトークン列＋1 トークン（棄却位置の補正トークン、または全受理時のボーナストークン）を出力する。

---

## Qwen4 の公式 MTP アーキテクチャ（`mtp.*` 全 31 テンソル）

`Qwen/Qwen4-35B-A3B` の実チェックポイントに含まれる MTP 層は、単なる線形ヘッドではなく **Hyper-Connections を保持した 1 層の `full_attention + Sparse MoE` デコーダ** です：

1. **入力融合（`pre_fc_norm_*` + `fc_*`）**:
   - 次トークン埋め込み $e_{t+1} \in \mathbb{R}^{H}$ を `mtp.pre_fc_norm_embedding` (`[H]`) と `mtp.fc_embedding` (`[H, H]`) で射影し、4 ストリームへ展開する。
   - メインモデル（または前段 MTP ステップ）の 4 ストリーム隠れ状態 $h_t \in \mathbb{R}^{4 \times H}$ を `mtp.pre_fc_norm_hidden` (`[4H]`) でストリーム別 RMSNorm し、各ストリームへ `mtp.fc_hidden` (`[H, H]`) を適用する。
   - 両者を加算して MTP 層の 4 ストリーム入力を作る：
     $$z_t^{(s)} = W_{\text{hidden}}\,\mathrm{RMSNorm}(h_t^{(s)}) + W_{\text{emb}}\,\mathrm{RMSNorm}(e_{t+1}) \quad (s = 0..3)$$
2. **1 層デコーダ（`mtp.layers.0.*`）**:
   - `attn_hyper_connection` → `self_attn`（GQA + Partial RoPE、`mtp.rope_theta`）→ `mlp_hyper_connection` → `mlp`（Sparse MoE）。
3. **出力と多段階先読み**:
   - `mtp.hyper_connection_mixer` → 共有 `lm_head` で次トークンロジットを得る。
   - 2 トークン先以降を予測するときは、`mixer` 前の 4 ストリーム隠れ状態 $h^{\text{mtp}}_{t+1}$ とドラフトトークン $d_0$ を再び MTP へ再帰入力する。

実装: [Qwen4MTP.swift](../../Sources/AmatsubameModel/Qwen4MTP.swift)

---

## 数学的等価性：Greedy 検証と Leviathan 棄却サンプリング

投機的デコードは「近似高速化」ではなく、**元のターゲット分布 $p$ と厳密に同一の出力分布**を保証します（[SpeculativeDecoder.swift](../../Sources/AmatsubameModel/SpeculativeDecoder.swift)）：

- **Greedy（`temperature == 0` / `top_k == 1`）**:
  - 各位置 $i$ で $\arg\max p_i = d_i$ なら受理。最初の不一致位置 $i$ で $\arg\max p_i$ を出力して打ち切る。全受理なら末尾位置 $K$ の $\arg\max p_K$（ボーナストークン）も獲得する。
- **確率的サンプリング（Leviathan et al. / Chen et al.）**:
  - 位置 $i$ のドラフト $d_i$ を確率 $\min\left(1, \frac{p_i(d_i)}{q_i(d_i)}\right)$ で受理する。
  - 棄却された場合は、残差分布
    $$p_{\text{res}}(x) = \frac{\max(0, p_i(x) - q_i(x))}{\sum_v \max(0, p_i(v) - q_i(v))}$$
    から補正トークンを 1 つサンプルして打ち切る。

---

## ハイブリッドモデル固有の難所：SSM / PLE 状態の正確な巻き戻し

純粋な Transformer なら KV キャッシュを末尾から切り詰める（`truncate`）だけで巻き戻せます。
しかし Qwen4 は **3:1 Hybrid（30 層の GatedDeltaNet SSM + 10 層の GQA + Layer 1 PLE）** であり、SSM の再帰行列 $S \in \mathbb{R}^{H_v \times d_k \times d_v}$ や因果 Conv1D 履歴、N-gram トークン履歴は **スライスでは元に戻せません**。

`amatsubame` では以下で解決しています（[Qwen4Cache.swift](../../Sources/AmatsubameModel/Qwen4Cache.swift)）：

- 検証バッチ（通常 $K + 1 = 3\text{〜}4$ トークン）では、重い線形射影（QKV / Z / a / b / Out / 全 MoE エキスパート）は **すべてバッチ GEMM で一括実行**する。
- 軽量な再帰状態更新（GatedDeltaNet の $S$ と Conv1D 履歴、PLE の N-gram と Conv1D 履歴）のみ各トークン位置の直後に `Qwen4StepStateSnapshot` を記録する。
- $a$ 件受理（$0 \le a < K$）時は、`LayerKVCache.truncate(to: base + a + 1)` と `stepSnapshots[a]` の復元を同時に行うことで、**1 トークンずつ生成した場合と全 40 層のキャッシュ状態が完全一致**する。

---

## CLI での利用例

```sh
# MTP（mtp.* 非搭載モデルでは自動で N-gram フォールバック）による投機的デコード
swift run amatsubame run Tests/AmatsubameModelTests/Fixtures/tiny-qwen4 \
  --tokens "1,5,12,34" --max-tokens 8 --speculative --draft-tokens 3
```
