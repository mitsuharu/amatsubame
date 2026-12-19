# 05. Golden Parity テスト（PyTorch リファレンスとの層別数値一致）

PR #6 では、Swift 実装の数値的正確さを継続的に検証するための **Tier 2（Golden Parity）テスト基盤** を整備しました。

---

## 1. なぜ最終ロジットだけでなく「層別の中間テンソル」を比較するのか

LLM は 40 層もの非線形変換を重ねるため、どこかの 1 演算に小さなバグ（例: `RMSNorm` の `1.0 + weight` 忘れ、RoPE の回転方向逆転、GatedDeltaNet の `sigmoid` と `silu` の取り違え）があるだけで、最終ロジットは完全に別物になります。

最終ロジットだけを比較しても「どの層・どの数式がずれたか」が分かりません。そこで `Tools/reference/generate_tiny_golden.py` は次の単位で Golden テンソル（`golden.safetensors`）を記録します。

- `embed_tokens_out` / `hc_initial`
- `layer.0.attn_hc.{normed, mixed_input, injection_weights}`（Hyper-Connections）
- `layer.0.linear_attn_out`（GatedDeltaNet）
- `layer.1.ple_embed` / `layer.1.ple_out`（Engram / PLE）
- `layer.3.self_attn_out`（Qwen Sparse Attention）
- `layer.L.mlp_out` / `layer.L.out`（MoE + 残差注入）
- `final_hidden` / `logits` / `next_token_id`

PR #7〜#12 で各層を 1 つずつ Swift に実装するとき、該当する Golden テンソルと一致することを確認しながら進められます。

---

## 2. 浮動小数点誤差の評価指標（`maxAbsError` と `cosineSimilarity`）

同じ数式でも、PyTorch（BLAS / SIMD）と Swift（スカラー累積 / GPU シェーダー）では加算順序の違いにより $10^{-6}$〜$10^{-5}$ 程度の丸め誤差（FP32）が生じます。

`GoldenParity` ヘルパーでは次の 2 指標を組み合わせて検証します。

1. **最大絶対誤差（Max Absolute Error）**:
   $$E_{\max} = \max_i |a_i - b_i|$$
   1 要素だけのインデックスずれや符号ミスを確実にあぶり出せます。
2. **コサイン類似度（Cosine Similarity）**:
   $$\cos(a, b) = \frac{\sum_i a_i b_i}{\|a\|_2 \|b\|_2}$$
   層が深くなって絶対スケールが変動しても、方向の一致度（通常 $0.99999$ 以上）を安定して評価できます。

---

## 3. なぜ小さなフィクスチャをリポジトリに同梱するのか

Tiny Qwen4（4 層・`hidden_size = 64`・8 エキスパート）の重みと Golden テンソルは合計でも **約 1.6 MB** です。

- 決定論的シード（`20261219`）で生成したフィクスチャを `Tests/AmatsubameModelTests/Fixtures/tiny-qwen4/` に配置することで、**GitHub Actions CI（Ubuntu / Windows / macOS）では PyTorch を入れずに毎 PR で Tier 2 数値一致を自動検証** できます。
- リファレンスを変更したときだけ、手元の `uv` 環境から `Tools/reference/generate_tiny_golden.py` を再実行して更新します。
