# 06. Hyper-Connections（4 ストリーム残差接続）

PR #7 では、`Qwen4-35B-A3B` のすべての層と最終出力を支える **Hyper-Connections（`Qwen4MoeTextGatedResidual`）** を実装し、PyTorch Golden との数値一致を確認しました。

---

## 1. 標準 Transformer の残差接続との違い

従来の Transformer（Llama / Qwen2 / Qwen3 等）では、隠れ状態は常に 1 本のベクトル $x \in \mathbb{R}^{d}$ です。

$$x_{\text{next}} = x + \text{Block}(\text{RMSNorm}(x))$$

これに対して `Qwen4-35B-A3B` は、残差ストリームを **$C = 4$ 本の並列ストリーム**（`hc_count = 4`）へ拡張し、層全体を通して幅 $C \cdot d = 4 \times 2048 = 8192$ のテンソル $H \in \mathbb{R}^{T \times (C \cdot d)}$ を伝播させます。

- **入口**: 埋め込みベクトル $e \in \mathbb{R}^{T \times d}$ を 4 回コピーして初期状態 $H^{(0)} = [e, e, e, e] \in \mathbb{R}^{T \times 4d}$ を作る。
- **各サブブロック（Attention / MLP）**: 4 ストリームを動的に混合して 1 本の入力 $u \in \mathbb{R}^{T \times d}$ にまとめ、ブロック出力 $y = \text{Block}(u)$ を各ストリームへ異なる重みで書き戻す。
- **出口（`hyper_connection_mixer`）**: 40 層通過後の 4 ストリームを 1 本の $h_{\text{final}} \in \mathbb{R}^{T \times d}$ に集約し、`lm_head` へ渡す。

---

## 2. 正確な数式（公式 `modeling_qwen4_moe.py` 準拠）

1. **ストリーム独立のグループ RMSNorm**:
   $$\tilde{H} = \text{GroupRMSNorm}_{g=d}(H) \odot (1 + w_{\text{norm}})$$
   4 本のストリームそれぞれを長さ $d$ 単位で独立に正規化します。
2. **低ランク動的ミキシング重み**（`hc_lowrank = 256`）:
   $$M = \sigma\!\left(W_{\text{up}} \cdot \text{SiLU}\!\left(\frac{W_{\text{down}} \tilde{H}}{C}\right)\right) \in (0, 1)^{T \times C \times d}$$
   8192 → 256 → 8192 のボトルネック構造により、パラメータ数を抑えつつトークン依存のチャネル重みを作ります。
3. **ストリーム平均による入力集約**:
   $$u = \frac{1}{C} \sum_{s=0}^{C-1} M_{:, s, :} \odot \tilde{H}_{:, s, :} \in \mathbb{R}^{T \times d}$$
4. **残差注入重みと書き戻し**（`useCombine = true`）:
   $$\alpha = 2 \, \sigma\!\left(\frac{W_{\text{inject}} \tilde{H}}{C}\right) \in (0, 2)^{T \times C}$$
   $$H_{\text{next}, :, s, :} = H_{:, s, :} + \alpha_{:, s} \cdot \text{Block}(u)$$

---

## 3. パフォーマンス上の意味

- Hyper-Connections のパラメータ数は 1 層あたり約 $8192 \times 256 \times 2 \times 2 \approx 8.4\text{M}$（全 40 層でも約 0.33B）と小さく、**VRAM 常駐** させても負担が少ない一方で、4 ストリームの表現力を保ちつつ Attention / MoE の計算幅は $d = 2048$ のままに抑えられます。
- ただし 1 層につき `attn_hyper_connection` と `mlp_hyper_connection` の 2 回実行されるため、Phase 3 の `VulkanBackend`（PR #17）では `hc_norm` → `down` → `up` → `mean` を融合カーネル化してメモリ往復を削減するのが効果的です。
