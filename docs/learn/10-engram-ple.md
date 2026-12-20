# 10. Engram / PLE（Per-Layer Embedding）とゼロ VRAM スパース参照

PR #11 では、`Qwen4-35B-A3B` の大きな特徴である **Engram / PLE（`Qwen4PLELayer`）** を Layer 1 向けに実装し、PyTorch Golden（`EOS` 境界リセットを含む）および逐次デコードとの一致を確認しました。

---

## 1. Engram / PLE のアイデア

Transformer の知識をすべて MLP 重みへ押し込むと、モデルサイズが増えるほど毎トークンの計算量（FLOPs）も増えます。

Qwen4 の Engram（PLE）は、**「頻出する 2-gram / 3-gram の語彙パターンを巨大なハッシュテーブル（約 20.5B パラメータ）に記憶し、Layer 1 で O(1) 参照だけ行う」** ことで、計算量をほぼ増やさずに知識容量を大きく引き上げています。

---

## 2. 厳密な計算フロー（公式 `modeling_qwen4_moe.py` 準拠）

1. **EOS 境界リセット付き N-gram ウィンドウ**:
   直前 2 トークン（`context_len = ngram_size - 1 = 2`）を保持し、`eos_token_id` を跨いだ場合は過去トークンを `eos_token_id` へリセットします。
2. **素数剰余マルチヘッドハッシュ（16 ヘッド）**:
   2-gram × 8 ヘッドと 3-gram × 8 ヘッドそれぞれについて、乗数 `layer_multipliers` と XOR を取ったハッシュ値を各ヘッド固有の素数テーブル長で割った余りを求めます。
   $$h_{t, n} = \bigoplus_{p=0}^{n-1} \bigl(\text{token}_{t-p} \cdot m_p\bigr), \qquad \text{row}_{t, j} = (h_{t, n} \bmod V_j) + \text{offset}_j$$
3. **ストリーム別 Signed-Sqrt ゲーティング**:
   引いたベクトル $e_t \in \mathbb{R}^{2048}$ から $K_t \in \mathbb{R}^{4 \times 2048}$ と $V_t \in \mathbb{R}^{2048}$ を作り、現在の 4 ストリーム隠れ状態 $Q_t$ との内積でゲートを計算します。
   $$g_{t, s} = \frac{\langle \tilde{K}_{t, s}, \tilde{Q}_{t, s} \rangle}{\sqrt{d}}, \qquad \tilde{g}_{t, s} = \text{sign}(g_{t, s})\sqrt{\max(|g_{t, s}|, 10^{-6})}$$
   $$u_{t, s} = \sigma(\tilde{g}_{t, s}) \cdot V_t$$
4. **Dilated Causal Conv1D（`dilation = 3`）と残差加算**:
   `norm_conv(u)` に膨張率 3・カーネル幅 4 の因果 Conv1D と SiLU を掛けて $u$ へ足し、Layer 1 の隠れ状態へ加算します。

---

## 3. パフォーマンス・メモリ上の最大の利点（ゼロ VRAM 設計）

- 実モデルの Engram テーブルは **128 シャード、BF16 で約 40.96 GB、Q4（`IQ4_NL`）でも約 11.52 GB** あります。
- しかし 1 トークンあたり実際に参照するのは **わずか 16 行（合計 4〜8 KB）だけ** です。
- `Qwen4PLELayer` はテーブル本体を `ComputeBackend`（VRAM）へ一切ロードせず、**`WeightStore`（System RAM / SSD `mmap`）から直接 O(1) で 16 行だけ gather** します。これにより RTX 4070 の 12 GB VRAM を 1 バイトも圧迫せずに 20.5B パラメータの恩恵を受けられます。
