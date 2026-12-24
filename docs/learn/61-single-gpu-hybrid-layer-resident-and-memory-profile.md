# 61. 単 GPU 層単位ハイブリッド配置と `Qwen4MemoryProfile` 動的配分

Phase 10-1 では、単一 GPU（8〜16 GB VRAM）で `Qwen4-35B-A3B`（32.76 GiB GGUF・GPU 対象重み約 21.71 GiB）を動かす際に、**「前方 $N$ 層の全エキスパート GPU 常駐」と「後方 $L - N$ 層の VRAM スラブ LRU＋CPU ハイブリッドオフロード」を自動で組み合わせる層単位ハイブリッド配置**と、**`Qwen4MemoryProfile` による実バイト数・KV 精度連動の動的 VRAM 配分**を導入しました。

---

## 1. これまでの課題（なぜ単 GPU で Phase 7/9 の最適化が発動しなかったのか）

従来の単 GPU オフロードには 2 つの構造的な無駄がありました。

1. **全 40 層がスラブ LRU 経路（`offloadedSource != nil`）を通っていた**
   - 空き VRAM に約 11 GiB もの余裕（5,356 スラブ相当）があっても、全 40 層が `offloadContext != nil` で初期化されるため、Phase 7〜9 で実装した以下の高速経路が **1 層も発動していません** でした。
     - GPU 完結 `mul_mat_id`（`indirect != nil`）
     - Decode MoE 4 ウェーブ完全融合（`linear_q8_0_gate_up_silu_vec4` + `linear_<fmt>_moe_down_reduce_dp4a`、PR #99）
     - Prefill `VK_KHR_cooperative_matrix` 32×64×32 グループ化 MoE（PR #74）
     - 層境界の非同期コマンド結合（全 40 層で毎層ルーター同期が入り `42 waits/tok`）
2. **固定 4.5 GB 予約による粗いスラブ数見積り**
   - `AmatsubameCLI` がモデル形状や KV 精度（`f16` vs `f32`）を見ずに一律 `4.5 GB` を差し引いていたため、実際の非 Expert 重みサイズや `f16` KV による VRAM 節約分を常駐層・スラブへ還元できていませんでした。

---

## 2. 数式モデルと `Qwen4MemoryProfile` 動的配分

### 2.1 必須常駐バイト数と Expert 予算

各層 $i \in \{0, \dots, L-1\}$ の総重み $W_i$ を **非 Expert（Attention / GDN / HC / Router / Shared Expert）** $W_i^{\text{non}}$ と **Routed MoE Expert** $W_i^{\text{exp}}$ へ分離し、末尾重み（`lm_head` + `finalMixer` + `MTP`）も同様に非 Expert $W_{\text{tail}}^{\text{non}}$ と MTP Expert $W_{\text{tail}}^{\text{exp}}$ へ分離します。

オフロード運用時でも必ず GPU へ常駐する重み総量は次式で決まります。

$$W_{\text{always}} = W_{\text{head}} + \sum_{i=0}^{L-1} W_i^{\text{non}} + W_{\text{tail}}^{\text{non}}$$

さらに KV 精度に応じたワークスペース予備 $R_{\text{ws}}$（`f16`/`q8`: $1.5\text{ GiB}$、`f32`: $2.0\text{ GiB}$、小容量 GPU は $\min(R_{\text{ws}}, V_{\text{avail}}/4)$）を控除した残りが、Routed MoE Expert 用の総予算 $B_{\text{exp}}$ です。

$$B_{\text{exp}} = \max\!\left(0,\; V_{\text{avail}} - R_{\text{ws}} - W_{\text{always}}\right)$$

### 2.2 前方 $R$ 層常駐とスラブカバレッジのトレードオフ

先頭 $R$ 層（$0 \le R < L$）の全エキスパートを GPU 常駐させると、残りのオフロード層 $L - R$ 層（＋MTP）へ確保できるスラブ数 $S(R)$ は次式になります（$s_{\text{align}}$ は 256 B アライン済み 1 スラブサイズ）。

$$S(R) = \min\!\left((L - R + m_{\text{mtp}}) E,\; \left\lfloor \frac{B_{\text{exp}} - \sum_{i=0}^{R-1} W_i^{\text{exp}}}{s_{\text{align}}} \right\rfloor \right)$$

ここで、オフロード層 1 層あたりのスラブ占有率（カバレッジ）は

$$c(R) = \frac{S(R)}{(L - R) E}$$

となります。$R$ を増やすほど **ゼロ同期・4 ウェーブ融合 MoE・CoopMat Prefill が効く層** が増える一方、$c(R)$ が MoE ルーターの Zipf ホットワーキングセット（Qwen4 実測で約 30〜31%、1 層あたり約 80/256 エキスパート）を下回ると、オフロード層のキャッシュヒット率が急落し CPU フォールバックが増えます。

### 2.3 汎用カバレッジ基準（`effectiveCoverage`）

全層オフロード時のベースラインカバレッジ $c_0 = \min(1, S(0)/(LE))$ を用い、目標カバレッジを次式で決定します。

$$c_{\text{target}} = \min\!\left(0.31,\; 0.62 \, c_0\right)$$

- **16 GB VRAM（$c_0 \approx 51.3\%$）**: 上限 $0.31$ が効き、オフロード層にホット集合分（約 80 slabs/層・ヒット率 73%）を確保したうえで、超過分をすべて前方常駐へ投入（**`0..<16` 層常駐 + `1,924 slabs`**）。
- **12 GB VRAM（$c_0 \approx 33.3\%$）**: 比例則 $0.62 \, c_0 \approx 20.6\%$ が効き、常駐層とスラブの双方を枯渇させない均衡点（**`0..<8` 層常駐 + `1,776 slabs`**）を選択。
- **8 GB VRAM（$c_0 \approx 15\%$）**: $R=0$ へ退行せず前方数層を常駐させつつホットスラブも維持。
- **24 GB+ VRAM（$B_{\text{exp}} \ge \sum W_i^{\text{exp}} + W_{\text{tail}}^{\text{exp}}$）**: 自動的に全層常駐（オフロード無効）。

---

## 3. 実装のポイント

1. **`Qwen4Model.init` の `offloadedMoELayers: Set<Int>?`**
   - 従来の「バックエンド単位で全層オフロード ON/OFF」を「層単位」へ拡張。`0..<R` は `offloadContext = nil`（`indirect` 有効・PR #99 融合 MoE・CoopMat 32×64×32 有効）、`R..<L` および MTP は `offloadContext` 経由で実行します。
2. **`kickAfterLayer` の連続常駐ラン限定**
   - 早期コマンド投入（`kickPendingWork`）は連続する GPU 常駐層ラン（長さ $\ge 6$）に対してのみ行い、前方常駐ブロック実行中に CPU の残り層記録を並列化します。
3. **CLI 検証オプション（`--vram-budget` / `--resident-layers`）**
   - `--vram-budget <MiB>`（または `AMATSUBAME_VRAM_BUDGET_MIB`）で 16 GB GPU 上から 12 GB / 8 GB 環境の配置を正確に再現・検証でき、`--resident-layers <N>` で手動チューニングや A/B 比較も可能です。

---

## 4. 実測結果（1× RTX 5060 Ti 16 GB・`Qwen4-35B-A3B-UD-Q4_K_M`・`f16` KV）

### 16 GB 単機での常駐層数スイープ

| `R`（前方常駐層） | Slabs | カバレッジ | `load` | `pp64` | `tg64 @ d=64` | `pp256` | `tg8 @ d=256` | `tg64` Hit 率 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0`（旧全層オフロード） | `5,248` | 51.3% | `1.37 s` | `220.2` | `28.29 tok/s` | `374.3` | `23.77 tok/s` | `83.8%` |
| `10` | `3,193` | 41.6% | `2.70 s` | `253.9` | `34.33 tok/s` | **`432.3`** | `41.32 tok/s` | `84.9%` |
| `14` | `2,347` | 35.3% | `3.24 s` | **`290.3`** | `46.73 tok/s` | `314.8` | `42.19 tok/s` | `77.6%` |
| **`16`（自動選択）** | **`1,924`** | **31.3%** | **`3.54 s`** | **`279.7`** | **`51.11 tok/s`** | **`311.1`** | **`43.01 tok/s`** | **`72.7%`** |
| `18` | `1,502` | 26.7% | `3.87 s` | `240.3` | `42.88 tok/s` | `273.7` | `42.36 tok/s` | `48.5%` |
| `22` | `656` | 14.2% | `4.42 s` | `200.7` | `47.44 tok/s` | `263.7` | `42.91 tok/s` | `34.6%` |

- `R=16`（自動選択）では、`llama.cpp b13559` Vulkan（`tg64 = 47.06 tok/s`、`tg16@d=2048 = 35.79 tok/s`）に対し、**単機 16 GB の `tg64`（`51.11 tok/s`, 108.6%）および長文 `tg16 @ d=2048`（`42.80 tok/s`, 119.6%）の両方で上回り**ました。
- 12 GB 相当（`--vram-budget 11500`）でも自動選択 `R=8`（`1,776 slabs`）で `tg64` `36.94 → 38.22 tok/s`・`tg16 @ d=2048` `32.52 → 35.46 tok/s`（+9.0%）の改善を確認しました。
- なお、`pp2048` で増える CPU フォールバック（単トークン GEMV 実行）の高速化は次段 **Phase 10-2（CPU 側 MoE マルチトークン・バッチ GEMM タイル化）** で解消します。
