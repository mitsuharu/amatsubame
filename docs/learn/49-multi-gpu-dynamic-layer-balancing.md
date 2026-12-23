# 49. マルチ GPU 動的層ロードバランス（実常駐バイト数・末尾オーバーヘッド均衡配置・PR #75）

PR #75 では、マルチ GPU 連続層分割（[GPUPlacement.swift](../../Sources/AmatsubameServer/GPUPlacement.swift)）を従来の「最大層サイズ近似による均等割（例: `20/20`）」から、**WeightStore メタデータに基づく層別実常駐バイト数＋末尾オーバーヘッド（`lm_head`・`finalMixer`・`MTP`）の動的均衡配置**へ刷新しました。

---

## 1. 従来方式の課題（なぜ `20/20` は不均衡だったのか）

従来の `GPUPlacement` は「全層が同一バイト数（`maxLayerBytes + 55 MB`）」と仮定して各 GPU の空き VRAM 比率へ層数を割り当てていました。しかし実際の量子化モデル（特に Unsloth Dynamic Quant `UD-Q4_K_M`）には 2 つの大きな非対称性があります。

1. **層ごとの量子化ビット幅の偏り**:
   - `Qwen4-35B-A3B` (`UD-Q4_K_M`) では前半層（`0..7`）が `IQ4_XS` Gate+Up / `Q5_K` Down（約 `525 MiB/層`）、中間層（`8..31`）が `Q4_K` / `Q5_K`（約 `542 MiB/層`）であるのに対し、後半層（`32..39`）は高精度な `Q5_K` / `Q6_K`（約 `644 MiB/層`）です。
2. **最終ステージ GPU への末尾重みの集中**:
   - `Qwen4Model` は最終層を持つ `outputBackend`（末尾ステージ GPU）に `lm_head.weight`（`Q8_0 [248320×2048]` = **`515 MiB`**・毎トークン 100% 読み出しで `~1.39 ms`）、`finalMixer`（`~4.5 MiB`）、および `MTP` 層全体（`~580 MiB`）を配置します。

この結果、同一 VRAM の 2× RTX 5060 Ti 16 GB で均等 `20/20` 分割すると、GPU 0 が `~9.89 GiB` に対して GPU 1 が `~11.82 GiB`（**`1.93 GiB` の偏り**）を背負い、Decode 演算時間も `5.20 ms` 対 `8.00 ms`（`2.80 ms` 差）と大きく偏っていました。

---

## 2. 設計と数式（`Qwen4MemoryProfile` ＋ `GPUPlacement.planWeightedStages`）

### 2.1 `Qwen4MemoryProfile.measure(config:store:)`（メタデータのみの高速集計）

モデル本体を GPU へアップロードする前に `store.tensorNames` を 1 パス走査し、VRAM 常駐重みを 3 区分で正確に集計します。

- **除外対象**:
  - `*.ple.ple_embedding.*`: Engram（PLE 埋め込みテーブル）は常にホスト RAM mmap のみで VRAM 消費ゼロ。
  - `*.gguf.*`: GGUF の結合仮想エイリアス（`attn_qkv_gate` 等）は正規の分割テンソルと同一データを指すため除外し、二重計上を防止。
- **集計区分**:
  - `headResidentBytes`: `embed_tokens.weight`（非量子化 FP32/BF16/FP16 のみ。量子化済み GGUF は CPU 常駐 `.hostQuantized` のため `0`）。
  - `layerResidentBytes[i]`: 各デコーダ層 $i \in [0, L)$ の VRAM 常駐バイト合計 $b_i$。
  - `tailResidentBytes`: `lm_head.weight` + `hyper_connection_mixer.*` + `mtp.*` の合計 $B_{\text{tail}}$。

### 2.2 任意台数・異種 GPU 対応の連続層均衡分割アルゴリズム

空き VRAM 降順（先頭が最も余裕のある主 GPU）に並べた候補デバイス群 $g_0, \dots, g_{M-1}$ に対し、以下を実行します。

1. **極小デバイスの安全除外**: 末尾 GPU $g_{M-1}$ がワークスペース予備 $R = 2\text{ GiB}$ に加えて $B_{\text{tail}} + b_{L-1}$ すら収容できない場合（内蔵 iGPU 混在 PC 等）、自動的に分割対象から除外します。
2. **各 GPU の利用可能 VRAM**: $U_k = \max(0,\, \text{free}(g_k) - R)$、層用上限 $C_0 = \max(0, U_0 - B_{\text{head}})$、$C_k = U_k$（中間）、$C_{M-1} = \max(0, U_{M-1} - B_{\text{tail}})$。
3. **全層常駐モード（$\sum_i b_i \le \sum_k C_k$）**:
   総モデルバイト数 $B_{\text{total}} = B_{\text{head}} + \sum_i b_i + B_{\text{tail}}$ を空き VRAM 比 $U_k / \sum_j U_j$ で按分した目標常駐量から、各ステージの目標層バイト数を定義します。

$$
T_k^{\text{layer}} = \max\!\left(0,\; B_{\text{total}} \cdot \frac{U_k}{\sum_{j=0}^{M-1} U_j} - E_k\right), \qquad
E_k = \mathbf{1}_{k=0} B_{\text{head}} + \mathbf{1}_{k=M-1} B_{\text{tail}}
$$

   累積和 `prefix[i]` 上で各ステージ境界 `end` を「自ステージ容量 $C_k$ を超えず、かつ残り層合計が後続ステージ容量和 $\sum_{j>k} C_j$ に収まる」範囲内で $|\text{segBytes} - T_k^{\text{layer}}|$ 最小となる位置に決定します。
4. **スピル（オフロード）モード（$\sum_i b_i > \sum_k C_k$）**:
   副 GPU 群（末尾 $M-1$ から前方 $1$ へ）を上限 $C_k$ 内で最大限常駐パック（`usesOffload = false`）し、残りの先頭層のみ主 GPU（`OffloadManager` 担当、`usesOffload = true`）へ割り当てます。

---

## 3. 実測結果（Windows / 2× RTX 5060 Ti 16 GB・Release クリーン計測）

`unsloth/Qwen4-35B-A3B-GGUF`（`UD-Q4_K_M`、診断用環境変数すべて解除、GPU 0 `2872 MHz`・GPU 1 `1522 MHz` の同一条件 A/B）：

- **自動配置結果**: `gpu_placement: GPU 0 (0..<22 層, 10.90 GiB) + GPU 1 (22..<40 層, 10.81 GiB)`
  - GPU 間 VRAM 差が **`1.93 GiB → 0.09 GiB`（92 MiB）** へ解消し、GPU 1 の空き VRAM 余裕が **`+1.01 GiB`** 増加。

| 指標 | PR #74（`20/20` 分割） | PR #75（動的 `22/18` 分割） | 変化 |
| --- | ---: | ---: | --- |
| Prefill `256/8` (`f32`) | `701.25 tok/s` peak (avg `666.95`) | **`744.43 tok/s`** peak（`343.9 ms`・2 回平均 **`722.94 tok/s`**） | **+6.2% peak / +8.4% avg**（100% ビット一致） |
| Prefill `64/64` (`f32`) | `428.40 tok/s` (`149.4 ms`) | **`446.69 tok/s`** peak（`143.3 ms`・2 回平均 `429.51`） | **+4.3% peak**（64 トークン全ビット一致） |
| Decode `64/64` (`f32`) | `62.10 tok/s` (`16.10 ms/tok`) | **`63.02 tok/s`** peak（`15.87 ms/tok`・2 回平均 **`62.62 tok/s`**） | **+1.5% peak**（GPU 1 クリーン `7.98 → 7.41 ms`） |

`AMATSUBAME_GPU_TIMING=1` でも Decode の GPU 0 / GPU 1 バランスが **`5.20 vs 8.00 ms`（差 `2.80 ms`）→ `5.67 vs 7.41 ms`（差 `1.74 ms`、合計 `13.20 → 13.08 ms`）** へ改善したことを確認しました。
