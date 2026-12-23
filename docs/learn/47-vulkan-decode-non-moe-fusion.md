# 47. Vulkan Decode 最適化 第 3 弾：非 MoE カーネル融合（4 ワープ並列 HC Up＋`scaledSilu`・残差注入＋RMSNorm・2 列 `vec1`・Subgroup RMSNorm）

本ドキュメントでは、PR #73 で実装した **Decode（`seqLen == 1`）向け非 MoE カーネルの徹底融合と高占有率化** の数式・GPU マイクロアーキテクチャ上の設計意図・2× RTX 5060 Ti 実測結果を解説します。

---

## 1. PR #72 後の非 MoE ボトルネック構造（2× RTX 5060 Ti）

PR #72 で MoE 直接 `Q8_1` 出力・5 ウェーブ並列化・GPU 1 非同期先行記録を完了した後、プロファイル（`AMATSUBAME_GPU_TIMING=1`）で GPU 0 合計 `5.70 ms`・GPU 1 合計 `8.78 ms` の最大の残り塊は **非 MoE の Hyper-Connection と小幅 `Q8_0` 射影群** でした。

1. **`hc_up_sigmoid_mul_mean_q8_0[8192×256]`（81 回/tok）**: GPU 0 `1.04 ms` + GPU 1 `1.40 ms` = **`2.44 ms/tok`**。重み総量は GPU 0 あたり `89.1 MB`（448 GB/s 理論下限 `0.20 ms`）にもかかわらず実効帯域効率が **19%** に留まっていました。原因は、1 ワープが 4 ストリーム（$s = 0, 1, 2, 3$）を直列ループ処理して 4 回のメモリ待機＋`subgroupAdd` ストールを起こしていたことと、512 WG が RTX 5060 Ti（36 SM × 12 WG/SM = 432 WG/wave）の 80 WG 端数ウェーブを踏んでいたことです。さらに直前に `scaledSilu`（`elementwise_unary`）が 81 回/tok 走っていました。
2. **`hc_stream_inject`（80 回/tok）＋直後の `rmsnorm`（79 回/tok）**: `Qwen4DecoderLayer` では Attention 後の `attnHC.combine` の直後に `mlpHC.mix` の `rmsNorm` が、MoE 後の `mlpHC.combine` の直後に次層 `attnHC.mix`（または `finalMixer.mix`）の `rmsNorm` が連続しており、全 80 箇所のうち **79 箇所** が直結しているのに 32 KB の残差テンソルを VRAM 往復＋フルバリアしていました。
3. **`linear_q8_0_vec1_vec4[260×8192]`（80 回/tok）＋`[512×2048]`（100 回/tok）**: GPU 0 `0.90 ms` + GPU 1 `1.16 ms` = **`2.06 ms/tok`**。1 列/WG（128 スレッド = 4 ワープ）のため、`[260×8192]` では 260 WG × 4 = 1,040 ワープ（SM 占有率 60%）に留まり、`normed`（32 KB）を全 260 WG が重複読込していました。
4. **残り `rmsnorm`（64 回/tok）**: `local_size_x = 64` で 6 回の共有メモリ `barrier()` 木構造リダクションと入力 2 回読込を行っていました。

---

## 2. 4 ストリーム並列＋2 列先発行 `hc_up_sigmoid_mul_mean_q8_0_4warp` & `scaledSilu` 融合

### 数式

$$
a_k = \mathrm{SiLU}\!\left(\frac{x_k}{S}\right), \qquad
u_{s, d} = \sum_{k=0}^{255} a_k \, W^{(s)}_{d, k}, \qquad
y_d = \frac{1}{4} \sum_{s=0}^{3} \sigma(u_{s, d}) \cdot n_{s, d}
$$

### 設計意図

- **81 回の `scaledSilu` を完全撤廃**: PushConstant に `downScale = 1 / hcCount` を渡し、レジスタへ `vec4` 128-bit ロードした入力 `x0, x1` 上で直接 `SiLU(x * downScale)` を計算します。これにより 81 個の中間 `downAct` バッファ、81 回の `elementwise_unary` ディスパッチ（GPU 0 側 `60 → 20` 回へ削減）、81 回のフルパイプラインバリアを完全に撤廃しました。
- **4 ワープ並列（1 ワープ = 1 ストリーム）× 隣接 2 列先発行**:
  - `hcCount == 4 && inFeatures == 256` 専用の `hc_up_sigmoid_mul_mean_q8_0_4warp.spv`（`#define STREAM_PARALLEL`）は `local_size = (32, 4, 1)`、`groupCountX = ceil(hiddenSize / 2) = 1024` WG（4,096 ワープ = 2.37 フルウェーブ）で起動します。
  - 各ワープ $s \in \{0, 1, 2, 3\}$ がストリーム $s$ の隣接 2 列 $(d_0, d_1)$ の重みロード（連続 544 B）を **先に発行してから** `applyDownAct`（SFU `exp`）を実行することで、SFU 演算を GDDR7 レイテンシの裏へ隠蔽し、かつ SFU 命令数も半減させます。
  - 末尾で 1 回だけ `barrier()` して `(((s0 + s1) + s2) + s3) * 0.25` を書き出します。
- **実測効果**: `hc_up_sigmoid_mul_mean_q8_0` が GPU 0 で **`1.04 → 0.73 ms`（-29.8%）**、GPU 1 で **`1.40 → 0.95 ms`（-32.1%）** へ短縮されました。

---

## 3. 残差注入＋次段グループ RMSNorm 融合（`hc_stream_inject_rmsnorm.comp`）

### 数式

各トークン $t$・各ストリーム $s \in \{0, \dots, S-1\}$ に対して 1 ワークグループ（256 スレッド = 8 ワープ）で次を 1 パス計算します。

$$
r'_{t, s, d} = r_{t, s, d} + b_{t, d} \cdot \mathrm{scale}(w_{t, s}), \qquad
n_{t, s, d} = \frac{r'_{t, s, d}}{\sqrt{\frac{1}{H}\sum_{j=0}^{H-1} (r'_{t, s, j})^2 + \varepsilon}} \cdot (\text{offset} + \gamma_{s, d})
$$

### 設計意図

- `hiddenSize <= 2048` の通常ケースでは計算した残差 $r'_{t, s, d}$ をスレッドあたり最大 8 要素のレジスタ配列 `cached[8]` へ保持したまま `outResidual` へ書き出し、1 回の `barrier()`（`gl_SubgroupSize == 32` 時の 8 ワープ `subgroupAdd` リダクション）で `invRms` を求めた後、**VRAM から再読込せずレジスタ上の `cached[idx]` から直接 `outNormed` を計算** します。
- `Qwen4Model.swift` で以下 **79 / 80 箇所** を `HyperConnection.combineAndNorm` へ統合し、`HyperConnection.mix(precomputedNormed:)` へ引き渡しました（PLE 層直前と GPU ステージ境界のみ非融合フォールバック）。
  - 全 40 層の `attnHC.combine → mlpHC.mix`（40 箇所）
  - 同一 GPU・非 PLE の層間 `mlpHC.combine → nextLayer.attnHC.mix`（38 箇所）
  - 最終層 `mlpHC.combine → finalMixer.mix`（1 箇所）
- 1 トークンあたり **79 回の `rmsnorm` ディスパッチ・79 回のフルバリア・2.53 MB の VRAM 再読込** を撤廃し、Decode だけでなく Prefill `seq=64`（`382.6 → 424.8 tok/s`、+11.0%）も同時に高速化しました。

---

## 4. 2 列/WG・8 ワープ `linear_q8_0_vec1_2col_vec4` と Subgroup `rmsnorm`

- **`linear_q8_0_vec1_2col_vec4.comp`**: `outFeatures = 128..512`（`hc_down_inject[260×8192]` や `shared_gate/up[512×2048]`）に対し、1 WG（256 スレッド = 8 ワープ）で隣接 2 出力列を処理し、`vec4` 128-bit ロードした入力 `x` を 2 列で再利用します。
  - `[260×8192]` は GPU 0 で **`0.55 → 0.43–0.45 ms`（-20%）**、GPU 1 で **`0.75 → 0.54 ms`（-28%）** へ短縮されました。
  - なお `[260×8192]` 向けに 512 スレッド（16 ワープ）版も A/B 実測しましたが、レジスタ圧と 16 ワープ集約コスト増により GPU 0+1 合計で `+0.71 ms` 悪化したため不採用とし、256 スレッド版を統一採用しました。
- **`rmsnorm.comp` の Subgroup 高速化**: 残る 64 回/tok の `rmsnorm` も 256 スレッド・レジスタキャッシュ・1 バリア `subgroupAdd`（Lavapipe 向け共有メモリフォールバック維持）へ更新し、GPU 0 の `rmsnorm` 総時間を `0.30 ms → < 0.08 ms` へ短縮しました。

---

## 5. 2× RTX 5060 Ti 実機 A/B 実測結果

同一マシン状態（GPU 0: `2872 MHz`、GPU 1: WDDM 省電力クロック `1522 MHz`）で Release ビルド・診断環境変数 OFF でのクリーン計測を行いました。

| 指標（`Qwen4-35B-A3B` UD-Q4_K_M / `64/64`） | PR #70 対照 | PR #71 | PR #72 | **PR #73（本 PR）** | 改善（対 PR #72 / 対 PR #70） |
| --- | ---: | ---: | ---: | ---: | --- |
| 通常 Decode `f32` KV（ピーク） | 50.96 tok/s (`19.62 ms/tok`) | 57.70 tok/s (`17.33 ms/tok`) | 60.04 tok/s (`16.66 ms/tok`) | **66.80 tok/s (`14.97 ms/tok`)** | **`-1.69 ms/tok` (+11.3%) / `-4.65 ms/tok` (+31.1%)** |
| 通常 Decode `f32` KV（2 回平均） | — | 57.05 tok/s (`17.53 ms/tok`) | 59.72 tok/s (`16.74 ms/tok`) | **64.27 tok/s (`15.56 ms/tok`)** | **`+4.55 tok/s` (+7.6%)** |
| Prefill `seq=64`（`f32`） | 368.23 tok/s | 385.33 tok/s | 382.58 tok/s | **424.81 tok/s (`150.7 ms`)** | **+11.0%** |
| GPU 0 合計 GPU 時間（`2872 MHz`） | 6.65 ms | 5.78–5.90 ms | 5.67–5.70 ms | **5.20–5.22 ms** | **`-0.48 ms` (-8.4%) / `-1.45 ms` (-21.8%)** |
| GPU 1 合計 GPU 時間（`1522 MHz`） | — | 9.23 ms | 8.78 ms | **7.98–8.01 ms** | **`-0.79 ms` (-9.0%)** |
| `hc_up`（GPU 0 / GPU 1） | 1.29 / — ms | 0.98–1.10 / 1.45 ms | 1.04 / 1.40 ms | **0.73 / 0.95 ms** | **-29.8% / -32.1%** |
| `[260×8192]`（GPU 0 / GPU 1） | — | 0.67 / 0.81 ms | 0.55 / 0.75 ms | **0.43–0.45 / 0.54 ms** | **-20% / -28%** |
| 削減ディスパッチ / バリア（/tok） | — | -81 | -40 / -160 | **-160 ディスパッチ / -160 バリア** | `scaledSilu` -81・`rmsnorm` -79 |
