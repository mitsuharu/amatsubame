# 70. GatedDeltaNet / SparseAttention 結合射影の `seqLen >= 2` 拡大と融合 QKV+Norm+RoPE カーネル

本ドキュメントは **PR #124（Phase 13-1）** で実装した、Qwen4 の 2 種類のミキサー層（30 層の `Qwen4GatedDeltaNet` と 10 層＋MTP 1 層の `Qwen4SparseAttention`）における入力射影の統合、1 ディスパッチ融合前処理カーネル `attn_qkv_split_norm_rope.comp`、128-bit 列分割カーネル `split_columns_vec4.comp`、および Prefill vs Decode/MTP での結合閾値 A/B 設計の解説です。

---

## 1. 背景とボトルネック構造

PR #116 で `HyperConnection` の結合重み `[260 × 8192]` を全 `seqLen` へ統合した一方、ミキサー層には以下の非効率が残っていました。

1. **`Qwen4SparseAttention`（10 層＋MTP 1 層）の入力射影と前処理が 7 ディスパッチに分断**:
   - `q_proj [8192 × 2048]`・`k_proj [512 × 2048]`・`v_proj [512 × 2048]` を 3 回の独立した `linear` で実行していたため、`k_proj` / `v_proj`（各 `512` 出力列）は `seq = 1..4` で SM 占有率が低く、さらに同一入力 `hiddenStates` を 3 回グローバルメモリから読み直していました。
   - その直後に **Q/Gate 分離 → Q RMSNorm → K RMSNorm → Q Partial RoPE → K Partial RoPE** の 5 回の独立ディスパッチ・5 回のパイプラインバリア・4 個の中間テンソル確保・さらに毎層 2 回の `positions` ホスト→GPU アップロードが発生していました。
2. **`Qwen4GatedDeltaNet`（30 層）の結合重みが `seqLen == 1` 限定**:
   - `inProjQKVZFused [12288 × 2048]` と `inProjBAFused [64 × 2048]` は GGUF ロード時に既に単一バッファで共有済みだったにもかかわらず、`seqLen >= 2`（MTP 検証 `seq = 2..4` や Prefill）では 4 回の個別 `linear` にフォールバックしていました。
   - 特に `inProjB [32 × 2048]` と `inProjA [32 × 2048]`（計 `64` 出力列の FP32 行列）は、`seq >= 16` で `linear_f32_coopmat` の最低条件 `outFeatures >= 32` ギリギリの 1 タイル幅にとどまり、`seq = 2..4` でも 2 回の極小ディスパッチを生んでいました。
3. **`split_columns.comp` のスカラー 1D 転送**:
   - `splitLastDim` がスカラー `float`＋スレッド毎の整数除算（`idx / totalCols`）でコピーを行っていたため、16 バイト境界に揃う全結合射影の分離で 128-bit コアレス転送（`LDG.E.128` / `STG.E.128`）を活かせていませんでした。

---

## 2. 設計と数式

### 2.1 ゼロ追加 VRAM 結合ローダ `WeightLoader.tryLoadConcatenatedMatrices`

同一の量子化形式（例: `Q8_0`）かつ同一 `inFeatures` を持つ複数行列 $W_0 \in \mathbb{R}^{M_0 \times K}, \dots, W_{n-1} \in \mathbb{R}^{M_{n-1} \times K}$ を行方向に結合し、単一の GPU バッファへ連続配置します。

$$
W_{\text{fused}} = \begin{bmatrix} W_0 \\ W_1 \\ \vdots \\ W_{n-1} \end{bmatrix} \in \mathbb{R}^{(\sum_i M_i) \times K}
$$

- 各子行列（`qProj`, `kProj`, `vProj` 等）は `W_fused.buffer` 内の `byteOffset` を指す **ゼロコピースライス** として構築されるため、**追加 VRAM は 0 B** です。
- `Qwen4SparseAttention` の `q_proj`（`8192`）+ `k_proj`（`512`）+ `v_proj`（`512`）= `qkvFused [9216 × 2048]` は全 10 層＋MTP 1 層で自動結合され、Safetensors の小さなテストモデルでも `GDN` とともに自動的に結合経路が検証されます。

### 2.2 融合前処理カーネル `attn_qkv_split_norm_rope.comp`

結合線形射影の出力 $Y = X W_{\text{qkv}}^\top \in \mathbb{R}^{S \times (2 H_q D + 2 H_{kv} D)}$ の各トークン行 $t \in [0, S)$ は次のレイアウトを持ちます（Qwen4 の `q_proj` はヘッド毎に $Q_h$ と $\text{Gate}_h$ が交互配置）：

$$
Y[t] = \bigl[\underbrace{Q_0, G_0, \dots, Q_{H_q - 1}, G_{H_q - 1}}_{2 H_q D}, \underbrace{K_0, \dots, K_{H_{kv} - 1}}_{H_{kv} D}, \underbrace{V_0, \dots, V_{H_{kv} - 1}}_{H_{kv} D}\bigr]
$$

`attn_qkv_split_norm_rope.comp` は 2D Workgroup グリッド `(X = H_q + 2 H_{kv}, Y = S)`・`local_size_x = 256` で 1 ディスパッチ起動し、各 Workgroup が 1 ヘッドを担当します。

1. **`wg < H_q`（Q＋Gate ヘッド $h$）**:
   - $G_h$ を `gateOut[t, h, d]` へ直接書き出しつつ、$Q_h$ を `shared float sVal[256]`（`headDim <= 256` 時）へキャッシュしながら二乗和を算出。
   - `subgroupAdd`＋`sWarp[64]` の 2 バリア集約（Wave8〜64 全環境対応）で
     $$
     \text{invRms}_h = \left(\frac{1}{D}\sum_{d=0}^{D-1} Q_{t,h,d}^2 + \varepsilon\right)^{-1/2}
     $$
     を求める。
   - `sVal` から直接読み出して RMSNorm（重み $w_{\text{off}} + w_d$）と Partial NeoX RoPE（位置 $p = \text{posBase} + t$、回転次元 $D_{\text{rot}} = 64$、ペア $(d, d + D_{\text{rot}}/2)$）：
     $$
     \begin{pmatrix} \hat{q}_d \\ \hat{q}_{d + D_{\text{rot}}/2} \end{pmatrix}
     =
     \begin{pmatrix} \cos\theta_{p,d} & -\sin\theta_{p,d} \\ \sin\theta_{p,d} & \cos\theta_{p,d} \end{pmatrix}
     \begin{pmatrix} Q_{t,h,d}\,\text{invRms}_h\,(w_{\text{off}} + w_d) \\ Q_{t,h,d+D_{\text{rot}}/2}\,\text{invRms}_h\,(w_{\text{off}} + w_{d+D_{\text{rot}}/2}) \end{pmatrix},
     \quad
     \theta_{p,d} = p \cdot \exp\!\left(-\frac{2d}{D_{\text{rot}}}\ln\theta_{\text{base}}\right)
     $$
     を 1 パスで計算して `qOut` へ書き出す（$d \ge D_{\text{rot}}$ は RMSNorm のみ）。
2. **`H_q <= wg < H_q + H_{kv}`（K ヘッド $k$）**: 同様に `sVal` キャッシュ＋`subgroupAdd` RMSNorm＋Partial NeoX RoPE を 1 パスで計算し `kOut` へ書き出す。
3. **`wg >= H_q + H_{kv}`（V ヘッド $v$）**: $V_v$ を `vOut` へ直接書き出す。

これにより、**10 層＋MTP 1 層の計 11 層で `77 → 22` ディスパッチ（-55 ディスパッチ・-55 バリア）、-44 中間バッファ、毎層 2 回の `positions` ホスト転送（-22 DMA）を撤廃**しました。

### 2.3 128-bit 列分割カーネル `split_columns_vec4.comp`

`firstCols`, `secondCols` が 4 の倍数かつ入出力オフセットが 16 バイト境界のとき、`vec4[]` SSBO と 2D グリッド `(X = ceil((firstCols4 + secondCols4)/256), Y = rows)` により整数除算を完全に排除し、真の 128-bit コアレス読み書きで分割します。

### 2.4 大規模 Prefill での結合コピー対トレードオフ（`seqLen <= 16` 閾値の実測設計）

GDN の `inProjQKVZFused [12288 × 2048]` を全 `seqLen` に適用する案（Variant A）と、`seqLen <= 16`（Decode・MTP 検証）に限定し `seqLen > 16`（大規模 Prefill）ではゼロコピーの分離 CoopMat `[8192 × 2048]`＋`[4096 × 2048]` を使う案（Variant B）を実測比較しました。

- `seqLen = 256` では `[256, 12288]` の中間テンソルが **1 層あたり 12.58 MiB** となり、30 層分で **377 MiB の読み出し＋377 MiB の書き出し（`split_columns_vec4` で約 3.56 ms / 256 tok チャンク）** が発生します。一方、分離した `[8192 × 2048]`（512 WG）と `[4096 × 2048]`（256 WG）はどちらも RTX 5060 Ti（36 SM）を 100% 飽和できるため、分離の方がコピーコスト分そのまま高速になります。
- 逆に `seqLen = 1..16`（Decode / MTP 検証 `seq = 2..4`）では結合出力が 48〜768 KiB と極小（`seq = 1` はゼロコピースライス、`seq = 4` でも 30 層計 `< 0.1 ms`）なうえ、入力 `hiddenStates` の再読込削減と SM 占有率 1.5× 化が大きく効きます。
- 一方、`inProjBAFused [64 × 2048]`（出力 `64` 列・`seq=256` でも 64 KiB）と `SparseAttention qkvFused [9216 × 2048]`（`attn_qkv_split_norm_rope` が分離＋Norm＋RoPE を 1 パスで同時実行するため追加コピーなし）は **全 `seqLen` で融合が常に優位** です。

---

## 3. 実測パフォーマンス（クリーン Release・`f16` KV・Windows + RTX 5060 Ti 16 GB）

### 3.1 2× RTX 5060 Ti 16 GB — Variant A vs Variant B A/B 比較 & `v0.1.4` 対比

| 指標（`f16` KV） | `v0.1.4` (PR #116) | Variant A（GDN QKVZ 全 `seqLen` 結合） | **Variant B（PR #124 採用: `seqLen <= 16` 結合）** | `v0.1.4` 比改善 |
| --- | ---: | ---: | ---: | ---: |
| **Prefill `pp64`** | `512.0–523.4 tok/s` | `526.31 tok/s` (`121.60 ms`) | **`524.57 tok/s`** (`122.01 ms`) | +0.2〜2.5% |
| **Prefill `pp256`** | `1,226.4–1,232.3 tok/s` | `1,225.83 tok/s` (`208.84 ms`) | **`1,247.24–1,247.90 tok/s`** (`205.14 ms`) | **+1.3〜1.8% (-3.7 ms vs A)** |
| **Prefill `pp2048`** | `1,908.7–1,935.6 tok/s` | `1,906.82 tok/s` (`1,074.04 ms`) | **`1,948.40–1,951.75 tok/s`** (`1,049.31 ms`) | **+0.8〜2.3% (-24.7 ms vs A)** |
| **Prefill `pp4096`** | `1,982.9–1,990.2 tok/s` | `2,012.77 tok/s` (`2,035.01 ms`) | **`2,046.11–2,057.42 tok/s`** (`1,990.84 ms`) | **+3.4%（2 秒切り・`llama.cpp` Vulkan `2,070.5` の 99.4%!!）** |
| **Decode `tg64`** | `81.88–83.84 tok/s` | `81.54 tok/s` (`12.26 ms/tok`) | **`82.06 tok/s`** (`12.19 ms/tok`) | 同等・出力 100% ビット一致 |
| **MTP `draft=3` (`pp64`)** | `120.77–130.94 tok/s` | `126.91 tok/s` (`496.41 ms`) | **`127.34–129.16 tok/s`** (`487.75–494.75 ms`, `7.74 ms/tok`) | **GPU `seq=4` verify `-6.1%` (`26.73 → 25.10 ms`)・100% ビット一致** |

### 3.2 1× RTX 5060 Ti 16 GB（単機ハイブリッドオフロード）

- **`pp256`**: `541.6 → 555.09 tok/s`（**+2.5%**、`llama.cpp` Vulkan `167.70` 比 **3.31×**）
- **`pp2048`**: `587.8 → 588.73 tok/s`（`llama.cpp` Vulkan `341.76` 比 **1.72×**）
- **`MTP draft=3`**: `81.46 → 81.73 tok/s`（`770.82 ms`、100% ビット一致）

---

## 4. テスト・検証

- `Tests/AmatsubameVulkanTests/VulkanQwen4ParityTests.swift` へ `testFusedAttnQKVSplitNormRoPEAndVec4SplitColumnsParity` を追加し、実 Qwen4 形状（`16:2` ヘッド、`headDim = 256`、`rotaryDim = 64`、`seqLen = 1, 4, 16`）での CPU 参照実装との数値一致、および `split_columns_vec4`（4 要素アライン）と `split_columns`（非アライン）の両経路を Vulkan Validation Layer 有効下で検証。
- `Shaders/compile.sh --check`（135 本の SPIR-V シェーダー検証）および `AMATSUBAME_RUN_VULKAN_TESTS=1 swift test --no-parallel`（全 186 テスト）すべて通過。
