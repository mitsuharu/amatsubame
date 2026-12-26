# 77. 単 GPU ハイブリッドオフロードの間接スラブ MoE バッチ化と K-Quant `rows=1..3` `dp4a` 解放（Phase 15-4）

本稿では、Phase 15-4（PR #141）で実装した **① 非間接（Dense）K-Quant の `rows = 1..3` `dp4a` カーネル解放** と、**② 単 GPU ハイブリッドオフロード層における 256 MiB アリーナ単位の間接スラブ MoE バッチ実行（Decode 融合 `dp4a` ＆ Prefill Tensor Core `CoopMat`）** の数理・メモリ配置・オーバーラップ設計を解説します。

---

## 1. 背景：`AMATSUBAME_GPU_TIMING=1` 監査で見つかった 2 つの大きな非効率

Phase 14 完了後に 2× および 1× RTX 5060 Ti で全カーネルの GPU タイムスタンプ監査を行った結果、次の 2 点が浮かび上がりました。

### 1.1 非間接 K-Quant `rows = 1..3` のスカラーフォールバック

`VulkanIndirectMoE.swift` の `dp4aLinearKernelName(for:rows:isIndirect:)` には、かつて `Q8_0` の `rows = 1..7` で `quantize_q8_1` 起動コストを避けて専用 `linear_q8_0_vec4` / `subgroupShuffle` へ流すために導入された `if !isIndirect && rows < 4 { return nil }` というガードがありました。

しかし、このガードは `Q8_0` だけでなく **K-Quant（`Q4_K` / `Q5_K` / `Q6_K` / `IQ4_XS`）にも一律にかかっていた** ため、以下の箇所が 8-bit 整数ドット積（`dp4a`）を使えず、FP32 展開スカラー GEMV（`linear_q5_k.comp` 等）へ落ちていました。

1. **2× / 1× GPU 共通**: MTP 投機的デコードのドラフト生成（`seqLen = 1`）における `Q5_K` 密射影や、標準 `Q4_K_M` 量子化モデル（非 `UD` 版）で K-Quant 化されている Attention / GDN / `lm_head` 射影。
2. **単 GPU ハイブリッドオフロード**: VRAM スラブにヒットした個別 Expert が `rows = 1..3` で呼び出されたときの Gate / Up / Down 3 射影すべて。

`Q8_0` には専用の `vec4` / `2col` カーネルが存在しますが、K-Quant の非 `dp4a` カーネルは 1 要素ずつ FP32 で積和するため、`quantize_q8_1` 1 回（数 $\mu\text{s}$）を挟んででも `linear_<fmt>_dp4a` を使った方が `outFeatures >= 512` では圧倒的に高速です。

### 1.2 単 GPU オフロード層（`18..<40` / `8..<40` 層）の 1-Expert 逐次ディスパッチ

単 GPU（16 GB / 12 GB）で 32.76 GiB の `Qwen4-35B-A3B`（256 Experts, Top-8 + Shared 1）を動かす際、前方 $R$ 層（16 GB で 18 層、12 GB で 8 層）は全 Expert 常駐ですが、後方 $40 - R$ 層は `OffloadManager` の VRAM スラブキャッシュ（約 1,776〜1,854 スラブ）と CPU AVX2 のハイブリッドで実行されます。

従来のオフロード層は、VRAM スラブにヒットした Expert $e_1, e_2, \dots, e_H$ に対して **1 Expert ずつループ** を回していました。

- **Decode (`seqLen == 1`)**:
  - Shared Expert が未融合（`gate` / `up` / `silu` / `mul` / `down` の 5 ディスパッチ）のまま実行され、かつ `moeRouterTopKAndHidden` より先に記録されていたため、CPU AVX2 との並列重複区間が短かった。
  - スラブヒットした各 Expert ごとに `quantize_q8_1` + `gate` + `up` + `silu` + `mul` + `quantize_q8_1` + `down` + `scale` + `add` が個別発行され、1 層あたり数十ディスパッチと一時バッファ確保が発生していた。
- **Prefill (`seqLen >= 16`)**:
  - Phase 11-2（PR #114）で「スラブミスした高集中コールド Expert」には CoopMat ストリーミング（`forwardStreamedMoEMiniBatch`）が入った一方、**すでに VRAM スラブ上に載っているホット Expert 群（`hit_rate = 46〜74%`）** は 1 Expert ずつ `gatherRows` → `quantize_q8_1` → `dp4a`（非 CoopMat!）→ `scatterAdd` を繰り返していた。
  - 例えば `pp256` で 1 層あたり 120 個のスラブヒット Expert があると、22 層で **約 2,640 回の個別 Expert ループ（約 18,000 カーネル発火）** が発生し、Tensor Core（`CoopMat`）が一切使われていませんでした。

---

## 2. 解決策：新規シェーダー追加ゼロのアリーナ単位・間接スラブ MoE バッチ化

### 2.1 `OffloadManager` の 256 MiB アリーナ構造の活用

`OffloadManager` は個別 `VkBuffer` の断片化を防ぐため、初期化時に 256 MiB 単位の `arenaBuffers` を確保し、各スラブを固定ストライド `alignedSlabStride`（256 B アライン）で切り出しています。

あるアリーナの先頭バッファ `arenaBuffer` 内のローカルスラブ番号を $s \in [0, S_{\text{arena}})$ とすると、そのスラブのオフセットは厳密に次式で表せます。

$$
\text{offset}(s) = s \cdot \text{alignedSlabStride}
$$

ここで、同一層・同一プロジェクション（`gate` / `up` / `down`）に属するスラブヒット集合 $\{s_1, s_2, \dots, s_m\}$ を `arenaBuffer` ごとにグループ化し、最小インデックス $s_{\min} = \min_j s_j$、最大インデックス $s_{\max} = \max_j s_j$ をとると、部分範囲 $[s_{\min}, s_{\max}]$ は **ベースオフセット $s_{\min} \cdot \text{alignedSlabStride}$、エキスパート間ストライド `alignedSlabStride`、仮想エキスパート数 $(s_{\max} - s_{\min} + 1)$ の標準 `ExpertMatrix` と完全に同型** になります！

$$
\text{offset}(s_j) = \underbrace{s_{\min} \cdot \text{alignedSlabStride}}_{\text{baseOffset}} + \underbrace{(s_j - s_{\min})}_{\text{virtualExpertIdx}} \cdot \underbrace{\text{alignedSlabStride}}_{\text{expertStride}}
$$

256 MiB アリーナ 1 本あたりのスラブ数は最大でも数百〜千個程度（$s_{\max} - s_{\min} + 1 \le 4096$）であり、間の無関係なスラブ（他層の重み等）は間接インデックス配列 `expertIndices` から参照されないため一切読み込まれません。これにより、**GLSL シェーダーを 1 行も増やすことなく**、全常駐層向けに磨き上げた最高速の間接 MoE カーネル群をそのままオフロード層のスラブヒットへ適用できました。

### 2.2 Decode（`seqLen == 1`）：`forwardOffloadedMoEDecode` と Router 先行重複

1. **Router 先行と `kickPendingWork()` 重複最大化**:
   - オフロード層に入った直後に `moeRouterTopKAndHidden` を実行して `topKIndices` / `topKWeights` と入力ベクトルを取り出し、スラブキャッシュの `resolve` を行った直後に **Shared Expert（融合 `linear_q8_0_gate_up_silu_vec4` + `down`）と全スラブヒット Routed Experts を単一コマンドバッチに記録して `kickPendingWork()` で GPU へ非同期サブミット** します。
   - GPU が Shared Expert ＋ ホット Routed Experts を実行している裏で、CPU スレッドプールがコールドミス Experts のみを AVX2 `Q8_K` GEMV で並列計算するため、GPU と CPU の待ち時間が極小化されます。
2. **単一 `Q8_1` 共有 ＋ 融合 Gate/Up/SiLU ＋ 融合 Down/Reduce**:
   - 入力ベクトル `[1, hiddenSize]` の `quantize_q8_1` は **層あたりたった 1 回** に削減。
   - スラブヒットが単一アリーナに収まる場合（大半のケース）：`linear_<fmt>_moe_gate_up_q81_dp4a`（Gate+Up+SiLU 融合・直接 `Q8_1` 出力）→ `linear_<fmt>_moe_down_reduce_dp4a`（Down 射影＋ルーティング重み乗算＋Shared Expert 出力への in-place 加算）の **わずか 2 カーネル** で全ヒット Expert が完了します。
   - 複数アリーナに跨る場合も、アリーナごとの `moe_gate_up_q81_dp4a` + `dp4a_id` の出力を連続スロットへ並べ、最後の `moe_reduce_weighted_id` 1 回で Shared 出力へ集約します。

### 2.3 Prefill（`seqLen >= 16`）：`dispatchResidentArenaPrefillBatches`（Tensor Core `CoopMat`）

`seqLen >= 16` の Prefill では、アリーナごとに仮想ローカル ID $0 \dots (U - 1)$ を割り当てた `(seqLen, U)` ルーティング重みテーブルを構築し、`forwardStreamedMoEMiniBatch` を呼び出します。

- `moe_group_tiles_16` / `moe_group_tiles_32` が実際に選択されたトークン行だけを 16 / 32 行タイルに自動パッキングし、**Tensor Core（`VK_KHR_cooperative_matrix` 16×64×32 / 32×64×32）の融合 `gate_up` → `down` → `moe_reduce_weighted_id`** で一括計算します。
- 従来の `gatherRows`・個別 `quantize_q8_1`・非 CoopMat `dp4a`・`scatterAdd` が **すべてゼロ** になり、かつコールドミス Expert に対する Phase 11-2 のピンポン動的 GPU ストリーミングおよび CPU AVX2 バッチ GEMM ともそのまま共存します（`evictions == 0`・追加 VRAM 0 B）。

---

## 3. 実測パフォーマンス（クリーン Release・`Qwen4-35B-A3B-UD-Q4_K_M`）

診断用環境変数をすべて解除したクリーン Release ビルドでの A/B 実測結果です（同一条件の複数回実行で `generated_tokens` が 100% ビット一致することを確認）。

### 3.1 1× RTX 5060 Ti 16 GB（`--gpus 0`、`0..<18` 層常駐 + `18..<40` 層オフロード、`1,854 slabs`、`evictions = 0`）

| 指標 | Phase 11-2 / 13-1（従来） | **Phase 15-4（PR #141）** | **改善率** | vs `llama.cpp b13559` Vulkan |
| --- | ---: | ---: | ---: | ---: |
| **Prefill `pp64` (`f16` / `q8`)** | `292.4` / `283.4 tok/s` | **`501.0–516.6` / `506.7 tok/s`** (`123.9 ms`) | **+76.7% / +78.8%** | **9.08× 高速!!** (`56.88`) |
| **Prefill `pp256` (`f16` / `q8`)** | `541.6–555.1 tok/s` | **`903.8` / `895.7 tok/s`** (`283.3 ms`) | **+62.8–66.9%** | **5.39× 高速!!** (`167.70`) |
| **Prefill `pp2048` (`f16` / `q8`)** | `587.8` / `560.5 tok/s` | **`976.3` / `935.6 tok/s`** (`2,097.8 ms`) | **+66.1% / +66.9%** | **2.86× 高速!!** (`341.76`) |
| **Decode `tg64 @ d=64` (`f16`)** | `52.41 tok/s` (`19.08 ms`) | **`56.18–57.02 tok/s`** (`17.54 ms/tok`) | **+8.8%** | **121.2%（超過!!）** (`47.06`) |
| **Decode `tg64 @ d=64` (`q8`)** | `45.02 tok/s` (`22.21 ms`) | **`55.05–57.32 tok/s`** (`17.45 ms/tok`) | **+27.3%** | **121.8%（超過!!）** |
| **長文 Decode `tg16 @ d=2048` (`f16` / `q8`)** | `44.93–46.48 tok/s` | **`50.40` / `50.36 tok/s`** (`19.84 ms/tok`) | **+8.4%** | **140.8%（超過!!）** (`35.79`) |
| **Decode MTP `draft=3` (`pp64 / tg64`)** | `81.46–81.73 tok/s` | **`82.81 tok/s`** (`12.08 ms/tok`, `92.0%`) | **+1.7%** | 2× GPU 通常 `tg64` 同等 |

### 3.2 12 GB VRAM 相当シミュレート（`--gpus 0 --vram-budget 11500`、`0..<8` 層常駐 + `8..<40` 層オフロード、`1,776 slabs`、`evictions = 0`）

| 指標（`f16` KV） | Phase 11-2（従来） | **Phase 15-4（PR #141）** | **改善率** |
| --- | ---: | ---: | ---: |
| **Prefill `pp64`** | `233.6 tok/s` | **`351.4 tok/s`** (`182.1 ms`) | **+50.4%** |
| **Prefill `pp256`** | `395.2–407.7 tok/s` | **`558.4 tok/s`** (`458.5 ms`) | **+37.0–41.3%** |
| **Prefill `pp2048`** | `470.0–471.5 tok/s` (`4,344 ms`) | **`668.4 tok/s`** (`3,064.1 ms`) | **+41.8%（`-1.28 s` 短縮）** |
| **Decode `tg64 @ d=64`** | `40.15 tok/s` | **`42.70 tok/s`** (`23.42 ms/tok`) | **+6.4%** |
| **長文 Decode `tg16 @ d=2048`** | `38.70 tok/s` | **`40.13 tok/s`** (`24.92 ms/tok`) | **+3.7%** |

---

## 4. まとめと教訓

1. **データレイアウトの同型性を見抜くとシェーダーを増やさずに済む**: `OffloadManager` の 256 MiB アリーナ内スラブ配置が固定ストライドの `ExpertMatrix` と数学的に同型であることに着目したことで、SPIR-V バイナリ肥大化ゼロ・追加 VRAM ゼロで常駐層と同じ Tensor Core CoopMat / 融合 `dp4a` パイプラインに合流できました。
2. **ガード条件は量子化形式の特性ごとに分離する**: `Q8_0` 向けに妥当だった `rows < 4` の `dp4a` 回避条件が K-Quant まで巻き込んでいたのを分離しただけで、MTP ドラフト・標準 `Q4_K_M`・部分オフロードのすべてが同時に底上げされました。
