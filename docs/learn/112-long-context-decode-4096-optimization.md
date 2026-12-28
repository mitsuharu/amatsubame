# 112. 長コンテキスト Decode（`d=4096`）`llama.cpp` 完全逆転 — 並列ストリームコンパクション選択 ＆ `BF16/F16 vec4` GEMV（Phase 24-4）

## 1. 背景とボトルネック

Phase 24-3 完了時点の `2× RTX 5060 Ti 16 GB`（`Qwen4-35B-A3B UD-Q4_K_M`）で、`d=4096` の長コンテキスト Decode（`tg32 @ d=4096`, `f16` KV）を `AMATSUBAME_GPU_TIMING=1` で実測したところ、`d=64`（`11.31 ms/tok`）から `d=4096`（`12.16–12.32 ms/tok`, `81.16–82.27 tok/s`）への差 `~0.9 ms/tok` の大半が次の 3 点に集中していることが判明した。

1. **`indexer_select_groups`（GPU 1 だけで `0.24–0.29 ms (6)`・10 層計 `~0.40 ms/tok`）**:
   - 旧実装は `d=4096`（`causalCompleteGroups = 1024`, `groupBudget = 512`）に対し、単一 WG（`groupCountX = 1`）内で 4 パス 8-bit Radix ヒストグラム（256 スレッドが指数部 4〜5 バケットへ集中して SMEM アトミック競合）＋パス毎の `sPicked[1024]` アトミック書込（計 5 回のグローバル再読込）＋スレッド 0 直列タイブレーク＋16+ バリアの Bitonic Sort を実行していた。
2. **`linear_bf16_f16`（GPU 0 `0.26 ms (10)` + GPU 1 `~0.24 ms (12)` = 計 `~0.50 ms/tok`）**:
   - Lightning Indexer の `index_qk_proj`（`[512×2048]` + `[128×2048]` × 10 層、BF16/F16）および Layer 1 PLE（`key_proj` / `value_proj`）が、Vulkan 1.2 互換の **64 スレッド・2B スカラー読込・6 バリア SMEM 簡約** カーネル（`linear_bf16_f16.comp`）で実行されていた。
   - さらに長コンテキスト（`d > 2048`）のスパース経路では、同一連続テンソル `indexQKProj` の Q 行と K 行を 2 回の独立 `linear` ディスパッチへ分離していた。
3. **`indexer_score_groups_vec4` / `gqa_attention_splitk_stage2` / `gqa_attention_sparse_splitk_gqa8_stage1` の小ボトルネック**:
   - `indexer_score_groups_vec4` は各レーンが自分の `lane` 要素しか参照しないにもかかわらず `shared vec4 sQ[8][32]` へコピーして `barrier()` を発行し、1 WG = 4 グループしか処理していなかった。
   - `gqa_attention_splitk_stage2` は 32 スレッドのスカラー `float` 読込・書込（8 反復 × 32 分割 = 256 スカラーロード/スレッド）だった。
   - `gqa_attention_sparse_splitk_gqa8_stage1` は全キー読込毎に 32-bit 整数除算 `sIdx / pc.compressRatio` を発行していた。

## 2. 設計意図と最適化内容

### 2.1 `indexer_select_groups.comp` — Bitonic Sort 全廃＋並列ストリームコンパクション＋8 ワープ分離ヒストグラム＋レジスタキャッシュ

- **アルゴリズム刷新（Bitonic Sort 不要の厳密昇順出力）**:
  - 4 パス IEEE-754 Radix 探索の役割を「厳密な第 $K$ 閾値 `thresholdBits` と同点採用枠 `remainingK` の決定のみ」に限定し、パス内の `sPicked` アトミック書き出しとグローバル再読込を全廃した。
  - 続いて自然昇順 $g = 0, 1, \dots, N-1$ に対して `isGt = (bits > thresholdBits)` と `isEq = (bits == thresholdBits)` の並列プレフィックス和（2 バリア / 1024 要素）を走らせ、`keep = isGt || (isEq && eqRank <= remainingK)` を満たす要素だけを直接 `selectedGroups[]` へストリームコンパクションする。
  - これにより **Bitonic Sort（16+ バリア）・`sPicked[1024]`・スレッド 0 直列タイブレークを完全撤廃**しつつ、`LightningIndexerSelector.selectCausalTokenIndices`（`lhs < rhs` 安定タイブレーク＋昇順出力）と 100% ビット完全一致を保証する（`groupBudget` 上限も解消）。
- **8 ワープ分離ヒストグラム & レジスタキャッシュ**:
  - `shared uint sWarpHist[8][256]`（8 KiB）によりワープ間の SMEM アトミック競合を 1/8 へ削減。
  - `causalCompleteGroups <= 1024`（`d <= 4096`）では各スレッドが連続 4 要素 `b0..b3` をレジスタへ 1 回だけロードして全 4 パス＋コンパクションを完結する（グローバル再読込 0）。

### 2.2 Wave32 `linear_bf16_f16_vec4.comp` ＋ `Qwen4LightningIndexer.projectQKOnDevice` 融合

- **`linear_bf16_f16_vec4.comp`**: 4 ワープ（128 スレッド = 4 出力列/WG）・**バリア 0**（`subgroupAdd`）・`vec4`（`LDG.E.128`）入力＋`uvec2`（`LDG.E.64` = 4 BF16/F16 要素）重みの高速 GEMV を新設。`rows == 1` は 2 倍アンロール、`rows = 2..4` は重み共有（`groupCountZ = (rows + 3) / 4`）で実行する。Wave32・`inDim % 4 == 0`・16B/8B アライン時のみ自動選択し、非 Wave32 環境（Lavapipe 等）は従来カーネルを維持する。
- **`projectQKOnDevice` 融合（`seqLen == 1`）**: 長コンテキストスパース Decode 時に `indexQKProj`（`[640×2048]`）を 1 回の `linear` で一括射影し、ゼロコピー行スライスで Q/K の `rmsNorm` を並列実行する（毎トークン -10 `linear` ディスパッチ・-10 バリア・追加 VRAM 0 B）。

### 2.3 ゼロバリア `indexer_score_groups_vec4`・`gqa_attention_splitk_stage2_vec4`・2 冪シフト

- **`indexer_score_groups_vec4.comp`**: `shared sQ[8][32]` と `barrier()` を全廃して各レーンが自分の `vec4 q0..q3` を直接レジスタ保持し、1 ワープ 4 グループ（1 WG = 16 グループ）処理で `idxQ` 読込を 1/4 へ償却。
- **`gqa_attention_splitk_stage2_vec4.comp`**: 64 スレッド（2 ワープ）で `headDim = 256`（64 `vec4`）を 1 反復・`LDG.E.128`/`STG.E.128` 完結化（Dense/Sparse 両方の Split-K Stage 2 へ自動適用）。
- **`gqa_attention_sparse_splitk_gqa8_stage1.comp`**: `compressRatio` が 2 の冪（Qwen4 = 4）のとき整数除算をビットシフト（`>> ratioShift` / `& ratioMask`）へ置換。

## 3. 実測結果（Windows 11, 2× RTX 5060 Ti 16 GB, `Qwen4-35B-A3B UD-Q4_K_M`, Release クリーン条件・診断環境変数すべて解除）

| 指標（`2× UD-Q4_K_M`） | Phase 23 末 / Phase 24-3 基準 | **Phase 24-4** | `llama.cpp b13559` Vulkan | **対 `llama.cpp` 比 / 改善** |
| --- | ---: | ---: | ---: | ---: |
| **長文 Decode `tg32 @ d=4096` (`f16` KV)** | `77.74` *(Phase 23)* / `81.16–82.27 tok/s` *(Phase 24-3)* | **`84.78–85.90 tok/s`** (`360.87 ms`, **`11.64 ms/tok`**) | `80.40 ± 2.90 tok/s` | **106.8%（完全逆転・+10.5% over Phase 23!!）** |
| **長文 Decode `tg32 @ d=4096` (`q8` KV)** | `77.10` *(Phase 23)* / `80.45–81.41 tok/s` *(Phase 24-3)* | **`85.43–86.50 tok/s`** (`358.39 ms`, **`11.56 ms/tok`**) | `80.40 ± 2.90 tok/s` | **107.6%（完全逆転・出力 100% 一致!!）** |
| **長文 Decode `tg64 @ d=2048` (`f16` KV)** | `80.12–80.86 tok/s` (`12.37 ms/tok`) | **`87.06 tok/s`** (`723.67 ms`, **`11.49 ms/tok`**) | `65.25 ± 23.04 tok/s` | **133.4%（大幅超過＋+7.7% 伸長!!）** |
| **Decode `tg64 @ d=64` (`f16` KV)** | `88.12–88.41 tok/s` (`11.31 ms/tok`) | **`88.46–89.89 tok/s`** (`700.88 ms`, **`11.13 ms/tok`**) | `84.65 ± 1.05 tok/s` | **106.2%（過去最高・90 tok/s 肉薄!!）** |
| **Prefill `pp2048` (`f16` KV)** | `3,634.5 tok/s` (`563.50 ms`) | **`3,659.2 tok/s`** (`559.68 ms`) | `2,313.48 ± 10.26 tok/s` | **158.2%（過去最高更新!!）** |
| **`AMATSUBAME_GPU_TIMING` (`d=4096 seq=1`)** | GPU 0 `5.72` + GPU 1 `8.00` = `13.72 ms` | **GPU 0 `5.47` + GPU 1 `7.68` = `13.15 ms`** | — | **`-0.57 ms/tok`（`linear_bf16_f16`・`indexer_select_groups` とも Top 12 消滅）** |
