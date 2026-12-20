# 26. 第 2 弾高速化: 4×4 タイル化＋Subgroup リダクション・GPU 常駐 KV キャッシュ・Prefill MoE GPU 完結化

## 目的

PR #26（Decode `14.0〜14.6 tok/s`・Prefill `15.26 tok/s`）の直後に RTX 4070 実機で層・コンポーネント別のプロファイル計測（`AMATSUBAME_PROFILE=1`）を行った結果、次の 3 大ボトルネックが浮かび上がりました。

1. **Full Attention 10 層が Decode 全体の 35%（`22〜26 ms/tok`）を消費**
   - `q_proj` 出力の Q/Gate 分割、Lightning Indexer の Q/K 分割・正規化、`LayerKVCache` への追記・全履歴再アップロード、および `applyPartialRoPE` の `.staging` バッファ確保により、10 層合計で **約 80 回/tok の GPU 途中フラッシュ** が発生していた。
2. **量子化 GEMV/GEMM シェーダーが 1 出力列 × 1 入力行ずつ共有メモリ 6 段バリアで処理**
   - `lm_head`（`Q6_K`, 417 MB）が `6.0 ms`（実効帯域 ~70 GB/s）に留まり、Prefill では `rows` 回同じ重みを VRAM から繰り返し読み込んでいた。
3. **Prefill MoE が Prefill 全体の 86%（`3,094 ms`）を消費**
   - ユニークエキスパートごとにホストへ出力をダウンロードして加算しており、64 トークン Prefill で約 6,000 回の GPU フラッシュが発生していた。

本 PR ではこれらを一掃し、**Decode `20.14 tok/s`（ピーク `25.4 tok/s` = `39.3 ms/tok`、初期比 54 倍）・Prefill `21.67 tok/s`（初期比 13.4 倍）** へ引き上げました。

---

## 1. 4×4 タイル化＋`GL_KHR_shader_subgroup_arithmetic`（`subgroupAdd`）

`linear_iq4_xs`, `linear_q4_k`, `linear_q5_k`, `linear_q6_k`, `linear_q8_0` の 5 シェーダーを `layout(local_size_x = 32, local_size_y = 4)`（1 ワークグループ = 4 出力列 × 最大 4 入力行）へ刷新しました。

- **Decode（`rows == 1`）**:
  - ワークグループ数を 1/4 へ削減し、4 出力列が L1 キャッシュ上の入力ベクトル `xData` を共有。
  - RTX 4070（`gl_SubgroupSize == 32`）では共有メモリも `barrier()` も一切使わず、ハードウェアワープシャッフル命令（`subgroupAdd`）1 発でリダクションを完結。
  - Lavapipe（`gl_SubgroupSize == 8`）や AMD Wave64（`gl_SubgroupSize == 64`）環境では動的均一分岐で安全な共有メモリフォールバックへ自動切替。
- **Prefill（`rows > 1`）**:
  - 1 回の重みロード・デクォンタイズ結果を最大 4 トークン行（`acc0..acc3`）へ同時積和することで、Prefill 時の重み読み出し帯域とデクォンタイズ命令数を最大 **1/4** へ削減。

---

## 2. Full Attention の完全 GPU 常駐化（80 フラッシュ/tok → 0 フラッシュ/tok）

- **`Shaders/glsl/split_q_gate.comp`**: `[seqLen, numHeads, 2 * headDim]` を GPU 上で Q と Gate へ直接分割。
- **`AttentionDeviceKVBox` + `Shaders/glsl/kv_cache_append.comp`**: `totalKVLen <= indexerBudget`（2048）の密アテンション範囲では、K/V キャッシュおよび Indexer 用 K キャッシュを VRAM 上で直接追記・参照し、ホスト往復を完全にゼロ化。長コンテキストで `indexerBudget` を超えた瞬間にのみホストのページ化 `LayerKVCache` へシームレス移行。
- **`Qwen4LightningIndexer.projectKOnlyOnDevice`**: 密アテンション範囲では `index_qk_proj` の K 行スライス（128 行のみ）だけをゼロコピー射影し、不要な Q 射影・Q-Norm・ダウンロードを省略。
- **`applyPartialRoPE` / `embeddingLookup` の `.storage` プール化**: 一時インデックスバッファを `.staging` から `.storage` へ変更したことで、RoPE ごとの `vkAllocateMemory` と GPU 途中フラッシュ（20 回/tok）を完全撤廃。

これにより Full Attention 10 層の処理時間は **Prefill `241.5 ms` → `40.6 ms`（約 6 倍）・Decode `23.6 ms` → `4.4 ms`（約 5.4 倍）** へ短縮されました。

---

## 3. Prefill MoE の完全 GPU 完結化（`gather_scatter_rows.comp`）

- **`Shaders/glsl/gather_scatter_rows.comp`** に 3 モード（`gather` / `scatterAdd` / `scaleRows`）を実装。
- 1 エキスパートに割り当てられるトークン番号は重複しない（Top-K が各トークンで異なるエキスパートを選ぶ）ため、アトミック演算なしで高速に並列 `scatterAdd` できる。
- Prefill 時の 6,000 回のエキスパート別ダウンロードをゼロ化し、`ModelBenchmark.run` も `forwardLastTokenLogits` を呼ぶよう修正。

---

## 4. RTX 4070 実機ベンチマーク推移（`Qwen4-35B-A3B-UD-Q4_K_M`, 33 GB）

| 条件・指標 | PR #25（初期） | PR #26（第 1 弾） | PR #27（第 2 弾） | 初期比倍率 |
| --- | --- | --- | --- | --- |
| **16 prompt / 16 decode (`warmup=0`)** | | | | |
| Prefill（16 tok） | `1.62 tok/s` (`9,891 ms`) | `8.59〜9.36 tok/s` | **`9.93 tok/s` (`1,612 ms`)** | **6.1×** |
| Decode（16 tok） | `0.37 tok/s` (`2,699 ms/tok`) | `14.00〜14.64 tok/s` | **`20.14 tok/s` (`49.65 ms/tok`)** | **54.4×** |
| **64 prompt / 64 decode (`warmup=1`)** | | | | |
| Prefill（64 tok） | — | `15.26 tok/s` (`4,194 ms`) | **`21.23〜21.67 tok/s` (`2,953〜3,014 ms`)** | **13.4×** |
| Decode（64 tok） | — | `13.14 tok/s` (`76.09 ms/tok`) | **`19.34 tok/s` (`51.71 ms/tok`、最速 `39.3 ms/tok` = `25.4 tok/s`)** | **52.3×** |
| **Decode 層別内訳（64/64 ウォーム時）** | | | | |
| Attention（10 層） | — | `23.6 ms` | **`4.4 ms`** | **5.4×** |
| MoE（40 層） | — | `35〜40 ms` | **`25.4〜30 ms`** | **1.4×** |

---

## 5. さらなる高速化（30〜50+ tok/s ＆ Prefill 80+ tok/s へ）

今回のプロファイルで残った主成分は **MoE（Decode `25〜30 ms` / Prefill `2,748 ms`）** です。次段階では以下が最も効きます。

1. **Prefill MoE の非同期 Transfer Queue ダブルバッファ先読み**: 64 トークン Prefill で発生する約 14 GB のコールドエキスパート DMA を、専用 Transfer Queue で次エキスパート先読みしながら GPU 演算と並列化する。
2. **GPU 側 Top-K ルーター**: 毎層 1 回残っている `routerProbs` ダウンロード（40 回/tok の GPU 同期）を解消する。
3. **MTP 投機的デコードの実モデル有効化**: `Qwen4-35B-A3B` 付属の 41 層目（MTP 層）を活用し、1 回の重み読み出しで 2〜3 トークンを同時生成して実効 Decode 速度を **1.4〜1.8 倍（30〜40+ tok/s）** へ引き上げる。
