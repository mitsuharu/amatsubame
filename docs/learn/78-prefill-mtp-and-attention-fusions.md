# 78. 中距離 Decode Split-K・Prefill/MTP カーネル融合・GPU 常駐量子化 Embedding と PLE 並列化（Phase 15-5）

本稿では、Phase 15 の最終ステップ（15-5 / PR #142）として実装した **6 つのカーネル・実行パイプライン最適化** の数理・ハードウェア挙動・A/B 検証結果（2 スロットコマンドリングとの相互作用を含む）をまとめます。

---

## 1. 中距離コンテキスト（`d = 128..511`）Decode の「速度の谷」と GQA-8 Split-K 拡大

### 1.1 原因：16 Workgroups による SM 遊休と KV 8 回重複ロード

`VulkanBackend+Attention.swift` の `causalGQAAttention` では、これまで `seqLen == 1` の Split-K FlashDecoding 発動閾値を `validKeyCount >= 512` に置いていました。そのため、`pp256 / tg64`（`validKeyCount = 256..319`）のような日常的な中距離チャットでは非 Split-K の汎用 `gqa_attention` が選択されていました。

しかし `Qwen4-35B-A3B`（`numQHeads = 16`, `numKVHeads = 2`, `headDim = 256`）において `seqLen == 1` の汎用 `gqa_attention` は以下の 2 重のペナルティを抱えていました。

1. **SM 占有率の不足**: `groupCountX = numQHeads = 16`, `groupCountY = 1` のため、RTX 5060 Ti（36 SM）の半分以上（20 SM）が完全に遊休する。
2. **GQA 共有の欠如**: 同一 KV ヘッドを参照する 8 個の Q ヘッドが別々の Workgroup で走るため、256〜511 トークン分の K/V キャッシュをグローバルメモリ（L2）から 8 回重複して読み込む。

その結果、2× RTX 5060 Ti の Decode 速度は `d=64` で `82 tok/s`、`d=2048` で `80 tok/s` 出るにもかかわらず、**中間の `d=256` だけ `64.25 tok/s`（`15.56 ms/tok`）へ落ち込む「中距離の谷」** が発生していました。

### 1.2 解決：`validKeyCount >= 128` への閾値引き下げと分割数設計

閾値を `validKeyCount >= 128` へ引き下げ、GQA-8 共有メモリ Split-K（`gqa_attention_splitk_gqa8_stage1` / `_q8`）の中距離分割数を次のように設計しました。

$$
N_{\text{splits}} = \begin{cases}
\max\!\left(4,\ \left\lceil \dfrac{L_{\text{kv}}}{32} \right\rceil\right) & (128 \le L_{\text{kv}} < 512) \\[8pt]
\min\!\left(32,\ \max\!\left(8,\ \left\lfloor \dfrac{L_{\text{kv}}}{64} \right\rfloor\right)\right) & (L_{\text{kv}} \ge 512)
\end{cases}
$$

$L_{\text{kv}} = 256$ では $N_{\text{splits}} = 8$ となり、`numKVHeads(2) × 8 = 16` 個の **8-warp（256 スレッド）Workgroup = 計 128 ワープ** が全 SM へ展開され、かつ `TILE_KV = 16` の `uvec4` 共有メモリ協調ロードにより KV 読み出し量が $1/8$ になります。

実測の結果、2× RTX 5060 Ti の `pp256 / tg64` Decode は **`64.25 → 85.68 tok/s`（`11.67 ms/tok`、+33.4%!!）**、1× RTX 5060 Ti でも **`44.41 → 48.5–50.8 tok/s`（+14.3%）** へ跳ね上がり、中距離の谷は完全に消滅しました。

---

## 2. Prefill / MTP の小カーネル・メモリアロケーション融合

### 2.1 `HyperConnection`：`split_columns_vec4` への `scaledSilu` 融合と 1D vs 2D タイル A/B 検証

`seqLen >= 2`（Prefill および MTP 検証バッチ）の `HyperConnection.mix` では、結合射影 `[seqLen, 260]` の直後に：
1. `split_columns_vec4` で `downRaw [seqLen, 256]` と `injectRaw [seqLen, 4]` に分割
2. `elementwise_unary_vec4`（`scaledSilu`）で $\text{downAct} = \text{SiLU}(\text{downRaw} / H_c)$ を別バッファへ書き出し

という 2 段階のメモリアクセスが毎チャンク **80 回** 走っていました。`split_columns_vec4.comp`（および `split_columns.comp`）に Push Constant `firstSiluScale` を追加し、`col < firstCols` の書き出し時にレジスタ上で直接 $\text{SiLU}(v \cdot \text{scale})$ を計算することで、**チャンクあたり 80 回のカーネル発火・80 回のパイプラインバリア・80 個の一時バッファ確保/解放** を撤廃しました。

> **A/B 検証の知見（1 行 1 WG vs 4 行 2D WG）**:
> `[256, 260]`（`totalCols4 = 65`）で 256 スレッド WG の遊休スレッドを減らすため `local_size = (64, 4)` + X グリッドストライド（計 64 WG）も試作・実測しましたが、1 行 = 1,040 B（非 2 冪ストライド）を 4 行跨ぐことによる L2 セクタ境界の分散と WG 波数減少（`256 WG → 64 WG`）により `pp256` が逆効果（`203 ms → 219 ms`）となることを実測で確認し、1 行連続バーストの `local_size = (256, 1)` + `firstSiluScale` 融合を採用しました。結果として `pp256` **`1,262.2 tok/s`**・`pp2048` **`1,980.7 tok/s`** の自己ベストを更新しています。

### 2.2 Full Attention / GDN 出力ゲートの `sigmoidMul` 融合

`elementwise_binary.comp`（および `_vec4`）に `op = 4`：

$$
y_i = \frac{a_i}{1 + \exp(-b_i)}
$$

を追加し、`Qwen4SparseAttention`（10 層 + MTP 1 層）の `sigmoid` + `elementwiseMul` を 1 ディスパッチへ統合しました（毎ステップ 11 発火・11 バリア・11 一時バッファ削減）。

### 2.3 MTP 多ステップ `causal_conv1d_silu_snap` と GDN `QKVZ+BA` 完全結合

- **`causal_conv1d_silu_snap`**: MTP 検証バッチ（`seqLen = 2..4`）では、30 層の `GatedDeltaNet` がステップごとに `causal_conv1d_silu`（4 回）と `captureConvHistorySnapshot`（3 回）を個別発行し、検証 1 回あたり **210 ディスパッチ** を費やしていました。`causal_conv1d_silu.comp` に `-DCAPTURE_SNAPSHOTS` バリアントを追加し、レジスタ上のスライディング履歴 `curHist` から中間スナップショット `snap0..2` を直接書き出すことで **210 → 30 ディスパッチ（-180 発火・-180 バリア/verify）** へ圧縮しました。
- **GDN `inProjQKVZBAFused` `[12352, 2048]`**: `qkvz` と `ba` が同一量子化形式のチェックポイントではロード時に追加 VRAM 0 B で単一バッファへ結合し、`seqLen == 1` Decode で `[64, 2048]` の極小 1-WG 発火 30 回をゼロコピー吸収します（混在量子化時は自動的に `qkvz` + `ba` の 2 射影へフォールバック）。

---

## 3. GPU 常駐量子化 `embedding_lookup` と短文早期 `kickPendingWork()` ＋ 並列ゼロ確保 PLE Gather

### 3.1 全 6 GGML 量子化形式対応の GPU `embedding_lookup`

従来、`embed_tokens.weight` が量子化 GGUF（`UD-Q4_K_M` では `Q5_K` `[248320, 2048]` = `335.4 MiB`）の場合、毎回ホスト CPU で行単位にデクォンタイズ（しかも 1 行ずつ `[Float]` をヒープ確保）してからステージング経由で PCIe アップロードしていました。

1. **全層 GPU 常駐構成（2× 16 GB 等、`moeOffloadContext == nil`）**: `Shaders/glsl/embedding_lookup.comp` を拡張して `F32`/`BF16`/`F16` に加え **`Q8_0` / `Q4_K` / `Q5_K` / `Q6_K` / `IQ4_NL` / `IQ4_XS` の全 6 量子化形式** を GPU 上で直接オンザフライ展開可能にし、GPU 0（および MTP 搭載時は GPU 1）へ量子化のまま常駐化しました。Prefill・Decode・MTP ドラフト/検証すべてでホストデクォンタイズと PCIe 転送が完全にゼロになります。
2. **単 GPU ハイブリッドオフロード構成（`moeOffloadContext != nil`）**: MoE スラブ用の貴重な VRAM を 1 バイトも削らないようホスト mmap 常駐を維持しつつ、`GGMLDequantizer.dequantizeRow(..., into: UnsafeMutablePointer<Float>)` と `CPUWorkerPool` 並列化により **ヒープ確保ゼロ・マルチコア並列展開** へ高速化しました。

### 3.2 `EngramHostLoader.gatherRowsBatch` と 2 スロットコマンドリングを意識した早期 `kickPendingWork()`

Layer 1 の `Qwen4PLELayer` は 11.5 GB の巨大 N-gram テーブルをゼロ VRAM で参照するため、`pp64` で 512 行、`pp256` で 2,048 行をホスト mmap から収集します。

- `EngramHostLoader.gatherRowsBatch` を新設し、2,048 回の辞書検索・2,048 回の `[Float]` 確保・2,048 回のロック取得を **単一 `withTensorBytes`・ヒープ確保ゼロ・`CPUWorkerPool` 並列・単一ロック** へ置換しました。
- さらに単一チャンク短文 Prefill（`!skipOutputHead && seqLen > 4 && seqLen <= 128`）では、Layer 1 の PLE gather に入る直前に `backend.kickPendingWork()` を呼び出し、**GPU 0 での Layer 0 実行と CPU での PLE N-gram gather を並列重複** させました。
  - *注*: 256 トークン単位の多チャンク長文 Prefill（`pp2048` / `pp4096`）では、`VulkanDevice` が 2 スロットのコマンドバッファリング（`slot 0` / `slot 1`）で次チャンク先行記録と GPU 1 非同期ハンドオフを回しているため、チャンク途中で `kickPendingWork()` を撃つと 2 スロットを使い切って次チャンクの `vkWaitForFences` ストールを招くことを実測で確認し、`!skipOutputHead && seqLen <= 128` に限定しています。

---

## 4. 実測結果まとめ（クリーン Release・`Qwen4-35B-A3B-UD-Q4_K_M`）

| 環境・指標 | Phase 15-4 以前 | **Phase 15-5（PR #142）** | **変化・達成値** |
| --- | ---: | ---: | --- |
| **2× RTX 5060 Ti `pp64` (`f16`)** | `524.6 tok/s` (`122.0 ms`) | **`607.5–623.2 tok/s`** (`102.7 ms`) | **+18.8%（対 `llama.cpp` 80.0%）** |
| **2× RTX 5060 Ti 中距離 `tg64 @ d=256` (`f16`)** | `64.25 tok/s` (`15.56 ms/tok`) | **`85.62–85.68 tok/s`** (`11.67 ms/tok`) | **+33.4%（中距離の谷を完全解消!!）** |
| **2× RTX 5060 Ti `pp256` / `pp2048` (`f16`)** | `1,247.9` / `1,951.8 tok/s` | **`1,262.2` / `1,980.7 tok/s`** | **双方で自己ベスト更新** |
| **2× RTX 5060 Ti `MTP draft=3` (`f16` / `q8`)** | `128.60` / `126.53 tok/s` | **`130.83` / `129.32 tok/s`** (`7.64 ms`) | **`q8` +2.2%・MTP TTFT `553.8 tok/s`** |
| **1× RTX 5060 Ti `pp64` (`f16`)** | `516.6 tok/s` *(Phase 11-2: `292.4`)* | **`555.1 tok/s`** (`115.3 ms`) | **対 `llama.cpp` Vulkan 9.76× 高速!!** |
| **1× RTX 5060 Ti 中距離 `tg16–64 @ d=256`** | `44.41 tok/s` (`22.52 ms/tok`) | **`48.47–50.77 tok/s`** (`19.69 ms/tok`) | **+14.3%** |
| **Studio ライブ検証（2× GPU・MTP+Vision）** | — | Text Turn 2 TTFT `204 ms` / `768px` Vision OCR 正答 & Turn 2 TTFT `390 ms` (`750/779` cached) / Peak `111.1 tok/s` | **JS コンソールエラー 0 / HTTP エラー 0** |
