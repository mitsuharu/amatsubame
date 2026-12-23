# 51. 超長文（`seq > 2048`）GPU 完結 KV / Lightning Indexer Sparse Attention（PR #77）

PR #77 では、`Qwen4-35B-A3B` の `indexerBudget`（`2048` トークン）を超える長コンテキストにおいて、従来の「ホスト CPU へ KV 移行＋毎トークン PCIe 往復（`7.93 tok/s` / `126 ms/tok`）」を完全に撤廃し、**グループ圧縮・スコア計算・4 パス IEEE-754 Radix Top-K・スパース Split-K FlashDecoding を 100% GPU 上で完結**させました。

---

## 1. ボトルネックの正体と GPU 完結アーキテクチャ

従来の `Qwen4SparseAttention` は `projectedTotalKVLen > indexerBudget`（`2049 > 2048`）になった瞬間に `migrateLayerToHost` で全 KV・Indexer K を CPU へ引き戻し、10 層のフルアテンション層すべてで毎トークン 30 回以上の GPU-CPU 同期と約 80 MB の PCIe 再アップロードを起こしていました（`seq = 4096` の Prefill ではさらに 1 トークン単位の CPU ループで数分を要する状態）。

そこで `AmatsubameBackend` に `DeviceSparseAttentionBackend` プロトコルを導入し、以下の 5 つの軽量 Vulkan 1.2 Compute Shader で全工程を GPU 上に閉じ込めました（全シェーダーで共有メモリ `<= 5.1 KiB`、Vulkan 最小保証 `16 KiB` の 1/3 以下なので NVIDIA・AMD・Intel・Lavapipe まで完全に動作します）。

1. **`indexer_pool_groups.comp`（増分グループ平均プーリング）**:
   - `AttentionDeviceKVBox.appendIndexerK` 内で新しく完了した圧縮グループ（`Qwen4-35B-A3B` は `compressRatio = 4`）だけを増分平均プーリングし、`indexerGroupKBuffer` を常に最新化します。投機的デコードのロールバック（`truncateAll`）でも `indexerCompleteGroups = indexerSeqLen / compressRatio` に正確に追従します。
2. **`indexer_score_groups.comp`（Pass 1: 全 SM 並列スコア算出）**:
   - クエリ正規化済み $Q_{\text{idx}}$（`4 × 128 = 512` 要素 = `2 KiB`）を共有メモリへ常駐させ、全因果完了グループ $g \in [0, G)$ に対し公式と同一のスコアを全 SM で並列算出します（グループ数上限なし、32K〜128K+ 対応）。

$$
s_g = \frac{1}{H_{\text{idx}}\sqrt{d_{\text{idx}}}} \sum_{h=0}^{H_{\text{idx}}-1} \max\!\left(0,\; \langle q_h,\, k^{\text{group}}_{g,\, h \bmod H_{\text{kv}}} \rangle\right) \ge 0
$$

3. **`indexer_select_groups.comp`（Pass 2: 4 パス IEEE-754 Radix Top-K + Bitonic Sort）**:
   - スコア $s_g \ge 0$ は非負の IEEE-754 浮動小数点数であるため、`floatBitsToUint(max(s_g, 0.0))` の符号なし 32 bit 整数順序が実数順序と厳密一致します。
   - これを利用し、8 bit × **わずか 4 パス**（`256` ビンヒストグラム = `1 KiB` SMEM）で `groupBudget`（`Qwen4-35B-A3B` では `2048 / 4 = 512`、最大 `1024`）個の上位グループを抽出し、同点時は小さいグループ番号優先（`lhs < rhs`）で厳密タイブレークした後、並列 Bitonic Sort（`sPicked[1024]` = `4 KiB`）で昇順整列します。
   - 密範囲（`validTokens <= budget`）のクエリはそのまま昇順恒等写像を出力するため、`budget = 2048` 境界を跨ぐ Prefill チャンクでも 1 ディスパッチで密・疎クエリを混在処理できます。
4. **`gqa_attention_sparse_splitk_stage1.comp` + 既存 `gqa_attention_splitk_stage2.comp`（Decode Split-K）**:
   - `seqLen == 1` かつ Wave32（`subgroupSize == 32`）環境では、選択済みグループ + 末尾未完グループ（計最大 `2048 + 3 = 2051` トークン）を最大 32 分割して全 SM へ展開し、既存の `gqa_attention_splitk_stage2` で厳密 log-sum-exp 結合します。
   - コンテキストが `4K → 8K → 32K` と伸びても Attention 参照トークン数は **定数 O(1)（~2,051 トークン）** に保たれます。
5. **`gqa_attention_sparse.comp`（Prefill / 非 Wave32 汎用経路）**:
   - Prefill（`seqLen > 1`）および Lavapipe / Intel Arc 向けには 1 ディスパッチで全クエリ行を処理するスパース GQA カーネル（Wave32 レジスタ高速経路 + 共有メモリ汎用フォールバック両搭載）を使用します。

---

## 2. 実測結果（Windows / 2× RTX 5060 Ti 16 GB・Release クリーン計測）

`unsloth/Qwen4-35B-A3B-GGUF`（`UD-Q4_K_M`、`GPU 0 (0..<22 層) + GPU 1 (22..<40 層)`、診断用環境変数すべて解除、GPU 0 `2872 MHz`・GPU 1 `1522 MHz`）：

| 条件 | PR #76（CPU ホストスパース移行） | PR #77（100% GPU 完結スパース） | 変化 |
| --- | ---: | ---: | --- |
| **`2048/16` (`f16` KV) Decode** | `7.93 tok/s` (`126.06 ms/tok`) | **`67.80 tok/s`** peak（`14.75 ms/tok`・2 回平均 **`63.87 tok/s`**） | **8.05× avg / 8.55× peak 高速化**（生成列 100% ビット一致） |
| **`2048/16` (`f16` KV) Prefill** | `1,168.77 tok/s` | `1,024.90 tok/s` (`1,981 ms`) | 1,000+ tok/s 維持（KV + Indexer 計 `52.88 MiB`） |
| **`4096/32` (`f16` KV) Prefill** | ホスト CPU ループで実用外 | **`1,048.88 tok/s`** peak（2 回平均 **`1,042.03 tok/s`**, `3,905 ms`） | **4K 長文でも 1,040+ tok/s 維持** |
| **`4096/32` (`f16` KV) Decode** | ホスト CPU ループで実用外 | **`50.73 tok/s`** peak（`19.71 ms/tok`・2 回平均 **`47.82 tok/s`**） | **4K 超長文でも 50 tok/s 圏**（KV 計 `105.79 MiB`） |

`2048/16` では **PR #76 の CPU ホストスパース出力と 16/16 トークンが完全にビット一致**（`[11, 220, 16, 15, ...]`）しつつ、Decode 速度が **`7.93 → 67.80 tok/s`（8.55 倍）** へ跳ね上がりました。
