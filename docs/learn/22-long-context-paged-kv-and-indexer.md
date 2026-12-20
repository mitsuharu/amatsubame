# 22. 長コンテキスト最適化（ページ化・量子化 KV キャッシュ & Lightning Indexer）

## なぜ長コンテキストで KV と Attention がボトルネックになるのか

Qwen4-35B-A3B は 3:1 Hybrid（GatedDeltaNet 30 層 + Sparse Attention 10 層）を採用しており、30 層の線形アテンションは **シーケンス長によらず固定 60 MB** で動作します。
しかし残り 10 層の `full_attention`（`num_key_value_heads = 2`, `head_dim = 256`）はトークン数 $L$ に比例して KV キャッシュが増加します：

| コンテキスト長 $L$ | FP32 KV（10 層） | FP16 ページ化 KV（2x 圧縮） | Q8 ブロック 32 ページ化 KV（3.76x 圧縮） |
| --- | ---: | ---: | ---: |
| 32K (32,768) | 1.25 GiB | 640 MiB | **340 MiB** |
| 128K (131,072) | 5.00 GiB | 2.50 GiB | **1.33 GiB** |

12 GB VRAM（RTX 4070）で 32K〜128K+ の長文を扱うには、**(1) ページ化＋量子化による KV 容量圧縮** と **(2) Lightning Indexer によるスパース KV 読み込み削減** の両輪が不可欠です。

---

## 1. ページ化・量子化 KV キャッシュ（`LayerKVCache` / `KVPage`）

従来の連続配列（`[Float]`）は長文で再確保（copy）と断片化を引き起こします。`amatsubame` では vLLM の PagedAttention に着想を得た固定サイズページプール（デフォルト `pageSize = 16` トークン）を採用しました（[KVCache.swift](../../Sources/AmatsubameModel/KVCache.swift)）：

- **論理→物理ページテーブル**: `pageTable[absPos / pageSize]` で物理ページを引き、スロット `absPos % pageSize` へ読み書きする。
- **フリーリスト再利用**: 投機的デコードの `truncate(to:)` や `reset()` で不要になったページは解放せず `freePageIndices` へ戻し、次回 `append` 時にゼロアロケーションで再利用する。
- **3 段階の格納精度（`KVStoragePrecision`）**:
  - `f32`: 参照・Golden Parity 検証用（32 bit/要素）。
  - `f16`: IEEE-754 Float16（`Float16Bits`、2x 圧縮）。
  - `q8`: 32 要素ごとに対称 Int8 量子化＋FP16 スケール（`34 bytes / 32 floats`、**約 3.76x 圧縮**）。
- **スパース直接デクォンタイズ（`gather(indices:)`）**: 選択されたトークン位置のページ・スロットだけをピンポイントで復元するため、128K 文脈でも上位 2,048 トークン分しか帯域を消費しません。

---

## 2. 本格 Lightning Indexer（`Qwen4LightningIndexer`）

`Qwen/Qwen4-35B-A3B` の実チェックポイントの `full_attention` 各層には、軽量なスパース選択器（`layers.L.self_attn.indexer.*`）が組み込まれています（[LightningIndexer.swift](../../Sources/AmatsubameModel/LightningIndexer.swift)）：

- `index_qk_proj.weight`: `[(indexerNHeads + indexerKVHeads) * indexerHeadDim, hiddenSize]`（実モデルでは `[640, 2048]`）
- `q_layernorm.weight` / `k_layernorm.weight`: `[indexerHeadDim]`（実モデルでは `[128]`）

### 動作フロー

1. **圧縮グループキー更新（`IndexerKeyCache`）**:
   - 各トークンの正規化済み Indexer Key を `compressRatio`（実モデルでは `4`）トークンごとに平均プーリングして圧縮グループキー $\bar{k}^{\text{idx}}_g$ を保持する。
   - 投機的デコードの `truncate(to:)` 時は完了グループと未完末尾を境界まで正確に巻き戻す。
2. **短文 vs 長文の自動切替**:
   - `validTokens <= indexerBudget`（実モデルでは `2048`）: 通常の密アテンションと完全に同一の結果を返す。
   - `validTokens > indexerBudget`: 各因果完了グループ $g$ のスコア
     $$s(t, g) = \frac{1}{H_{\text{idx}}\sqrt{d_{\text{idx}}}} \sum_{h=0}^{H_{\text{idx}}-1} \mathrm{ReLU}\!\left(q^{\text{idx}}_{t, h} \cdot \bar{k}^{\text{idx}}_{g, h \bmod H_{\text{kv,idx}}}\right)$$
     を算出し、`LightningIndexerSelector` で上位 `budget / compressRatio` グループ＋未完の最新末尾トークンだけを選択する。
3. **スパース GQA 実行**:
   - 選択されたインデックス群（最大 `budget + compressRatio - 1` トークン）のみを `LayerKVCache.gather(indices:)` でページテーブルから取り出し、`ComputeBackend.causalGQAAttention`（Vulkan では Flash-style GPU カーネル）へ渡す。

---

## CLI での利用例

```sh
# Q8 ページ化 KV キャッシュを有効にしてベンチマーク計測
swift run amatsubame bench Tests/AmatsubameModelTests/Fixtures/tiny-qwen4 \
  --backend vulkan --kv-precision q8 --kv-page-size 16 --prompt-tokens 16 --decode-tokens 8
```
