# 86. 短距離 Decode GQA-8 Split-K 解放 & 64×32 Split-K FP32 CoopMat（MoE Router）高速化

Phase 18-1（AMD Radeon AI PRO R9700 32 GB × 2 実機プロファイル由来の汎用 Vulkan 高速化第 1 弾）では、マルチベンダー GPU（RDNA 4 64 CU / RTX 36+ SM / Intel Xe2）のすべてで共通してボトルネックになっていた 2 つの「小グリッド遊休（Workgroup 不足）」を解消しました。

1. **短距離 Decode（`32 <= validKeyCount < 128`）への GQA-8 Split-K 閾値引き下げ**
2. **FP32 CoopMat（`linear_f32_coopmat.comp`）の `64×32` タイル化＋Z 軸 Split-K＋決定論的 `reduce_splitk_f32` リダクション**

---

## 1. 短距離 Decode（`d = 32..127`）の GQA-8 Split-K 解放

### なぜ `d = 64` が `d = 256` より遅かったのか

Qwen4-35B-A3B の Full Attention 層（全 40 層中 10 層）は `numQHeads = 16`、`numKVHeads = 2`（GQA グループ比 8）、`headDim = 256` です。

Phase 15-5（PR #142）時点では、2 段階 Split-K FlashDecoding（`gqa_attention_splitk_gqa8`）の発動閾値が `validKeyCount >= 128` に設定されていました。そのため標準ベンチマークの `d = 64`（`pp64` 直後の Decode）や日常チャット前半（32〜127 トークン）では従来の 1 Q ヘッド = 1 Workgroup 経路（`gqa_attention`）が選ばれていました。

この旧経路には 2 つの構造的非効率がありました。

| 項目 | 旧経路 `gqa_attention` (`d = 64`) | GQA-8 Split-K (`d = 64`, `split = 4`) |
| --- | --- | --- |
| Workgroup 数 | `16` WG（64 CU で **75% 遊休** / 36 SM で 56% 遊休） | `2 KV × 4 split = 8` WG × 8 Q ヘッド並列（各 WG が `TILE_KV = 16` を 1 ステップで処理） |
| KV メモリ読込量 | 同一 KV ヘッドを 8 個の Q WG が **8 重読込** | 同一 KV ヘッドを **1 回だけ** SMEM へ読込し 8 Q ヘッドで完全共有 |
| Stage 2 統合コスト | なし | `numQHeads = 16` WG・`numSplits = 4` の極小オンライン Softmax 統合（`< 0.02 ms`） |

実際、AMD Radeon AI PRO R9700（64 CU）のプロファイルでは `d = 64` の `gqa_attention` が **1.33〜1.61 ms/tok（GPU 時間の 17%）** を消費していた一方、Split-K が発動する `d = 256` では `< 0.23 ms/tok`（**7× 高速**）まで縮小していました。2× RTX 5060 Ti でも `d = 64` で GPU 0 + GPU 1 合計 `0.86 ms/tok` を消費していました。

### `TILE_KV = 16` に整合させた短距離分割数設計

`VulkanBackend+Attention.swift` で `seqLen == 1`・`headDim == 256`・`gqa == 8`・16B アライン（FP16 / Q8_0 KV）の Split-K 閾値を **`validKeyCount >= 128` から `validKeyCount >= 32` へ引き下げ** ました。

分割数 `numSplits` は Stage 1 シェーダーの KV タイル幅 `TILE_KV = 16` と整合するよう次のように決定します。

```swift
let numSplits: Int
if validKeyCount < 128 {
  // d=32 -> 2 splits (16/split), d=64 -> 4 splits (16/split), d=96 -> 6 splits, d=127 -> 8 splits
  numSplits = min(8, max(2, (validKeyCount + 15) / 16))
} else if validKeyCount < 512 {
  numSplits = 8
} else if validKeyCount < 1024 {
  numSplits = 16
} else {
  numSplits = 32
}
```

- `d = 32` では `numSplits = 2`（各 split がちょうど 16 キー = 1 タイル）、`d = 64` では `numSplits = 4`（各 split がちょうど 16 キー = 1 タイル）となり、空 split や端数タイルによる無駄な反復をゼロに抑えられます。
- `d < 32` の極短コンテキストでは 2 段階ディスパッチの起動遅延が勝つため、従来経路（`gqa_attention`）を維持しています。

---

## 2. `linear_f32_coopmat`（MoE Router）の 64×32 タイル化 & Z 軸 Split-K

### ボトルネックの正体

Qwen4-35B-A3B では全 40 層の MoE Router 重み `blk.*.ffn_gate_inp.weight` が FP32（`[256 × 2048]`）で格納されています。従来の `linear_f32_coopmat.comp`（32×32 タイル・4 Warp・Split-K なし）では次の問題がありました。

- `pp64` 時のグリッドサイズは `ceil(256/32) × ceil(64/32) = 8 × 2 = 16 WG`、`pp256` でも `8 × 8 = 64 WG` に留まり、RDNA 4（64 CU）や RTX（36+ SM）のレイテンシ隠蔽に必要な並列度（128 WG 級）に届きませんでした。
- 1 Warp が 1 個の `16×16` サブタイルしか計算せず、`matB`（重み）のレジスタ再利用が 1× に留まっていました。
- 出力書き戻しが毎回 `sC[warpId]`（共有メモリ）経由のスカラー書込になっていました。

### 実測アブレーションで得た重要な教訓（不採用案の記録）

最適化の過程で 2× RTX 5060 Ti 上で 4 通りの実装を実測比較したところ、直感に反する重要な知見が得られました。

| 案 | タイル / ロード方式 | `pp64` Router 合計（2× GPU） | 評価・理由 |
| --- | --- | ---: | --- |
| ベースライン（旧） | `32×32×32`・32-lane `float` コアレス | `2.16 ms` (`1.27 + 0.89`) | 基準 |
| 不採用案 1 | 1-Warp `16×16×32`・`vec4` ロード | **`5.94 ms`（2.7× 悪化）** | `M` 分割で重み読込が 4 倍増＋1 ワープではロード遅延を隠蔽不可 |
| 不採用案 2 | 4-Warp `32×32×32`・`vec4` (`kVec = tid & 7u`) | **`3.30 ms`（1.53× 悪化）** | 1 ワープ（32 レーン）を 4 行に跨がせると 128B 単一行コアレスが崩れ SMEM バンク衝突が発生 |
| 不採用案 3 | 4-Warp `32×32×64`・`uvec2`/`vec4` (`kVec = tid & 15u`) | **`3.34 ms`（1.55× 悪化）** | 同様に 2 行跨ぎでキャッシュライン効率低下＋共有メモリ増加 |
| **採用案** | **4-Warp `64×32×32`・32-lane `float` コアレス＋Z 軸 Split-K＋直接 `coopMatStore`** | **`< 0.7 ms`（Top 12 から消滅・約 3× 高速化!!）** | **128B 単一行コアレス維持＋`matB` 2× 再利用＋Z 軸 Split-K で 64〜128 WG 飽和** |

**教訓**: Cooperative Matrix 用の共有メモリ充填では、無理に 1 レーン `vec4` 化してワープを複数行へ割るより、**「32 連続レーン × `float` = 128B 完全コアレス」** を守った上で **タイル縦拡張（`64×32` で `matB` を `acc0`/`acc1` 2 回再利用）と Z 軸 Split-K** で占有率と帯域効率を両立する方が圧倒的に速くなります。

### Z 軸 Split-K と決定論的リダクション設計

- `linear_f32_coopmat.comp` の PushConstant に `splitK` を追加し、各 Workgroup の `gl_WorkGroupID.z` が $K$ 軸の部分区間 `[splitIdx * kChunk, (splitIdx + 1) * kChunk)` を独立に累積します。
- `totalElems <= 262_144` かつ `baseWGs < 128`（かつ `inFeatures` が `splitK * 32` で割り切れる）場合に `splitK ∈ {8, 4, 2}` を自動選択します（例: `pp64` `[64, 256, 2048]` → `baseWGs = 8` → `splitK = 8` で **64 WG**、`pp256` `[256, 256, 2048]` → `baseWGs = 32` → `splitK = 4` で **128 WG**）。
- 部分和は永続スクラッチバッファ `.f32CoopMatSplitK` へ書き出し、直後に `reduce_splitk_f32.comp` で `s = 0 ..< splitK` の固定順序で総和して最終出力へ書き戻します。`atomicAdd` を使わないため実行ごとの浮動小数点丸め揺らぎが発生せず、完全に決定論的です。
- 16×16 境界に揃い 16B アライン条件を満たすサブタイルは `coopMatStore` で直接 `yData` へ書き出し、端数タイルのみ `sC[warpId]` フォールバック経路を通ります。

---

## 3. 実測効果（2× RTX 5060 Ti・`Qwen4-35B-A3B-UD-Q4_K_M`・クリーン Release）

- **`d = 64` Decode（`pp64 / tg64`, `f16` KV）**: `77.22 tok/s`（`12.95 ms/tok`）→ **`86.00–86.33 tok/s`（`11.58–11.63 ms/tok`, +11.8%!!）**
  - `gqa_attention` が GPU 0/1 合計 `0.86 ms/tok` から `< 0.25 ms` へ短縮され Top 12 プロファイルから消滅。
- **`pp64` / `pp256` MoE Router（`linear_f32_coopmat[256×2048]`）**: 2× GPU 合計 `2.16 ms` → `< 0.7 ms`（約 3× 短縮・Top 12 から消滅、`pp256` GPU 合計 `-1.81 ms`）。
- **AMD RDNA 4（R9700 64 CU）での見込み効果**: R9700 では `d = 64` の `gqa_attention`（`1.33–1.61 ms`）と `linear_f32_coopmat`（`pp64` `6.57 ms` / `pp2048` `52.55 ms`）の比重が RTX 以上に大きいため、さらに顕著な短縮が見込まれます。
