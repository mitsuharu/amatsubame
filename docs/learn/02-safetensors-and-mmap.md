# 02. Safetensors バイナリ形式と `mmap` によるゼロコピー読み込み

PR #3 では、モデル重みの読み込み基盤（`AmatsubameWeights`）と、モデル構造を確認する `amatsubame inspect` サブコマンドを実装しました。

---

## 1. Safetensors のバイナリレイアウト

Safetensors は Hugging Face が策定したシンプルかつ安全なテンソル格納形式です。ファイル全体は次の 3 部構成になっています。

```text
+------------------------+------------------------------+-----------------------------------+
| 8 bytes (UInt64 LE)    | N bytes (UTF-8 JSON Header)  | 残りの全バイト（生テンソルデータ）   |
| ヘッダ長 N              | 各テンソルの dtype/shape/    | data_offsets はこの領域先頭 (8+N)  |
|                        | data_offsets + __metadata__  | からの相対バイト範囲 [begin, end)  |
+------------------------+------------------------------+-----------------------------------+
```

この形式が推論エンジンにとって優秀な理由は 3 つあります。

1. **O(1) ランダムアクセス**: 先頭ヘッダだけ読めば全テンソルの開始オフセットと長さが確定するため、100 GB 超のモデルでも必要なテンソルだけ即座に参照できます。
2. **デシリアライズ不要（ゼロコピー）**: PyTorch の `.pt`（pickle）と異なり任意コード実行リスクがなく、重みバイナリがそのままメモリレイアウトになっています。
3. **厳格な境界検証が可能**: `end - begin == shape.elementCount * dtype.byteSize` および `8 + N + end <= fileSize` をロード時に全テンソル分チェックすることで、破損ファイルによる範囲外メモリアクセスを完全に防げます。

---

## 2. なぜ通常の `read()` ではなく `mmap` を使うのか

仮に 36 GB〜60 GB のモデル重みを通常の `Data(contentsOf:)` でヒープへ読み込むと、次の問題が起きます。

- **起動が遅い**: 最初の 1 トークンを出す前に、全ファイルをディスクから RAM へコピーし切るまで数秒〜数十秒待たされる。
- **メモリが 2 倍近く消費される**: OS のページキャッシュとプロセスのヒープの両方にデータが載る。
- **使わない重みまで RAM を圧迫する**: Vision Encoder（`model.visual.*`）や、その会話では一度も選ばれない MoE エキスパート／Engram 行まで読み込んでしまう。

これに対し `mmap(PROT_READ, MAP_PRIVATE)` を使うと、ファイルの仮想アドレス空間へのマッピングだけが一瞬で完了し、**実際に触れた 4 KB ページだけが OS のデマンドページングで読み込まれます**。

### `madvise` ヒントのパフォーマンス上の意味

`MappedFile.advise(_:)` は Linux / macOS の `madvise(2)` をラップしています。

- **`.sequential`（`MADV_SEQUENTIAL`）**: 起動時に VRAM へ一括転送する常駐重み（Attention / GatedDeltaNet / HC など）に対して OS の先読み（readahead）を最大化します。
- **`.random`（`MADV_RANDOM`）**: **Layer 1 の Engram（11.52 GB）** のように 1 トークンごとに 16 箇所へ飛び飛びアクセスするテーブルでは、OS の過剰な先読みを止めることで不要な SSD I/O とページキャッシュ汚染を防ぎます。

---

## 3. `WeightStore` プロトコルによるフォーマット抽象化

`amatsubame` は Phase 1〜3 で **Safetensors（Tiny Qwen4 互換モデル）**、Phase 4 で **`unsloth/Qwen4-35B-A3B-GGUF`（Qwen4 限定 GGUF ローダー）** を扱います。

モデル推論層（`AmatsubameModel`）がファイル形式の違いを知らなくて済むよう、`AmatsubameWeights` では次の `WeightStore` プロトコルを境界にしています。

- `SafetensorsWeightStore`: 単一 `.safetensors` と複数シャード `model.safetensors.index.json`（公式 `Qwen4-35B-A3B` は 33 シャード）を透過的に統合。
- 将来の `GGUFWeightStore`（PR #13）: GGUF の独自テンソル名や分割ファイルを論理テンソル名へ正規化して同じ `WeightStore` として提供。

さらに、複数シャードの `index.json` を読む際はシャード名に `/` や `..` が含まれるパストラバーサルを拒否し、安全性を確保しています。
