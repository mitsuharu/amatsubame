# 45. Vulkan Decode 最適化：融合 HC Up+SigmoidMulMean・`vec4` 2-col Q8_0・2 段並列 Argmax・ホスト記録ゼロ確保化

本ドキュメントでは、PR #71 で実装した **Decode（`seqLen == 1`）特化の Vulkan カーネル最適化とホストコマンド記録最適化** の数式・GPU マイクロアーキテクチャ上の設計意図・実機 A/B 計測から得た教訓を解説します。

---

## 1. Decode ボトルネックの構造（2× RTX 5060 Ti 16 GB）

`Qwen4-35B-A3B`（`UD-Q4_K_M`）では 1 トークン生成あたり約 **3.10 GB** の重み（非 MoE `Q8_0` 約 2.44 GB + アクティブ 8/256 MoE エキスパート約 0.66 GB）を読み出します。2 枚の RTX 5060 Ti（GDDR7 448 GB/s・36 SM/GPU）で連続層分割（GPU 0: `0..<20` 層、GPU 1: `20..<40` 層 + `lm_head`）すると、Decode 実行はメモリ帯域律速とホスト／同期オーバーヘッドの合算で決まります。

PR #70 時点のプロファイルでは、以下の 4 点が明確なボトルネックでした。

1. **`linear_q8_0[2048×4096]`（40 回/tok）**: 重み総量は 356 MB（理論下限 0.80 ms）なのに実測 3.04 ms（帯域効率 26%）。入力 `x` が `float` スカラー 8 回ロード（`LDG.E.32` × 8）になっており、さらに `outFeatures = 2048` で 512 WG を起動していたため、RTX 5060 Ti（36 SM × 12 WG/SM = **432 WG/wave**）をわずかに超えて **80 WG の端数ウェーブ**（ウェーブ量子化損失）が発生していた。
2. **Hyper-Connection Up 射影（`[8192×256]` × 81 回/tok）+ `hc_sigmoid_mul_reduce`**: 毎層 2 回 + 最終 `finalMixer` の計 81 回、`linear_q8_0[8192×256]` で 32 KB の中間バッファ `upRaw` を書き出し、フルパイプラインバリアを挟んで `hc_sigmoid_mul_reduce` で読み戻していた。
3. **Greedy 推論・ベンチマークの 970 KB ロジット転送**: `ModelBenchmark.run` と `Qwen4Model.generate`（Greedy 時）が `forwardLastTokenLogits` 経由で `248,320 × 4 B = 970 KB` を毎トークン PCIe ダウンロードし CPU 走査していた。また既存 `argmax_rows.comp` は `groupCountX = 1`（1 WG = 256 スレッドのみ）で 248,320 要素を直列走査していた。
4. **CPU コマンド記録オーバーヘッド（~850 ディスパッチ/tok）**: 毎ディスパッチで `[VkBuffer]` 配列確保・クロージャ確保・`bufferLock` の 3〜4 回個別取得・`Set<UInt>` ハッシュ計算・`Array.removeFirst()` の O(N) シフトが発生していた。

---

## 2. 融合 Hyper-Connection `Up + SigmoidMulMean`（`hc_up_sigmoid_mul_mean_q8_0.comp`）

### 数式

Hyper-Connection の入力混合は、低ランク活性化 $x \in \mathbb{R}^{256}$（`downAct`）とストリーム正規化済み隠れ状態 $n \in \mathbb{R}^{S \times H}$（`normed`、$S = 4, H = 2048$）から次を計算します。

$$
u_{s, d} = \sum_{k=0}^{K-1} x_k \, W^{(s)}_{d, k}, \qquad
y_d = \frac{1}{S} \sum_{s=0}^{S-1} \sigma(u_{s, d}) \cdot n_{s, d}
$$

### 設計意図（共有メモリ 0・`barrier()` 0・レジスタ常駐再利用）

- 1 ワープ（32 レーン）が 1 出力次元 $d$ の全 $S$ ストリーム（$s = 0, \dots, S-1$）を連続計算します（`local_size = (32, 4, 1)`、`groupCountX = ceil(H / 4) = 512`）。
- `Qwen4-35B-A3B` の `inFeatures = 256`（Q8_0 8 ブロック = 4 ペア = 32 レーンちょうど 1 周）では、各レーンが `vec4` 128-bit ロードで `x0, x1` を **1 回だけレジスタへ読み込み**、全 4 ストリームで使い回します。
- **共有メモリと `barrier()` を一切使わない** ため、SM 占有率と隣接カーネルのオーバーラップを損ないません（4 ストリーム一括アンロールプリフェッチも実測比較しましたが、レジスタ圧増で `0.98 ms → 1.10 ms` へ悪化したため、低レジスタ圧の 1 ストリームループを採用しました）。
- 1 トークンあたり **81 個の中間 `upRaw` バッファ（計 2.56 MB）・81 回のディスパッチ・81 回のフルパイプラインバリア** を完全に撤廃しました。
- Prefill（`seqLen >= 16`）では既存の `VK_KHR_cooperative_matrix` Tensor Core 経路の方が高速なため、`seqLen <= 4`（Decode + MTP 検証）に限定して融合カーネルを起動します。

---

## 3. `vec4` 128-bit 入力ロード & 2-col/warp `linear_q8_0_2col_vec4`

### 3.1 `LDG.E.128` による LSU 負荷 4 分の 1 化

`linear_q8_0.comp` と `linear_q8_0_vec1.comp` に `#ifdef VEC4_INPUT` 経路を追加し、`input.byteOffset % 16 == 0` 時は `vec4 xData4[]` から 128-bit ロード（`LDG.E.128`）を行います（非 16 バイト整列スライスは従来スカラー版へ自動フォールバック）。

- 1 イテレーション（64 要素）あたりの入力 `x` ロード命令が **8 回 → 2 回** へ削減され、GPU 0 の `linear_q8_0[2048×4096]`（20 回）だけで **`1.52 ms → 0.79 ms`（1.92× 高速化）** を達成しました。

### 3.2 ウェーブ量子化（Wave Quantization）解消の 2-col/warp カーネル

RTX 5060 Ti は 36 SM、1 SM あたり最大 48 ワープ（128 スレッド WG なら 12 WG/SM）のため、1 フルウェーブは $36 \times 12 = 432$ WG です。

- 4 列/WG（`linear_q8_0_vec4`）で `outFeatures = 2048` を実行すると **512 WG** となり、第 1 ウェーブ（432 WG）の後に **80 WG だけの端数第 2 ウェーブ** が発生します。
- `linear_q8_0_2col_vec4.comp` は 1 ワープで隣接 2 出力列（1 WG = 8 出力列）を計算することで **256 WG（単一ウェーブ、7.11 WG/SM）** へ収め、さらに 1 回の `x0, x1` ロードを 2 出力列で再利用します。

### 教訓：三項演算子内の非一様 `subgroupShuffle`

GLSL で `(qIdx == 7u) ? w8 : subgroupShuffle(u0, nextLane)` のように分岐・三項演算子内へ `subgroupShuffle` を書くと、`qIdx == 7` のレーン（7, 15, 23, 31）がシャッフルに参加せず、隣接レーン（6, 14, 22, 30）が未定義値を読んでトークン分岐を引き起こします。**必ず全 32 レーンが一様に `uint nextU0 = subgroupShuffle(u0, nextLane);` を実行した後に三項選択を行う** 必要があります。

---

## 4. 2 段階並列 GPU Argmax と `forwardLastTokenGreedy`

- 248,320 語彙に対して `argmax_rows_stage1.comp`（128 WG × 256 スレッド = 32,768 スレッド並列走査）→ `argmax_rows_stage2.comp`（1 WG 最終集約）の 2 段階並列リダクションを実装しました（`cols >= 4096` で自動選択、NaN スキップ・同値時最小インデックス採用で `TokenSampler.argmax` と厳密一致）。
- `Qwen4Model.forwardLastTokenGreedy` を追加し、`ModelBenchmark.run` と `Qwen4Model.generate`（`temperature == 0 || topK == 1`）から呼び出すことで、GPU 1 からの PCIe ダウンロード量を **`970 KB → 4 バイト`（242,500 分の 1）** へ削減しました。

---

## 5. ホストコマンド記録ホットパスのゼロ確保化

- **`recordBatchedPushDispatch`（`VulkanDevice.swift`）**: `VK_KHR_push_descriptor` 有効時にスタック上の `UnsafeBufferPointer<VkBuffer>`（`dispatch2`/`dispatch3`/`dispatch4`）を直接受け取り、`[VkBuffer]` 配列と `flushCallback` クロージャのヒープ確保を撤廃しました。
- **線形配列によるハザード追跡**: バリア間の未同期バッファ数は通常 1〜8 個のため、`Set<UInt>`（SipHash）を `[UInt]` 線形走査へ置換し、`slotTouchedBuffers` への二重挿入も除去しました。
- **O(1) FIFO バッファプール & ロック統合**: `PooledBufferBucket`（`head` インデックス方式）で `Array.removeFirst()` の O(N) シフトを解消し、`releaseBuffer` を単一の `queueLock -> bufferLock` 獲得へ統合、`lookupBuffers` で 2〜4 バッファを 1 回の `bufferLock` でまとめて解決します。
- **`kickPendingWork()` 位置の教訓**: 早期キックを `layer 2` へ早めたところ、GPU 0 の先頭 3 層実行（~0.87 ms）が残り 17 層の CPU 記録（~1.49 ms）より先に終わってインターバッチ GPU バブルが発生しました。`layer 4`（5 層・~1.45 ms）を維持することで `gpu=0 waitMs` が `4.95 ms → 4.49 ms` へ短縮されました。

---

## 6. 2× RTX 5060 Ti 実機 A/B 実測結果

同一マシン状態（GPU 0: `2872 MHz`、GPU 1: WDDM 省電力クロック `1522 MHz` 張り付き状態）で Release ビルド・診断環境変数 OFF でのクリーン A/B 比較を行いました。

| 指標（`Qwen4-35B-A3B` UD-Q4_K_M / `64/64`） | PR #70 ベースライン | **PR #71（本 PR）** | 改善 |
| --- | ---: | ---: | ---: |
| 通常 Decode `f32` KV（壁時計） | 50.96 tok/s (`19.62 ms/tok`) | **57.70 tok/s** (`17.33 ms/tok`, 2 回平均 `57.05 tok/s`) | **`-2.29 ms/tok`（+13.2%）** |
| MTP 投機的 Decode（`draft=3`） | — | **87.85 tok/s** (`11.38 ms/tok`, 受諾率 95.83%, `3.56 tok/step`) | — |
| GPU 0 合計 GPU 時間（`2872 MHz`・`AMATSUBAME_GPU_TIMING=1`） | 6.65 ms | **5.78 ms** | **`-0.87 ms`（-13.1%）** |
| GPU 0 `waitMs`（`AMATSUBAME_PROFILE=1`） | 4.95 ms | **4.49 ms** | **`-0.46 ms`（-9.3%）** |
| GPU 0 `linear_q8_0[2048×4096]`（20 回） | 1.52 ms | **0.79 ms**（`vec4`）+ 2-col 端数ウェーブ解消 | **1.92× 高速化** |
| GPU 0 HC Up+Sigmoid（40 回） | 1.29 ms（非融合） | **0.98 ms**（融合・81 バッファ/バリア撤廃） | **1.32× 高速化** |
| GPU 1 `downloadKB` / tok | 970.000 KB | **0.004 KB**（4 バイト） | **242,500 分の 1** |
| 生成トークン決定論性（通常 `f32`） | `[82, 13, 198, 760, ...]` | `[82, 13, 198, 760, ...]` | **100% ビット一致** |
