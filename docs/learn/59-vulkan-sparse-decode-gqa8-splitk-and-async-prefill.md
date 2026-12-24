# 59. 4K+ スパース Decode 高速化（vec4 Indexer / Subgroup Top-K / GQA-8 Split-K）と 3 層バッファプール・非同期 Prefill パイプライン

Phase 9-4 では、`Qwen4-35B-A3B`（2× RTX 5060 Ti 16 GB・`f16` KV・両 GPU フルブースト）において課題だった **4K+ 長文スパース Decode（`d=4096`）** と **マルチ GPU チャンク Prefill（`pp256` / `pp2048` / `pp4096`）** を同時に大幅に高速化し、`pp4096` と `tg32 @ d=4096` の両方で `llama.cpp` Vulkan (`b13559`) を明確に上回りました。

また、開発中に実機 Blackwell（RTX 5060 Ti）上で踏んだ **2 つの重要な低レベル Vulkan 落とし穴**（バッファプール枯渇による `vkAllocateMemory`/`vkFreeMemory` ストームと、再利用バッファに対する `COMPUTE -> TRANSFER` 非同期 Copy Engine 競合）の原因と恒久対策も記録します。

---

## 1. 4K+ スパース Decode の 4 段階ボトルネック削減

`Qwen4-35B-A3B` の 10 層 `full_attention` は `totalKVLen > indexerBudget (2048)` で Lightning Indexer によるグループ選択（`compressRatio = 4`、`groupBudget = 512` グループ = 2,048 トークン）＋スパース Attention を実行します。

### (1) `indexer_score_groups_vec4.comp`: 128-bit コアレス 1-Warp/Group スコア算出

従来の `indexer_score_groups.comp` は 1 スレッド = 1 グループで `d = 128` を直列走査するため、ストライド読み出し（非コアレス）かつ `d=4096`（1,024 グループ）時にわずか 8 Workgroup しか起動せず、36 SM の大半が遊んでいました。

新カーネル `indexer_score_groups_vec4.comp`（Wave32・`idxHeadDim == 128`・`idxNumKVHeads == 1`・16B アライン）では以下へ刷新しました。

- **1 Workgroup = 4 ワープ（128 スレッド）= 4 グループ**（`d=4096` で **256 WG** 起動し全 36 SM を飽和）。
- 各ワープの 32 レーンが `vec4`（128-bit `LDG.E.128`）で `idxHeadDim = 128` 要素を 1 命令で完全コアレス読込。
- 共有 `groupK`（1 回読込）をレジスタに保持したまま全 `idxNumHeads`（4 ヘッド）と内積を取り `subgroupAdd` で集約するため、**`groupK` グローバル帯域を 1/4 へ削減**。

$$\text{score}(q, g) = \sum_{h=0}^{H_{\text{idx}}-1} \text{ReLU}\!\left(\sum_{d=0}^{127} q_{h,d} \cdot \bar{k}_{g,d}\right)$$

### (2) `indexer_select_groups.comp`: Wave32 並列 Subgroup Radix Top-K + Bitonic Sort

上位 `groupBudget = 512` グループを IEEE-754 順序変換キーで 4 パス Radix Top-K 抽出し、昇順 Bitonic Sort するカーネルを Wave32 向けに最適化しました。

- 各パスの 256-bin ヒストグラム累積和を 8 ワープ並列 `subgroupInclusiveAdd` + 8 要素ワープ間スキャンへ置換。
- Bitonic Sort の `j < 32` 段階を共有メモリ `barrier()` なしの `subgroupShuffleXor`（レジスタ間シャッフル）へ置換し、Workgroup バリア回数を **45 回 → 15 回** へ削減。
- 非 Wave32 環境（Lavapipe 等）向けに既存の共有メモリ経路をそのままフォールバック維持。

### (3) `gqa_attention_sparse_splitk_gqa8_stage1.comp` / `gqa_attention_splitk_gqa8_stage1.comp`: GQA-8 共有 SMEM Split-K Stage 1

従来の Split-K Stage 1 は 1 Q ヘッド = 1 Workgroup で同一 KV ヘッドを 8 回重複読み込みしていました。
PR #97 で確立した **ゼロスピル GQA-8 共有 SMEM 構造（`TILE_KV=16`・`uvec4` 128-bit・`OpVariable Function` 0 件）** を Decode 向け密・スパース Split-K Stage 1 へ適用しました。

- 同一 `kvHead` を共有する 8 Q ヘッド（8 ワープ = 256 スレッド）を 1 Workgroup へ集約し、選択トークンの `K` / `V` を 16 KiB SMEM へ 1 回だけ協調ロードして **グローバル KV 帯域を 1/8 へ削減**。
- 既存の `gqa_attention_splitk_stage2` へ無変更で接続し、最大 32 分割（`numKVHeads × numSplits = 4 × 32 = 128 WG`）で 36 SM を並列稼働。

### (4) 永続スクラッチバッファ再利用（`VulkanBackend.persistentScratchBuffer`）

毎トークン 10 層で計 40 回発生していた `sparseScores`・`sparseSelected`・`splitKPartialOut`・`splitKPartialLSE` の一時バッファ確保・解放を `VulkanBackend` 内の永続スロット（`deinit` で確実に解放）へ統合しました。

---

## 2. マルチ GPU 非同期チャンク Prefill ハンドオフ

`Qwen4Model.swift` の GPU 0 → GPU 1 連続層境界では、これまで `seqLen == 1`（Decode）のみが `AsyncStageHandoffBackend`（非同期ダウンロード＋遅延ステージングアップロード）を使用し、Prefill（`seqLen = 256`）はチャンク毎に同期 `downloadFloat32` + 8 MiB `[Float]` ヒープ確保＋`uploadFloat32` を行っていました。

本 PR では以下を追加し、Prefill チャンクでも GPU 0 実行中に GPU 1 コマンド記録と前チャンク GPU 1 実行を並列重複させました。

1. `AsyncStageHandoffBackend.submitDeferredStageNonBlocking()`（`VulkanDevice.submitDeferredBatchNonBlocking()`）を追加し、中間チャンク（`skipOutputHead == true`）末尾で遅延アップロード付きバッチを非ブロッキング投入して次スロットへ切替。
2. `VulkanDevice.recordDeferredUpload` の事前フラッシュ条件を `if batchActive || hasAnyInFlight` から `if batchActive` へ緩和し、反対スロットが前チャンクを実行中でも空きスロットへ次チャンクを先行記録できるように変更。

---

## 3. 実機デバッグで判明した 2 つの低レベル Vulkan 教訓

### 教訓 A: `.state` バッファのプール汚染と 3 層サイズ帯プール分離

当初 `d=4096` Decode で GPU 実演算は `12.99 → 11.66 ms/tok` へ短縮したにもかかわらず、6 トークン目以降に CPU 時間が急増して `18–20 ms/tok` へ落ちる現象が発生しました。さらに単一上限を 2 層（16 MiB / 96 MiB）へ変更した際には `pp64` の Decode でも同じ現象が再現しました。

`VulkanDevice` にプロファイル計測を入れたところ、GPU 0 で毎トークン **`rawAlloc = 27 (3.0 ms)`・`rawFree = 26 (4.1 ms)` = 計 `7.1 ms/tok`** の `vkAllocateMemory` / `vkFreeMemory` が発生していたことが判明しました。

- **原因**:
  1. KV キャッシュ・Indexer K 用の `.state` バッファが `isPoolable` に含まれており、`4096 → 8192` 倍増リサイズ時に解放された 4〜8 MiB の旧 KV バッファが 64 MiB プール上限を占有し、Decode 用の極小 `.storage` バッファ（4〜256 KiB）がプールへ戻れず毎回破棄・再確保されていた。
  2. `pp64` 実行時も Prefill の 512 KiB〜1 MiB バッファが 16 MiB 小容量枠を埋めてしまい、同様に Decode 用極小バッファを追い出していた。
  3. 毎トークン数十回の `vkAllocateMemory` / `vkFreeMemory` を連続ベンチマークで繰り返すと、Windows WDDM 側のメモリ管理リソースを圧迫し、連続実行時に `VIDEO_TDR_FAILURE (0x00000116, STATUS_INSUFFICIENT_RESOURCES)` を誘発するリスクもあった。
- **恒久対策（[VulkanDevice.swift](../../Sources/AmatsubameVulkan/VulkanDevice.swift)）**:
  - `.state`（倍増リサイズのみで旧サイズを再利用しない長期状態バッファ）を `isPoolable` から除外。
  - `.storage` プールを 3 つのサイズ帯へ独立分離：
    - **Tiny（`<= 256 KiB`、上限 `12 MiB`）**: Decode の全スクラッチ（計 `< 4 MiB`）を Prefill バッファから完全隔離。
    - **Medium（`512 KiB〜1 MiB`、上限 `24 MiB`）**: `pp64`/`pp128` 中間および `lm_head` 出力用。
    - **Large（`2 MiB〜64 MiB`、上限 `96 MiB`）**: 256 トークン複スロット Prefill 用。
  - これにより全コンテキスト長（`pp64`〜`pp4096`）で Decode 定常時の `rawFree = 0`・`rawAlloc = 0` を達成し、同時に Prefill の大容量スラッシングも解消して **`pp4096` が `1,521 → 1,766 tok/s`、`d=4096` Decode が `59.9 → 76.4 tok/s`** へ跳ね上がりました。

### 教訓 B: 再利用バッファに対する `COMPUTE -> TRANSFER` 非同期 Copy Engine 競合

`maxLargePoolBytes` 拡大後、`pp256/tg8` でまれに非決定的な出力トークン破損が発生しました。原因は Blackwell の非同期 Copy Engine とバッチ内バリア追跡の相互作用でした。

1. Layer 0 の `hiddenStates`（`256 × 2048 × 4 B = 2 MiB`）が Compute で読み書きされた後、別の Compute ディスパッチによって `COMPUTE -> COMPUTE` バリアが挿入され、`dirtyReadBuffers` / `dirtyWriteBuffers` がクリアされる。
2. 解放された 2 MiB バッファが `freeBufferPool[2 MiB]` 経由で直後の `DeltaNetDeviceStateBox.getOrCreate`（`uploadFloat32`、同じく `2 MiB`）に再利用される。
3. `upload` は `dirtyWriteBuffers` / `dirtyReadBuffers` のみを確認していたため、直前の `COMPUTE -> COMPUTE` バリアで消えたバッファに対して `COMPUTE -> TRANSFER` バリアを挿入せず `vkCmdCopyBuffer` を発行し、非同期 Copy Engine が実行中 Compute と競合した。

**恒久対策**:
- `upload` で `dirtyWriteBuffers` / `dirtyReadBuffers` に加えて **`slotTouchedBuffers[activeBatchSlot].contains(dstKey)`** を確認し、同一バッチ内で一度でも Compute が触れた再利用バッファへの `vkCmdCopyBuffer` 前に必ず `ALL_COMMANDS`（`MEMORY_WRITE -> MEMORY_READ | MEMORY_WRITE`）バリアを挿入。
- `download` / `beginAsyncDownload` / `downloadPair` でも、バッチ内に先行コマンドがある場合は必ず `ALL_COMMANDS` Transfer バリアを挿入して `COMPUTE -> TRANSFER` のメモリ可視性を完全保証。

---

## 4. 実機ベンチマーク結果（2× RTX 5060 Ti 16 GB・Release・クリーン条件）

`Qwen4-35B-A3B-UD-Q4_K_M`・`f16` KV・両 GPU フルブースト（診断用環境変数すべて解除）での計測結果です。

| 指標 | PR #97 (`main`) | **PR #98（本 PR）** | PR #97 比 | `llama.cpp b13559` Vulkan *(注)* |
| --- | ---: | ---: | ---: | ---: |
| モデルロード時間 | `4.18 s` | **`4.15–4.22 s`** | 同等 | 数秒台 |
| Prefill `pp256` | `1,011.2 tok/s` | **`1,205.9–1,206.8 tok/s`** (`212.1 ms`) | **`+19.3%`** | `1,344.6 tok/s` |
| Prefill `pp2048` | `1,325–1,340 tok/s` | **`1,707.7 tok/s`** (`1,199.3 ms`) | **`+28.4%`** | `1,719.4 tok/s` |
| Prefill `pp4096` | `1,521.1 tok/s` (peak `1,533.1`) | **`1,745.7–1,766.5 tok/s`** (`2,318.8 ms`) | **`+16.1%`** | `1,702.4 tok/s`（**超過**） |
| Decode `tg64` (`d=64`) | `82.10 tok/s` | **`82.12–82.24 tok/s`** (`12.16 ms/tok`) | **`+0.2%`** | `66.73–71.05 tok/s` |
| 長文 Decode `tg32 @ d=4096` | `57.5–60.1 tok/s` (`16.6–17.4 ms/tok`) | **`75.86–76.45 tok/s`** (`13.08 ms/tok`) | **`+27.2%`** | `65.43 tok/s`（**+16.8% 超過**） |

*(注: `llama.cpp b13559` Vulkan の記録は 2026-12-23 時点の値。Phase 9 項目 6 で両 GPU フルブースト条件での同条件再計測を予定しています。)*

## 5. 検証内容

- `Shaders/compile.sh && Shaders/compile.sh --check`: 全 122 SPIR-V 生成・整合性 OK、新シェーダーの `OpVariable Function` ローカルスピル 0 件確認。
- `AMATSUBAME_RUN_VULKAN_TESTS=1 AMATSUBAME_VULKAN_VALIDATION=1 VK_LAYER_VALIDATE_SYNC=1 swift test --filter "VulkanFastPathTests|VulkanQwen4ParityTests"`: 24/24 テスト通過・Validation / Sync エラー 0 件（新設テスト `testPhase9SparseDecodeGQA8SplitKAndVec4IndexerParity` を含む）。
- 実モデル `pp4096/tg4` で `AMATSUBAME_VULKAN_VALIDATION=1 VK_LAYER_VALIDATE_SYNC=1` 実行: 同期ハザード 0 件、`generatedTokens = [42583, 220, 16, 15]` 完全一致。
- クリーン条件での複数回実行で全コンテキスト長（`pp64` / `pp256` / `pp2048` / `pp4096`）のトークン出力 100% 決定論一致および `nvlddmkm` エラー 0 件を確認。
