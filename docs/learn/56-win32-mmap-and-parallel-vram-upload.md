# 56. Win32 真の `MapViewOfFile`・ダブルバッファリング VRAM ストリーミング・マルチ GPU 並列ロード

## 1. 背景と課題（なぜ 2× RTX 5060 Ti でモデル読み込みが 43〜54 秒もかかっていたのか）

Phase 8 の Vulkan 同士実機比較（[docs/performance.md](../performance.md)）では、推論速度が `llama.cpp` Vulkan に肉薄する一方、**2× RTX 5060 Ti 全常駐（21.71 GiB）のモデル読み込み時間が `43.4〜54.7 s`（実効約 0.4 GiB/s）** と極端に遅い課題が残っていました（同じ 32.76 GiB GGUF を開く Ubuntu Linux 環境では `1.31〜1.37 s`）。

Windows 上でのロード中メモリ・GPU 使用率を直接計測したところ、次の 3 つのボトルネックが複合していたことが判明しました。

1. **Windows での `Data(contentsOf:options:.mappedIfSafe)` による 32.76 GiB 全量ヒープコピー**
   - `Sources/AmatsubameWeights/MappedFile.swift` は Linux/macOS で `mmap(2)` を使う一方、Windows では `Data(contentsOf: url, options: .mappedIfSafe)` を呼んでいました。
   - Windows 版 Swift Foundation では `.mappedIfSafe` が真の仮想メモリマッピングにならず、`malloc` + `ReadFile` で **32.76 GiB 全量をプライベートヒープ RAM へ丸ごとコピー** していました（GPU VRAM へ 1 バイトも送る前に `PrivateMemorySize64` が `22〜33 GiB` へ膨張し、ページファイルとディスク帯域を圧迫）。
   - さらにホスト側のみで使用する 10 GiB 超の埋め込みテンソル（`per_layer_token_embd` 等）まで起動時に全量コピーされていました。
2. **16 MiB 超の大容量テンソルでのテンソル毎同期ステージング確保・破棄**
   - `VulkanDevice.upload(_:to:offset:)` は 16 MiB 超のテンソル（MoE エキスパート群 170〜370 MiB × 80 本、`lm_head` 540 MiB）ごとに、`flushPendingCommands()` → 巨大ステージング `vkCreateBuffer` / `vkAllocateMemory` → 単スレッド `memcpy` → 同期 `vkCmdCopyBuffer` + `vkWaitForFences` → `vkDestroyBuffer` / `vkFreeMemory` を直列実行していました。
   - CPU `memcpy` 中は GPU PCIe DMA が完全停止し、DMA 中は CPU が完全停止するパイプラインバブルが発生していました。
3. **2× GPU 間の直列ロード**
   - `Qwen4Model.init` は `0..<40` 層を単一ループで直列に読み込んでいたため、GPU 0（`0..<22` 層・10.90 GiB）の転送中は GPU 1 が完全待機し、GPU 1（`22..<40` 層 + `lm_head` + `MTP`・10.81 GiB）の転送中は GPU 0 が完全待機していました。

---

## 2. 設計と実装

### 2.1 Win32 `CreateFileW` + `CreateFileMappingW` + `MapViewOfFile`（`MappedFile.swift`）

Windows (`#elseif os(Windows)`) で `WinSDK` を直接呼び出し、POSIX `mmap(PROT_READ, MAP_PRIVATE)` と等価な読み取り専用メモリマップを実装しました。

- `CreateFileW`: `GENERIC_READ`、`FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE`、`FILE_FLAG_SEQUENTIAL_SCAN` で開き、他プロセスとの共有競合を防ぎつつ OS のシーケンシャル先読みを有効化。
- `GetFileSizeEx`: 64-bit ファイルサイズを取得し、0 バイトファイルは POSIX 側と同様にマップせず空バッファとして安全に扱う。
- `CreateFileMappingW(PAGE_READONLY)` + `MapViewOfFile(FILE_MAP_READ)`: 仮想アドレス空間へ O(1) でマッピングし、プライベートヒープ RAM 消費を **32.76 GiB → 0 B** へ削減。
- `deinit` で `UnmapViewOfFile` → `CloseHandle(mappingHandle)` → `CloseHandle(fileHandle)` の順に確実に解放。

### 2.2 64 MiB 永続マップ済みダブルバッファリング・ストリーミング転送（`VulkanDevice.swift`）

`VulkanDevice.upload` の 16 MiB 境界分岐を廃止し、サイズを問わず永続マップ済みダブルバッファリング・ステージング経由でストリーミング転送する単一経路へ統合しました。

- 16 MiB 超の大容量転送が入ると、永続マップ済みステージングバッファを **64 MiB（2 スロット × 32 MiB）** へ 1 度だけ拡張（小容量モデルやテストでは従来の 32 MiB を維持）。
- 32 MiB スロットが満杯になると、従来の全同期 `flushBatchLocked()` ではなく **`submitActiveBatchNonBlockingLocked()` + スロット切替（`activeBatchSlot = 1 - activeBatchSlot`）** を行います。
- これにより、スロット A が PCIe DMA（`vkCmdCopyBuffer`）で VRAM へ転送している裏で、CPU がスロット B へ次チャンク 32 MiB を `memcpy` する完全パイプライン重複を実現します。

$$\text{Time}_{\text{serial}} = \sum_{i} \left(T_{\text{alloc},i} + T_{\text{memcpy},i} + T_{\text{DMA},i} + T_{\text{free},i}\right)$$

$$\text{Time}_{\text{pipelined}} \approx \sum_{c} \max\!\left(T_{\text{memcpy},c},\; T_{\text{DMA},c}\right)$$

### 2.3 マルチ GPU バックエンド単位の並列ロード（`Qwen4Model.swift`）

`secondaryMoEBackends.isEmpty` かつ `layerBackends` が 2 台以上の独立バックエンドへ連続層分割されている場合、バックエンド ID ごとにワーカースレッドを起動して並列ロードします。

- GPU 0 ワーカー: `layers 0..<22` をロードし、末尾で `kickPendingWork()` を発行。
- GPU 1 ワーカー: `layers 22..<40` + `finalMixer` + `lmHead` + `mtp` を同時にロードし、末尾で `kickPendingWork()` を発行。
- 読み取り専用かつ不変の `MappedFile` / `GGUFWeightStore` はロック不要で複数スレッドから安全に同時読み取りでき、2 本の独立 PCIe リンクを同時に稼働させます。
- 進捗コールバック `onProgress` はロック保護された完了カウンタ経由で単調に通知します。

---

## 3. 実測結果（Windows・2× RTX 5060 Ti 16 GB・`Qwen4-35B-A3B-UD-Q4_K_M` 21.71 GiB）

| 指標 | 変更前 (`main`) | 変更後 (PR #95) | 改善率 |
| --- | ---: | ---: | ---: |
| モデルロード時間 `load_ms`（定常・OS ページキャッシュ温存時） | `54,720.29 ms`（54.7 s） | **`6,317.42 ms`（6.32 s）** | **8.66× 高速化** |
| コールド起動初回 `load_ms`（ディスク読み出し込み） | `54,720.29 ms` | `30,490.19 ms` | 1.79× 高速化 |
| ロード時プライベートヒープ RAM 消費 | `~22〜33 GiB`（全量ヒープコピー） | **実質 0 GiB**（OS ファイルキャッシュ共有） | **-32 GiB 削減** |
| 実効エンドツーエンド転送帯域（デバイス初期化＋21.71 GiB 転送込み） | `~0.40 GiB/s` | **`3.44 GiB/s`** | **8.6×** |
| 推論出力（`generated_tokens`） | `[220, 188, 188, 188]` | **`[220, 188, 188, 188]`** | **100% ビット一致** |
