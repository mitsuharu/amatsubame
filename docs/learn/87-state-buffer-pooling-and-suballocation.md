# 87. 初回 Prefill 状態バッファの VRAM サブアロケーション & プール再利用

Phase 18-2 では、初回 Prefill（チャンク 1）時に GDN（30 層）および Attention KV（10 層）の状態バッファ（`.state`）を個別に `vkAllocateMemory` していたことで発生していた Windows WDDM / Linux DRM のカーネル確保遅延を解消するため、**状態バッファ専用 VRAM サブアロケータ＋完全一致プール（`VulkanStateArena`）** を実装しました。

---

## 1. 背景：なぜ `.state` バッファだけ `vkAllocateMemory` が大量発生していたのか

Qwen4-35B-A3B の推論セッション開始時（チャンク 1）には、以下のような `.state` バッファが一気に確保されます。

- **GatedDeltaNet（30 層）**: `convState`（~32 KiB × 30）＋ `ssmState`（2.0 MiB × 30） = **60 バッファ（約 61 MiB）**
- **Sparse Attention（10 層）**: `kCache` / `vCache` / `indexerKCache`（3 × 10） = **30 バッファ（初期 ~10–15 MiB）**
- **PLE / MTP 状態**: 数バッファ

合計 **90 個以上** の `.state` バッファがチャンク 1 の中で確保されます。

Phase 9-4（PR #98）で一時計算用の `.storage` バッファは 3 層プール化しましたが、`.state` バッファはあえて除外していました。理由は「KV キャッシュが倍増リサイズ（1 → 2 → 4 → 8 MiB）するたびに旧バッファが `.storage` プールへ流れ込み、Decode の高頻度スクラッチを追い出してしまうから」です。

その結果、すべての `.state` バッファが毎回個別に `vkAllocateMemory` を呼んでいました。Vulkan において `vkCreateBuffer` はユーザー空間の軽量処理（約 1 µs）である一方、**`vkAllocateMemory` は OS カーネル（Windows WDDM では DxgKrnl ioctl）を跨ぐ重い処理（約 200〜500 µs/回）** です。実際、AMD Radeon AI PRO R9700 での `AMATSUBAME_PROFILE=1` 実測では、チャンク 1 だけで `gdn=17.7–18.9 ms` + `attn=10.2–11.9 ms` = **約 29 ms（`pp64` TTFT の 33%）** を状態バッファ確保に費やしていました。

---

## 2. 設計：VRAM スラブ・サブアロケーション＋自動フラッシュ付き完全一致プール

### 2.1 `VkBuffer` は個別のまま `VkDeviceMemory` をスラブ共有する

Vulkan では、1 つの大きな `VkDeviceMemory` スラブ（`>= 8 GiB` VRAM GPU では **64 MiB**、Lavapipe や小 VRAM GPU では **16 MiB**）を確保し、その内部の重複しないアライン済み区間へ複数の `VkBuffer` を `vkBindBufferMemory(device, vkBuffer, slab.memory, offset)` でバインドできます。

```text
StateArenaSlab (64 MiB VkDeviceMemory — vkAllocateMemory 1 回)
┌─────────────┬──────┬─────────────┬──────┬────────────┬──────────────────┐
│ GDN0 ssm    │ conv │ GDN1 ssm    │ conv │ KV0 K/V/Ix │ Free Range ...   │
│ (2.0 MiB)   │ 32K  │ (2.0 MiB)   │ 32K  │ (各 256K)  │ (Best-Fit 待機)  │
└─────────────┴──────┴─────────────┴──────┴────────────┴──────────────────┘
  ^ 個別の VkBuffer ハンドルをそれぞれオフセット指定でバインド
```

この方式の大きな利点は以下の通りです。

- **シェーダー・ディスクリプタ変更ゼロ**: 各バッファは独立した `VkBuffer` ハンドルを持つため、既存の `VK_WHOLE_SIZE` バインディングや RAW/WAR バリア追跡がそのまま機能します。
- **初回コールド実行から効く**: 2× GPU 環境（片側 ~35–45 MiB）では **GPU あたり 1 回**、1× 32 GB GPU 全 40 層（~75 MiB）でも **わずか 2 回** の `vkAllocateMemory` で 90 個以上の状態バッファ確保が完了します（90+ 回 → 1〜2 回）。
- **`.storage` プールを汚染しない**: 状態専用スラブと専用プールを `.storage` プールから完全分離しています。

### 2.2 Best-Fit＋隣接結合（Coalescing）フリーリスト (`StateArenaFreeList`)

各スラブ内は、ソート済み空き区間配列を管理する `StateArenaFreeList`（Vulkan 非依存の純 Swift 構造体）で切り出します。

- **Best-Fit 選択**: `convState`（32 KiB）と `ssmState`（2 MiB）のように大小が交互に並ぶパターンでも、小サイズを最小の穴へ詰めて大きな連続領域を KV 拡張用に温存します。
- **二分探索＋前後結合（Coalescing）**: 解放時は $O(\log K)$ で挿入位置を特定し、前後の空き区間と隣接していれば即座に結合して断片化を防ぎます。
- **温存上限（`maxWarmEmptyStateSlabs = 1`）**: 完全に空になったスラブは次回セッション用に 1 枚だけ温存し、2 枚目以降の空スラブは即座に `vkFreeMemory` で OS へ返却します。

### 2.3 完全一致状態プール＋KV 倍増時の自動フラッシュ

さらに、解放されたサブアロケーション済み `.state` `VkBuffer` は、サイズ完全一致の FIFO プール（`stateFreeBufferPool`、上限 128 MiB / 小 VRAM 32 MiB）へ一時保持します。

1. **同一構成のセッション再開**: プールから即座にヒットし、`vkAllocateMemory` に加えて `vkCreateBuffer` / `vkBindBufferMemory` すら省略（0 ioctl）します。
2. **KV キャッシュ倍増時**: 既存スラブの空き区間だけでは倍増後サイズ（例: 4 MiB → 8 MiB）が収まらない場合、新規 `vkAllocateMemory` を呼ぶ前に **`flushStateBufferPoolLocked()`** を実行して未使用プール内バッファをスラブへ返却・隣接結合し、同一スラブから連続領域を取り戻します。

---

## 3. Vulkan 仕様・安全性で守った不変条件

- **`vkGetBufferMemoryRequirements` 厳守**: 各 `VkBuffer` ごとに `memReqs.memoryTypeBits`・`memReqs.size`・`max(memReqs.alignment, 256)` を必ず確認し、適合する `memoryTypeIndex` のスラブのみから切り出します。
- **共有 `VkDeviceMemory` の二重 `vkMapMemory` 禁止**: Vulkan 仕様では同一 `VkDeviceMemory` を同時に 2 回マップできません（Lavapipe や ReBAR 環境で `DEVICE_LOCAL | HOST_VISIBLE` が選ばれた際に危険）。サブアロケーションされた `.state` バッファはすべて **`isHostVisible = false`** 扱いとし、`clearBuffer`（`vkCmdFillBuffer`）および永続ステージングバッファ経由のコピーのみを行うことで、仕様違反を構造的にゼロにしています。
- **フェンス完了後の安全解放**: `.state` バッファは `releaseBuffer` 時にコマンドバッファ飛行中であれば `slotPendingReleases` へ積まれ、GPU 実行完了（`vkWaitForFences`）後にのみ `recycleOrDestroyAllocation` からプール返却／スラブ返却されます。また `deinit` では `alloc.stateArenaSuballoc == nil` のバッファのみ個別 `vkFreeMemory` し、スラブ本体を最後に 1 回だけ解放することで二重解放を完全に防いでいます。
- **超大容量バッファの上限ゲート**: 単一バッファが `16 MiB`（小 VRAM では `8 MiB`）を超える超長文 KV 等は従来通り専用 `vkAllocateMemory` を使い、解放時に即座に OS へ返却されるようにしています。

---

## 4. 実測効果（2× RTX 5060 Ti・`Qwen4-35B-A3B-UD-Q4_K_M`・クリーン Release）

- **`pp64` TTFT**: `119.63–123.11 ms` → **`106.86–112.80 ms`（最大 `-12.8 ms` / +12.0%）**
- **`pp256` TTFT**: `181.10–182.04 ms` → **`178.91–178.92 ms`（`1,430.9 tok/s`）**
- **`pp2048` Prefill**: `905.26 ms`（`2,262.3 tok/s`）→ **`888.68 ms`（`2,304.55 tok/s`, `-16.6 ms`, `llama.cpp b13559` Vulkan `2,313.5 tok/s` 比 99.6%!!）**
- **`AMATSUBAME_PROFILE=1`（計測ラン）**: チャンク 1 の CPU `gdn = 1.3 ms`、`attn = 0.3 ms` まで縮小（プールヒットで 0 `vkAllocateMemory`）。
- **AMD Radeon AI PRO R9700（WDDM 下で従来 `~29 ms` 消費）での見込み**: チャンク 1 の約 90 回の `vkAllocateMemory` が 2 回（2 回目以降は 0 回）へ激減するため、`pp64` TTFT の大幅な短縮が見込まれます。
