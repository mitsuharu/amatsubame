# 17. 非同期 DMA ステージングリングと CPU/GPU ハイブリッド MoE 実行

PR #18 では、PR #14 で作った階層オフロード基盤（`OffloadManager` / `ExpertLRUCache`）を `VulkanBackend` と `Qwen4SparseMoE` へ本統合し、**専用 Transfer Queue 上の永続マップ済み Staging Ring（非同期 DMA）** と **ホット VRAM / コールド CPU ハイブリッド MoE 実行** を実装しました。

---

## 1. なぜ永続マップ済み Staging Ring と専用 Transfer Queue が必要なのか

離散 GPU（RTX 4070）の `DEVICE_LOCAL` VRAM へホスト RAM のエキスパート重みを送る際、毎回 `vkCreateBuffer` → `vkAllocateMemory` → `vkMapMemory` → コピー → `vkDestroyBuffer` を繰り返すと、OS/ドライバのメモリ確保オーバーヘッドが PCIe 転送時間を大きく上回ってしまいます。

さらに RTX 4070 は Compute Queue（`family 0 / 2`）とは別に、**独立したハードウェア DMA コピーエンジン（`queueFamilyIndex = 1`, `VK_QUEUE_TRANSFER_BIT`）** を 2 基搭載しています。

```text
Host RAM (mmap MoE Weights)
  │  memcpy (vkMapMemory 済み・システムコール 0 回)
  ▼
VulkanStagingRing (4 スロット × 4 MiB, HOST_VISIBLE | HOST_COHERENT)
  │  Slot 0..3 をラウンドロビン + スロット単位 VkFence でバックプレッシャ制御
  │  vkQueueSubmit -> Dedicated Transfer Queue (RTX 4070 family 1)
  ▼  (VK_SHARING_MODE_CONCURRENT で所有権移行バリア不要)
GPU VRAM Hot Expert Slab Pool (DEVICE_LOCAL, ~5.5 GB / ~2,600 スラブ)
```

Lavapipe のように専用 Transfer Queue が存在しない環境では自動的に Compute Queue と同一ロックを共有するフォールバック経路へ切り替わるため、単一キュー環境でも Validation Layer エラーなし・データ競合なしで動作します。

---

## 2. MoE 3 モード実行（常駐 / VRAM LRU + DMA / ハイブリッド CPU-GPU）

`Qwen4SparseMoE` に `MoEOffloadContext(offloadManager:, cpuFallbackBackend:)` を渡すと、起動時にエキスパート重みを一切 VRAM へ展開せず、推論時に 1 エキスパート単位（`gate_up_proj` + `down_proj` を連結パック）で以下の 2 戦略を切り替えられます。

1. **`.dmaToVRAM` / `.dmaWithCPUFallback`（VRAM スラブ LRU + DMA）**:
   - Router で選ばれた Top-K エキスパートが VRAM スラブにあれば即座に GPU 実行（キャッシュヒット）。
   - ミスした場合は `VulkanStagingRing` 経由で空スラブ（またはピン 0 の LRU 末尾スラブ）へ DMA 転送して GPU 実行し、次トークン以降のヒット率を高めます。
2. **`.hybridCPUFallback`（ホット VRAM + コールド CPU 協調実行）**:
   - 頻出エキスパートを `preloadExpert` で VRAM スラブへ事前常駐させます。
   - 推論中にコールドエキスパートが選ばれた場合は **PCIe 重量転送（約 2.1 MB）を一切行わず**、ホスト側の `CPUBackend`（Ryzen 7 5700X）で直接 GEMV を計算し、出力ベクトル（`[2048]` = わずか 8 KB）だけを合算します。

---

## 3. 実機検証結果（Lavapipe & RTX 4070）

`VulkanOffloadIntegrationTests` により、Tiny Qwen4（4 層 × 8 = 32 エキスパート）に対してわずか **4 スラブ（全体の 12.5%）** しか VRAM を与えない厳しい条件でも、

- **VRAM LRU + DMA モード**: 退避・再ロードを高頻度発生させながら PyTorch Golden と `< 1e-4` 一致、4 ステップ生成 `[45, 169, 47, 135]` 完全一致。
- **ハイブリッド CPU/GPU モード**: 事前ロードしたホットエキスパートを RTX 4070 VRAM で実行しつつコールドを CPU で実行し、追加 DMA ゼロで PyTorch Golden と `< 1e-4` 一致・トークン列完全一致。

の両方を Validation Layer エラー 0 で確認しました。
