# 14. Vulkan Compute の初期化・Capability 判定・メモリ転送

PR #15 では、`CVulkan`（システムライブラリ `libvulkan` バインディング）と `AmatsubameVulkan` の中核 `VulkanDevice` を実装し、GitHub Actions CI のソフトウェア Vulkan（**Lavapipe**）と手元の **RTX 4070 実機** の両方で動作する基盤を構築しました。

---

## 1. Vulkan 初期化のパイプライン

Vulkan は OpenGL / CUDA と異なり、暗黙のグローバル状態を持ちません。明示的に以下の順序でハンドルを構築し、`deinit` では**厳密な逆順**で破棄します（順序が逆転すると `VK_LAYER_KHRONOS_validation` が即座にエラーを報告します）。

```text
VkInstance (Vulkan 1.2 + 任意の Validation Layer)
  └─ VkPhysicalDevice (GPU 列挙・スコアリング・Capability 判定)
       └─ VkDevice (論理デバイス + Compute Queue)
            ├─ VkCommandPool (コマンドバッファ確保プール)
            ├─ VkFence (CPU-GPU 同期フェンス)
            └─ VkBuffer + VkDeviceMemory (DEVICE_LOCAL / HOST_VISIBLE)
```

---

## 2. Capability 判定と 4 段階 `KernelTier`

`VulkanDevice` は起動時に以下 3 つの API で GPU の能力を自動検出します。

1. `vkEnumerateDeviceExtensionProperties`:
   - `VK_KHR_shader_float16_int8` / `VK_KHR_shader_bfloat16`
   - `VK_KHR_cooperative_matrix`（Tensor Core 相当の行列積拡張）
   - `VK_EXT_shader_float8`（Ada Lovelace / RDNA 4 以降のネイティブ FP8）
2. `vkGetPhysicalDeviceProperties2` + `VkPhysicalDeviceSubgroupProperties`:
   - 実際の **Subgroup サイズ**（RTX 4070 では 32、Lavapipe AVX2 では 8）を取得し、将来の Warp/Subgroup リダクションの前提にします。
3. `vkGetPhysicalDeviceMemoryProperties`:
   - `VK_MEMORY_HEAP_DEVICE_LOCAL_BIT` ヒープの合計を `vramBytes` として取得します。

これにより、**同じバイナリ**が CI の Lavapipe では `.baselineCompute`、RTX 4070 実機では `.nativeFP8` を自動選択できます。

---

## 3. `DEVICE_LOCAL` と Staging 転送の使い分け

離散 GPU（RTX 4070）と統合メモリ / Lavapipe ではメモリ種別が異なります。

| メモリ種別 | RTX 4070 での挙動 | Lavapipe での挙動 |
| --- | --- | --- |
| `HOST_VISIBLE \| HOST_COHERENT`（`.staging`） | PCIe 経由で CPU から `vkMapMemory` 可能 | システム RAM を直接 `vkMapMemory` |
| `DEVICE_LOCAL`（`.storage` / `.weights`） | GPU 専用 GDDR6X（CPU から直接マップ不可） | CPU RAM がそのまま `DEVICE_LOCAL \| HOST_VISIBLE` |

`VulkanDevice` は確保したメモリ型の `propertyFlags` を記録し、

- `HOST_VISIBLE | HOST_COHERENT` の場合は直接 `vkMapMemory` + コピー
- 純粋な `DEVICE_LOCAL` の場合は一時 Staging バッファへ書き込んで `vkCmdCopyBuffer` で GPU VRAM へ DMA 転送（`vkWaitForFences` で完了待ち）

を自動選択します。これにより、PR #16 以降の Compute Shader は RTX 4070 の高速 GDDR6X 帯域（504 GB/s）をそのまま活用できます。

---

## 4. Lavapipe による GPU なし CI 検証

Ubuntu 26.04 の `mesa-vulkan-drivers` に含まれる **Lavapipe**（`lvp_icd.json`）は、Vulkan 1.4 準拠のソフトウェア実装です。`VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json` と `VK_LAYER_KHRONOS_validation` を併用することで、GPU のない GitHub Actions ランナー上でも毎 PR で Vulkan の API 呼び出し・メモリリーク・SPIR-V 実行結果を自動検証できます。
