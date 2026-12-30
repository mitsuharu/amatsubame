# 145. `FastASCIIStringMap` パイプライン探索・スタック `dispatch10/16`・`gated_deltanet_conv_step` Wave32 固定（Phase 33-1 / Milestone 28）

## 1. 背景と狙い

Phase 32 完了後の `AMATSUBAME_PROFILE=1` 実測から、1 ステップの推論（`1,000〜1,400` ディスパッチ）において CPU コマンド記録になお `3.0 ms`（`1× UD-IQ2_M seq=1`）〜 `6.5 ms/chunk`（`2× UD-Q4_K_M pp4096`）が残っており、以下の 4 要因が支配的であることが判明しました。

1. **`VulkanPipelineCache` の `Dictionary<String, VulkanComputePipeline>`**: 毎ディスパッチで Swift `String` の Unicode 正規化＋SipHash 探索が `1,000+` 回実行されていた。
2. **高頻度カーネルの個別 `lookupAllocation` ロック＆ヒープ `[VkBuffer]` 確保**: 特に Phase 32-3 で導入した `gated_deltanet_conv_step_vec4[_snap]`（30 層/step）が 10〜16 回の個別 `bufferLock` 取得＋ヒープ配列確保を行っていたほか、`gdn_rmsnorm_silu_mul`（30 層/step）・`causal_conv1d_silu` でも同様にヒープ配列確保が残っていた。
3. **非計測時の `timingLabel ?? name` 文字列参照**: `AMATSUBAME_GPU_TIMING` 無効時でも毎ディスパッチで `String` の参照カウント操作が走っていた。
4. **`requiresSubgroupSize32` の判定漏れ修正**: `gated_deltanet_conv_step_vec4[_snap]` が `name.hasPrefix("gated_deltanet_step")` に一致せず、AMD RDNA（既定 Wave64）や Intel Arc（可変 SIMD16/32）で `requiredSubgroupSize = 32` が指定されない潜在バグがあった。

## 2. 設計と実装（シェーダー変更 0・100% ビット完全一致）

- **`FastASCIIStringMap<Value>`（[VulkanFastPrimitives.swift](../../Sources/AmatsubameVulkan/VulkanFastPrimitives.swift)）**:
  - キーバイト列を単一の連続 `ContiguousArray<UInt8>` アリーナに保持し、2 の冪オープンアドレス配列＋64-bit FNV-1a ハッシュ＋`memcmp` で O(1) 検索（SipHash・Unicode 正規化・キー毎ヒープ確保を全廃）。`VulkanPipelineCache.cache` を置換し、全 167 箇所の `pipelines.pipeline(named:)` を一括高速化。
- **ゼロ確保 `dispatch10` / `dispatch16` ＆ 単一ロック `lookupBuffers`（7/10/16 バッファ）**:
  - `VulkanComputePipeline` にスタックタプル版 `dispatch10` / `dispatch16`、`VulkanDevice` に単一 `bufferLock` の `lookupBuffers`（7/10 本）・`lookupBuffers16` を追加し、`dispatchFusedGatedDeltaNetConvRecurrence`・`dispatchGDNRMSNormGateMul`・`causalConv1DSiLU` のヒープ配列確保とロック往復を撤廃。
- **非計測時 `label: String? = nil` 省略**:
  - `recordBatchedPushDispatch` / `recordBatchedCompute` の `label` を `String?` 化し、`!device.isGPUTimingEnabled` 時は `nil` を渡すよう統一。
- **`requiresSubgroupSize32` 修正**:
  - `name.hasPrefix("gated_deltanet_conv_step")` を追加し、Wave32 前提の融合 GDN カーネルを全 GPU ベンダーで安全に動作させるよう修正。

## 3. 実測パフォーマンス（RTX 5060 Ti 16 GB・Windows Release）

| 対象・指標（`f16` KV） | Phase 32-4 (`c10af8b`) | **Phase 33-1（本 PR）** | 改善 |
| --- | ---: | ---: | --- |
| `1× UD-IQ2_M seq=1` 定常 CPU 記録 (`PROFILE=1`) | `3.0 ms` (`hc 1.0, gdn 0.5, moe 1.2`) | **`1.7–1.9 ms`** (`hc 0.7, gdn 0.3, moe 0.4–0.6`) | **`-1.1 ms` (-37%!!)** |
| **`1× UD-IQ2_M` MTP `d=3 tg64`**（クリーン Release） | `113.76 tok/s` (`553.79 ms`) | **`114.48 tok/s` (`550.33 ms`, `19.65 ms/verify`)** | **`-3.46 ms`（64/64 完全一致・過去最速!!）** |
| **`2× UD-Q4_K_M` Prefill `pp4096`**（クリーン Release） | `4,014.42 tok/s` (`1,020.32 ms`, Phase 32-2) | **`4,019.68 tok/s` (`1,018.99 ms`)** | **初の 1,020 ms 切り・`llama.cpp` Vulkan 比 194.1%・過去最速!!** |

## 4. テスト・検証

- 新規 `Phase33VulkanFastDispatchTests`（`FastASCIIStringMap` 200 キー拡張・更新・接頭辞区別・`removeAll`、および `requiresSubgroupSize32` の `gated_deltanet_conv_step_vec4[_snap]` 検証）
- `AMATSUBAME_RUN_VULKAN_TESTS=1 AMATSUBAME_VULKAN_VALIDATION=1` で `Phase33VulkanFastDispatchTests` / `Phase32*` / `VulkanDeviceTests` / `VulkanQwen4ParityTests` 計 **36/36 テスト全通過**（Validation エラー 0）
- `swift format lint --strict`（変更 6 ファイル全通過）・`git diff --check`
