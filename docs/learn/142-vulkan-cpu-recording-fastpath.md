# 142. Vulkan CPU コマンド記録・バッファプール管理の高速化（Phase 32-2 / Milestone 27）

## 1. 背景と狙い

Phase 32-1 完了後の `AMATSUBAME_PROFILE=1` 実測から、RTX 5060 Ti 16 GB（Windows）において GPU 実行だけでなく **CPU 側の Vulkan コマンド記録および一時バッファ確保／解放** が 1 ステップあたり数ミリ秒（`1× UD-IQ2_M pp64` で `6.3 ms`、`2× UD-Q4_K_M pp4096` で `3.6 ms/chunk`）を占めていることが判明しました。

1 ステップの推論（40 層）ではおよそ `1,000〜1,400` 回の Compute Dispatch と数百回の一時バッファ取得／返却が走りますが、従来コードではその全回で以下のホットパス負荷が発生していました。

1. **`Foundation.NSLock` のロック往復**: Windows 環境の `NSLock` は動的ディスパッチ・Objective-C/Foundation ランタイムラッパーを経由するため、1 ステップ数千回の取得／解放で無視できない CPU オーバーヘッドを生んでいました。
2. **Swift `Set<UInt>`（SipHash）によるスロット内バッファ重複チェック**: 毎ディスパッチのバインディング（平均 3〜6 本）ごとに `slotTouchedBuffers[slot].insert(bufKey)` で SipHash 計算とハッシュテーブル探索を行っていました。
3. **Swift `Dictionary<UInt64, BufferAllocation>`（SipHash）によるバッファ管理**: `allocations[id]` の参照・挿入・削除が、全バッファ確保／解放・全ディスパッチ・全メモリコピーで毎回ハッシュ計算を行っていました。
4. **Swift `Dictionary<Int, PooledBufferBucket>` によるプール検索**: 2 の冪バケットサイズ（`4 KiB`〜`128 MiB`）に対して辞書ハッシュ探索をしていました。
5. **毎ディスパッチの `VkWriteDescriptorSet` 構築＋冗長な `vkCmdBindPipeline`**: `recordBatchedPushDispatch` で毎回 2 本の `withUnsafeTemporaryAllocation` を呼び、`VkWriteDescriptorSet`（64 B × バインディング数）をゼロ初期化・再設定し、直前と同一パイプラインでも毎回 `vkCmdBindPipeline` を発行していました。

## 2. 設計と実装（シェーダー変更 0・100% ビット完全一致）

新規ファイル [VulkanFastPrimitives.swift](../../Sources/AmatsubameVulkan/VulkanFastPrimitives.swift) へ純 Swift の軽量プリミティブを集約し、`VulkanDevice` / `VulkanPipeline` / `VulkanKernelDispatcher` のホットパスを置換しました。

### 2.1 `VulkanFastLock`（OS ネイティブ薄型排他制御）

- **Windows**: `WinSDK.SRWLOCK`（`InitializeSRWLock` / `AcquireSRWLockExclusive` / `ReleaseSRWLockExclusive`、1 ポインタ幅・非競合時ユーザー空間アトミック CAS のみ）
- **Linux**: `Glibc.pthread_mutex_t`（`PTHREAD_MUTEX_INITIALIZER` / `pthread_mutex_lock` / `pthread_mutex_unlock`）
- **macOS**: `os_unfair_lock`（`os_unfair_lock_lock` / `os_unfair_lock_unlock`）
- `VulkanDevice` の `queueLock` / `bufferLock` / `transferQueueLock` / `profileLock` / `iqGridLock`、および `VulkanPipelineCache.lock` / `VulkanKernelDispatcher.lock` をすべて移行しました。

### 2.2 `FastUIntSet`（Fib ハッシュ開番地セット）

- `slotTouchedBuffers[0/1]`（`VkBuffer` ポインタ `UInt` の重複登録判定）専用のインライン開番地ハッシュテーブルを実装。
- 0 を空センチネルとし、乗算 Fibonacci ハッシュ（`key &* 0x9E37_79B9_7F4A_7C15 >> shift`）＋線形探査で SipHash を完全撤廃。負荷率 50% 到達時に自動で 2 倍拡張します。`removeAll(keepingCapacity: true)` は確保済み配列のゼロ埋めのみで再確保ゼロです。

### 2.3 `AllocationSlotTable<Value>`（世代付き O(1) スロット配列）

- `VulkanDevice.allocations` を `Dictionary<UInt64, BufferAllocation>` から世代付き配列テーブルへ置換しました。
- ID は `(generation << 32) | slotIndex` の 64-bit 整数。空きスロットはフリーリストで O(1) 再利用し、解放時に `generation` をインクリメントするため、万一の stale ID・二重解放も安全に検出して `nil` を返します。

### 2.4 固定長 16 バケット `freeBufferPoolBuckets`

- プール対象バッファサイズ（`4 KiB = 2^12`〜`128 MiB = 2^27` の 2 の冪）に対し、`trailingZeroBitCount - 12` で O(1) インデックス算出（`freePoolBucketIndex(forPowerOfTwoBytes:)`）する 16 要素配列へ置換し、プール探索からハッシュ計算を排除しました。

### 2.5 事前初期化 `VkWriteDescriptorSet` テンプレート ＆ 冗長 `vkCmdBindPipeline` スキップ

- `VulkanDevice` 上に最大 32 バインディング分の `pushDescInfos`（`VkDescriptorBufferInfo`）と `pushDescWrites`（`VkWriteDescriptorSet`）を事前初期化して保持。`queueLock` 下の `recordBatchedPushDispatch` では `pushDescInfos[idx].buffer = buffers[idx]` の 1 フィールド上書きのみで `vkCmdPushDescriptorSetKHR` を直接発行します（`withUnsafeTemporaryAllocation` 2 回と 64 B 構造体の毎ディスパッチ再構築を撤廃）。
- `lastBoundPipeline: VkPipeline?` をバッチ単位で追跡し、直前と同一のパイプラインなら `vkCmdBindPipeline` 呼び出しをスキップします（バッチ開始・サブミット・非バッチ記録経路で必ず `nil` へリセット）。

## 3. 実測パフォーマンス（RTX 5060 Ti 16 GB・Windows Release・クリーン条件）

### 3.1 `AMATSUBAME_PROFILE=1` CPU コマンド記録時間

| 対象 | Phase 32-1 (`aa0a51e`) | **Phase 32-2（本 PR）** | 改善 |
| --- | ---: | ---: | ---: |
| `1× UD-IQ2_M pp64` CPU 記録 (`ple+hc+gdn+attn+moe`) | `6.3 ms` | **`4.1 ms`** | **`-2.2 ms` (-35%!!)** |
| `1× UD-IQ2_M MTP d=3 tg16` (`PROFILE=1`) | `162.76 ms` (`92.16 tok/s`) | **`158.44 ms` (`94.67 tok/s`)** | **`-4.32 ms`（16/16 完全一致）** |
| `2× UD-Q4_K_M pp4096 q8` チャンク 0 CPU 記録 | `3.6 ms` | **`2.7 ms`** | **`-0.9 ms` (-25%)** |

### 3.2 クリーン Release ベンチマーク（7 項目すべて過去最速更新!!）

| 構成・指標（`f16` KV・クリーン Release） | 従来最速（Phase 31-3/4 等） | **Phase 32-2（本 PR）** | 改善・備考 |
| --- | ---: | ---: | --- |
| **`1× UD-IQ2_M` Decode `tg64 @ d=64`** | `107.89 tok/s` (`9.27 ms/tok`, `583.93 ms`) | **`114.28 tok/s` (`8.75 ms/tok`, `551.29 ms`)** | **`+6.39 tok/s` (+5.92%・`-32.64 ms`・初の 110 超 & 9 ms 切り!!)** |
| **`1× UD-IQ2_M` Prefill `pp64`** | `1,482.88 tok/s` (`43.16 ms`) | **`1,504.73 tok/s` (`42.53 ms`)** | **単機初の 1,500 tok/s 突破!!** |
| **`1× UD-IQ2_M` Prefill `pp256`** | `2,652.64 tok/s` (`96.51 ms`) | **`2,704.68 tok/s` (`94.65 ms`)** | **`-1.86 ms`・単機初の 2,700 tok/s 超 & 95 ms 切り!!** |
| `1× UD-IQ2_M` Prefill `pp2048` | `2,899.06 tok/s` (`706.44 ms`) | **`2,897.80 tok/s` (`706.74 ms`)** | 同等維持（100% ビット一致） |
| **`2× UD-Q4_K_M` Prefill `pp64`** | `1,088.86 tok/s` (`58.78 ms`) | **`1,089.15 tok/s` (`58.76 ms`)** | **`llama.cpp` Vulkan 比 139.8%・過去最速!!** |
| **`2× UD-Q4_K_M` Prefill `pp2048`** | `4,551.60 tok/s` (`449.95 ms`) | **`4,556.49 tok/s` (`449.47 ms`)** | **`llama.cpp` Vulkan 比 196.9%・過去最速!!** |
| **`2× UD-Q4_K_M` Prefill `pp4096`** | `4,002.06 tok/s` (`1,023.47 ms`) | **`4,014.42 tok/s` (`1,020.32 ms`)** | **`llama.cpp` Vulkan 比 193.9%・過去最速!!** |
| `2× UD-Q4_K_M` Decode `tg64 @ d=64`（同日 A/B） | `85.30 tok/s` (`738.58 ms`) | **`87.16 tok/s` (`722.80 ms`)** | **`-15.78 ms` (+2.2%)** |

## 4. テスト・検証

- 新規 `Phase32VulkanFastPrimitivesTests`（`FastUIntSet` 挿入・重複・拡張・クリア、`AllocationSlotTable` 世代検証・二重解放保護、`VulkanFastLock` 8 スレッド並行ストレステスト、`freePoolBucketIndex` 境界値テスト）
- `AMATSUBAME_RUN_VULKAN_TESTS=1 AMATSUBAME_VULKAN_VALIDATION=1` で `Phase32VulkanFastPrimitivesTests` / `VulkanDeviceTests` / `VulkanQwen4ParityTests` 計 29 テスト全通過（Vulkan Validation エラー 0）
- `swift format lint --strict`（変更 8 ファイル全通過）・`git diff --check`
