import Dispatch
import Foundation
import Testing

#if canImport(CVulkan)
  @testable import AmatsubameVulkan

  @Suite("Phase 32-2 Vulkan CPU Recording Fast Primitives Tests")
  struct Phase32VulkanFastPrimitivesTests {
    @Test("FastUIntSet が挿入・検索・自動リサイズ・0 キー無視・removeAll を正しく処理する")
    func testFastUIntSetOperationsAndGrow() {
      var set = FastUIntSet(initialCapacity: 16)
      #expect(!set.contains(0))
      set.insert(0)
      #expect(set.count == 0)
      #expect(!set.contains(0))

      var inserted: [UInt] = []
      for i in 1...400 {
        let key = UInt(i) &* 0x1000 + UInt(i & 0xFF)
        inserted.append(key)
        set.insert(key)
        // 重複挿入でカウントが増えないことを確認
        set.insert(key)
      }
      #expect(set.count == 400)
      for key in inserted {
        #expect(set.contains(key))
      }
      #expect(!set.contains(0xDEAD_BEEF))

      set.removeAll(keepingCapacity: true)
      #expect(set.count == 0)
      for key in inserted {
        #expect(!set.contains(key))
      }
      set.insert(0xCAFE_BABE)
      #expect(set.count == 1)
      #expect(set.contains(0xCAFE_BABE))
    }

    @Test("AllocationSlotTable が O(1) 解決・解放・スロット再利用・旧世代ハンドル拒否を保証する")
    func testAllocationSlotTableGenerationSafety() {
      var table = AllocationSlotTable<Int>(initialCapacity: 8)
      var ids: [UInt64] = []
      for i in 0..<64 {
        let id = table.insert(i * 10)
        #expect(id != 0)
        ids.append(id)
      }
      for (i, id) in ids.enumerated() {
        #expect(table.lookup(id) == i * 10)
      }
      #expect(table.allValues.count == 64)

      // 偶数スロットを解放し、旧ハンドルが拒否され二重解放も nil になることを確認
      for i in stride(from: 0, to: 64, by: 2) {
        let removed = table.remove(ids[i])
        #expect(removed == i * 10)
        #expect(table.lookup(ids[i]) == nil)
        #expect(table.remove(ids[i]) == nil)
      }
      #expect(table.allValues.count == 32)

      // 再挿入時は空きスロットが新世代で再利用され、旧世代ハンドルは依然 nil のまま
      var reusedIds: [UInt64] = []
      for i in 0..<32 {
        let newId = table.insert(10_000 + i)
        reusedIds.append(newId)
        #expect(table.lookup(newId) == 10_000 + i)
      }
      for i in stride(from: 0, to: 64, by: 2) {
        #expect(table.lookup(ids[i]) == nil)
      }
      #expect(table.allValues.count == 64)

      table.removeAll()
      #expect(table.allValues.isEmpty)
      for id in reusedIds {
        #expect(table.lookup(id) == nil)
      }
    }

    @Test("VulkanFastLock が複数スレッド競合下で排他制御を保つ")
    func testVulkanFastLockConcurrency() {
      let lock = VulkanFastLock()
      final class CounterBox: @unchecked Sendable {
        var value: Int = 0
      }
      let box = CounterBox()
      let group = DispatchGroup()
      let queue = DispatchQueue.global(qos: .userInitiated)
      let workers = 8
      let iters = 5_000
      for _ in 0..<workers {
        group.enter()
        queue.async {
          for _ in 0..<iters {
            lock.lock()
            box.value += 1
            lock.unlock()
          }
          group.leave()
        }
      }
      group.wait()
      #expect(box.value == workers * iters)
    }

    @Test("VulkanDevice.freePoolBucketIndex が 4KiB..64MiB の 2 の冪のみ正当なバケットを返す")
    func testFreePoolBucketIndexMapping() {
      #expect(VulkanDevice.freePoolBucketIndex(forPowerOfTwoBytes: 4096) == 0)
      #expect(VulkanDevice.freePoolBucketIndex(forPowerOfTwoBytes: 8192) == 1)
      #expect(VulkanDevice.freePoolBucketIndex(forPowerOfTwoBytes: 64 * 1024 * 1024) == 14)
      #expect(VulkanDevice.freePoolBucketIndex(forPowerOfTwoBytes: 2048) == nil)
      #expect(VulkanDevice.freePoolBucketIndex(forPowerOfTwoBytes: 6000) == nil)
      #expect(VulkanDevice.freePoolBucketIndex(forPowerOfTwoBytes: 0) == nil)
    }
  }
#endif
