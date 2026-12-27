import AmatsubameBackend
import AmatsubameCore
import AmatsubameVulkan
import Foundation
import Testing

private func isStateArenaVulkanEnabled() -> Bool {
  ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1"
    && VulkanDevice.isSupportedPlatform
}

@Suite("Phase 18-2: State Buffer Sub-Allocation Arena & Pool Tests")
struct Phase18StateArenaTests {
  // MARK: - Tier 1 クロスプラットフォーム単体テスト（macOS / Linux / Windows 共通）

  @Test("StateArenaFreeList が Best-Fit 切り出し・アライメント・前後結合（Coalescing）を正確に処理する")
  func freeListBestFitAndCoalescing() throws {
    var list = StateArenaFreeList(capacity: 1024 * 1024)
    #expect(list.isEmpty)
    #expect(list.freeRanges.count == 1)

    let optA = list.allocate(size: 64 * 1024, alignment: 256)
    let optB = list.allocate(size: 128 * 1024, alignment: 4096)
    let optC = list.allocate(size: 64 * 1024, alignment: 256)
    let a = try #require(optA)
    let b = try #require(optB)
    let c = try #require(optC)
    #expect(a == 0)
    #expect(b == 64 * 1024)
    #expect(c == 192 * 1024)
    #expect(list.liveCount == 3)
    #expect(list.liveBytes == 256 * 1024)

    // 中央 b を解放し、小サイズ 32 KiB を確保すると Best-Fit により b の穴（128 KiB）が選ばれ、
    // 末尾の 768 KiB 連続領域は手付かずのまま温存される。
    list.free(offset: b, size: 128 * 1024)
    let optSmall = list.allocate(size: 32 * 1024, alignment: 256)
    let small = try #require(optSmall)
    #expect(small == b)
    let optLarge = list.allocate(size: 512 * 1024, alignment: 4096)
    let large = try #require(optLarge)
    #expect(large == 256 * 1024)

    // 逆順・飛び飛びで全解放すると 1 本の [0, capacity) へ完全結合する。
    list.free(offset: c, size: 64 * 1024)
    list.free(offset: a, size: 64 * 1024)
    list.free(offset: small, size: 32 * 1024)
    list.free(offset: large, size: 512 * 1024)
    #expect(list.isEmpty)
    #expect(list.liveBytes == 0)
    #expect(list.freeRanges == [StateArenaFreeList.FreeRange(offset: 0, size: 1024 * 1024)])
  }

  @Test("StateArenaFreeList が非整列パディング保持・枯渇時の nil 返却・再確保を正しく処理する")
  func freeListAlignmentPaddingAndExhaustion() throws {
    var list = StateArenaFreeList(capacity: 16 * 1024)
    let optFirst = list.allocate(size: 300, alignment: 256)
    let first = try #require(optFirst)
    #expect(first == 0)
    // 次の 4096 アライン要求は 4096 から切り出され、先行パディング [300, 4096) が保持される。
    let optAligned = list.allocate(size: 4096, alignment: 4096)
    let aligned = try #require(optAligned)
    #expect(aligned == 4096)
    // 先行パディング内に収まる 2048 B はベストフィットで [512, 2560) から切り出される。
    let optPadFit = list.allocate(size: 2048, alignment: 256)
    let padFit = try #require(optPadFit)
    #expect(padFit == 512)

    // 残り連続領域は 8192 B のため 12288 B は確保失敗する。
    let failedAlloc = list.allocate(size: 12 * 1024, alignment: 256)
    #expect(failedAlloc == nil)

    list.free(offset: first, size: 300)
    list.free(offset: aligned, size: 4096)
    list.free(offset: padFit, size: 2048)
    #expect(list.isEmpty)
    #expect(list.freeRanges == [StateArenaFreeList.FreeRange(offset: 0, size: 16 * 1024)])

    // 解放後は全容量 16 KiB を一括再確保できる。
    let optFull = list.allocate(size: 16 * 1024, alignment: 4096)
    let full = try #require(optFull)
    #expect(full == 0)
  }

  // MARK: - Tier 3 Vulkan Validation Layer 結合テスト

  #if canImport(CVulkan)
    @Test(
      "初回 Prefill 相当の 90 個 .state バッファ確保が極少 vkAllocateMemory で完結し全バッファが独立動作する",
      .enabled(if: isStateArenaVulkanEnabled())
    )
    func stateArenaSuballocationIsolationAndPoolReuse() throws {
      let device = try VulkanDevice(enableValidation: true)

      // Qwen4-35B-A3B 相当: GDN 30 層 (2 MiB + 32 KiB) + KV 10 層 (3 × 256 KiB) = 90 バッファ (~68.5 MiB)
      var specs: [Int] = []
      for _ in 0..<30 {
        specs.append(2 * 1024 * 1024)
        specs.append(32 * 1024)
      }
      for _ in 0..<30 {
        specs.append(256 * 1024)
      }

      var bufs: [DeviceBuffer] = []
      bufs.reserveCapacity(specs.count)
      for bytes in specs {
        bufs.append(try device.allocateBuffer(bytes: bytes, usage: .state))
      }

      let afterCold = device.stateArenaStats()
      let expectedMaxSlabs = device.capabilities.vramBytes >= 8 * 1024 * 1024 * 1024 ? 2 : 6
      #expect(
        afterCold.vkAllocateMemoryCount <= expectedMaxSlabs,
        "90 state buffers should use <= \(expectedMaxSlabs) slabs, got \(afterCold.vkAllocateMemoryCount)"
      )
      #expect(afterCold.totalSuballocationCount == specs.count)

      // 各バッファの先頭・末尾に異なるパターンを書き込み、サブアロケーション間の隔離と vkCmdFillBuffer を検証
      for (idx, buf) in bufs.enumerated() {
        try device.clearBuffer(buf, offset: 0, byteCount: min(buf.byteCount, 4096))
        let marker: [UInt32] = [
          UInt32(0xA500_0000 | idx), UInt32(truncatingIfNeeded: idx) &* 2_654_435_761,
        ]
        try marker.withUnsafeBytes { raw in
          try device.upload(raw, to: buf, offset: 0)
          try device.upload(raw, to: buf, offset: buf.byteCount - 8)
        }
      }
      for (idx, buf) in bufs.enumerated() {
        var head = [UInt32](repeating: 0, count: 2)
        var tail = [UInt32](repeating: 0, count: 2)
        try head.withUnsafeMutableBytes { raw in
          try device.download(from: buf, offset: 0, into: raw)
        }
        try tail.withUnsafeMutableBytes { raw in
          try device.download(from: buf, offset: buf.byteCount - 8, into: raw)
        }
        let expected: [UInt32] = [
          UInt32(0xA500_0000 | idx), UInt32(truncatingIfNeeded: idx) &* 2_654_435_761,
        ]
        #expect(head == expected, "Buffer \(idx) head mismatch")
        #expect(tail == expected, "Buffer \(idx) tail mismatch")
      }

      // 全解放して同一構成を再確保 → プールヒットし vkAllocateMemory が 0 回増であることを検証
      for buf in bufs {
        device.releaseBuffer(buf)
      }
      bufs.removeAll(keepingCapacity: true)

      for bytes in specs {
        bufs.append(try device.allocateBuffer(bytes: bytes, usage: .state))
      }
      let afterWarm = device.stateArenaStats()
      #expect(
        afterWarm.vkAllocateMemoryCount == afterCold.vkAllocateMemoryCount,
        "Warm session reallocation should perform 0 extra vkAllocateMemory calls"
      )
      #expect(
        afterWarm.poolHitCount >= 20,
        "Expected pool hits on warm reuse, got \(afterWarm.poolHitCount)")

      for buf in bufs {
        device.releaseBuffer(buf)
      }
    }

    @Test(
      "KV キャッシュ倍増リサイズ時に状態プール自動フラッシュ＆スラブ結合が機能し断片化リークしない",
      .enabled(if: isStateArenaVulkanEnabled())
    )
    func stateArenaKVResizeCoalescingAndPoolFlush() throws {
      let device = try VulkanDevice(enableValidation: true)

      // 1 MiB × 12 個確保→解放（プール滞留）したあと、4 MiB × 3 個へ倍増確保しても結合再利用できる
      var smallBufs: [DeviceBuffer] = []
      for _ in 0..<12 {
        smallBufs.append(try device.allocateBuffer(bytes: 1024 * 1024, usage: .state))
      }
      let slabsBefore = device.stateArenaStats().vkAllocateMemoryCount
      for buf in smallBufs {
        device.releaseBuffer(buf)
      }

      var grownBufs: [DeviceBuffer] = []
      for i in 0..<3 {
        let buf = try device.allocateBuffer(bytes: 4 * 1024 * 1024, usage: .state)
        try device.clearBuffer(buf, offset: 0, byteCount: 4096)
        var tag: UInt32 = UInt32(0xDEAD_0000 + i)
        try withUnsafeBytes(of: &tag) { raw in
          try device.upload(raw, to: buf, offset: 0)
        }
        grownBufs.append(buf)
      }
      let slabsAfter = device.stateArenaStats().vkAllocateMemoryCount
      #expect(
        slabsAfter == slabsBefore,
        "Pool flush + coalescing should satisfy 4 MiB growth without extra vkAllocateMemory"
      )

      for (i, buf) in grownBufs.enumerated() {
        var readTag: UInt32 = 0
        try withUnsafeMutableBytes(of: &readTag) { raw in
          try device.download(from: buf, offset: 0, into: raw)
        }
        #expect(readTag == UInt32(0xDEAD_0000 + i))
        device.releaseBuffer(buf)
      }
    }

    @Test(
      "複数タスクからの並行 .state サブアロケーション・クリア・解放で競合やデータ破損が起きない",
      .enabled(if: isStateArenaVulkanEnabled())
    )
    func stateArenaConcurrentAllocRelease() async throws {
      let device = try VulkanDevice(enableValidation: true)

      try await withThrowingTaskGroup(of: Void.self) { group in
        for worker in 0..<6 {
          group.addTask {
            for iter in 0..<6 {
              let byteSize = (iter % 2 == 0) ? 64 * 1024 : 256 * 1024
              let buf = try device.allocateBuffer(bytes: byteSize, usage: .state)
              defer { device.releaseBuffer(buf) }
              try device.clearBuffer(buf, offset: 0, byteCount: 256)
              let payload: [UInt32] = [UInt32(worker), UInt32(iter), 0xCAFE_BABE]
              try payload.withUnsafeBytes { raw in
                try device.upload(raw, to: buf, offset: 0)
              }
              var readBack = [UInt32](repeating: 0, count: 3)
              try readBack.withUnsafeMutableBytes { raw in
                try device.download(from: buf, offset: 0, into: raw)
              }
              #expect(readBack == payload)
            }
          }
        }
        try await group.waitForAll()
      }
    }
  #endif
}
