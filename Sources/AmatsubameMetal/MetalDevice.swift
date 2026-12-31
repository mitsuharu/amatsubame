import AmatsubameBackend
import AmatsubameCore
import Foundation

#if os(macOS) && canImport(Metal)
  import Darwin
  import Metal

  public final class MetalDevice: @unchecked Sendable {
    public static let backendTag = "metal"
    public static let isSupportedPlatform = true

    public let mtlDevice: MTLDevice
    public let commandQueue: MTLCommandQueue
    public let capabilities: DeviceCapabilities
    public let iqGridBuffer: MTLBuffer
    public let gpuTimingEnabled: Bool
    public let supportsMetal4TensorOps: Bool
    private var pendingReuseBarrier: Bool = false

    internal final class Allocation {
      let id: UInt64
      let mtlBuffer: MTLBuffer
      let byteCount: Int
      let usage: BufferUsage
      let isZeroCopy: Bool
      let owner: AnyObject?

      init(
        id: UInt64,
        mtlBuffer: MTLBuffer,
        byteCount: Int,
        usage: BufferUsage,
        isZeroCopy: Bool = false,
        owner: AnyObject? = nil
      ) {
        self.id = id
        self.mtlBuffer = mtlBuffer
        self.byteCount = byteCount
        self.usage = usage
        self.isZeroCopy = isZeroCopy
        self.owner = owner
      }
    }

    private let lock = NSLock()
    private var nextBufferId: UInt64 = 1
    private var allocations: [UInt64: Allocation] = [:]

    // スクラッチ（.storage）バッファの 2 冪サイズバケット別再利用プール（最大 64 MiB）。
    // `idleStoragePools` は完了済み CB の未使用バッファ、`inFlightStoragePools` は同一コマンドバッファ内
    // で解放済みのバッファを FIFO 再利用する。全 40 層が同一の物理ページ（Decode ~300 KiB / pp256 ~15 MiB）
    // を回すことで Apple M5 の L2/SLC ヒット率を極大化し、makeBuffer ページフォルトと DRAM 帯域消費を根絶する。
    // CB 境界（kickPendingWorkLocked）では未取得分を committed CB の releases へ移管して CB 間共有を禁止し、
    // 64 KiB 以上（Prefill Metal 4 matmul2d 対象）の再利用時のみ memoryBarrier(scope: .buffers) を入れる。
    private static let maxPoolBucketShift = 26  // 64 MiB
    private static func maxBuffers(forBucket bucket: Int) -> Int {
      bucket >= 25 ? 2 : 6
    }
    private var idleStoragePools: [[MTLBuffer]] = Array(
      repeating: [], count: maxPoolBucketShift + 1
    )
    private var inFlightStoragePools: [[MTLBuffer]] = Array(
      repeating: [], count: maxPoolBucketShift + 1
    )

    // バッチコマンドバッファ・単一コンピュートエンコーダ管理。
    // コンピュートエンコーダは `.serial` を使用（Apple Silicon の Metal ドライバはバッファ単位の
    // 自動ハザード追跡で独立ディスパッチをオーバーラップ実行するため、`.concurrent` + 明示バリアより高速）。
    // プール上限を超えた大型バッファや非プール対象バッファは CB 単位で遅延解放し、
    // 256 MiB 超過で非同期キック・512 MiB 超過で最古の CB のみ完了待ちしてスワップを防ぐ。
    private static let deferredKickThresholdBytes = 256 * 1024 * 1024
    private static let maxDeferredReleaseBytes = 512 * 1024 * 1024
    private var activeCommandBuffer: MTLCommandBuffer?
    private var activeEncoder: MTLComputeCommandEncoder?
    private var activeDispatchCount: Int = 0
    private var hasEarlyKickedCurrentBatch: Bool = false
    private var touchedBufferIDs: Set<UInt64> = []
    private var touchedMTLBuffers: Set<ObjectIdentifier> = []
    private var activeDeferredReleases: [Allocation] = []
    private var activeDeferredBytes: Int = 0
    private var inFlightCommandBuffers:
      [(cb: MTLCommandBuffer, releases: [Allocation], bytes: Int)] =
        []
    private var totalDeferredReleaseBytes: Int = 0

    // macOS 15+ MTLResidencySet（モデル重み・定数バッファを GPU ページテーブルへ常駐固定し、
    // CB コミット毎の常駐検証と 21+ GiB モデルでの不意なページアウト／フォルトスパイクを防ぐ）。
    private var weightResidencySetStorage: AnyObject? = nil
    private var weightResidencyDirty: Bool = false

    // プロファイル・GPU タイミング計測・FP16 入力キャッシュ。
    private var counters = BackendProfileCounters()
    private var gpuTimingByName: [String: (calls: UInt64, ms: Double)] = [:]
    private var cachedHalfCastKey: (bufId: UInt64, byteOffset: Int, elemCount: Int)? = nil

    public static var isAvailable: Bool {
      MTLCreateSystemDefaultDevice() != nil
    }

    public init(device: MTLDevice? = nil, enableGPUTiming: Bool? = nil) throws {
      guard let mtl = device ?? MTLCreateSystemDefaultDevice() else {
        throw MetalError.noMetalDevice
      }
      guard let queue = mtl.makeCommandQueue() else {
        throw MetalError.commandQueueCreationFailed
      }
      self.mtlDevice = mtl
      self.commandQueue = queue
      self.gpuTimingEnabled =
        enableGPUTiming ?? (ProcessInfo.processInfo.environment["AMATSUBAME_GPU_TIMING"] == "1")

      // 17 KiB IQ2/IQ3 共通グリッド LUT を 1 回だけ定数共有バッファへ配置する。
      let iqGridSlice = GGMLDequantizer.iqGridPackedU32
      let iqBytes = iqGridSlice.count * MemoryLayout<UInt32>.stride
      guard let gridBuf = mtl.makeBuffer(length: max(iqBytes, 256), options: .storageModeShared)
      else {
        throw MetalError.bufferAllocationFailed(bytes: iqBytes)
      }
      if let src = iqGridSlice.baseAddress, iqBytes > 0 {
        memcpy(gridBuf.contents(), src, iqBytes)
      }
      self.iqGridBuffer = gridBuf
      if #available(macOS 15.0, *) {
        let desc = MTLResidencySetDescriptor()
        desc.initialCapacity = 1024
        if let rset = try? mtl.makeResidencySet(descriptor: desc) {
          rset.addAllocation(gridBuf)
          rset.commit()
          queue.addResidencySet(rset)
          self.weightResidencySetStorage = rset
        }
      }

      let supportsSimdgroupMatrix = mtl.supportsFamily(.apple7) || mtl.supportsFamily(.metal3)
      let supportsBF16 = mtl.supportsFamily(.apple9) || mtl.supportsFamily(.metal3)
      let supportsM4Tensor: Bool
      if #available(macOS 26.0, *) {
        supportsM4Tensor =
          mtl.supportsFamily(.metal4)
          && ProcessInfo.processInfo.environment["AMATSUBAME_DISABLE_METAL4_TENSOR"] != "1"
      } else {
        supportsM4Tensor = false
      }
      self.supportsMetal4TensorOps = supportsM4Tensor
      let workingSet = UInt64(mtl.recommendedMaxWorkingSetSize)
      let tiles: [String] =
        supportsM4Tensor
        ? ["metal4_matmul2d", "8x8x8_simdgroup"]
        : (supportsSimdgroupMatrix ? ["8x8x8_simdgroup"] : [])
      self.capabilities = DeviceCapabilities(
        deviceName: mtl.name,
        vramBytes: workingSet,
        maxKernelTier: supportsSimdgroupMatrix ? .cooperativeMatrix : .baselineCompute,
        subgroupSize: 32,
        supportsFloat16: true,
        supportsBFloat16: supportsBF16,
        supportsCooperativeMatrix: supportsSimdgroupMatrix,
        cooperativeMatrixTile16Enabled: supportsSimdgroupMatrix,
        cooperativeMatrixTiles: tiles,
        supportsIntDotProduct: true,
        supportsFloat8: false,
        supportsFloat4: false
      )
    }

    deinit {
      flushAndWaitLockedNoThrow()
      if #available(macOS 15.0, *), let rset = weightResidencySetStorage as? MTLResidencySet {
        rset.endResidency()
        commandQueue.removeResidencySet(rset)
        rset.removeAllAllocations()
        rset.commit()
      }
    }

    private func addWeightToResidencySetLocked(_ buf: MTLBuffer) {
      if #available(macOS 15.0, *), let rset = weightResidencySetStorage as? MTLResidencySet {
        rset.addAllocation(buf)
        weightResidencyDirty = true
      }
    }

    private func removeWeightFromResidencySetLocked(_ buf: MTLBuffer) {
      if #available(macOS 15.0, *), let rset = weightResidencySetStorage as? MTLResidencySet {
        rset.removeAllocation(buf)
        weightResidencyDirty = true
      }
    }

    private func commitResidencySetIfDirtyLocked() {
      guard weightResidencyDirty else { return }
      weightResidencyDirty = false
      if #available(macOS 15.0, *), let rset = weightResidencySetStorage as? MTLResidencySet {
        rset.commit()
        rset.requestResidency()
      }
    }

    public func readProfileCounters() -> BackendProfileCounters {
      lock.lock()
      defer { lock.unlock() }
      return counters
    }

    public func consumeGPUTimingSummary() -> [(name: String, calls: UInt64, ms: Double)] {
      lock.lock()
      let snapshot = gpuTimingByName
      gpuTimingByName.removeAll(keepingCapacity: true)
      lock.unlock()
      return snapshot.map { (name: $0.key, calls: $0.value.calls, ms: $0.value.ms) }
        .sorted { $0.ms > $1.ms }
    }

    // MARK: - バッファ確保・ゼロコピー mmap マッピング・解放

    private static func poolBucketIndex(for bytes: Int) -> Int? {
      guard bytes > 0 else { return nil }
      let maxPoolBytes = 1 << maxPoolBucketShift
      guard bytes <= maxPoolBytes else { return nil }
      let minBytes = max(256, bytes)
      let shift = Int.bitWidth - (minBytes - 1).leadingZeroBitCount
      return min(shift, maxPoolBucketShift)
    }

    public func allocateBuffer(bytes: Int, usage: BufferUsage) throws -> DeviceBuffer {
      guard bytes >= 0 else {
        throw BackendError.outOfBoundsAccess(offset: 0, length: bytes, capacity: 0)
      }
      let allocBytes = max(256, bytes)
      lock.lock()
      reapCompletedInFlightLocked()
      if activeDeferredBytes >= Self.deferredKickThresholdBytes, activeCommandBuffer != nil {
        kickPendingWorkLocked()
        reapCompletedInFlightLocked()
      }
      // 滞留バッファ合計が上限超過時はパイプライン全体を止めず最古の飛行中 CB だけ完了待ちして回収する。
      while totalDeferredReleaseBytes > Self.maxDeferredReleaseBytes,
        !inFlightCommandBuffers.isEmpty
      {
        do {
          try waitOldestInFlightLocked()
        } catch {
          lock.unlock()
          throw error
        }
      }
      var reused: MTLBuffer?
      if usage == .storage, let bucket = Self.poolBucketIndex(for: allocBytes) {
        if let buf = idleStoragePools[bucket].popLast() {
          reused = buf
        } else if !inFlightStoragePools[bucket].isEmpty {
          // 同一 CB 内の既解放バッファを FIFO 順で再利用する（idle 優先により 6 本ローテーションを保ち、
          // 隣接ディスパッチ間の偽 WAW/WAR 直列化を避けつつ SLC ヒット率を最大化する）。
          let buf = inFlightStoragePools[bucket].removeFirst()
          touchedMTLBuffers.insert(ObjectIdentifier(buf))
          if buf.length >= 64 * 1024 {
            pendingReuseBarrier = true
          }
          reused = buf
        }
      }
      let mtlBuf: MTLBuffer
      if let reused {
        mtlBuf = reused
      } else {
        let reqSize: Int
        if usage == .storage, let bucket = Self.poolBucketIndex(for: allocBytes) {
          reqSize = 1 << bucket
        } else {
          reqSize = allocBytes
        }
        lock.unlock()
        guard let created = mtlDevice.makeBuffer(length: reqSize, options: .storageModeShared)
        else {
          throw MetalError.bufferAllocationFailed(bytes: reqSize)
        }
        lock.lock()
        mtlBuf = created
      }

      let id = nextBufferId
      nextBufferId &+= 1
      allocations[id] = Allocation(
        id: id,
        mtlBuffer: mtlBuf,
        byteCount: bytes,
        usage: usage,
        isZeroCopy: false,
        owner: nil
      )
      if usage == .weights || usage == .state {
        addWeightToResidencySetLocked(mtlBuf)
      }
      lock.unlock()
      return DeviceBuffer(id: id, byteCount: bytes, usage: usage, backendTag: Self.backendTag)
    }

    /// Apple Silicon Unified Memory 向けゼロコピーマッピング:
    /// 読み取り専用 mmap テンソル区間をページ境界整列の `makeBuffer(bytesNoCopy:)` へ直接包み、
    /// 21+ GiB モデルでも追加 RAM 複製ゼロ・ロード時間 1 秒未満で GPU 常駐させる。
    public func tryMapReadOnlyHostSlice(
      fileBase: UnsafeRawPointer,
      fileByteCount: Int,
      tensorOffset: Int,
      tensorByteLength: Int,
      owner: AnyObject
    ) throws -> (buffer: DeviceBuffer, byteOffset: Int)? {
      // 小規模テンソル（64 KiB 未満）は通常共有バッファへ集約し、MTLBuffer 個数増大を防ぐ。
      guard tensorByteLength >= 64 * 1024,
        tensorOffset >= 0,
        tensorOffset + tensorByteLength <= fileByteCount
      else {
        return nil
      }
      let pageSize = Int(getpagesize())
      guard pageSize > 0 else { return nil }
      let alignedStart = tensorOffset & ~(pageSize - 1)
      let rawEnd = tensorOffset + tensorByteLength
      let alignedEnd = min(fileByteCount, (rawEnd + pageSize - 1) & ~(pageSize - 1))
      let mapLength = alignedEnd - alignedStart
      let maxBufLen = Int(mtlDevice.maxBufferLength)
      guard mapLength > 0, mapLength <= maxBufLen else { return nil }

      let rawPtr = UnsafeMutableRawPointer(mutating: fileBase.advanced(by: alignedStart))
      guard
        let mtlBuf = mtlDevice.makeBuffer(
          bytesNoCopy: rawPtr,
          length: mapLength,
          options: .storageModeShared,
          deallocator: nil
        )
      else {
        return nil
      }

      let relativeOffset = tensorOffset - alignedStart
      lock.lock()
      let id = nextBufferId
      nextBufferId &+= 1
      allocations[id] = Allocation(
        id: id,
        mtlBuffer: mtlBuf,
        byteCount: mapLength,
        usage: .weights,
        isZeroCopy: true,
        owner: owner
      )
      addWeightToResidencySetLocked(mtlBuf)
      lock.unlock()
      let devBuf = DeviceBuffer(
        id: id,
        byteCount: mapLength,
        usage: .weights,
        backendTag: Self.backendTag
      )
      return (buffer: devBuf, byteOffset: relativeOffset)
    }

    public func releaseBuffer(_ buffer: DeviceBuffer) {
      guard buffer.backendTag == Self.backendTag else { return }
      lock.lock()
      if let alloc = allocations.removeValue(forKey: buffer.id) {
        if cachedHalfCastKey?.bufId == buffer.id {
          cachedHalfCastKey = nil
        }
        if alloc.usage == .weights || alloc.usage == .state {
          removeWeightFromResidencySetLocked(alloc.mtlBuffer)
        }
        retainOrPoolReleasedLocked(alloc)
      }
      lock.unlock()
    }

    private func retainOrPoolReleasedLocked(_ alloc: Allocation) {
      if activeCommandBuffer == nil && inFlightCommandBuffers.isEmpty {
        recycleCompletedAllocationLocked(alloc)
        return
      }
      if !alloc.isZeroCopy, alloc.usage == .storage, activeCommandBuffer != nil,
        let bucket = Self.poolBucketIndex(for: alloc.mtlBuffer.length)
      {
        let cap = Self.maxBuffers(forBucket: bucket)
        if inFlightStoragePools[bucket].count < cap {
          inFlightStoragePools[bucket].append(alloc.mtlBuffer)
          return
        }
      }
      activeDeferredReleases.append(alloc)
      activeDeferredBytes += alloc.mtlBuffer.length
      totalDeferredReleaseBytes += alloc.mtlBuffer.length
    }

    private func recycleCompletedAllocationLocked(_ alloc: Allocation) {
      guard !alloc.isZeroCopy, alloc.usage == .storage,
        let bucket = Self.poolBucketIndex(for: alloc.mtlBuffer.length)
      else {
        return
      }
      let cap = Self.maxBuffers(forBucket: bucket)
      if idleStoragePools[bucket].count < cap {
        idleStoragePools[bucket].append(alloc.mtlBuffer)
      }
    }

    private func promoteInFlightPoolsToIdleLocked() {
      for bucket in 0...Self.maxPoolBucketShift {
        guard !inFlightStoragePools[bucket].isEmpty else { continue }
        let cap = Self.maxBuffers(forBucket: bucket)
        for buf in inFlightStoragePools[bucket] {
          if idleStoragePools[bucket].count < cap {
            idleStoragePools[bucket].append(buf)
          }
        }
        inFlightStoragePools[bucket].removeAll(keepingCapacity: true)
      }
    }

    internal func lookupAllocation(_ buffer: DeviceBuffer) throws -> Allocation {
      guard buffer.backendTag == Self.backendTag else {
        throw BackendError.invalidBufferHandle(id: buffer.id, backend: buffer.backendTag)
      }
      lock.lock()
      let alloc = allocations[buffer.id]
      lock.unlock()
      guard let alloc else {
        throw MetalError.invalidBuffer(id: buffer.id)
      }
      return alloc
    }

    // MARK: - 転送・クリア

    public func upload(
      _ data: UnsafeRawBufferPointer,
      to buffer: DeviceBuffer,
      offset: Int
    ) throws {
      guard buffer.backendTag == Self.backendTag else {
        throw BackendError.invalidBufferHandle(id: buffer.id, backend: buffer.backendTag)
      }
      let t0 = BackendProfileCounters.seconds
      lock.lock()
      guard var alloc = allocations[buffer.id] else {
        lock.unlock()
        throw MetalError.invalidBuffer(id: buffer.id)
      }
      let (end, overflow) = offset.addingReportingOverflow(data.count)
      guard offset >= 0, !overflow, end <= alloc.byteCount else {
        lock.unlock()
        throw BackendError.outOfBoundsAccess(
          offset: offset, length: data.count, capacity: alloc.byteCount
        )
      }
      guard data.count > 0, let src = data.baseAddress else {
        lock.unlock()
        return
      }
      if touchedBufferIDs.contains(buffer.id) {
        // 現在のハンドル自体が GPU 参照済みの場合は順序保証のため同期フラッシュする。
        do {
          try flushAndWaitLocked()
        } catch {
          lock.unlock()
          throw error
        }
      } else if touchedMTLBuffers.contains(ObjectIdentifier(alloc.mtlBuffer)) {
        // 新規ハンドルだが再利用元の物理 MTLBuffer が GPU 飛行中のため、
        // GPU を止めずに未使用バッファへ差し替えてから CPU 書き込みを行う。
        let oldAlloc = alloc
        let reqSize = oldAlloc.mtlBuffer.length
        let freshBuf: MTLBuffer
        if oldAlloc.usage == .storage,
          let bucket = Self.poolBucketIndex(for: reqSize),
          let idle = idleStoragePools[bucket].popLast()
        {
          freshBuf = idle
        } else {
          lock.unlock()
          guard let created = mtlDevice.makeBuffer(length: reqSize, options: .storageModeShared)
          else {
            throw MetalError.bufferAllocationFailed(bytes: reqSize)
          }
          lock.lock()
          freshBuf = created
        }
        retainOrPoolReleasedLocked(oldAlloc)
        let swapped = Allocation(
          id: oldAlloc.id,
          mtlBuffer: freshBuf,
          byteCount: oldAlloc.byteCount,
          usage: oldAlloc.usage,
          isZeroCopy: false,
          owner: nil
        )
        allocations[buffer.id] = swapped
        alloc = swapped
      }
      if cachedHalfCastKey?.bufId == buffer.id {
        cachedHalfCastKey = nil
      }
      memcpy(alloc.mtlBuffer.contents().advanced(by: offset), src, data.count)
      counters.hostUploadBytes &+= UInt64(data.count)
      counters.transferMs += (BackendProfileCounters.seconds - t0) * 1000.0
      lock.unlock()
    }

    public func download(
      from buffer: DeviceBuffer,
      offset: Int,
      into dest: UnsafeMutableRawBufferPointer
    ) throws {
      let alloc = try lookupAllocation(buffer)
      let (end, overflow) = offset.addingReportingOverflow(dest.count)
      guard offset >= 0, !overflow, end <= alloc.byteCount else {
        throw BackendError.outOfBoundsAccess(
          offset: offset, length: dest.count, capacity: alloc.byteCount
        )
      }
      guard dest.count > 0, let dst = dest.baseAddress else { return }
      let t0 = BackendProfileCounters.seconds
      lock.lock()
      try flushAndWaitLocked()
      memcpy(dst, alloc.mtlBuffer.contents().advanced(by: offset), dest.count)
      counters.hostDownloadBytes &+= UInt64(dest.count)
      counters.transferMs += (BackendProfileCounters.seconds - t0) * 1000.0
      lock.unlock()
    }

    public func downloadBatch(_ segments: [BufferDownloadSegment]) throws -> [Data] {
      if segments.isEmpty { return [] }
      var allocs: [Allocation] = []
      allocs.reserveCapacity(segments.count)
      for seg in segments {
        let alloc = try lookupAllocation(seg.buffer)
        let (end, overflow) = seg.offset.addingReportingOverflow(seg.byteCount)
        guard seg.offset >= 0, seg.byteCount >= 0, !overflow, end <= alloc.byteCount else {
          throw BackendError.outOfBoundsAccess(
            offset: seg.offset, length: seg.byteCount, capacity: alloc.byteCount
          )
        }
        allocs.append(alloc)
      }
      let t0 = BackendProfileCounters.seconds
      lock.lock()
      try flushAndWaitLocked()
      var results: [Data] = []
      results.reserveCapacity(segments.count)
      var totalBytes: UInt64 = 0
      for (seg, alloc) in zip(segments, allocs) {
        if seg.byteCount == 0 {
          results.append(Data())
        } else {
          let src = alloc.mtlBuffer.contents().advanced(by: seg.offset)
          results.append(Data(bytes: src, count: seg.byteCount))
          totalBytes &+= UInt64(seg.byteCount)
        }
      }
      counters.hostDownloadBytes &+= totalBytes
      counters.transferMs += (BackendProfileCounters.seconds - t0) * 1000.0
      lock.unlock()
      return results
    }

    public func clearBuffer(_ buffer: DeviceBuffer, offset: Int, byteCount: Int) throws {
      let alloc = try lookupAllocation(buffer)
      let (end, overflow) = offset.addingReportingOverflow(byteCount)
      guard offset >= 0, byteCount >= 0, !overflow, end <= alloc.byteCount else {
        throw BackendError.outOfBoundsAccess(
          offset: offset, length: byteCount, capacity: alloc.byteCount
        )
      }
      guard byteCount > 0 else { return }
      lock.lock()
      if cachedHalfCastKey?.bufId == buffer.id {
        cachedHalfCastKey = nil
      }
      if !touchedMTLBuffers.contains(ObjectIdentifier(alloc.mtlBuffer)) {
        memset(alloc.mtlBuffer.contents().advanced(by: offset), 0, byteCount)
        lock.unlock()
        return
      }
      // 飛行中のコマンドバッファと順序を保つため同一コマンドバッファ上で Blit fill を行う。
      endActiveComputeEncoderLocked()
      let cmdBuf: MTLCommandBuffer
      if let existing = activeCommandBuffer {
        cmdBuf = existing
      } else {
        guard let created = commandQueue.makeCommandBufferWithUnretainedReferences() else {
          lock.unlock()
          throw MetalError.commandBufferFailed(reason: "makeCommandBuffer returned nil")
        }
        activeCommandBuffer = created
        cmdBuf = created
      }
      guard let blit = cmdBuf.makeBlitCommandEncoder() else {
        lock.unlock()
        throw MetalError.commandBufferFailed(reason: "makeBlitCommandEncoder returned nil")
      }
      blit.fill(buffer: alloc.mtlBuffer, range: offset..<(offset + byteCount), value: 0)
      blit.endEncoding()
      touchedBufferIDs.insert(buffer.id)
      touchedMTLBuffers.insert(ObjectIdentifier(alloc.mtlBuffer))
      lock.unlock()
    }

    public func copyBuffer(
      from src: DeviceBuffer,
      sourceOffset: Int,
      to dst: DeviceBuffer,
      destinationOffset: Int,
      byteCount: Int
    ) throws {
      guard byteCount > 0 else { return }
      let srcAlloc = try lookupAllocation(src)
      let dstAlloc = try lookupAllocation(dst)
      guard sourceOffset >= 0, sourceOffset + byteCount <= srcAlloc.byteCount,
        destinationOffset >= 0, destinationOffset + byteCount <= dstAlloc.byteCount
      else {
        throw BackendError.outOfBoundsAccess(
          offset: destinationOffset, length: byteCount, capacity: dstAlloc.byteCount
        )
      }
      lock.lock()
      if cachedHalfCastKey?.bufId == dst.id {
        cachedHalfCastKey = nil
      }
      endActiveComputeEncoderLocked()
      let cmdBuf: MTLCommandBuffer
      if let existing = activeCommandBuffer {
        cmdBuf = existing
      } else {
        guard let created = commandQueue.makeCommandBufferWithUnretainedReferences() else {
          lock.unlock()
          throw MetalError.commandBufferFailed(reason: "makeCommandBuffer returned nil")
        }
        activeCommandBuffer = created
        cmdBuf = created
      }
      guard let blit = cmdBuf.makeBlitCommandEncoder() else {
        lock.unlock()
        throw MetalError.commandBufferFailed(reason: "makeBlitCommandEncoder returned nil")
      }
      blit.copy(
        from: srcAlloc.mtlBuffer,
        sourceOffset: sourceOffset,
        to: dstAlloc.mtlBuffer,
        destinationOffset: destinationOffset,
        size: byteCount
      )
      blit.endEncoding()
      touchedBufferIDs.insert(src.id)
      touchedBufferIDs.insert(dst.id)
      touchedMTLBuffers.insert(ObjectIdentifier(srcAlloc.mtlBuffer))
      touchedMTLBuffers.insert(ObjectIdentifier(dstAlloc.mtlBuffer))
      lock.unlock()
    }

    // MARK: - コマンドエンコード・送信・同期

    internal func encodeCompute(
      label: @autoclosure () -> String,
      pipeline: MTLComputePipelineState,
      gridGroups: MTLSize,
      threadgroupSize: MTLSize,
      touchedIDs: [UInt64],
      readIDs: [UInt64]? = nil,
      writeIDs: [UInt64]? = nil,
      configure: (MTLComputeCommandEncoder) -> Void
    ) throws {
      guard gridGroups.width > 0, gridGroups.height > 0, gridGroups.depth > 0 else { return }
      lock.lock()
      defer { lock.unlock() }

      if gpuTimingEnabled {
        let labelStr = label()
        // タイミング計測時はカーネル単位で GPU 実行時間を厳密計測する。
        try flushAndWaitLocked()
        guard let cmdBuf = commandQueue.makeCommandBufferWithUnretainedReferences(),
          let enc = cmdBuf.makeComputeCommandEncoder()
        else {
          throw MetalError.commandBufferFailed(reason: "Failed to start timed command buffer.")
        }
        enc.setComputePipelineState(pipeline)
        configure(enc)
        enc.dispatchThreadgroups(gridGroups, threadsPerThreadgroup: threadgroupSize)
        enc.endEncoding()
        cmdBuf.commit()
        cmdBuf.waitUntilCompleted()
        counters.queueSubmits &+= 1
        counters.fenceWaits &+= 1
        if let err = cmdBuf.error {
          throw MetalError.commandBufferFailed(reason: err.localizedDescription)
        }
        let elapsedMs = max(0.0, (cmdBuf.gpuEndTime - cmdBuf.gpuStartTime) * 1000.0)
        var entry = gpuTimingByName[labelStr] ?? (0, 0.0)
        entry.calls &+= 1
        entry.ms += elapsedMs
        gpuTimingByName[labelStr] = entry
        if !labelStr.hasPrefix("gemm_m4_") && labelStr != "cast_f32_to_f16" {
          cachedHalfCastKey = nil
        } else if let key = cachedHalfCastKey, let outId = touchedIDs.last, outId == key.bufId {
          cachedHalfCastKey = nil
        }
        return
      }

      let enc = try ensureComputeEncoderLocked()
      if pendingReuseBarrier {
        enc.memoryBarrier(scope: .buffers)
        pendingReuseBarrier = false
      }

      enc.setComputePipelineState(pipeline)
      configure(enc)
      enc.dispatchThreadgroups(gridGroups, threadsPerThreadgroup: threadgroupSize)
      for id in touchedIDs {
        touchedBufferIDs.insert(id)
        if let alloc = allocations[id] {
          touchedMTLBuffers.insert(ObjectIdentifier(alloc.mtlBuffer))
        }
      }
      activeDispatchCount &+= 1
      // 1 フォワードパスあたり 1 回だけ先頭 36 ディスパッチ（約 2 層分 ≈ GPU 1.1 ms）を早期コミットして
      // GPU を即座に起動し、残り 38 層の CPU エンコード（~0.65 ms）が CB #1 完了前に必ず間に合うよう
      // CB 境界の GPU 飢餓バブルを完全にゼロ化する。
      if !hasEarlyKickedCurrentBatch && activeDispatchCount == 36 {
        hasEarlyKickedCurrentBatch = true
        kickPendingWorkLocked()
      }
      // キャッシュ対象バッファへ書き込むディスパッチのみ FP16 入力キャッシュを無効化する。
      // `writeIDs` が明示され `key.bufId` を含まない演算（`moe_router_topk` や連続射影）では維持する。
      if let key = cachedHalfCastKey {
        if let writeIDs {
          if writeIDs.contains(key.bufId) {
            cachedHalfCastKey = nil
          }
        } else {
          let labelStr = label()
          if !labelStr.hasPrefix("gemm_m4_") && labelStr != "cast_f32_to_f16" {
            cachedHalfCastKey = nil
          } else if let outId = touchedIDs.last, outId == key.bufId {
            cachedHalfCastKey = nil
          }
        }
      }
    }

    private func ensureComputeEncoderLocked() throws -> MTLComputeCommandEncoder {
      if let existing = activeEncoder {
        return existing
      }
      let cmdBuf: MTLCommandBuffer
      if let existingCB = activeCommandBuffer {
        cmdBuf = existingCB
      } else {
        guard let created = commandQueue.makeCommandBufferWithUnretainedReferences() else {
          throw MetalError.commandBufferFailed(reason: "makeCommandBuffer returned nil")
        }
        activeCommandBuffer = created
        cmdBuf = created
      }
      guard let createdEnc = cmdBuf.makeComputeCommandEncoder() else {
        throw MetalError.commandBufferFailed(reason: "makeComputeCommandEncoder returned nil")
      }
      activeEncoder = createdEnc
      return createdEnc
    }

    private func endActiveComputeEncoderLocked() {
      if let enc = activeEncoder {
        enc.endEncoding()
        activeEncoder = nil
      }
      pendingReuseBarrier = false
    }

    internal func isHalfCastCacheHit(bufId: UInt64, byteOffset: Int, elemCount: Int) -> Bool {
      lock.lock()
      defer { lock.unlock() }
      guard let key = cachedHalfCastKey else { return false }
      return key.bufId == bufId && key.byteOffset == byteOffset && key.elemCount == elemCount
    }

    internal func recordHalfCastCache(bufId: UInt64, byteOffset: Int, elemCount: Int) {
      lock.lock()
      cachedHalfCastKey = (bufId, byteOffset, elemCount)
      lock.unlock()
    }

    internal func encodeComputeIndirect(
      label: @autoclosure () -> String,
      pipeline: MTLComputePipelineState,
      indirectBuffer: MTLBuffer,
      indirectBufferOffset: Int,
      threadgroupSize: MTLSize,
      touchedIDs: [UInt64],
      configure: (MTLComputeCommandEncoder) -> Void
    ) throws {
      lock.lock()
      defer { lock.unlock() }

      if gpuTimingEnabled {
        let labelStr = label()
        try flushAndWaitLocked()
        guard let cmdBuf = commandQueue.makeCommandBufferWithUnretainedReferences(),
          let enc = cmdBuf.makeComputeCommandEncoder()
        else {
          throw MetalError.commandBufferFailed(reason: "Failed to start timed indirect command.")
        }
        enc.setComputePipelineState(pipeline)
        configure(enc)
        enc.dispatchThreadgroups(
          indirectBuffer: indirectBuffer,
          indirectBufferOffset: indirectBufferOffset,
          threadsPerThreadgroup: threadgroupSize
        )
        enc.endEncoding()
        cmdBuf.commit()
        cmdBuf.waitUntilCompleted()
        counters.queueSubmits &+= 1
        counters.fenceWaits &+= 1
        if let err = cmdBuf.error {
          throw MetalError.commandBufferFailed(reason: err.localizedDescription)
        }
        let elapsedMs = max(0.0, (cmdBuf.gpuEndTime - cmdBuf.gpuStartTime) * 1000.0)
        var entry = gpuTimingByName[labelStr] ?? (0, 0.0)
        entry.calls &+= 1
        entry.ms += elapsedMs
        gpuTimingByName[labelStr] = entry
        cachedHalfCastKey = nil
        return
      }

      let enc = try ensureComputeEncoderLocked()
      if pendingReuseBarrier {
        enc.memoryBarrier(scope: .buffers)
        pendingReuseBarrier = false
      }

      enc.setComputePipelineState(pipeline)
      configure(enc)
      enc.dispatchThreadgroups(
        indirectBuffer: indirectBuffer,
        indirectBufferOffset: indirectBufferOffset,
        threadsPerThreadgroup: threadgroupSize
      )
      for id in touchedIDs {
        touchedBufferIDs.insert(id)
        if let alloc = allocations[id] {
          touchedMTLBuffers.insert(ObjectIdentifier(alloc.mtlBuffer))
        }
      }
      cachedHalfCastKey = nil
    }

    public func kickPendingWork() throws {
      lock.lock()
      defer { lock.unlock() }
      // 既に早期キック済みかつ小規模ディスパッチ（Decode 中盤等）なら不要な CB 分割を避ける。
      if hasEarlyKickedCurrentBatch && activeDispatchCount < 400 {
        return
      }
      kickPendingWorkLocked()
    }

    private func kickPendingWorkLocked() {
      guard let cmdBuf = activeCommandBuffer else { return }
      hasEarlyKickedCurrentBatch = true
      endActiveComputeEncoderLocked()
      activeCommandBuffer = nil
      activeDispatchCount = 0
      var attachedReleases = activeDeferredReleases
      var attachedBytes = activeDeferredBytes
      activeDeferredReleases.removeAll(keepingCapacity: true)
      activeDeferredBytes = 0
      for bucket in 0...Self.maxPoolBucketShift {
        guard !inFlightStoragePools[bucket].isEmpty else { continue }
        for buf in inFlightStoragePools[bucket] {
          attachedReleases.append(
            Allocation(id: 0, mtlBuffer: buf, byteCount: buf.length, usage: .storage))
          attachedBytes += buf.length
          totalDeferredReleaseBytes += buf.length
        }
        inFlightStoragePools[bucket].removeAll(keepingCapacity: true)
      }
      commitResidencySetIfDirtyLocked()
      cmdBuf.commit()
      counters.queueSubmits &+= 1
      inFlightCommandBuffers.append((cb: cmdBuf, releases: attachedReleases, bytes: attachedBytes))
    }

    private func reapCompletedInFlightLocked() {
      while let first = inFlightCommandBuffers.first, first.cb.status == .completed {
        inFlightCommandBuffers.removeFirst()
        totalDeferredReleaseBytes = max(0, totalDeferredReleaseBytes - first.bytes)
        for alloc in first.releases {
          recycleCompletedAllocationLocked(alloc)
        }
      }
      if inFlightCommandBuffers.isEmpty && activeCommandBuffer == nil {
        touchedBufferIDs.removeAll(keepingCapacity: true)
        touchedMTLBuffers.removeAll(keepingCapacity: true)
        promoteInFlightPoolsToIdleLocked()
        drainActiveDeferredReleasesLocked()
      }
    }

    private func waitOldestInFlightLocked() throws {
      guard !inFlightCommandBuffers.isEmpty else { return }
      let oldest = inFlightCommandBuffers.removeFirst()
      let t0 = BackendProfileCounters.seconds
      oldest.cb.waitUntilCompleted()
      counters.fenceWaits &+= 1
      counters.fenceWaitMs += (BackendProfileCounters.seconds - t0) * 1000.0
      totalDeferredReleaseBytes = max(0, totalDeferredReleaseBytes - oldest.bytes)
      for alloc in oldest.releases {
        recycleCompletedAllocationLocked(alloc)
      }
      if let err = oldest.cb.error {
        throw MetalError.commandBufferFailed(reason: err.localizedDescription)
      }
      if inFlightCommandBuffers.isEmpty && activeCommandBuffer == nil {
        touchedBufferIDs.removeAll(keepingCapacity: true)
        touchedMTLBuffers.removeAll(keepingCapacity: true)
        promoteInFlightPoolsToIdleLocked()
        drainActiveDeferredReleasesLocked()
      }
    }

    public func flushAndWait() throws {
      lock.lock()
      defer { lock.unlock() }
      try flushAndWaitLocked()
    }

    private func flushAndWaitLocked() throws {
      endActiveComputeEncoderLocked()
      cachedHalfCastKey = nil
      if let cmdBuf = activeCommandBuffer {
        activeCommandBuffer = nil
        activeDispatchCount = 0
        let attachedReleases = activeDeferredReleases
        let attachedBytes = activeDeferredBytes
        activeDeferredReleases.removeAll(keepingCapacity: true)
        activeDeferredBytes = 0
        commitResidencySetIfDirtyLocked()
        cmdBuf.commit()
        counters.queueSubmits &+= 1
        inFlightCommandBuffers.append(
          (cb: cmdBuf, releases: attachedReleases, bytes: attachedBytes))
      }
      if !inFlightCommandBuffers.isEmpty {
        let t0 = BackendProfileCounters.seconds
        let pending = inFlightCommandBuffers
        inFlightCommandBuffers.removeAll(keepingCapacity: true)
        var firstError: Error?
        for entry in pending {
          if entry.cb.status != .completed {
            entry.cb.waitUntilCompleted()
            counters.fenceWaits &+= 1
          }
          if firstError == nil, let err = entry.cb.error {
            firstError = MetalError.commandBufferFailed(reason: err.localizedDescription)
          }
          for alloc in entry.releases {
            recycleCompletedAllocationLocked(alloc)
          }
        }
        counters.fenceWaitMs += (BackendProfileCounters.seconds - t0) * 1000.0
        if let firstError {
          touchedBufferIDs.removeAll(keepingCapacity: true)
          touchedMTLBuffers.removeAll(keepingCapacity: true)
          promoteInFlightPoolsToIdleLocked()
          drainActiveDeferredReleasesLocked()
          totalDeferredReleaseBytes = 0
          throw firstError
        }
      }
      touchedBufferIDs.removeAll(keepingCapacity: true)
      touchedMTLBuffers.removeAll(keepingCapacity: true)
      hasEarlyKickedCurrentBatch = false
      promoteInFlightPoolsToIdleLocked()
      drainActiveDeferredReleasesLocked()
      totalDeferredReleaseBytes = 0
    }

    private func flushAndWaitLockedNoThrow() {
      lock.lock()
      defer { lock.unlock() }
      try? flushAndWaitLocked()
    }

    private func drainActiveDeferredReleasesLocked() {
      totalDeferredReleaseBytes = max(0, totalDeferredReleaseBytes - activeDeferredBytes)
      activeDeferredBytes = 0
      guard !activeDeferredReleases.isEmpty else { return }
      let toRecycle = activeDeferredReleases
      activeDeferredReleases.removeAll(keepingCapacity: true)
      for alloc in toRecycle {
        recycleCompletedAllocationLocked(alloc)
      }
    }
  }
#else
  public final class MetalDevice: @unchecked Sendable {
    public static let backendTag = "metal"
    public static let isSupportedPlatform = false
    public static var isAvailable: Bool { false }
  }
#endif
