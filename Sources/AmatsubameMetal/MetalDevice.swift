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

    // スクラッチ（.storage）バッファの 2 冪サイズバケット別再利用プール（最大 16 MiB × 4 本）。
    // 32 GiB Unified Memory 環境で 21+ GiB モデル常駐時に長文 Prefill がスワップ領域へ溢れるのを防ぐため
    // プール滞留上限を低く抑え、Decode/Prefill の高頻度小〜中バッファのみを高速再利用する。
    private static let maxPoolBucketShift = 24  // 16 MiB
    private static let maxBuffersPerBucket = 4
    private var freeStoragePools: [[MTLBuffer]] = Array(
      repeating: [], count: maxPoolBucketShift + 1
    )

    // バッチコマンドバッファ・単一コンピュートエンコーダ管理。
    // コマンドバッファ単位で未解放バッファを紐付けて完了済み CB から順次即座にプール返却する。
    // Prefill 中に未解放バッファが 256 MiB を超えたら非ブロッキングで早期コミット（パイプライン化）し、
    // 合計滞留が 1 GiB を超えた場合もパイプライン全体を止めず最古の CB のみ完了待ちしてメモリを回収する。
    // コンピュートエンコーダは `.serial` を使用（Apple Silicon の Metal ドライバはバッファ単位の
    // 自動ハザード追跡で独立ディスパッチをオーバーラップ実行するため、`.concurrent` + 明示バリアより高速）。
    private static let deferredKickThresholdBytes = 256 * 1024 * 1024
    private static let maxDeferredReleaseBytes = 1024 * 1024 * 1024
    private var activeCommandBuffer: MTLCommandBuffer?
    private var activeEncoder: MTLComputeCommandEncoder?
    private var activeDispatchCount: Int = 0
    private var touchedBufferIDs: Set<UInt64> = []
    private var activeDeferredReleases: [Allocation] = []
    private var activeDeferredBytes: Int = 0
    private var inFlightCommandBuffers:
      [(cb: MTLCommandBuffer, releases: [Allocation], bytes: Int)] =
        []
    private var totalDeferredReleaseBytes: Int = 0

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
        if let buf = freeStoragePools[bucket].popLast() {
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
        if activeCommandBuffer != nil || !inFlightCommandBuffers.isEmpty {
          activeDeferredReleases.append(alloc)
          activeDeferredBytes += alloc.mtlBuffer.length
          totalDeferredReleaseBytes += alloc.mtlBuffer.length
        } else {
          recycleAllocationLocked(alloc)
        }
      }
      lock.unlock()
    }

    private func recycleAllocationLocked(_ alloc: Allocation) {
      guard !alloc.isZeroCopy, alloc.usage == .storage,
        let bucket = Self.poolBucketIndex(for: alloc.mtlBuffer.length)
      else {
        return
      }
      if freeStoragePools[bucket].count < Self.maxBuffersPerBucket {
        freeStoragePools[bucket].append(alloc.mtlBuffer)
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
      let alloc = try lookupAllocation(buffer)
      let (end, overflow) = offset.addingReportingOverflow(data.count)
      guard offset >= 0, !overflow, end <= alloc.byteCount else {
        throw BackendError.outOfBoundsAccess(
          offset: offset, length: data.count, capacity: alloc.byteCount
        )
      }
      guard data.count > 0, let src = data.baseAddress else { return }
      let t0 = BackendProfileCounters.seconds
      lock.lock()
      // 飛行中のコマンドバッファが触れていない新規バッファ（PLE 埋め込みアップロード等）への書き込みは
      // 同期フラッシュ不要（releaseBuffer は飛行中バッファを deferredReleases へ退避するため競合しない）。
      if touchedBufferIDs.contains(buffer.id) {
        try flushAndWaitLocked()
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
      if !touchedBufferIDs.contains(buffer.id) {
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
      lock.unlock()
    }

    // MARK: - コマンドエンコード・送信・同期

    internal func encodeCompute(
      label: String,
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
        var entry = gpuTimingByName[label] ?? (0, 0.0)
        entry.calls &+= 1
        entry.ms += elapsedMs
        gpuTimingByName[label] = entry
        if !label.hasPrefix("gemm_m4_") && label != "cast_f32_to_f16" {
          cachedHalfCastKey = nil
        } else if let key = cachedHalfCastKey, let outId = touchedIDs.last, outId == key.bufId {
          cachedHalfCastKey = nil
        }
        return
      }

      let enc = try ensureComputeEncoderLocked()

      enc.setComputePipelineState(pipeline)
      configure(enc)
      enc.dispatchThreadgroups(gridGroups, threadsPerThreadgroup: threadgroupSize)
      for id in touchedIDs {
        touchedBufferIDs.insert(id)
      }
      activeDispatchCount &+= 1
      // 先頭 96 ディスパッチ（Layer 0 PLE kick 後の約 4 層分）を早期コミットして GPU を即座に起動し、
      // 残り 35 層の CPU コマンドエンコード（~1.5 ms）を GPU 実行と完全並列重複させる。
      if inFlightCommandBuffers.count <= 1 && activeDispatchCount == 96 {
        kickPendingWorkLocked()
      }
      // キャッシュ対象バッファへ書き込むディスパッチのみ FP16 入力キャッシュを無効化する。
      // `writeIDs` が明示され `key.bufId` を含まない演算（`moe_router_topk` や連続射影）では維持する。
      if let key = cachedHalfCastKey {
        if let writeIDs {
          if writeIDs.contains(key.bufId) {
            cachedHalfCastKey = nil
          }
        } else if !label.hasPrefix("gemm_m4_") && label != "cast_f32_to_f16" {
          cachedHalfCastKey = nil
        } else if let outId = touchedIDs.last, outId == key.bufId {
          cachedHalfCastKey = nil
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
      label: String,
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
        var entry = gpuTimingByName[label] ?? (0, 0.0)
        entry.calls &+= 1
        entry.ms += elapsedMs
        gpuTimingByName[label] = entry
        cachedHalfCastKey = nil
        return
      }

      let enc = try ensureComputeEncoderLocked()

      enc.setComputePipelineState(pipeline)
      configure(enc)
      enc.dispatchThreadgroups(
        indirectBuffer: indirectBuffer,
        indirectBufferOffset: indirectBufferOffset,
        threadsPerThreadgroup: threadgroupSize
      )
      for id in touchedIDs {
        touchedBufferIDs.insert(id)
      }
      cachedHalfCastKey = nil
    }

    public func kickPendingWork() throws {
      lock.lock()
      defer { lock.unlock() }
      kickPendingWorkLocked()
    }

    private func kickPendingWorkLocked() {
      guard let cmdBuf = activeCommandBuffer else { return }
      endActiveComputeEncoderLocked()
      activeCommandBuffer = nil
      activeDispatchCount = 0
      let attachedReleases = activeDeferredReleases
      let attachedBytes = activeDeferredBytes
      activeDeferredReleases.removeAll(keepingCapacity: true)
      activeDeferredBytes = 0
      cmdBuf.commit()
      counters.queueSubmits &+= 1
      inFlightCommandBuffers.append((cb: cmdBuf, releases: attachedReleases, bytes: attachedBytes))
    }

    private func reapCompletedInFlightLocked() {
      while let first = inFlightCommandBuffers.first, first.cb.status == .completed {
        inFlightCommandBuffers.removeFirst()
        totalDeferredReleaseBytes = max(0, totalDeferredReleaseBytes - first.bytes)
        for alloc in first.releases {
          recycleAllocationLocked(alloc)
        }
      }
      if inFlightCommandBuffers.isEmpty && activeCommandBuffer == nil {
        touchedBufferIDs.removeAll(keepingCapacity: true)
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
        recycleAllocationLocked(alloc)
      }
      if let err = oldest.cb.error {
        throw MetalError.commandBufferFailed(reason: err.localizedDescription)
      }
      if inFlightCommandBuffers.isEmpty && activeCommandBuffer == nil {
        touchedBufferIDs.removeAll(keepingCapacity: true)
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
          entry.cb.waitUntilCompleted()
          counters.fenceWaits &+= 1
          if firstError == nil, let err = entry.cb.error {
            firstError = MetalError.commandBufferFailed(reason: err.localizedDescription)
          }
          for alloc in entry.releases {
            recycleAllocationLocked(alloc)
          }
        }
        counters.fenceWaitMs += (BackendProfileCounters.seconds - t0) * 1000.0
        if let firstError {
          touchedBufferIDs.removeAll(keepingCapacity: true)
          drainActiveDeferredReleasesLocked()
          totalDeferredReleaseBytes = 0
          throw firstError
        }
      }
      touchedBufferIDs.removeAll(keepingCapacity: true)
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
        recycleAllocationLocked(alloc)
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
