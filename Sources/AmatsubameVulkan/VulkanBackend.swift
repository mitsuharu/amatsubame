import AmatsubameBackend
import AmatsubameCore
import Foundation

#if canImport(Darwin)
  import Darwin
#elseif canImport(Glibc)
  import Glibc
#elseif canImport(ucrt)
  import ucrt
#endif
#if canImport(CVulkan)
  extension VulkanBackend {
    public func readProfileCounters() -> BackendProfileCounters { device.readProfileCounters() }
    public func consumeGPUTimingSummary() -> [(name: String, calls: UInt64, ms: Double)] {
      device.consumeGPUTimingSummary()
    }
    public var pipelineCacheInitialBytes: Int { pipelines.loadedInitialBytes }
    @discardableResult
    public func flushPipelineCacheToDisk() -> Int { pipelines.saveToDisk() }
  }

  extension VulkanBackend: DeviceSparseAttentionBackend {}

  extension VulkanBackend: AsyncStageHandoffBackend {
    public func beginAsyncStageDownload(from view: TensorView) throws -> (any Sendable)? {
      guard view.dtype == .float32 else { return nil }
      return try device.beginAsyncDownload(
        from: view.buffer,
        offset: view.byteOffset,
        byteCount: view.shape.elementCount * 4
      )
    }

    public func recordDeferredStageUpload(
      to view: TensorView,
      fillStaging: @escaping @Sendable (UnsafeMutableRawBufferPointer) throws -> Void
    ) throws -> Bool {
      guard view.dtype == .float32 else { return false }
      return try device.recordDeferredUpload(
        to: view.buffer,
        offset: view.byteOffset,
        byteCount: view.shape.elementCount * 4,
        fill: fillStaging
      )
    }

    public func finishAsyncStageDownload(
      _ token: any Sendable,
      into dest: UnsafeMutableRawBufferPointer
    ) throws {
      guard let state = token as? VulkanDevice.AsyncDownloadState else {
        throw VulkanError.invalidDispatch(reason: "Invalid async stage download token.")
      }
      try device.finishAsyncDownload(state, into: dest)
    }

    public func cancelAsyncStageDownload(_ token: any Sendable) {
      if let state = token as? VulkanDevice.AsyncDownloadState {
        device.cancelAsyncDownload(state)
      }
    }

    public func clearPendingDeferredUpload() {
      device.clearPendingDeferredUpload()
    }

    public func submitDeferredStageNonBlocking() throws {
      try device.submitDeferredBatchNonBlocking()
    }
  }
  import CVulkan

  // GLSL Compute Shader（SPIR-V 1.5 / Vulkan 1.2）で ComputeBackend 全プリミティブを実行するバックエンド。
  // Lavapipe（CI）および RTX 4070 実機の両方で CPUBackend と数値一致するベースライン経路を提供する。
  public final class VulkanBackend: ComputeBackend, @unchecked Sendable {
    public let device: VulkanDevice
    public let stagingRing: VulkanStagingRing?
    public let dispatcher: VulkanKernelDispatcher
    public var capabilities: DeviceCapabilities { device.capabilities }

    let pipelines: VulkanPipelineCache

    // 長コンテキスト Decode / Prefill 毎トークンの一時バッファ確保・解放チャーン（40 回/tok）を
    // 排除するための永続再利用スクラッチスロット。
    private let scratchLock = NSLock()
    private var sparseScoresScratch: (buffer: DeviceBuffer, capacity: Int)?
    private var sparseSelectedScratch: (buffer: DeviceBuffer, capacity: Int)?
    private var splitKPartialOutScratch: (buffer: DeviceBuffer, capacity: Int)?
    private var splitKPartialLSEScratch: (buffer: DeviceBuffer, capacity: Int)?
    private var logitPenaltyPairsScratch: (buffer: DeviceBuffer, capacity: Int)?
    private var logitAllowedBitmaskScratch: (buffer: DeviceBuffer, capacity: Int)?
    private var f32CoopMatSplitKScratch: (buffer: DeviceBuffer, capacity: Int)?

    deinit {
      scratchLock.lock()
      let bufs = [
        sparseScoresScratch?.buffer,
        sparseSelectedScratch?.buffer,
        splitKPartialOutScratch?.buffer,
        splitKPartialLSEScratch?.buffer,
        logitPenaltyPairsScratch?.buffer,
        logitAllowedBitmaskScratch?.buffer,
        f32CoopMatSplitKScratch?.buffer,
      ]
      sparseScoresScratch = nil
      sparseSelectedScratch = nil
      splitKPartialOutScratch = nil
      splitKPartialLSEScratch = nil
      logitPenaltyPairsScratch = nil
      logitAllowedBitmaskScratch = nil
      f32CoopMatSplitKScratch = nil
      scratchLock.unlock()
      for b in bufs.compactMap({ $0 }) {
        device.releaseBuffer(b)
      }
    }

    internal enum PersistentScratchKind {
      case sparseScores
      case sparseSelected
      case splitKPartialOut
      case splitKPartialLSE
      case logitPenaltyPairs
      case logitAllowedBitmask
      case f32CoopMatSplitK
    }

    internal func persistentScratchBuffer(
      _ kind: PersistentScratchKind,
      minBytes: Int
    ) throws -> DeviceBuffer {
      let needed = max(minBytes, 256)
      scratchLock.lock()
      let current: (buffer: DeviceBuffer, capacity: Int)?
      switch kind {
      case .sparseScores: current = sparseScoresScratch
      case .sparseSelected: current = sparseSelectedScratch
      case .splitKPartialOut: current = splitKPartialOutScratch
      case .splitKPartialLSE: current = splitKPartialLSEScratch
      case .logitPenaltyPairs: current = logitPenaltyPairsScratch
      case .logitAllowedBitmask: current = logitAllowedBitmaskScratch
      case .f32CoopMatSplitK: current = f32CoopMatSplitKScratch
      }
      if let current, current.capacity >= needed {
        scratchLock.unlock()
        return current.buffer
      }
      scratchLock.unlock()

      let newBuf = try device.allocateBuffer(bytes: needed, usage: .storage)
      scratchLock.lock()
      let old: DeviceBuffer?
      switch kind {
      case .sparseScores:
        old = sparseScoresScratch?.buffer
        sparseScoresScratch = (newBuf, needed)
      case .sparseSelected:
        old = sparseSelectedScratch?.buffer
        sparseSelectedScratch = (newBuf, needed)
      case .splitKPartialOut:
        old = splitKPartialOutScratch?.buffer
        splitKPartialOutScratch = (newBuf, needed)
      case .splitKPartialLSE:
        old = splitKPartialLSEScratch?.buffer
        splitKPartialLSEScratch = (newBuf, needed)
      case .logitPenaltyPairs:
        old = logitPenaltyPairsScratch?.buffer
        logitPenaltyPairsScratch = (newBuf, needed)
      case .logitAllowedBitmask:
        old = logitAllowedBitmaskScratch?.buffer
        logitAllowedBitmaskScratch = (newBuf, needed)
      case .f32CoopMatSplitK:
        old = f32CoopMatSplitKScratch?.buffer
        f32CoopMatSplitKScratch = (newBuf, needed)
      }
      scratchLock.unlock()
      if let old {
        device.releaseBuffer(old)
      }
      return newBuf
    }

    public init(
      device: VulkanDevice,
      stagingSlotCount: Int = 4,
      stagingSlotBytes: Int = 4 * 1024 * 1024,
      pipelineCacheDirectory: URL? = nil
    ) {
      self.device = device
      self.pipelines = VulkanPipelineCache(
        device: device,
        cacheDirectory: pipelineCacheDirectory
      )
      self.dispatcher = VulkanKernelDispatcher(
        capabilities: device.capabilities,
        cooperativeMatrixTile16Enabled: device.cooperativeMatrixF16F32Tile16Enabled
      )
      self.stagingRing = try? VulkanStagingRing(
        device: device,
        slotCount: stagingSlotCount,
        slotBytes: stagingSlotBytes
      )
    }

    public convenience init(
      preference: VulkanDevicePreference = .automatic,
      enableValidation: Bool? = nil,
      enableProfiling: Bool? = nil,
      stagingSlotCount: Int = 4,
      stagingSlotBytes: Int = 4 * 1024 * 1024,
      pipelineCacheDirectory: URL? = nil
    ) throws {
      let dev = try VulkanDevice(
        preference: preference,
        enableValidation: enableValidation,
        enableProfiling: enableProfiling
      )
      self.init(
        device: dev,
        stagingSlotCount: stagingSlotCount,
        stagingSlotBytes: stagingSlotBytes,
        pipelineCacheDirectory: pipelineCacheDirectory
      )
    }

    // MARK: - メモリ管理・転送

    public func allocate(bytes: Int, usage: BufferUsage) throws -> DeviceBuffer {
      try device.allocateBuffer(bytes: bytes, usage: usage)
    }

    public func release(_ buffer: DeviceBuffer) {
      device.releaseBuffer(buffer)
    }

    public func upload(
      _ data: UnsafeRawBufferPointer,
      to buffer: DeviceBuffer,
      offset: Int
    ) throws {
      // 通常アップロードは VulkanDevice の 32 MiB 永続マップ済みバッチステージングへ記録し、
      // MoE スラブ（3 セグメント）や RoPE / gather インデックスのたびに GPU フラッシュと
      // 同期フェンス待ちが発生するボトルネックを完全に排除する。
      // 専用 Transfer Queue の非同期先読みが必要な場合は enqueueAsyncUpload / waitTransfer を使用する。
      try device.upload(data, to: buffer, offset: offset)
    }

    public var supportsDirectStagingUpload: Bool { true }

    public func uploadFromDirectReader(
      byteCount: Int,
      to buffer: DeviceBuffer,
      offset: Int,
      readChunk: (_ dst: UnsafeMutableRawPointer, _ srcOffset: Int, _ count: Int) throws -> Bool
    ) throws -> Bool {
      try device.uploadFromDirectReader(
        byteCount: byteCount, to: buffer, offset: offset, readChunk: readChunk)
    }

    public func enqueueAsyncUpload(
      _ data: UnsafeRawBufferPointer,
      to buffer: DeviceBuffer,
      offset: Int = 0
    ) throws -> VulkanTransferTicket {
      guard let ring = stagingRing else {
        throw VulkanError.invalidDispatch(reason: "VulkanStagingRing is not initialized.")
      }
      return try ring.enqueueUpload(data, to: buffer, dstOffset: offset)
    }

    public func waitTransfer(_ ticket: VulkanTransferTicket) throws {
      try stagingRing?.wait(ticket)
    }

    public func download(
      from buffer: DeviceBuffer,
      offset: Int,
      into dest: UnsafeMutableRawBufferPointer
    ) throws {
      try device.download(from: buffer, offset: offset, into: dest)
    }

    public func downloadBatch(_ segments: [BufferDownloadSegment]) throws -> [Data] {
      try device.downloadBatch(segments)
    }

    public func kickPendingWork() throws {
      try device.kickPendingWork()
    }

    public func clearBuffer(_ buffer: DeviceBuffer, offset: Int, byteCount: Int) throws {
      try device.clearBuffer(buffer, offset: offset, byteCount: byteCount)
    }

    // MARK: - 基本演算プリミティブ（すべて SPIR-V Compute Shader で実行）

    public func rmsNorm(
      input: TensorView,
      weight: TensorView,
      eps: Float,
      weightOffset: Float = 1.0,
      groupSize: Int? = nil,
      output: TensorView
    ) throws {
      try requireFloat32(input, operation: "rmsNorm.input")
      try requireFloat32(output, operation: "rmsNorm.output")
      guard input.shape == output.shape, !input.shape.dimensions.isEmpty else {
        throw BackendError.shapeMismatch(
          operation: "rmsNorm",
          expected: "\(input.shape)",
          actual: "\(output.shape)"
        )
      }
      let lastDim = input.shape.dimensions[input.shape.rank - 1]
      guard weight.shape.dimensions == [lastDim] else {
        throw BackendError.shapeMismatch(
          operation: "rmsNorm.weight",
          expected: "[\(lastDim)]",
          actual: "\(weight.shape)"
        )
      }
      let effectiveGroupSize = groupSize ?? lastDim
      guard effectiveGroupSize > 0, lastDim % effectiveGroupSize == 0 else {
        throw BackendError.invalidGroupSize(lastDim: lastDim, groupSize: effectiveGroupSize)
      }

      let wMode = try dtypeMode(weight.dtype, operation: "rmsNorm.weight")
      let numRows = input.shape.elementCount / lastDim
      let groupsPerRow = lastDim / effectiveGroupSize
      let totalGroups = numRows * groupsPerRow
      if totalGroups == 0 { return }

      let (xBuf, wBuf, yBuf) = try device.lookupBuffers(input.buffer, weight.buffer, output.buffer)

      struct RMSNormPC {
        let numRows: UInt32
        let rowWidth: UInt32
        let groupSize: UInt32
        let xOffset: UInt32
        let wByteOffset: UInt32
        let yOffset: UInt32
        let wDtypeMode: UInt32
        let eps: Float
        let weightOffset: Float
      }

      let useVec4Aligned =
        (effectiveGroupSize & 3) == 0
        && (lastDim & 3) == 0
        && (input.byteOffset & 15) == 0
        && (output.byteOffset & 15) == 0
      let useWarpPath =
        device.supportsWave32
        && effectiveGroupSize == 128
        && useVec4Aligned

      let pipeName: String
      if useWarpPath {
        pipeName = "rmsnorm_warp"
      } else if useVec4Aligned {
        pipeName = "rmsnorm_vec4"
      } else {
        pipeName = "rmsnorm"
      }
      let pipe = try pipelines.pipeline(
        named: pipeName,
        bindingCount: 3,
        pushConstantSize: MemoryLayout<RMSNormPC>.size
      )
      let pc = RMSNormPC(
        numRows: UInt32(numRows),
        rowWidth: UInt32(lastDim),
        groupSize: UInt32(effectiveGroupSize),
        xOffset: UInt32(input.byteOffset / 4),
        wByteOffset: UInt32(weight.byteOffset),
        yOffset: UInt32(output.byteOffset / 4),
        wDtypeMode: wMode,
        eps: eps,
        weightOffset: weightOffset
      )
      try pipe.dispatch3(
        xBuf,
        wBuf,
        yBuf,
        pushConstants: pc,
        groupCountX: UInt32(useWarpPath ? (totalGroups + 7) / 8 : totalGroups)
      )
    }

    private func dispatchReduceSplitK(
      partialVk: VkBuffer,
      yBuf: VkBuffer,
      totalElems: Int,
      splitK: Int,
      yFloatOffset: Int
    ) throws {
      struct ReduceSplitKPC {
        let totalElements: UInt32
        let splitK: UInt32
        let yOffset: UInt32
      }
      let useVec4 = totalElems.isMultiple(of: 4) && yFloatOffset.isMultiple(of: 4)
      let count = useVec4 ? (totalElems / 4) : totalElems
      let offset = useVec4 ? (yFloatOffset / 4) : yFloatOffset
      let pipeName = useVec4 ? "reduce_splitk_f32_vec4" : "reduce_splitk_f32"
      let reducePipe = try pipelines.pipeline(
        named: pipeName,
        bindingCount: 2,
        pushConstantSize: MemoryLayout<ReduceSplitKPC>.size
      )
      try reducePipe.dispatch2(
        partialVk,
        yBuf,
        pushConstants: ReduceSplitKPC(
          totalElements: UInt32(count),
          splitK: UInt32(splitK),
          yOffset: UInt32(offset)
        ),
        groupCountX: UInt32((count + 255) / 256),
        writeBindingMask: (1 << 1),
        timingLabel: device.isGPUTimingEnabled ? pipeName : nil
      )
    }

    private func dispatchReduceSplitKSplit(
      partialVk: VkBuffer,
      dstABuf: VkBuffer,
      dstBBuf: VkBuffer,
      rows: Int,
      firstCols: Int,
      secondCols: Int,
      splitK: Int,
      dstAByteOffset: Int,
      dstBByteOffset: Int,
      firstSiluScale: Float
    ) throws {
      struct ReduceSplitKSplitPC {
        let rows: UInt32
        let firstCols4: UInt32
        let secondCols4: UInt32
        let splitK: UInt32
        let dstAOffset4: UInt32
        let dstBOffset4: UInt32
        let firstSiluScale: Float
      }
      let firstCols4 = firstCols / 4
      let secondCols4 = secondCols / 4
      let totalCols4 = firstCols4 + secondCols4
      let pipe = try pipelines.pipeline(
        named: "reduce_splitk_split_f32_vec4",
        bindingCount: 3,
        pushConstantSize: MemoryLayout<ReduceSplitKSplitPC>.size
      )
      let groupCountX = (totalCols4 <= 96) ? 1 : ((totalCols4 + 63) / 64)
      try pipe.dispatch3(
        partialVk,
        dstABuf,
        dstBBuf,
        pushConstants: ReduceSplitKSplitPC(
          rows: UInt32(rows),
          firstCols4: UInt32(firstCols4),
          secondCols4: UInt32(secondCols4),
          splitK: UInt32(splitK),
          dstAOffset4: UInt32(dstAByteOffset / 16),
          dstBOffset4: UInt32(dstBByteOffset / 16),
          firstSiluScale: firstSiluScale
        ),
        groupCountX: UInt32(groupCountX),
        groupCountY: UInt32(rows),
        writeBindingMask: (1 << 1) | (1 << 2),
        timingLabel: device.isGPUTimingEnabled
          ? "reduce_splitk_split_f32_vec4[\(rows)x\(firstCols)+\(secondCols)]" : nil
      )
    }

    public func linearSplitLastDim(
      input: TensorView,
      weight: MatrixWeightView,
      firstCols: Int,
      firstSiluScale: Float,
      first: TensorView,
      second: TensorView
    ) throws {
      try requireFloat32(input, operation: "linearSplitLastDim.input")
      try requireFloat32(first, operation: "linearSplitLastDim.first")
      try requireFloat32(second, operation: "linearSplitLastDim.second")
      guard input.shape.rank == 2 else {
        throw BackendError.shapeMismatch(
          operation: "linearSplitLastDim",
          expected: "rank 2",
          actual: "\(input.shape)"
        )
      }
      let rows = input.shape.dimensions[0]
      let inDim = input.shape.dimensions[1]
      guard inDim == weight.inFeatures else {
        throw BackendError.shapeMismatch(
          operation: "linearSplitLastDim.input",
          expected: "last dim \(weight.inFeatures)",
          actual: "\(inDim)"
        )
      }
      let outFeatures = weight.outFeatures
      let secondCols = outFeatures - firstCols
      guard firstCols >= 0, secondCols >= 0,
        first.shape.dimensions == [rows, firstCols],
        second.shape.dimensions == [rows, secondCols]
      else {
        throw BackendError.shapeMismatch(
          operation: "linearSplitLastDim",
          expected: "[\(rows), \(firstCols)] + [\(rows), \(secondCols)]",
          actual: "\(first.shape) + \(second.shape)"
        )
      }
      if rows == 0 || outFeatures == 0 { return }

      // 16B 整列済み Split-K CoopMat 経路では reduce_splitk と split_columns を 1 カーネルへ融合し、
      // 中間 combined バッファ確保・追加ディスパッチ・フルバリアを完全撤廃する。
      if input.byteOffset.isMultiple(of: 16),
        firstCols.isMultiple(of: 4),
        secondCols.isMultiple(of: 4),
        first.byteOffset.isMultiple(of: 16),
        second.byteOffset.isMultiple(of: 16)
      {
        let selectedKernel = try dispatcher.selectLinearKernel(
          rows: rows,
          outFeatures: outFeatures,
          inFeatures: inDim,
          format: weight.quantFormat,
          byteOffset: weight.byteOffset
        )
        let totalElems = rows * outFeatures
        switch selectedKernel {
        case .cooperativeMatrixQ80, .cooperativeMatrixQ80Tile64x32, .cooperativeMatrixQ80Tile32:
          let tileColDim = (selectedKernel == .cooperativeMatrixQ80) ? 64 : 32
          let tileRowDim = (selectedKernel == .cooperativeMatrixQ80Tile32) ? 32 : 64
          let gx = (outFeatures + tileColDim - 1) / tileColDim
          let gy = (rows + tileRowDim - 1) / tileRowDim
          let baseWGs = gx * gy
          var splitK = 1
          if totalElems <= 262_144 && baseWGs < 128 && inDim >= 1024 {
            let desired = max(1, (128 + baseWGs - 1) / max(1, baseWGs))
            for candidate in [8, 4, 2] {
              if desired >= candidate,
                inDim >= candidate * 256,
                inDim.isMultiple(of: candidate * 32)
              {
                splitK = candidate
                break
              }
            }
          }
          if splitK > 1 {
            struct CoopMatQ80SplitKPC {
              let rows: UInt32
              let outFeatures: UInt32
              let inFeatures: UInt32
              let xOffset: UInt32
              let wByteOffset: UInt32
              let yOffset: UInt32
              let splitK: UInt32
            }
            let partialBuf = try persistentScratchBuffer(
              .f32CoopMatSplitK,
              minBytes: splitK * totalElems * MemoryLayout<Float>.stride
            )
            let (xBuf, wBuf, partialVk, dstABuf, dstBBuf) = try device.lookupBuffers(
              input.buffer, weight.buffer, partialBuf, first.buffer, second.buffer
            )
            let pipe = try pipelines.pipeline(
              named: selectedKernel.rawValue,
              bindingCount: 3,
              pushConstantSize: MemoryLayout<CoopMatQ80SplitKPC>.size
            )
            let pc = CoopMatQ80SplitKPC(
              rows: UInt32(rows),
              outFeatures: UInt32(outFeatures),
              inFeatures: UInt32(inDim),
              xOffset: UInt32(input.byteOffset / 4),
              wByteOffset: UInt32(weight.byteOffset),
              yOffset: 0,
              splitK: UInt32(splitK)
            )
            try pipe.dispatch3(
              xBuf,
              wBuf,
              partialVk,
              pushConstants: pc,
              groupCountX: UInt32(gx),
              groupCountY: UInt32(gy),
              groupCountZ: UInt32(splitK),
              timingLabel: device.isGPUTimingEnabled
                ? "\(selectedKernel.rawValue)_sk\(splitK)[\(outFeatures)x\(inDim)]" : nil
            )
            try dispatchReduceSplitKSplit(
              partialVk: partialVk,
              dstABuf: dstABuf,
              dstBBuf: dstBBuf,
              rows: rows,
              firstCols: firstCols,
              secondCols: secondCols,
              splitK: splitK,
              dstAByteOffset: first.byteOffset,
              dstBByteOffset: second.byteOffset,
              firstSiluScale: firstSiluScale
            )
            dispatcher.recordDispatch(selectedKernel)
            return
          }

        case .cooperativeMatrixF32:
          let gx = (outFeatures + 31) / 32
          let gy = (rows + 63) / 64
          let baseWGs = gx * gy
          var splitK = 1
          if totalElems <= 262_144 && baseWGs < 128 {
            let desired = max(1, (128 + baseWGs - 1) / max(1, baseWGs))
            for candidate in [8, 4, 2] {
              if desired >= candidate,
                inDim >= candidate * 64,
                inDim.isMultiple(of: candidate * 32)
              {
                splitK = candidate
                break
              }
            }
          }
          if splitK > 1 {
            struct CoopMatF32PC {
              let rows: UInt32
              let outFeatures: UInt32
              let inFeatures: UInt32
              let xOffset: UInt32
              let wOffset: UInt32
              let yOffset: UInt32
              let splitK: UInt32
            }
            let partialBuf = try persistentScratchBuffer(
              .f32CoopMatSplitK,
              minBytes: splitK * totalElems * MemoryLayout<Float>.stride
            )
            let (xBuf, wBuf, partialVk, dstABuf, dstBBuf) = try device.lookupBuffers(
              input.buffer, weight.buffer, partialBuf, first.buffer, second.buffer
            )
            let pipe = try pipelines.pipeline(
              named: selectedKernel.rawValue,
              bindingCount: 3,
              pushConstantSize: MemoryLayout<CoopMatF32PC>.size
            )
            let pc = CoopMatF32PC(
              rows: UInt32(rows),
              outFeatures: UInt32(outFeatures),
              inFeatures: UInt32(inDim),
              xOffset: UInt32(input.byteOffset / 4),
              wOffset: UInt32(weight.byteOffset / 4),
              yOffset: 0,
              splitK: UInt32(splitK)
            )
            try pipe.dispatch3(
              xBuf,
              wBuf,
              partialVk,
              pushConstants: pc,
              groupCountX: UInt32(gx),
              groupCountY: UInt32(gy),
              groupCountZ: UInt32(splitK),
              timingLabel: device.isGPUTimingEnabled
                ? "\(selectedKernel.rawValue)_sk\(splitK)[\(outFeatures)x\(inDim)]" : nil
            )
            try dispatchReduceSplitKSplit(
              partialVk: partialVk,
              dstABuf: dstABuf,
              dstBBuf: dstBBuf,
              rows: rows,
              firstCols: firstCols,
              secondCols: secondCols,
              splitK: splitK,
              dstAByteOffset: first.byteOffset,
              dstBByteOffset: second.byteOffset,
              firstSiluScale: firstSiluScale
            )
            dispatcher.recordDispatch(selectedKernel)
            return
          }

        case .cooperativeMatrixQ4K, .cooperativeMatrixQ4KTile64x32,
          .cooperativeMatrixQ5K, .cooperativeMatrixQ5KTile64x32,
          .cooperativeMatrixQ6K, .cooperativeMatrixQ6KTile64x32:
          let tileColDim: Int
          switch selectedKernel {
          case .cooperativeMatrixQ4KTile64x32, .cooperativeMatrixQ5KTile64x32,
            .cooperativeMatrixQ6KTile64x32:
            tileColDim = 32
          default:
            tileColDim = 64
          }
          let gx = (outFeatures + tileColDim - 1) / tileColDim
          let gy = (rows + 63) / 64
          let baseWGs = gx * gy
          let numSuperBlocks = inDim / 256
          var splitK = 1
          if totalElems <= 262_144 && (baseWGs < 64 || (baseWGs < 128 && rows <= 64))
            && numSuperBlocks >= 4
          {
            let desired = max(1, (128 + baseWGs - 1) / max(1, baseWGs))
            for candidate in [8, 4, 2] {
              if desired >= candidate, numSuperBlocks >= candidate * 2 {
                splitK = candidate
                break
              }
            }
          }
          if splitK > 1 {
            struct CoopMatKQuantSplitKPC {
              let rows: UInt32
              let outFeatures: UInt32
              let inFeatures: UInt32
              let xOffset: UInt32
              let wByteOffset: UInt32
              let yOffset: UInt32
              let splitK: UInt32
            }
            let partialBuf = try persistentScratchBuffer(
              .f32CoopMatSplitK,
              minBytes: splitK * totalElems * MemoryLayout<Float>.stride
            )
            let (xBuf, wBuf, partialVk, dstABuf, dstBBuf) = try device.lookupBuffers(
              input.buffer, weight.buffer, partialBuf, first.buffer, second.buffer
            )
            let pipe = try pipelines.pipeline(
              named: selectedKernel.rawValue,
              bindingCount: 3,
              pushConstantSize: MemoryLayout<CoopMatKQuantSplitKPC>.size
            )
            let pc = CoopMatKQuantSplitKPC(
              rows: UInt32(rows),
              outFeatures: UInt32(outFeatures),
              inFeatures: UInt32(inDim),
              xOffset: UInt32(input.byteOffset / 4),
              wByteOffset: UInt32(weight.byteOffset),
              yOffset: 0,
              splitK: UInt32(splitK)
            )
            try pipe.dispatch3(
              xBuf,
              wBuf,
              partialVk,
              pushConstants: pc,
              groupCountX: UInt32(gx),
              groupCountY: UInt32(gy),
              groupCountZ: UInt32(splitK),
              timingLabel: device.isGPUTimingEnabled
                ? "\(selectedKernel.rawValue)_sk\(splitK)[\(outFeatures)x\(inDim)]" : nil
            )
            try dispatchReduceSplitKSplit(
              partialVk: partialVk,
              dstABuf: dstABuf,
              dstBBuf: dstBBuf,
              rows: rows,
              firstCols: firstCols,
              secondCols: secondCols,
              splitK: splitK,
              dstAByteOffset: first.byteOffset,
              dstBByteOffset: second.byteOffset,
              firstSiluScale: firstSiluScale
            )
            dispatcher.recordDispatch(selectedKernel)
            return
          }

        default:
          break
        }
      }

      let combined = try allocateTensor(shape: try TensorShape([rows, outFeatures]))
      defer { release(combined.buffer) }
      try linear(input: input, weight: weight, output: combined)
      try splitLastDim(
        input: combined,
        firstCols: firstCols,
        firstSiluScale: firstSiluScale,
        first: first,
        second: second
      )
    }

    public func linear(
      input: TensorView,
      weight: MatrixWeightView,
      output: TensorView
    ) throws {
      try requireFloat32(input, operation: "linear.input")
      try requireFloat32(output, operation: "linear.output")
      guard !input.shape.dimensions.isEmpty else {
        throw BackendError.shapeMismatch(
          operation: "linear",
          expected: "rank >= 1",
          actual: "\(input.shape)"
        )
      }
      let inDim = input.shape.dimensions[input.shape.rank - 1]
      guard inDim == weight.inFeatures else {
        throw BackendError.shapeMismatch(
          operation: "linear.input",
          expected: "last dim \(weight.inFeatures)",
          actual: "\(inDim)"
        )
      }
      var expectedOutDims = input.shape.dimensions
      expectedOutDims[expectedOutDims.count - 1] = weight.outFeatures
      guard output.shape.dimensions == expectedOutDims else {
        throw BackendError.shapeMismatch(
          operation: "linear.output",
          expected: "\(expectedOutDims)",
          actual: "\(output.shape)"
        )
      }

      let rows = input.shape.elementCount / inDim
      let outFeatures = weight.outFeatures
      if rows == 0 || outFeatures == 0 { return }

      let (xBuf, wBuf, yBuf) = try device.lookupBuffers(input.buffer, weight.buffer, output.buffer)

      var selectedKernel = try dispatcher.selectLinearKernel(
        rows: rows,
        outFeatures: outFeatures,
        inFeatures: inDim,
        format: weight.quantFormat,
        byteOffset: weight.byteOffset
      )
      if !input.byteOffset.isMultiple(of: 16) {
        switch selectedKernel {
        case .cooperativeMatrixQ80, .cooperativeMatrixQ80Tile64x32, .cooperativeMatrixQ80Tile32:
          selectedKernel = .baselineQ80
        case .cooperativeMatrixQ4K, .cooperativeMatrixQ4KTile64x32:
          selectedKernel = .baselineQ4K
        case .cooperativeMatrixQ5K, .cooperativeMatrixQ5KTile64x32:
          selectedKernel = .baselineQ5K
        case .cooperativeMatrixQ6K, .cooperativeMatrixQ6KTile64x32:
          selectedKernel = .baselineQ6K
        default:
          break
        }
      }

      // 巨大語彙（lm_head 248,320 等）でも maxComputeWorkGroupCount.x (65535 下限) を超えない 2D 展開。
      let outColStride = min(outFeatures, 32768)
      let groupsX = UInt32(outColStride)
      let groupsY = UInt32((outFeatures + outColStride - 1) / outColStride)
      let groupsZ = UInt32(rows)

      switch selectedKernel {
      case .baselineF32:
        struct LinearPC {
          let rows: UInt32
          let outFeatures: UInt32
          let inFeatures: UInt32
          let xOffset: UInt32
          let wOffset: UInt32
          let yOffset: UInt32
          let outColStride: UInt32
        }
        if device.supportsWave32,
          inDim >= 16,
          inDim.isMultiple(of: 4),
          input.byteOffset.isMultiple(of: 16),
          weight.byteOffset.isMultiple(of: 16),
          output.byteOffset.isMultiple(of: 4)
        {
          let pipe = try pipelines.pipeline(
            named: "linear_f32_vec4",
            bindingCount: 3,
            pushConstantSize: MemoryLayout<LinearPC>.size
          )
          let pc = LinearPC(
            rows: UInt32(rows),
            outFeatures: UInt32(outFeatures),
            inFeatures: UInt32(inDim / 4),
            xOffset: UInt32(input.byteOffset / 16),
            wOffset: UInt32(weight.byteOffset / 16),
            yOffset: UInt32(output.byteOffset / 4),
            outColStride: UInt32(outColStride)
          )
          try pipe.dispatch3(
            xBuf,
            wBuf,
            yBuf,
            pushConstants: pc,
            groupCountX: groupsX,
            groupCountY: groupsY,
            groupCountZ: UInt32((rows + 3) / 4)
          )
          break
        }
        let pipe = try pipelines.pipeline(
          named: selectedKernel.rawValue,
          bindingCount: 3,
          pushConstantSize: MemoryLayout<LinearPC>.size
        )
        let pc = LinearPC(
          rows: UInt32(rows),
          outFeatures: UInt32(outFeatures),
          inFeatures: UInt32(inDim),
          xOffset: UInt32(input.byteOffset / 4),
          wOffset: UInt32(weight.byteOffset / 4),
          yOffset: UInt32(output.byteOffset / 4),
          outColStride: UInt32(outColStride)
        )
        try pipe.dispatch3(
          xBuf,
          wBuf,
          yBuf,
          pushConstants: pc,
          groupCountX: groupsX,
          groupCountY: groupsY,
          groupCountZ: groupsZ
        )

      case .cooperativeMatrixF16:
        struct CoopMatPC {
          let rows: UInt32
          let outFeatures: UInt32
          let inFeatures: UInt32
          let xOffset: UInt32
          let wHalfOffset: UInt32
          let yOffset: UInt32
        }
        let pipe = try pipelines.pipeline(
          named: selectedKernel.rawValue,
          bindingCount: 3,
          pushConstantSize: MemoryLayout<CoopMatPC>.size
        )
        let pc = CoopMatPC(
          rows: UInt32(rows),
          outFeatures: UInt32(outFeatures),
          inFeatures: UInt32(inDim),
          xOffset: UInt32(input.byteOffset / 4),
          wHalfOffset: UInt32(weight.byteOffset / 2),
          yOffset: UInt32(output.byteOffset / 4)
        )
        try pipe.dispatch3(
          xBuf,
          wBuf,
          yBuf,
          pushConstants: pc,
          groupCountX: UInt32((outFeatures + 63) / 64),
          groupCountY: UInt32((rows + 63) / 64),
          groupCountZ: 1
        )

      case .cooperativeMatrixF32:
        struct CoopMatF32PC {
          let rows: UInt32
          let outFeatures: UInt32
          let inFeatures: UInt32
          let xOffset: UInt32
          let wOffset: UInt32
          let yOffset: UInt32
          let splitK: UInt32
        }
        let gx = (outFeatures + 31) / 32
        let gy = (rows + 63) / 64
        let baseWGs = gx * gy
        let totalElems = rows * outFeatures
        // 小〜中 WG 数かつ出力がコンパクト（例: MoE Router [64..256, 256]）な場合は
        // K 軸を 2〜8 分割して 64〜128 WG へ引き上げ、RDNA 4 (64 CU) / RTX (36+ SM) を飽和させる。
        var splitK = 1
        if totalElems <= 262_144 && baseWGs < 128 {
          let desired = max(1, (128 + baseWGs - 1) / max(1, baseWGs))
          for candidate in [8, 4, 2] {
            if desired >= candidate, inDim >= candidate * 64, inDim.isMultiple(of: candidate * 32) {
              splitK = candidate
              break
            }
          }
        }

        let pipe = try pipelines.pipeline(
          named: selectedKernel.rawValue,
          bindingCount: 3,
          pushConstantSize: MemoryLayout<CoopMatF32PC>.size
        )
        if splitK == 1 {
          let pc = CoopMatF32PC(
            rows: UInt32(rows),
            outFeatures: UInt32(outFeatures),
            inFeatures: UInt32(inDim),
            xOffset: UInt32(input.byteOffset / 4),
            wOffset: UInt32(weight.byteOffset / 4),
            yOffset: UInt32(output.byteOffset / 4),
            splitK: 1
          )
          try pipe.dispatch3(
            xBuf,
            wBuf,
            yBuf,
            pushConstants: pc,
            groupCountX: UInt32(gx),
            groupCountY: UInt32(gy),
            groupCountZ: 1,
            timingLabel: device.isGPUTimingEnabled
              ? "\(selectedKernel.rawValue)[\(outFeatures)x\(inDim)]" : nil
          )
        } else {
          let partialBuf = try persistentScratchBuffer(
            .f32CoopMatSplitK,
            minBytes: splitK * totalElems * MemoryLayout<Float>.stride
          )
          let (partialVk, _) = try device.lookupBuffers(partialBuf, output.buffer)
          let pc = CoopMatF32PC(
            rows: UInt32(rows),
            outFeatures: UInt32(outFeatures),
            inFeatures: UInt32(inDim),
            xOffset: UInt32(input.byteOffset / 4),
            wOffset: UInt32(weight.byteOffset / 4),
            yOffset: 0,
            splitK: UInt32(splitK)
          )
          try pipe.dispatch3(
            xBuf,
            wBuf,
            partialVk,
            pushConstants: pc,
            groupCountX: UInt32(gx),
            groupCountY: UInt32(gy),
            groupCountZ: UInt32(splitK),
            timingLabel: device.isGPUTimingEnabled
              ? "\(selectedKernel.rawValue)_sk\(splitK)[\(outFeatures)x\(inDim)]" : nil
          )
          try dispatchReduceSplitK(
            partialVk: partialVk,
            yBuf: yBuf,
            totalElems: totalElems,
            splitK: splitK,
            yFloatOffset: output.byteOffset / 4
          )
        }

      case .cooperativeMatrixQ80, .cooperativeMatrixQ80Tile64x32, .cooperativeMatrixQ80Tile32:
        struct CoopMatQ80SplitKPC {
          let rows: UInt32
          let outFeatures: UInt32
          let inFeatures: UInt32
          let xOffset: UInt32
          let wByteOffset: UInt32
          let yOffset: UInt32
          let splitK: UInt32
        }
        let tileColDim = (selectedKernel == .cooperativeMatrixQ80) ? 64 : 32
        let tileRowDim = (selectedKernel == .cooperativeMatrixQ80Tile32) ? 32 : 64
        let gx = (outFeatures + tileColDim - 1) / tileColDim
        let gy = (rows + tileRowDim - 1) / tileRowDim
        let baseWGs = gx * gy
        let totalElems = rows * outFeatures
        // 細長・高 K 射影（[260x8192], [512x2048], [64x2048] 等）は K 軸を 2..8 分割して
        // 64〜144 WG へ引き上げ、RDNA 4 (64 CU) / RTX (36+ SM) を高占有率で飽和させる。
        var splitK = 1
        if totalElems <= 262_144 && baseWGs < 128 && inDim >= 1024 {
          let desired = max(1, (128 + baseWGs - 1) / max(1, baseWGs))
          for candidate in [8, 4, 2] {
            if desired >= candidate,
              inDim >= candidate * 256,
              inDim.isMultiple(of: candidate * 32)
            {
              splitK = candidate
              break
            }
          }
        }
        let pipe = try pipelines.pipeline(
          named: selectedKernel.rawValue,
          bindingCount: 3,
          pushConstantSize: MemoryLayout<CoopMatQ80SplitKPC>.size
        )
        if splitK == 1 {
          let pc = CoopMatQ80SplitKPC(
            rows: UInt32(rows),
            outFeatures: UInt32(outFeatures),
            inFeatures: UInt32(inDim),
            xOffset: UInt32(input.byteOffset / 4),
            wByteOffset: UInt32(weight.byteOffset),
            yOffset: UInt32(output.byteOffset / 4),
            splitK: 1
          )
          try pipe.dispatch3(
            xBuf,
            wBuf,
            yBuf,
            pushConstants: pc,
            groupCountX: UInt32(gx),
            groupCountY: UInt32(gy),
            groupCountZ: 1,
            timingLabel: device.isGPUTimingEnabled
              ? "\(selectedKernel.rawValue)[\(outFeatures)x\(inDim)]" : nil
          )
        } else {
          let partialBuf = try persistentScratchBuffer(
            .f32CoopMatSplitK,
            minBytes: splitK * totalElems * MemoryLayout<Float>.stride
          )
          let (partialVk, _) = try device.lookupBuffers(partialBuf, output.buffer)
          let pc = CoopMatQ80SplitKPC(
            rows: UInt32(rows),
            outFeatures: UInt32(outFeatures),
            inFeatures: UInt32(inDim),
            xOffset: UInt32(input.byteOffset / 4),
            wByteOffset: UInt32(weight.byteOffset),
            yOffset: 0,
            splitK: UInt32(splitK)
          )
          try pipe.dispatch3(
            xBuf,
            wBuf,
            partialVk,
            pushConstants: pc,
            groupCountX: UInt32(gx),
            groupCountY: UInt32(gy),
            groupCountZ: UInt32(splitK),
            timingLabel: device.isGPUTimingEnabled
              ? "\(selectedKernel.rawValue)_sk\(splitK)[\(outFeatures)x\(inDim)]" : nil
          )
          try dispatchReduceSplitK(
            partialVk: partialVk,
            yBuf: yBuf,
            totalElems: totalElems,
            splitK: splitK,
            yFloatOffset: output.byteOffset / 4
          )
        }

      case .cooperativeMatrixQ4K, .cooperativeMatrixQ4KTile64x32,
        .cooperativeMatrixQ5K, .cooperativeMatrixQ5KTile64x32,
        .cooperativeMatrixQ6K, .cooperativeMatrixQ6KTile64x32:
        struct CoopMatKQuantSplitKPC {
          let rows: UInt32
          let outFeatures: UInt32
          let inFeatures: UInt32
          let xOffset: UInt32
          let wByteOffset: UInt32
          let yOffset: UInt32
          let splitK: UInt32
        }
        let tileColDim: Int
        switch selectedKernel {
        case .cooperativeMatrixQ4KTile64x32, .cooperativeMatrixQ5KTile64x32,
          .cooperativeMatrixQ6KTile64x32:
          tileColDim = 32
        default:
          tileColDim = 64
        }
        let gx = (outFeatures + tileColDim - 1) / tileColDim
        let gy = (rows + 63) / 64
        let baseWGs = gx * gy
        let totalElems = rows * outFeatures
        let numSuperBlocks = inDim / 256
        // 低ビットモデルの短文 Prefill（例: pp64 の [512x2048] Q5_K・[2048x4096] Q6_K・[4096x2048] Q4_K）は
        // Z 軸 Split-K（2..8 分割、1 スプリットあたり >= 2 スーパーブロック）で 64〜128 WG へ引き上げて SM を飽和させる。
        // pp256 以降（rows > 64）で既に baseWGs >= 64 を満たす場合は reduce_splitk の追加トラフィックを避ける。
        var splitK = 1
        if totalElems <= 262_144 && (baseWGs < 64 || (baseWGs < 128 && rows <= 64))
          && numSuperBlocks >= 4
        {
          let desired = max(1, (128 + baseWGs - 1) / max(1, baseWGs))
          for candidate in [8, 4, 2] {
            if desired >= candidate, numSuperBlocks >= candidate * 2 {
              splitK = candidate
              break
            }
          }
        }
        let pipe = try pipelines.pipeline(
          named: selectedKernel.rawValue,
          bindingCount: 3,
          pushConstantSize: MemoryLayout<CoopMatKQuantSplitKPC>.size
        )
        if splitK == 1 {
          let pc = CoopMatKQuantSplitKPC(
            rows: UInt32(rows),
            outFeatures: UInt32(outFeatures),
            inFeatures: UInt32(inDim),
            xOffset: UInt32(input.byteOffset / 4),
            wByteOffset: UInt32(weight.byteOffset),
            yOffset: UInt32(output.byteOffset / 4),
            splitK: 1
          )
          try pipe.dispatch3(
            xBuf,
            wBuf,
            yBuf,
            pushConstants: pc,
            groupCountX: UInt32(gx),
            groupCountY: UInt32(gy),
            groupCountZ: 1,
            timingLabel: device.isGPUTimingEnabled
              ? "\(selectedKernel.rawValue)[\(outFeatures)x\(inDim)]" : nil
          )
        } else {
          let partialBuf = try persistentScratchBuffer(
            .f32CoopMatSplitK,
            minBytes: splitK * totalElems * MemoryLayout<Float>.stride
          )
          let (partialVk, _) = try device.lookupBuffers(partialBuf, output.buffer)
          let pc = CoopMatKQuantSplitKPC(
            rows: UInt32(rows),
            outFeatures: UInt32(outFeatures),
            inFeatures: UInt32(inDim),
            xOffset: UInt32(input.byteOffset / 4),
            wByteOffset: UInt32(weight.byteOffset),
            yOffset: 0,
            splitK: UInt32(splitK)
          )
          try pipe.dispatch3(
            xBuf,
            wBuf,
            partialVk,
            pushConstants: pc,
            groupCountX: UInt32(gx),
            groupCountY: UInt32(gy),
            groupCountZ: UInt32(splitK),
            timingLabel: device.isGPUTimingEnabled
              ? "\(selectedKernel.rawValue)_sk\(splitK)[\(outFeatures)x\(inDim)]" : nil
          )
          try dispatchReduceSplitK(
            partialVk: partialVk,
            yBuf: yBuf,
            totalElems: totalElems,
            splitK: splitK,
            yFloatOffset: output.byteOffset / 4
          )
        }

      case .cooperativeMatrixMXFP4, .cooperativeMatrixMXFP4Tile64x32,
        .cooperativeMatrixNVFP4, .cooperativeMatrixNVFP4Tile64x32,
        .cooperativeMatrixBF16:
        struct CoopMatBytePC {
          let rows: UInt32
          let outFeatures: UInt32
          let inFeatures: UInt32
          let xOffset: UInt32
          let wByteOffset: UInt32
          let yOffset: UInt32
        }
        let pipe = try pipelines.pipeline(
          named: selectedKernel.rawValue,
          bindingCount: 3,
          pushConstantSize: MemoryLayout<CoopMatBytePC>.size
        )
        let pc = CoopMatBytePC(
          rows: UInt32(rows),
          outFeatures: UInt32(outFeatures),
          inFeatures: UInt32(inDim),
          xOffset: UInt32(input.byteOffset / 4),
          wByteOffset: UInt32(weight.byteOffset),
          yOffset: UInt32(output.byteOffset / 4)
        )
        let tileColDim: Int
        switch selectedKernel {
        case .cooperativeMatrixMXFP4Tile64x32, .cooperativeMatrixNVFP4Tile64x32:
          tileColDim = 32
        default:
          tileColDim = 64
        }
        try pipe.dispatch3(
          xBuf,
          wBuf,
          yBuf,
          pushConstants: pc,
          groupCountX: UInt32((outFeatures + tileColDim - 1) / tileColDim),
          groupCountY: UInt32((rows + 63) / 64),
          groupCountZ: 1,
          timingLabel: device.isGPUTimingEnabled
            ? "\(selectedKernel.rawValue)[\(outFeatures)x\(inDim)]" : nil
        )

      case .baselineHalf:
        struct LinearHalfPC {
          let rows: UInt32
          let outFeatures: UInt32
          let inFeatures: UInt32
          let xOffset: UInt32
          let wByteOffset: UInt32
          let yOffset: UInt32
          let outColStride: UInt32
          let dtypeMode: UInt32
        }
        let mode: UInt32 = (weight.quantFormat == .none(.bfloat16)) ? 1 : 2
        let useHalfVec4 =
          device.supportsWave32
          && inDim.isMultiple(of: 4)
          && input.byteOffset.isMultiple(of: 16)
          && weight.byteOffset.isMultiple(of: 8)
        if useHalfVec4 {
          let colGroups = (outFeatures + 3) / 4
          let colStride = min(colGroups, 32768)
          let gx = UInt32(colStride)
          let gy = UInt32((colGroups + colStride - 1) / colStride)
          let gz = UInt32((rows + 3) / 4)
          let pipe = try pipelines.pipeline(
            named: "linear_bf16_f16_vec4",
            bindingCount: 3,
            pushConstantSize: MemoryLayout<LinearHalfPC>.size
          )
          let pc = LinearHalfPC(
            rows: UInt32(rows),
            outFeatures: UInt32(outFeatures),
            inFeatures: UInt32(inDim),
            xOffset: UInt32(input.byteOffset / 4),
            wByteOffset: UInt32(weight.byteOffset),
            yOffset: UInt32(output.byteOffset / 4),
            outColStride: UInt32(colStride),
            dtypeMode: mode
          )
          try pipe.dispatch3(
            xBuf,
            wBuf,
            yBuf,
            pushConstants: pc,
            groupCountX: gx,
            groupCountY: gy,
            groupCountZ: gz,
            timingLabel: device.isGPUTimingEnabled
              ? "linear_bf16_f16_vec4[\(outFeatures)x\(inDim)]" : nil
          )
        } else {
          let pipe = try pipelines.pipeline(
            named: selectedKernel.rawValue,
            bindingCount: 3,
            pushConstantSize: MemoryLayout<LinearHalfPC>.size
          )
          let pc = LinearHalfPC(
            rows: UInt32(rows),
            outFeatures: UInt32(outFeatures),
            inFeatures: UInt32(inDim),
            xOffset: UInt32(input.byteOffset / 4),
            wByteOffset: UInt32(weight.byteOffset),
            yOffset: UInt32(output.byteOffset / 4),
            outColStride: UInt32(outColStride),
            dtypeMode: mode
          )
          try pipe.dispatch3(
            xBuf,
            wBuf,
            yBuf,
            pushConstants: pc,
            groupCountX: groupsX,
            groupCountY: groupsY,
            groupCountZ: groupsZ,
            timingLabel: device.isGPUTimingEnabled
              ? "\(selectedKernel.rawValue)[\(outFeatures)x\(inDim)]" : nil
          )
        }

      case .baselineQ80, .baselineQ8K, .baselineIQ4XS, .baselineIQ1S, .baselineIQ1M,
        .baselineTQ10, .baselineTQ20, .baselineMXFP4, .baselineNVFP4,
        .baselineIQ2XXS, .baselineIQ2XS, .baselineIQ2S,
        .baselineIQ3XXS, .baselineIQ3S, .baselineQ2K, .baselineQ3K, .baselineQ4K, .baselineQ5K,
        .baselineQ6K:
        struct LinearQuantPC {
          let rows: UInt32
          let outFeatures: UInt32
          let inFeatures: UInt32
          let xOffset: UInt32
          let wByteOffset: UInt32
          let yOffset: UInt32
          let outColStride: UInt32
        }
        let dp4aKernelName = dp4aLinearKernelName(
          for: selectedKernel,
          rows: rows,
          outFeatures: outFeatures,
          inFeatures: inDim,
          byteOffset: weight.byteOffset
        )

        if let dp4aName = dp4aKernelName {
          let qBuf = try quantizeInputQ81(input: input, rows: rows, inDim: inDim)
          defer { device.releaseBuffer(qBuf) }
          let qAlloc = try device.lookupAllocation(for: qBuf)

          // Q4_K / Q5_K（16B 整列）および Q6_K 大行列（outFeatures >= 1024, rows = 1..4）は
          // Wave32 2 列/ワープ（8 列/WG）経路へ振り分けて xQ8 読込と WG 数を半減する。
          let useKQuant2Col =
            (1...4).contains(rows)
            && outFeatures >= 1024
            && device.supportsWave32
            && (((dp4aName == "linear_q4_k_dp4a" || dp4aName == "linear_q5_k_dp4a")
              && weight.byteOffset.isMultiple(of: 16))
              || dp4aName == "linear_q6_k_dp4a")
          let resolvedName: String
          if useKQuant2Col {
            resolvedName = rows == 1 ? "\(dp4aName)_2col" : "\(dp4aName)_2col_r4"
          } else {
            resolvedName = dp4aName
          }
          let colGroups = useKQuant2Col ? (outFeatures + 7) / 8 : (outFeatures + 3) / 4
          let tiledColStride = min(colGroups, 32768)
          let tiledGroupsX = UInt32(tiledColStride)
          let tiledGroupsY = UInt32((colGroups + tiledColStride - 1) / tiledColStride)
          let tiledGroupsZ = UInt32((rows + 3) / 4)
          let pc = LinearQuantPC(
            rows: UInt32(rows),
            outFeatures: UInt32(outFeatures),
            inFeatures: UInt32(inDim),
            xOffset: 0,
            wByteOffset: UInt32(weight.byteOffset),
            yOffset: UInt32(output.byteOffset / 4),
            outColStride: UInt32(tiledColStride)
          )
          if selectedKernel.usesIQGridBuffer {
            let iqGridVk = try device.iqGridVkBuffer()
            let pipe = try pipelines.pipeline(
              named: resolvedName,
              bindingCount: 4,
              pushConstantSize: MemoryLayout<LinearQuantPC>.size
            )
            try pipe.dispatch4(
              qAlloc.buffer,
              wBuf,
              yBuf,
              iqGridVk,
              pushConstants: pc,
              groupCountX: tiledGroupsX,
              groupCountY: tiledGroupsY,
              groupCountZ: tiledGroupsZ,
              writeBindingMask: (1 << 2)
            )
          } else {
            let pipe = try pipelines.pipeline(
              named: resolvedName,
              bindingCount: 3,
              pushConstantSize: MemoryLayout<LinearQuantPC>.size
            )
            try pipe.dispatch3(
              qAlloc.buffer,
              wBuf,
              yBuf,
              pushConstants: pc,
              groupCountX: tiledGroupsX,
              groupCountY: tiledGroupsY,
              groupCountZ: tiledGroupsZ,
              timingLabel: device.isGPUTimingEnabled
                ? "\(resolvedName)[\(outFeatures)x\(inDim)]" : nil
            )
          }
        } else if selectedKernel == .baselineQ80,
          rows == 1,
          outFeatures >= 128,
          outFeatures <= 512,
          inDim >= 4096,
          inDim.isMultiple(of: 64),
          weight.byteOffset.isMultiple(of: 4),
          input.byteOffset.isMultiple(of: 16),
          device.supportsWave32
        {
          // 小 outFeatures・長 inFeatures（[260x8192] 等）の単発 Decode では 1 列/WG・4 ワープ・
          // 2 ペア先発行で 260 WG（7.22 WG/SM）を発火し、2 列/256 スレッド版のテール遊休を解消する。
          let tiledColStride = min(outFeatures, 32768)
          let tiledGroupsX = UInt32(tiledColStride)
          let tiledGroupsY = UInt32((outFeatures + tiledColStride - 1) / tiledColStride)
          let pipe = try pipelines.pipeline(
            named: "linear_q8_0_vec1_1col_vec4",
            bindingCount: 3,
            pushConstantSize: MemoryLayout<LinearQuantPC>.size
          )
          let pc = LinearQuantPC(
            rows: 1,
            outFeatures: UInt32(outFeatures),
            inFeatures: UInt32(inDim),
            xOffset: UInt32(input.byteOffset / 4),
            wByteOffset: UInt32(weight.byteOffset),
            yOffset: UInt32(output.byteOffset / 4),
            outColStride: UInt32(tiledColStride)
          )
          try pipe.dispatch3(
            xBuf,
            wBuf,
            yBuf,
            pushConstants: pc,
            groupCountX: tiledGroupsX,
            groupCountY: tiledGroupsY,
            groupCountZ: 1,
            timingLabel: device.isGPUTimingEnabled
              ? "linear_q8_0_vec1_1col_vec4[\(outFeatures)x\(inDim)]" : nil
          )
        } else if selectedKernel == .baselineQ80,
          (1...4).contains(rows),
          rows == 1 ? outFeatures >= 128 : outFeatures >= 4,
          outFeatures <= 512,
          inDim.isMultiple(of: 64),
          weight.byteOffset.isMultiple(of: 4),
          input.byteOffset.isMultiple(of: 16),
          device.supportsWave32
        {
          // 小 outFeatures（例: [260x8192]・[512x2048]）では 2 列/WG・8 ワープ経路で入力 x を 2 倍再利用しつつ
          // SM ワープ占有率を最適化する。rows == 2..4（MTP 検証バッチ）では重み 1 回読込の _r4 経路を使用する。
          let colPairs = (outFeatures + 1) / 2
          let tiledColStride = min(colPairs, 32768)
          let tiledGroupsX = UInt32(tiledColStride)
          let tiledGroupsY = UInt32((colPairs + tiledColStride - 1) / tiledColStride)
          let pipeName =
            rows == 1 ? "linear_q8_0_vec1_2col_vec4" : "linear_q8_0_vec1_2col_vec4_r4"
          let pipe = try pipelines.pipeline(
            named: pipeName,
            bindingCount: 3,
            pushConstantSize: MemoryLayout<LinearQuantPC>.size
          )
          let pc = LinearQuantPC(
            rows: UInt32(rows),
            outFeatures: UInt32(outFeatures),
            inFeatures: UInt32(inDim),
            xOffset: UInt32(input.byteOffset / 4),
            wByteOffset: UInt32(weight.byteOffset),
            yOffset: UInt32(output.byteOffset / 4),
            outColStride: UInt32(tiledColStride)
          )
          try pipe.dispatch3(
            xBuf,
            wBuf,
            yBuf,
            pushConstants: pc,
            groupCountX: tiledGroupsX,
            groupCountY: tiledGroupsY,
            groupCountZ: 1,
            timingLabel: device.isGPUTimingEnabled
              ? "\(pipeName)[\(outFeatures)x\(inDim)]" : nil
          )
        } else if selectedKernel == .baselineQ80, rows == 1, outFeatures <= 512 {
          let useVec4 = input.byteOffset.isMultiple(of: 16)
          let pipeName = useVec4 ? "linear_q8_0_vec1_vec4" : "linear_q8_0_vec1"
          let pipe = try pipelines.pipeline(
            named: pipeName,
            bindingCount: 3,
            pushConstantSize: MemoryLayout<LinearQuantPC>.size
          )
          let pc = LinearQuantPC(
            rows: 1,
            outFeatures: UInt32(outFeatures),
            inFeatures: UInt32(inDim),
            xOffset: UInt32(input.byteOffset / 4),
            wByteOffset: UInt32(weight.byteOffset),
            yOffset: UInt32(output.byteOffset / 4),
            outColStride: UInt32(outColStride)
          )
          try pipe.dispatch3(
            xBuf,
            wBuf,
            yBuf,
            pushConstants: pc,
            groupCountX: groupsX,
            groupCountY: groupsY,
            groupCountZ: 1,
            timingLabel: device.isGPUTimingEnabled
              ? "\(pipeName)[\(outFeatures)x\(inDim)]" : nil
          )
        } else if selectedKernel == .baselineQ80,
          (1...4).contains(rows),
          outFeatures >= 1024,
          outFeatures <= 262144,
          inDim.isMultiple(of: 64),
          weight.byteOffset.isMultiple(of: 4),
          input.byteOffset.isMultiple(of: 16),
          device.supportsWave32
        {
          // rows = 1..4 かつ outFeatures >= 1024（[2048x4096], [9216x2048], [12352x2048], lm_head [248320x2048] 等）で
          // 2 列/ワープ（8 列/WG）で入力 xData4 ロードを半減しつつ 2 列同時先発行で MLP を引き出す。
          let colGroups = (outFeatures + 7) / 8
          let tiledColStride = min(colGroups, 32768)
          let tiledGroupsX = UInt32(tiledColStride)
          let tiledGroupsY = UInt32((colGroups + tiledColStride - 1) / tiledColStride)
          let pipe = try pipelines.pipeline(
            named: "linear_q8_0_2col_vec4",
            bindingCount: 3,
            pushConstantSize: MemoryLayout<LinearQuantPC>.size
          )
          let pc = LinearQuantPC(
            rows: UInt32(rows),
            outFeatures: UInt32(outFeatures),
            inFeatures: UInt32(inDim),
            xOffset: UInt32(input.byteOffset / 4),
            wByteOffset: UInt32(weight.byteOffset),
            yOffset: UInt32(output.byteOffset / 4),
            outColStride: UInt32(tiledColStride)
          )
          try pipe.dispatch3(
            xBuf,
            wBuf,
            yBuf,
            pushConstants: pc,
            groupCountX: tiledGroupsX,
            groupCountY: tiledGroupsY,
            groupCountZ: 1,
            timingLabel: device.isGPUTimingEnabled
              ? "linear_q8_0_2col_vec4[\(outFeatures)x\(inDim)]" : nil
          )
        } else {
          // 4 出力列 × 最大 4 入力行を 1 ワークグループ（32×4 スレッド + Subgroup リダクション）で処理する。
          let colGroups = (outFeatures + 3) / 4
          let tiledColStride = min(colGroups, 32768)
          let tiledGroupsX = UInt32(tiledColStride)
          let tiledGroupsY = UInt32((colGroups + tiledColStride - 1) / tiledColStride)
          let tiledGroupsZ = UInt32((rows + 3) / 4)
          let pipeName =
            (selectedKernel == .baselineQ80 && input.byteOffset.isMultiple(of: 16))
            ? "linear_q8_0_vec4" : selectedKernel.rawValue
          let pc = LinearQuantPC(
            rows: UInt32(rows),
            outFeatures: UInt32(outFeatures),
            inFeatures: UInt32(inDim),
            xOffset: UInt32(input.byteOffset / 4),
            wByteOffset: UInt32(weight.byteOffset),
            yOffset: UInt32(output.byteOffset / 4),
            outColStride: UInt32(tiledColStride)
          )
          if selectedKernel.usesIQGridBuffer {
            let iqGridVk = try device.iqGridVkBuffer()
            let pipe = try pipelines.pipeline(
              named: pipeName,
              bindingCount: 4,
              pushConstantSize: MemoryLayout<LinearQuantPC>.size
            )
            try pipe.dispatch4(
              xBuf,
              wBuf,
              yBuf,
              iqGridVk,
              pushConstants: pc,
              groupCountX: tiledGroupsX,
              groupCountY: tiledGroupsY,
              groupCountZ: tiledGroupsZ,
              writeBindingMask: (1 << 2),
              timingLabel: device.isGPUTimingEnabled
                ? "\(pipeName)[\(outFeatures)x\(inDim)]" : nil
            )
          } else {
            let pipe = try pipelines.pipeline(
              named: pipeName,
              bindingCount: 3,
              pushConstantSize: MemoryLayout<LinearQuantPC>.size
            )
            try pipe.dispatch3(
              xBuf,
              wBuf,
              yBuf,
              pushConstants: pc,
              groupCountX: tiledGroupsX,
              groupCountY: tiledGroupsY,
              groupCountZ: tiledGroupsZ,
              timingLabel: device.isGPUTimingEnabled
                ? "\(pipeName)[\(outFeatures)x\(inDim)]" : nil
            )
          }
        }

      case .baselineIQ4NL:
        struct LinearQuantPC {
          let rows: UInt32
          let outFeatures: UInt32
          let inFeatures: UInt32
          let xOffset: UInt32
          let wByteOffset: UInt32
          let yOffset: UInt32
          let outColStride: UInt32
        }
        let pipe = try pipelines.pipeline(
          named: selectedKernel.rawValue,
          bindingCount: 3,
          pushConstantSize: MemoryLayout<LinearQuantPC>.size
        )
        let pc = LinearQuantPC(
          rows: UInt32(rows),
          outFeatures: UInt32(outFeatures),
          inFeatures: UInt32(inDim),
          xOffset: UInt32(input.byteOffset / 4),
          wByteOffset: UInt32(weight.byteOffset),
          yOffset: UInt32(output.byteOffset / 4),
          outColStride: UInt32(outColStride)
        )
        try pipe.dispatch3(
          xBuf,
          wBuf,
          yBuf,
          pushConstants: pc,
          groupCountX: groupsX,
          groupCountY: groupsY,
          groupCountZ: groupsZ
        )

      case .fp8Block128:
        struct LinearFP8PC {
          let rows: UInt32
          let outFeatures: UInt32
          let inFeatures: UInt32
          let xOffset: UInt32
          let wByteOffset: UInt32
          let scaleOffset: UInt32
          let yOffset: UInt32
          let outColStride: UInt32
          let scaleBlockRows: UInt32
          let scaleBlockCols: UInt32
          let scaleCols: UInt32
          let hasScale: UInt32
        }
        let scaleCols = (inDim + weight.scaleBlockCols - 1) / weight.scaleBlockCols
        let hasScale: UInt32 = weight.scaleBuffer != nil ? 1 : 0
        let scaleVkBuf: VkBuffer
        if let scaleBuf = weight.scaleBuffer {
          scaleVkBuf = try device.lookupAllocation(for: scaleBuf).buffer
        } else {
          // スケール未使用時は xBuf をダミーバインドして descriptor 整合性を保つ。
          scaleVkBuf = xBuf
        }
        let pipe = try pipelines.pipeline(
          named: selectedKernel.rawValue,
          bindingCount: 4,
          pushConstantSize: MemoryLayout<LinearFP8PC>.size
        )
        let pc = LinearFP8PC(
          rows: UInt32(rows),
          outFeatures: UInt32(outFeatures),
          inFeatures: UInt32(inDim),
          xOffset: UInt32(input.byteOffset / 4),
          wByteOffset: UInt32(weight.byteOffset),
          scaleOffset: UInt32(weight.scaleByteOffset / 4),
          yOffset: UInt32(output.byteOffset / 4),
          outColStride: UInt32(outColStride),
          scaleBlockRows: UInt32(weight.scaleBlockRows),
          scaleBlockCols: UInt32(weight.scaleBlockCols),
          scaleCols: UInt32(scaleCols),
          hasScale: hasScale
        )
        try pipe.dispatch4(
          xBuf,
          wBuf,
          scaleVkBuf,
          yBuf,
          pushConstants: pc,
          groupCountX: groupsX,
          groupCountY: groupsY,
          groupCountZ: groupsZ
        )
      }

      dispatcher.recordDispatch(selectedKernel)
    }

    public func silu(input: TensorView, output: TensorView) throws {
      try dispatchUnary(input: input, output: output, op: 0, name: "silu")
    }

    public func sigmoid(input: TensorView, output: TensorView) throws {
      try dispatchUnary(input: input, output: output, op: 1, name: "sigmoid")
    }

    public func elementwiseAdd(lhs: TensorView, rhs: TensorView, output: TensorView) throws {
      try dispatchBinary(lhs: lhs, rhs: rhs, output: output, op: 0, name: "elementwiseAdd")
    }

    public func elementwiseMul(lhs: TensorView, rhs: TensorView, output: TensorView) throws {
      try dispatchBinary(lhs: lhs, rhs: rhs, output: output, op: 1, name: "elementwiseMul")
    }

    public func siluMul(gate: TensorView, up: TensorView, output: TensorView) throws {
      try dispatchBinary(lhs: gate, rhs: up, output: output, op: 2, name: "siluMul")
    }

    public func sigmoidMul(lhs: TensorView, gate: TensorView, output: TensorView) throws {
      try dispatchBinary(lhs: lhs, rhs: gate, output: output, op: 4, name: "sigmoidMul")
    }

    public func softmax(input: TensorView, output: TensorView) throws {
      try requireMatchingFloat32(input, output, operation: "softmax")
      guard !input.shape.dimensions.isEmpty else {
        throw BackendError.shapeMismatch(
          operation: "softmax",
          expected: "rank >= 1",
          actual: "\(input.shape)"
        )
      }
      let lastDim = input.shape.dimensions[input.shape.rank - 1]
      if lastDim == 0 { return }
      let numRows = input.shape.elementCount / lastDim
      if numRows == 0 { return }

      let xAlloc = try device.lookupAllocation(for: input.buffer)
      let yAlloc = try device.lookupAllocation(for: output.buffer)

      struct SoftmaxPC {
        let numRows: UInt32
        let rowWidth: UInt32
        let xOffset: UInt32
        let yOffset: UInt32
      }
      let pipe = try pipelines.pipeline(
        named: "softmax",
        bindingCount: 2,
        pushConstantSize: MemoryLayout<SoftmaxPC>.size
      )
      let pc = SoftmaxPC(
        numRows: UInt32(numRows),
        rowWidth: UInt32(lastDim),
        xOffset: UInt32(input.byteOffset / 4),
        yOffset: UInt32(output.byteOffset / 4)
      )
      try pipe.dispatch(
        buffers: [xAlloc.buffer, yAlloc.buffer],
        pushConstants: pc,
        groupCountX: UInt32(numRows)
      )
    }

    public func embeddingLookup(
      table: TensorView,
      tokenIds: [Int],
      output: TensorView
    ) throws {
      try requireFloat32(output, operation: "embeddingLookup.output")
      guard table.shape.rank == 2 else {
        throw BackendError.shapeMismatch(
          operation: "embeddingLookup.table",
          expected: "rank 2 [vocabSize, dim]",
          actual: "\(table.shape)"
        )
      }
      let vocabSize = table.shape.dimensions[0]
      let dim = table.shape.dimensions[1]
      guard output.shape.dimensions == [tokenIds.count, dim] else {
        throw BackendError.shapeMismatch(
          operation: "embeddingLookup.output",
          expected: "[\(tokenIds.count), \(dim)]",
          actual: "\(output.shape)"
        )
      }
      if tokenIds.isEmpty || dim == 0 { return }

      var ids32: [Int32] = []
      ids32.reserveCapacity(tokenIds.count)
      for id in tokenIds {
        guard id >= 0, id < vocabSize else {
          throw BackendError.tokenIndexOutOfRange(tokenId: id, vocabSize: vocabSize)
        }
        ids32.append(Int32(id))
      }

      let mode = try dtypeMode(table.dtype, operation: "embeddingLookup.table")
      let elemBytes: Int
      switch table.dtype {
      case .float32: elemBytes = 4
      case .bfloat16, .float16: elemBytes = 2
      default:
        throw BackendError.unsupportedDType(operation: "embeddingLookup.table", dtype: table.dtype)
      }
      // .storage を使用してバッファプールと永続ステージングリングを経由し、バッチ途中フラッシュと vkAllocateMemory を防ぐ。
      let idsBuf = try allocate(bytes: ids32.count * MemoryLayout<Int32>.stride, usage: .storage)
      defer { release(idsBuf) }
      try ids32.withUnsafeBytes { raw in
        try upload(raw, to: idsBuf, offset: 0)
      }

      let tAlloc = try device.lookupAllocation(for: table.buffer)
      let iAlloc = try device.lookupAllocation(for: idsBuf)
      let yAlloc = try device.lookupAllocation(for: output.buffer)

      struct EmbedPC {
        let seqLen: UInt32
        let dim: UInt32
        let tableByteOffset: UInt32
        let rowByteStride: UInt32
        let yOffset: UInt32
        let dtypeMode: UInt32
      }
      let pipe = try pipelines.pipeline(
        named: "embedding_lookup",
        bindingCount: 3,
        pushConstantSize: MemoryLayout<EmbedPC>.size
      )
      let pc = EmbedPC(
        seqLen: UInt32(tokenIds.count),
        dim: UInt32(dim),
        tableByteOffset: UInt32(table.byteOffset),
        rowByteStride: UInt32(dim * elemBytes),
        yOffset: UInt32(output.byteOffset / 4),
        dtypeMode: mode
      )
      let groupsX = UInt32((dim + 255) / 256)
      try pipe.dispatch(
        buffers: [tAlloc.buffer, iAlloc.buffer, yAlloc.buffer],
        pushConstants: pc,
        groupCountX: groupsX,
        groupCountY: UInt32(tokenIds.count),
        writeBindingMask: (1 << 2)
      )
    }

    public func quantizedEmbeddingLookup(
      table: MatrixWeightView,
      tokenIds: [Int],
      output: TensorView
    ) throws {
      try requireFloat32(output, operation: "quantizedEmbeddingLookup.output")
      let vocabSize = table.outFeatures
      let dim = table.inFeatures
      guard output.shape.dimensions == [tokenIds.count, dim], output.byteOffset.isMultiple(of: 4)
      else {
        throw BackendError.shapeMismatch(
          operation: "quantizedEmbeddingLookup.output",
          expected: "[\(tokenIds.count), \(dim)] 4B-aligned",
          actual: "\(output.shape) off=\(output.byteOffset)"
        )
      }
      if tokenIds.isEmpty || dim == 0 { return }

      let mode: UInt32?
      switch table.quantFormat {
      case .none(.float32): mode = 0
      case .none(.bfloat16): mode = 1
      case .none(.float16): mode = 2
      case .ggmlQ80: mode = 3
      case .ggmlQ4K: mode = 4
      case .ggmlQ5K: mode = 5
      case .ggmlQ6K: mode = 6
      case .ggmlIQ4NL: mode = 7
      case .ggmlIQ4XS: mode = 8
      case .ggmlQ2K: mode = 9
      case .ggmlQ3K: mode = 10
      case .ggmlQ8K, .ggmlIQ1S, .ggmlIQ1M, .ggmlTQ10, .ggmlTQ20, .ggmlMXFP4, .ggmlNVFP4,
        .ggmlIQ2XXS, .ggmlIQ2XS, .ggmlIQ2S, .ggmlIQ3XXS, .ggmlIQ3S,
        .none, .affineQ4, .fp8Block128:
        mode = nil
      }

      guard let resolvedMode = mode else {
        // 未対応量子化形式はデフォルト参照経路へ安全にフォールバックする。
        let rowBytes = try table.quantFormat.byteCount(forElementCount: dim)
        var rawRow = [UInt8](repeating: 0, count: rowBytes)
        var out = [Float](repeating: 0, count: tokenIds.count * dim)
        try out.withUnsafeMutableBufferPointer { outBuf in
          guard let outBase = outBuf.baseAddress else { return }
          for (idx, tokenId) in tokenIds.enumerated() {
            guard tokenId >= 0, tokenId < vocabSize else {
              throw BackendError.tokenIndexOutOfRange(tokenId: tokenId, vocabSize: vocabSize)
            }
            try rawRow.withUnsafeMutableBytes { dst in
              try download(
                from: table.buffer,
                offset: table.byteOffset + tokenId * rowBytes,
                into: dst
              )
            }
            try rawRow.withUnsafeBytes { src in
              try GGMLDequantizer.dequantizeRow(
                bytes: src,
                elementCount: dim,
                format: table.quantFormat,
                into: outBase + idx * dim
              )
            }
          }
        }
        try out.withUnsafeBytes { try upload($0, to: output.buffer, offset: output.byteOffset) }
        return
      }

      var ids32: [Int32] = []
      ids32.reserveCapacity(tokenIds.count)
      for id in tokenIds {
        guard id >= 0, id < vocabSize else {
          throw BackendError.tokenIndexOutOfRange(tokenId: id, vocabSize: vocabSize)
        }
        ids32.append(Int32(id))
      }

      let rowBytes = try table.quantFormat.byteCount(forElementCount: dim)
      let idsBuf = try allocate(bytes: ids32.count * MemoryLayout<Int32>.stride, usage: .storage)
      defer { release(idsBuf) }
      try ids32.withUnsafeBytes { raw in
        try upload(raw, to: idsBuf, offset: 0)
      }

      let (tBuf, iBuf, yBuf) = try device.lookupBuffers(table.buffer, idsBuf, output.buffer)
      struct EmbedPC {
        let seqLen: UInt32
        let dim: UInt32
        let tableByteOffset: UInt32
        let rowByteStride: UInt32
        let yOffset: UInt32
        let dtypeMode: UInt32
      }
      let pipe = try pipelines.pipeline(
        named: "embedding_lookup",
        bindingCount: 3,
        pushConstantSize: MemoryLayout<EmbedPC>.size
      )
      try pipe.dispatch3(
        tBuf,
        iBuf,
        yBuf,
        pushConstants: EmbedPC(
          seqLen: UInt32(tokenIds.count),
          dim: UInt32(dim),
          tableByteOffset: UInt32(table.byteOffset),
          rowByteStride: UInt32(rowBytes),
          yOffset: UInt32(output.byteOffset / 4),
          dtypeMode: resolvedMode
        ),
        groupCountX: UInt32((dim + 255) / 256),
        groupCountY: UInt32(tokenIds.count),
        writeBindingMask: (1 << 2)
      )
    }

    public func applyPartialRoPE(
      tensor: TensorView,
      positions: [Int],
      rotaryDim: Int,
      ropeTheta: Double,
      output: TensorView
    ) throws {
      try requireMatchingFloat32(tensor, output, operation: "applyPartialRoPE")
      guard tensor.shape.rank == 3 else {
        throw BackendError.shapeMismatch(
          operation: "applyPartialRoPE",
          expected: "rank 3 [seqLen, numHeads, headDim]",
          actual: "\(tensor.shape)"
        )
      }
      let seqLen = tensor.shape.dimensions[0]
      let numHeads = tensor.shape.dimensions[1]
      let headDim = tensor.shape.dimensions[2]

      guard positions.count == seqLen else {
        throw BackendError.invalidRoPEConfiguration(
          reason: "positions count \(positions.count) != seqLen \(seqLen)."
        )
      }
      guard rotaryDim > 0, rotaryDim <= headDim, rotaryDim % 2 == 0 else {
        throw BackendError.invalidRoPEConfiguration(
          reason: "rotaryDim \(rotaryDim) must be positive, even, and <= headDim \(headDim)."
        )
      }
      if seqLen == 0 || numHeads == 0 { return }

      var isContiguous = true
      let posBase = Int32(positions[0])
      for i in 1..<seqLen {
        if positions[i] != positions[0] + i {
          isContiguous = false
          break
        }
      }

      let xAlloc = try device.lookupAllocation(for: tensor.buffer)
      let yAlloc = try device.lookupAllocation(for: output.buffer)
      let posBuf: DeviceBuffer?
      let posVkBuf: VkBuffer
      if isContiguous {
        // 連番位置（Decode・通常 Prefill の 100%）は PushConstant で渡し、バッファ確保・転送をゼロにする。
        posBuf = nil
        posVkBuf = xAlloc.buffer
      } else {
        let pos32 = positions.map { Int32($0) }
        let allocated = try allocate(
          bytes: pos32.count * MemoryLayout<Int32>.stride, usage: .storage)
        posBuf = allocated
        try pos32.withUnsafeBytes { raw in
          try upload(raw, to: allocated, offset: 0)
        }
        posVkBuf = try device.lookupAllocation(for: allocated).buffer
      }
      defer {
        if let posBuf { release(posBuf) }
      }

      struct RoPEPC {
        let seqLen: UInt32
        let numHeads: UInt32
        let headDim: UInt32
        let rotaryDim: UInt32
        let xOffset: UInt32
        let yOffset: UInt32
        let logRopeTheta: Float
        let posBase: Int32
        let useContiguousPos: UInt32
      }
      let pipe = try pipelines.pipeline(
        named: "partial_rope",
        bindingCount: 3,
        pushConstantSize: MemoryLayout<RoPEPC>.size
      )
      let pc = RoPEPC(
        seqLen: UInt32(seqLen),
        numHeads: UInt32(numHeads),
        headDim: UInt32(headDim),
        rotaryDim: UInt32(rotaryDim),
        xOffset: UInt32(tensor.byteOffset / 4),
        yOffset: UInt32(output.byteOffset / 4),
        logRopeTheta: Float(log(ropeTheta)),
        posBase: posBase,
        useContiguousPos: isContiguous ? 1 : 0
      )
      let groupsX = UInt32((headDim + 63) / 64)
      try pipe.dispatch(
        buffers: [xAlloc.buffer, posVkBuf, yAlloc.buffer],
        pushConstants: pc,
        groupCountX: groupsX,
        groupCountY: UInt32(numHeads),
        groupCountZ: UInt32(seqLen)
      )
    }

    // MARK: - 内部ヘルパ

    internal func dispatchUnary(
      input: TensorView,
      output: TensorView,
      op: UInt32,
      scale: Float = 1.0,
      postScale: Float = 1.0,
      name: String
    ) throws {
      try requireMatchingFloat32(input, output, operation: name)
      let count = input.shape.elementCount
      if count == 0 { return }

      let (xBuf, yBuf) = try device.lookupBuffers(input.buffer, output.buffer)

      struct UnaryPC {
        let count: UInt32
        let op: UInt32
        let xOffset: UInt32
        let yOffset: UInt32
        let scale: Float
        let postScale: Float
      }
      let useVec4IO =
        (count & 3) == 0
        && (input.byteOffset & 15) == 0
        && (output.byteOffset & 15) == 0
      let pipe = try pipelines.pipeline(
        named: useVec4IO ? "elementwise_unary_vec4" : "elementwise_unary",
        bindingCount: 2,
        pushConstantSize: MemoryLayout<UnaryPC>.size
      )
      let pc = UnaryPC(
        count: UInt32(count),
        op: op,
        xOffset: UInt32(input.byteOffset / 4),
        yOffset: UInt32(output.byteOffset / 4),
        scale: scale,
        postScale: postScale
      )
      let workItems = useVec4IO ? (count >> 2) : count
      try pipe.dispatch2(
        xBuf,
        yBuf,
        pushConstants: pc,
        groupCountX: UInt32((workItems + 255) / 256)
      )
    }

    internal func dispatchBinary(
      lhs: TensorView,
      rhs: TensorView,
      output: TensorView,
      op: UInt32,
      alpha: Float = 1.0,
      name: String
    ) throws {
      try requireMatchingFloat32(lhs, rhs, operation: "\(name).inputs")
      try requireMatchingFloat32(lhs, output, operation: "\(name).output")
      let count = lhs.shape.elementCount
      if count == 0 { return }

      let (aBuf, bBuf, yBuf) = try device.lookupBuffers(lhs.buffer, rhs.buffer, output.buffer)

      struct BinaryPC {
        let count: UInt32
        let op: UInt32
        let aOffset: UInt32
        let bOffset: UInt32
        let yOffset: UInt32
        let alpha: Float
      }
      let useVec4IO =
        (count & 3) == 0
        && (lhs.byteOffset & 15) == 0
        && (rhs.byteOffset & 15) == 0
        && (output.byteOffset & 15) == 0
      let pipe = try pipelines.pipeline(
        named: useVec4IO ? "elementwise_binary_vec4" : "elementwise_binary",
        bindingCount: 3,
        pushConstantSize: MemoryLayout<BinaryPC>.size
      )
      let pc = BinaryPC(
        count: UInt32(count),
        op: op,
        aOffset: UInt32(lhs.byteOffset / 4),
        bOffset: UInt32(rhs.byteOffset / 4),
        yOffset: UInt32(output.byteOffset / 4),
        alpha: alpha
      )
      let workItems = useVec4IO ? (count >> 2) : count
      try pipe.dispatch3(
        aBuf,
        bBuf,
        yBuf,
        pushConstants: pc,
        groupCountX: UInt32((workItems + 255) / 256)
      )
    }

    internal func requireFloat32(_ view: TensorView, operation: String) throws {
      guard view.dtype == .float32 else {
        throw BackendError.unsupportedDType(operation: operation, dtype: view.dtype)
      }
    }

    internal func requireMatchingFloat32(
      _ lhs: TensorView,
      _ rhs: TensorView,
      operation: String
    ) throws {
      try requireFloat32(lhs, operation: operation)
      try requireFloat32(rhs, operation: operation)
      guard lhs.shape == rhs.shape else {
        throw BackendError.shapeMismatch(
          operation: operation,
          expected: "\(lhs.shape)",
          actual: "\(rhs.shape)"
        )
      }
    }

    internal func dtypeMode(_ dtype: DType, operation: String) throws -> UInt32 {
      switch dtype {
      case .float32: return 0
      case .bfloat16: return 1
      case .float16: return 2
      default:
        throw BackendError.unsupportedDType(operation: operation, dtype: dtype)
      }
    }
  }

#else

  // macOS や Vulkan SDK 未導入環境用のフォールバックスタブ。
  public final class VulkanBackend: ComputeBackend, @unchecked Sendable {
    public let device: VulkanDevice
    public let stagingRing: VulkanStagingRing? = nil
    public let dispatcher: VulkanKernelDispatcher
    public var capabilities: DeviceCapabilities { device.capabilities }

    public init(
      device: VulkanDevice,
      stagingSlotCount: Int = 4,
      stagingSlotBytes: Int = 4 * 1024 * 1024,
      pipelineCacheDirectory: URL? = nil
    ) {
      self.device = device
      self.dispatcher = VulkanKernelDispatcher(
        capabilities: device.capabilities,
        cooperativeMatrixTile16Enabled: false
      )
    }

    public convenience init(
      preference: VulkanDevicePreference = .automatic,
      enableValidation: Bool? = nil,
      enableProfiling: Bool? = nil,
      stagingSlotCount: Int = 4,
      stagingSlotBytes: Int = 4 * 1024 * 1024,
      pipelineCacheDirectory: URL? = nil
    ) throws {
      let dev = try VulkanDevice(
        preference: preference,
        enableValidation: enableValidation,
        enableProfiling: enableProfiling
      )
      self.init(
        device: dev,
        stagingSlotCount: stagingSlotCount,
        stagingSlotBytes: stagingSlotBytes,
        pipelineCacheDirectory: pipelineCacheDirectory
      )
    }

    public func allocate(bytes: Int, usage: BufferUsage) throws -> DeviceBuffer {
      throw VulkanError.unavailableOnPlatform(reason: "CVulkan is not available.")
    }

    public func release(_ buffer: DeviceBuffer) {}

    public func upload(
      _ data: UnsafeRawBufferPointer,
      to buffer: DeviceBuffer,
      offset: Int
    ) throws {
      throw VulkanError.unavailableOnPlatform(reason: "CVulkan is not available.")
    }

    public func download(
      from buffer: DeviceBuffer,
      offset: Int,
      into dest: UnsafeMutableRawBufferPointer
    ) throws {
      throw VulkanError.unavailableOnPlatform(reason: "CVulkan is not available.")
    }

    public func downloadBatch(_ segments: [BufferDownloadSegment]) throws -> [Data] {
      throw VulkanError.unavailableOnPlatform(reason: "CVulkan is not available.")
    }

    public func rmsNorm(
      input: TensorView,
      weight: TensorView,
      eps: Float,
      weightOffset: Float,
      groupSize: Int?,
      output: TensorView
    ) throws {
      throw VulkanError.unavailableOnPlatform(reason: "CVulkan is not available.")
    }

    public func linear(
      input: TensorView,
      weight: MatrixWeightView,
      output: TensorView
    ) throws {
      throw VulkanError.unavailableOnPlatform(reason: "CVulkan is not available.")
    }

    public func silu(input: TensorView, output: TensorView) throws {
      throw VulkanError.unavailableOnPlatform(reason: "CVulkan is not available.")
    }

    public func sigmoid(input: TensorView, output: TensorView) throws {
      throw VulkanError.unavailableOnPlatform(reason: "CVulkan is not available.")
    }

    public func siluMul(gate: TensorView, up: TensorView, output: TensorView) throws {
      throw VulkanError.unavailableOnPlatform(reason: "CVulkan is not available.")
    }

    public func softmax(input: TensorView, output: TensorView) throws {
      throw VulkanError.unavailableOnPlatform(reason: "CVulkan is not available.")
    }

    public func elementwiseAdd(lhs: TensorView, rhs: TensorView, output: TensorView) throws {
      throw VulkanError.unavailableOnPlatform(reason: "CVulkan is not available.")
    }

    public func elementwiseMul(lhs: TensorView, rhs: TensorView, output: TensorView) throws {
      throw VulkanError.unavailableOnPlatform(reason: "CVulkan is not available.")
    }

    public func embeddingLookup(table: TensorView, tokenIds: [Int], output: TensorView) throws {
      throw VulkanError.unavailableOnPlatform(reason: "CVulkan is not available.")
    }

    public var pipelineCacheInitialBytes: Int { 0 }
    @discardableResult
    public func flushPipelineCacheToDisk() -> Int { 0 }

    public func applyPartialRoPE(
      tensor: TensorView,
      positions: [Int],
      rotaryDim: Int,
      ropeTheta: Double,
      output: TensorView
    ) throws {
      throw VulkanError.unavailableOnPlatform(reason: "CVulkan is not available.")
    }
  }

#endif
