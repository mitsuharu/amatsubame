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

    deinit {
      scratchLock.lock()
      let bufs = [
        sparseScoresScratch?.buffer,
        sparseSelectedScratch?.buffer,
        splitKPartialOutScratch?.buffer,
        splitKPartialLSEScratch?.buffer,
        logitPenaltyPairsScratch?.buffer,
      ]
      sparseScoresScratch = nil
      sparseSelectedScratch = nil
      splitKPartialOutScratch = nil
      splitKPartialLSEScratch = nil
      logitPenaltyPairsScratch = nil
      scratchLock.unlock()
      for b in bufs.compactMap({ $0 }) {
        device.releaseBuffer(b)
      }
    }

    private enum PersistentScratchKind {
      case sparseScores
      case sparseSelected
      case splitKPartialOut
      case splitKPartialLSE
      case logitPenaltyPairs
    }

    private func persistentScratchBuffer(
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

    public func kickPendingWork() throws {
      try device.kickPendingWork()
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
        device.capabilities.subgroupSize == 32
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

      let selectedKernel = try dispatcher.selectLinearKernel(
        rows: rows,
        outFeatures: outFeatures,
        inFeatures: inDim,
        format: weight.quantFormat,
        byteOffset: weight.byteOffset
      )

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
        }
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
          yOffset: UInt32(output.byteOffset / 4)
        )
        try pipe.dispatch3(
          xBuf,
          wBuf,
          yBuf,
          pushConstants: pc,
          groupCountX: UInt32((outFeatures + 31) / 32),
          groupCountY: UInt32((rows + 31) / 32),
          groupCountZ: 1,
          timingLabel: device.isGPUTimingEnabled
            ? "\(selectedKernel.rawValue)[\(outFeatures)x\(inDim)]" : nil
        )

      case .cooperativeMatrixQ80, .cooperativeMatrixQ80Tile32, .cooperativeMatrixBF16:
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
        let tileDim = (selectedKernel == .cooperativeMatrixQ80Tile32) ? 32 : 64
        try pipe.dispatch3(
          xBuf,
          wBuf,
          yBuf,
          pushConstants: pc,
          groupCountX: UInt32((outFeatures + tileDim - 1) / tileDim),
          groupCountY: UInt32((rows + tileDim - 1) / tileDim),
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
          groupCountZ: groupsZ
        )

      case .baselineQ80, .baselineIQ4XS, .baselineQ4K, .baselineQ5K, .baselineQ6K:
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

          let colGroups = (outFeatures + 3) / 4
          let tiledColStride = min(colGroups, 32768)
          let tiledGroupsX = UInt32(tiledColStride)
          let tiledGroupsY = UInt32((colGroups + tiledColStride - 1) / tiledColStride)
          let tiledGroupsZ = UInt32((rows + 3) / 4)
          let pipe = try pipelines.pipeline(
            named: dp4aName,
            bindingCount: 3,
            pushConstantSize: MemoryLayout<LinearQuantPC>.size
          )
          let pc = LinearQuantPC(
            rows: UInt32(rows),
            outFeatures: UInt32(outFeatures),
            inFeatures: UInt32(inDim),
            xOffset: 0,
            wByteOffset: UInt32(weight.byteOffset),
            yOffset: UInt32(output.byteOffset / 4),
            outColStride: UInt32(tiledColStride)
          )
          try pipe.dispatch3(
            qAlloc.buffer,
            wBuf,
            yBuf,
            pushConstants: pc,
            groupCountX: tiledGroupsX,
            groupCountY: tiledGroupsY,
            groupCountZ: tiledGroupsZ
          )
        } else if selectedKernel == .baselineQ80,
          (1...4).contains(rows),
          rows == 1 ? outFeatures >= 128 : outFeatures >= 4,
          outFeatures <= 512,
          inDim.isMultiple(of: 64),
          weight.byteOffset.isMultiple(of: 4),
          input.byteOffset.isMultiple(of: 16),
          device.capabilities.subgroupSize == 32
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
          rows == 1,
          outFeatures >= 1024,
          outFeatures <= 4096,
          inDim.isMultiple(of: 64),
          weight.byteOffset.isMultiple(of: 4),
          input.byteOffset.isMultiple(of: 16),
          device.capabilities.subgroupSize == 32
        {
          // outFeatures = 1024..4096（例: [2048x4096]）では 8 出力列/WG（256 WG）の 2 列/ワープ経路で
          // RTX 5060 Ti（36 SM × 12 WG = 432 WG/wave）の端数ウェーブを解消し、入力 x 再利用と 2 列並列ロードを行う。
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
            groupCountZ: tiledGroupsZ,
            timingLabel: device.isGPUTimingEnabled
              ? "\(pipeName)[\(outFeatures)x\(inDim)]" : nil
          )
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

      case .nativeFP4Reserved:
        throw BackendError.unsupportedQuantFormat(operation: "linear", format: weight.quantFormat)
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
        yOffset: UInt32(output.byteOffset / 4),
        dtypeMode: mode
      )
      let groupsX = UInt32((dim + 255) / 256)
      try pipe.dispatch(
        buffers: [tAlloc.buffer, iAlloc.buffer, yAlloc.buffer],
        pushConstants: pc,
        groupCountX: groupsX,
        groupCountY: UInt32(tokenIds.count)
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

    // MARK: - Qwen4 固有複合カーネル（SPIR-V 実行）

    public func moeReduceWeighted(
      accum: TensorView,
      expertOutputs: [TensorView],
      weights: [Float]
    ) throws {
      guard !expertOutputs.isEmpty else { return }
      guard expertOutputs.count == weights.count else {
        throw BackendError.shapeMismatch(
          operation: "moeReduceWeighted",
          expected: "\(expertOutputs.count) weights",
          actual: "\(weights.count) weights"
        )
      }
      // 8 個を超える場合は 8 個単位のチャンクで融合実行する。
      var offset = 0
      while offset < expertOutputs.count {
        let end = min(offset + 8, expertOutputs.count)
        let chunkOutputs = Array(expertOutputs[offset..<end])
        let chunkWeights = Array(weights[offset..<end])
        let count = chunkOutputs.count
        let hiddenSize = accum.shape.elementCount
        if hiddenSize == 0 { return }

        let accAlloc = try device.lookupAllocation(for: accum.buffer)
        var bufs: [VkBuffer] = [accAlloc.buffer]
        bufs.reserveCapacity(9)
        let fallbackBuf = try device.lookupAllocation(for: chunkOutputs[0].buffer).buffer
        for i in 0..<8 {
          if i < count {
            bufs.append(try device.lookupAllocation(for: chunkOutputs[i].buffer).buffer)
          } else {
            bufs.append(fallbackBuf)
          }
        }

        struct MoEReducePC {
          let count: UInt32
          let hiddenSize: UInt32
          let accumOffset: UInt32
          let pad: UInt32
          let w0: Float
          let w1: Float
          let w2: Float
          let w3: Float
          let w4: Float
          let w5: Float
          let w6: Float
          let w7: Float
        }
        let pipe = try pipelines.pipeline(
          named: "moe_reduce_weighted",
          bindingCount: 9,
          pushConstantSize: MemoryLayout<MoEReducePC>.size
        )
        let pc = MoEReducePC(
          count: UInt32(count),
          hiddenSize: UInt32(hiddenSize),
          accumOffset: UInt32(accum.byteOffset / 4),
          pad: 0,
          w0: count > 0 ? chunkWeights[0] : 0,
          w1: count > 1 ? chunkWeights[1] : 0,
          w2: count > 2 ? chunkWeights[2] : 0,
          w3: count > 3 ? chunkWeights[3] : 0,
          w4: count > 4 ? chunkWeights[4] : 0,
          w5: count > 5 ? chunkWeights[5] : 0,
          w6: count > 6 ? chunkWeights[6] : 0,
          w7: count > 7 ? chunkWeights[7] : 0
        )
        // binding 0（accum）のみ書き込み対象として writeBindingMask = 1 を指定する。
        try pipe.dispatch(
          buffers: bufs,
          pushConstants: pc,
          groupCountX: UInt32((hiddenSize + 255) / 256),
          writeBindingMask: 1
        )
        offset = end
      }
    }

    public func scaledSilu(input: TensorView, scale: Float, output: TensorView) throws {
      try dispatchUnary(
        input: input, output: output, op: 3, scale: scale, postScale: 1.0, name: "scaledSilu")
    }

    public func scaledSigmoidScale(
      input: TensorView,
      preScale: Float,
      postScale: Float,
      output: TensorView
    ) throws {
      try dispatchUnary(
        input: input, output: output, op: 4, scale: preScale, postScale: postScale,
        name: "scaledSigmoidScale")
    }

    public func hyperConnectionSigmoidMulMean(
      logits: TensorView,
      normed: TensorView,
      hcCount: Int,
      output: TensorView
    ) throws {
      try requireFloat32(logits, operation: "hyperConnectionSigmoidMulMean.logits")
      try requireFloat32(normed, operation: "hyperConnectionSigmoidMulMean.normed")
      try requireFloat32(output, operation: "hyperConnectionSigmoidMulMean.output")
      guard logits.shape == normed.shape else {
        throw BackendError.shapeMismatch(
          operation: "hyperConnectionSigmoidMulMean",
          expected: "\(logits.shape)",
          actual: "\(normed.shape)"
        )
      }
      let seqLen = output.shape.dimensions[0]
      let hiddenSize = output.shape.dimensions[1]
      if seqLen == 0 || hiddenSize == 0 { return }

      let lAlloc = try device.lookupAllocation(for: logits.buffer)
      let nAlloc = try device.lookupAllocation(for: normed.buffer)
      let yAlloc = try device.lookupAllocation(for: output.buffer)

      struct HCMixReducePC {
        let seqLen: UInt32
        let hcCount: UInt32
        let hiddenSize: UInt32
        let logitsOffset: UInt32
        let normedOffset: UInt32
        let yOffset: UInt32
      }
      let pipe = try pipelines.pipeline(
        named: "hc_sigmoid_mul_reduce",
        bindingCount: 3,
        pushConstantSize: MemoryLayout<HCMixReducePC>.size
      )
      let pc = HCMixReducePC(
        seqLen: UInt32(seqLen),
        hcCount: UInt32(hcCount),
        hiddenSize: UInt32(hiddenSize),
        logitsOffset: UInt32(logits.byteOffset / 4),
        normedOffset: UInt32(normed.byteOffset / 4),
        yOffset: UInt32(output.byteOffset / 4)
      )
      try pipe.dispatch3(
        lAlloc.buffer,
        nAlloc.buffer,
        yAlloc.buffer,
        pushConstants: pc,
        groupCountX: UInt32((hiddenSize + 255) / 256),
        groupCountY: UInt32(seqLen)
      )
    }

    public func hyperConnectionUpSigmoidMulMean(
      downAct: TensorView,
      upWeight: MatrixWeightView,
      normed: TensorView,
      hcCount: Int,
      output: TensorView
    ) throws {
      try hyperConnectionUpSigmoidMulMean(
        downInput: downAct,
        downScale: 0.0,
        upWeight: upWeight,
        normed: normed,
        hcCount: hcCount,
        output: output
      )
    }

    public func hyperConnectionUpSigmoidMulMean(
      downInput: TensorView,
      downScale: Float,
      upWeight: MatrixWeightView,
      normed: TensorView,
      hcCount: Int,
      output: TensorView
    ) throws {
      try requireFloat32(downInput, operation: "hyperConnectionUpSigmoidMulMean.downInput")
      try requireFloat32(normed, operation: "hyperConnectionUpSigmoidMulMean.normed")
      try requireFloat32(output, operation: "hyperConnectionUpSigmoidMulMean.output")
      guard downInput.shape.rank == 2, normed.shape.rank == 2, output.shape.rank == 2 else {
        throw BackendError.shapeMismatch(
          operation: "hyperConnectionUpSigmoidMulMean",
          expected: "rank-2 tensors",
          actual: "downInput=\(downInput.shape), normed=\(normed.shape), out=\(output.shape)"
        )
      }
      let seqLen = output.shape.dimensions[0]
      let hiddenSize = output.shape.dimensions[1]
      let inDim = downInput.shape.dimensions[1]
      let hcWidth = hcCount * hiddenSize
      guard hcCount > 0,
        downInput.shape.dimensions == [seqLen, inDim],
        normed.shape.dimensions == [seqLen, hcWidth],
        upWeight.outFeatures == hcWidth,
        upWeight.inFeatures == inDim
      else {
        throw BackendError.shapeMismatch(
          operation: "hyperConnectionUpSigmoidMulMean",
          expected:
            "downInput=[\(seqLen), \(inDim)], up=[\(hcWidth), \(inDim)], normed=[\(seqLen), \(hcWidth)]",
          actual:
            "downInput=\(downInput.shape), up=[\(upWeight.outFeatures), \(upWeight.inFeatures)], normed=\(normed.shape)"
        )
      }
      if seqLen == 0 || hiddenSize == 0 { return }

      // Decode（seqLen == 1）の Q8_0 重みでは scaledSilu + up 射影 + sigmoid * normed 平均を
      // 1 カーネルへ完全融合する。seqLen >= 2（MTP 検証バッチ等）では 2,048 WG で飽和する
      // linear_q8_0_vec4 経路へフォールバックする方が実測で高速。
      if seqLen == 1,
        upWeight.quantFormat == .ggmlQ80,
        device.capabilities.subgroupSize == 32,
        inDim >= 64,
        inDim.isMultiple(of: 64),
        upWeight.byteOffset.isMultiple(of: 4),
        downInput.byteOffset.isMultiple(of: 16),
        normed.byteOffset.isMultiple(of: 4),
        output.byteOffset.isMultiple(of: 4)
      {
        let (xBuf, wBuf, nBuf, yBuf) = try device.lookupBuffers(
          downInput.buffer,
          upWeight.buffer,
          normed.buffer,
          output.buffer
        )
        struct HCUpSigmoidPC {
          let seqLen: UInt32
          let hcCount: UInt32
          let hiddenSize: UInt32
          let inFeatures: UInt32
          let xVec4Offset: UInt32
          let wByteOffset: UInt32
          let normedOffset: UInt32
          let yOffset: UInt32
          let downScale: Float
        }
        let useStreamParallel = (hcCount == 4 && inDim == 256)
        let pipeName =
          useStreamParallel
          ? "hc_up_sigmoid_mul_mean_q8_0_4warp" : "hc_up_sigmoid_mul_mean_q8_0"
        let pipe = try pipelines.pipeline(
          named: pipeName,
          bindingCount: 4,
          pushConstantSize: MemoryLayout<HCUpSigmoidPC>.size
        )
        let pc = HCUpSigmoidPC(
          seqLen: UInt32(seqLen),
          hcCount: UInt32(hcCount),
          hiddenSize: UInt32(hiddenSize),
          inFeatures: UInt32(inDim),
          xVec4Offset: UInt32(downInput.byteOffset / 16),
          wByteOffset: UInt32(upWeight.byteOffset),
          normedOffset: UInt32(normed.byteOffset / 4),
          yOffset: UInt32(output.byteOffset / 4),
          downScale: downScale
        )
        let groupsX =
          useStreamParallel ? UInt32((hiddenSize + 1) / 2) : UInt32((hiddenSize + 3) / 4)
        try pipe.dispatch4(
          xBuf,
          wBuf,
          nBuf,
          yBuf,
          pushConstants: pc,
          groupCountX: groupsX,
          groupCountY: UInt32(seqLen),
          writeBindingMask: (1 << 3),
          timingLabel: device.isGPUTimingEnabled
            ? "\(pipeName)[\(hcWidth)x\(inDim)]" : nil
        )
        dispatcher.recordDispatch(.baselineQ80)
        return
      }

      let upRaw = try allocateTensor(shape: normed.shape)
      defer { release(upRaw.buffer) }
      if downScale > 0.0 {
        let downAct = try allocateTensor(shape: downInput.shape)
        defer { release(downAct.buffer) }
        try scaledSilu(input: downInput, scale: downScale, output: downAct)
        try linear(input: downAct, weight: upWeight, output: upRaw)
      } else {
        try linear(input: downInput, weight: upWeight, output: upRaw)
      }
      try hyperConnectionSigmoidMulMean(
        logits: upRaw,
        normed: normed,
        hcCount: hcCount,
        output: output
      )
    }

    public func hyperConnectionStreamMean(
      weighted: TensorView,
      hcCount: Int,
      output: TensorView
    ) throws {
      try requireFloat32(weighted, operation: "hyperConnectionStreamMean.weighted")
      try requireFloat32(output, operation: "hyperConnectionStreamMean.output")
      let seqLen = output.shape.dimensions[0]
      let hiddenSize = output.shape.dimensions[1]
      if seqLen == 0 || hiddenSize == 0 { return }

      let xAlloc = try device.lookupAllocation(for: weighted.buffer)
      let yAlloc = try device.lookupAllocation(for: output.buffer)

      struct HCReducePC {
        let seqLen: UInt32
        let hcCount: UInt32
        let hiddenSize: UInt32
        let xOffset: UInt32
        let yOffset: UInt32
      }
      let pipe = try pipelines.pipeline(
        named: "hc_stream_reduce",
        bindingCount: 2,
        pushConstantSize: MemoryLayout<HCReducePC>.size
      )
      let pc = HCReducePC(
        seqLen: UInt32(seqLen),
        hcCount: UInt32(hcCount),
        hiddenSize: UInt32(hiddenSize),
        xOffset: UInt32(weighted.byteOffset / 4),
        yOffset: UInt32(output.byteOffset / 4)
      )
      try pipe.dispatch(
        buffers: [xAlloc.buffer, yAlloc.buffer],
        pushConstants: pc,
        groupCountX: UInt32((hiddenSize + 255) / 256),
        groupCountY: UInt32(seqLen)
      )
    }

    public func hyperConnectionStreamInject(
      residual: TensorView,
      blockOutput: TensorView,
      injectionWeights: TensorView,
      output: TensorView
    ) throws {
      try hyperConnectionStreamInject(
        residual: residual,
        blockOutput: blockOutput,
        injectionWeights: injectionWeights,
        preScale: 1.0,
        postScale: 0.0,
        output: output
      )
    }

    public func hyperConnectionStreamInject(
      residual: TensorView,
      blockOutput: TensorView,
      injectionWeights: TensorView,
      preScale: Float,
      postScale: Float,
      output: TensorView
    ) throws {
      try requireMatchingFloat32(residual, output, operation: "hyperConnectionStreamInject")
      try requireFloat32(blockOutput, operation: "hyperConnectionStreamInject.block")
      try requireFloat32(injectionWeights, operation: "hyperConnectionStreamInject.weights")
      let seqLen = blockOutput.shape.dimensions[0]
      let hiddenSize = blockOutput.shape.dimensions[1]
      let hcCount = injectionWeights.shape.dimensions[1]
      let hcWidth = hcCount * hiddenSize
      if seqLen == 0 || hcWidth == 0 { return }

      let (rBuf, bBuf, wBuf, oBuf) = try device.lookupBuffers(
        residual.buffer,
        blockOutput.buffer,
        injectionWeights.buffer,
        output.buffer
      )

      struct HCInjectPC {
        let seqLen: UInt32
        let hcCount: UInt32
        let hiddenSize: UInt32
        let resOffset: UInt32
        let blockOffset: UInt32
        let weightOffset: UInt32
        let outOffset: UInt32
        let preScale: Float
        let postScale: Float
      }
      let pipe = try pipelines.pipeline(
        named: "hc_stream_inject",
        bindingCount: 4,
        pushConstantSize: MemoryLayout<HCInjectPC>.size
      )
      let pc = HCInjectPC(
        seqLen: UInt32(seqLen),
        hcCount: UInt32(hcCount),
        hiddenSize: UInt32(hiddenSize),
        resOffset: UInt32(residual.byteOffset / 4),
        blockOffset: UInt32(blockOutput.byteOffset / 4),
        weightOffset: UInt32(injectionWeights.byteOffset / 4),
        outOffset: UInt32(output.byteOffset / 4),
        preScale: preScale,
        postScale: postScale
      )
      try pipe.dispatch4(
        rBuf,
        bBuf,
        wBuf,
        oBuf,
        pushConstants: pc,
        groupCountX: UInt32((hcWidth + 255) / 256),
        groupCountY: UInt32(seqLen),
        writeBindingMask: (1 << 3)
      )
    }

    public func hyperConnectionStreamInjectAndRMSNorm(
      residual: TensorView,
      blockOutput: TensorView,
      injectionWeights: TensorView,
      preScale: Float,
      postScale: Float,
      normWeight: TensorView,
      eps: Float,
      weightOffset: Float,
      outResidual: TensorView,
      outNormed: TensorView
    ) throws {
      try requireMatchingFloat32(
        residual, outResidual, operation: "hyperConnectionStreamInjectAndRMSNorm.residual")
      try requireMatchingFloat32(
        residual, outNormed, operation: "hyperConnectionStreamInjectAndRMSNorm.normed")
      try requireFloat32(blockOutput, operation: "hyperConnectionStreamInjectAndRMSNorm.block")
      try requireFloat32(
        injectionWeights, operation: "hyperConnectionStreamInjectAndRMSNorm.weights")
      let seqLen = blockOutput.shape.dimensions[0]
      let hiddenSize = blockOutput.shape.dimensions[1]
      let hcCount = injectionWeights.shape.dimensions[1]
      let hcWidth = hcCount * hiddenSize
      guard normWeight.shape.dimensions == [hcWidth] else {
        throw BackendError.shapeMismatch(
          operation: "hyperConnectionStreamInjectAndRMSNorm.normWeight",
          expected: "[\(hcWidth)]",
          actual: "\(normWeight.shape)"
        )
      }
      if seqLen == 0 || hcWidth == 0 { return }

      let normWMode = try dtypeMode(
        normWeight.dtype, operation: "hyperConnectionStreamInjectAndRMSNorm.normWeight")
      let (rBuf, bBuf, iwBuf, nwBuf, orBuf, onBuf) = try device.lookupBuffers(
        residual.buffer,
        blockOutput.buffer,
        injectionWeights.buffer,
        normWeight.buffer,
        outResidual.buffer,
        outNormed.buffer
      )

      struct HCInjectRMSNormPC {
        let seqLen: UInt32
        let hcCount: UInt32
        let hiddenSize: UInt32
        let resOffset: UInt32
        let blockOffset: UInt32
        let injectWeightOffset: UInt32
        let normWByteOffset: UInt32
        let outResOffset: UInt32
        let outNormedOffset: UInt32
        let normWDtypeMode: UInt32
        let preScale: Float
        let postScale: Float
        let eps: Float
        let normWeightOffset: Float
      }
      let useVec4IO =
        (hiddenSize & 3) == 0
        && (residual.byteOffset & 15) == 0
        && (blockOutput.byteOffset & 15) == 0
        && (outResidual.byteOffset & 15) == 0
        && (outNormed.byteOffset & 15) == 0
      let pipe = try pipelines.pipeline(
        named: useVec4IO ? "hc_stream_inject_rmsnorm_vec4" : "hc_stream_inject_rmsnorm",
        bindingCount: 6,
        pushConstantSize: MemoryLayout<HCInjectRMSNormPC>.size
      )
      let pc = HCInjectRMSNormPC(
        seqLen: UInt32(seqLen),
        hcCount: UInt32(hcCount),
        hiddenSize: UInt32(hiddenSize),
        resOffset: UInt32(residual.byteOffset / 4),
        blockOffset: UInt32(blockOutput.byteOffset / 4),
        injectWeightOffset: UInt32(injectionWeights.byteOffset / 4),
        normWByteOffset: UInt32(normWeight.byteOffset),
        outResOffset: UInt32(outResidual.byteOffset / 4),
        outNormedOffset: UInt32(outNormed.byteOffset / 4),
        normWDtypeMode: normWMode,
        preScale: preScale,
        postScale: postScale,
        eps: eps,
        normWeightOffset: weightOffset
      )
      try pipe.dispatch6(
        rBuf,
        bBuf,
        iwBuf,
        nwBuf,
        orBuf,
        onBuf,
        pushConstants: pc,
        groupCountX: UInt32(hcCount),
        groupCountY: UInt32(seqLen),
        writeBindingMask: (1 << 4) | (1 << 5)
      )
    }

    public func causalGQAAttention(
      q: TensorView,
      k: TensorView,
      v: TensorView,
      pastLen: Int,
      scale: Float,
      output: TensorView
    ) throws {
      try requireFloat32(q, operation: "causalGQAAttention.q")
      try requireFloat32(output, operation: "causalGQAAttention.output")
      guard k.dtype == v.dtype, k.dtype == .float32 || k.dtype == .float16 || k.dtype == .int8
      else {
        throw BackendError.unsupportedDType(operation: "causalGQAAttention.kv", dtype: k.dtype)
      }
      let kvIsF16 = (k.dtype == .float16)
      let kvIsQ8 = (k.dtype == .int8)
      let kvMode: UInt32 = kvIsQ8 ? 2 : (kvIsF16 ? 1 : 0)
      let seqLen = q.shape.dimensions[0]
      let numQHeads = q.shape.dimensions[1]
      let headDim = q.shape.dimensions[2]
      let totalKVLen = k.shape.dimensions[0]
      let numKVHeads = k.shape.dimensions[1]
      if seqLen == 0 || numQHeads == 0 || totalKVLen == 0 { return }
      guard headDim <= 512 else {
        throw VulkanError.invalidDispatch(
          reason: "causalGQAAttention headDim \(headDim) exceeds shared memory limit 512."
        )
      }
      if kvIsF16 {
        guard headDim % 2 == 0, k.byteOffset % 4 == 0, v.byteOffset % 4 == 0 else {
          throw VulkanError.invalidDispatch(
            reason:
              "causalGQAAttention FP16 KV requires even headDim and 4-byte aligned offsets (headDim=\(headDim), kOff=\(k.byteOffset), vOff=\(v.byteOffset))."
          )
        }
      } else if kvIsQ8 {
        guard headDim % 32 == 0, k.byteOffset % 4 == 0, v.byteOffset % 4 == 0 else {
          throw VulkanError.invalidDispatch(
            reason:
              "causalGQAAttention Q8_0 KV requires headDim % 32 == 0 and 4-byte aligned offsets (headDim=\(headDim), kOff=\(k.byteOffset), vOff=\(v.byteOffset))."
          )
        }
      }

      // FP32 は float 単位(/4)、FP16 は f16 単位(/2)、Q8_0 は uint32 単位(/4) オフセット。
      let kvOffsetDivisor = kvIsF16 ? 2 : 4
      // 長コンテキスト Decode（seqLen == 1, validKeyCount >= 512）では 1 Q ヘッド=1 WG だと
      // 全 SM を使い切れないため、KV 軸を最大 32 分割する 2 段階 Split-K FlashDecoding を使用する。
      // subgroupSize == 32（NVIDIA / AMD RDNA Wave32）限定で有効化し、非 Wave32 環境（Lavapipe 等）は
      // 共有メモリ版の汎用 gqa_attention へ安全にフォールバックする。
      let validKeyCount = min(pastLen + 1, totalKVLen)
      if seqLen == 1, validKeyCount >= 512,
        device.capabilities.subgroupSize == 32,
        headDim <= 256, headDim.isMultiple(of: 2),
        k.byteOffset.isMultiple(of: 4), v.byteOffset.isMultiple(of: 4)
      {
        let useGQA8SplitK =
          (kvIsF16 || kvIsQ8)
          && headDim == 256
          && numKVHeads > 0
          && numQHeads == numKVHeads * 8
          && q.byteOffset.isMultiple(of: 16)
          && k.byteOffset.isMultiple(of: 16)
          && v.byteOffset.isMultiple(of: 16)
        let numSplits =
          useGQA8SplitK
          ? min(32, max(8, validKeyCount / 64))
          : min(32, max(4, validKeyCount / 128))
        let partialOutBuf = try persistentScratchBuffer(
          .splitKPartialOut,
          minBytes: numQHeads * numSplits * headDim * 4
        )
        let partialLSEBuf = try persistentScratchBuffer(
          .splitKPartialLSE,
          minBytes: numQHeads * numSplits * 2 * 4
        )
        struct SplitKStage1PC {
          let totalKVLen: UInt32
          let validKeyCount: UInt32
          let numQHeads: UInt32
          let numKVHeads: UInt32
          let headDim: UInt32
          let qOffset: UInt32
          let kOffset: UInt32
          let vOffset: UInt32
          let scale: Float
          let kvIsF16: UInt32
          let numSplits: UInt32
        }
        struct SplitKStage2PC {
          let numQHeads: UInt32
          let headDim: UInt32
          let outOffset: UInt32
          let numSplits: UInt32
        }
        let stage1PipeName: String
        if useGQA8SplitK {
          stage1PipeName =
            kvIsQ8 ? "gqa_attention_splitk_gqa8_stage1_q8" : "gqa_attention_splitk_gqa8_stage1"
        } else {
          stage1PipeName = "gqa_attention_splitk_stage1"
        }
        let stage1Pipe = try pipelines.pipeline(
          named: stage1PipeName,
          bindingCount: 5,
          pushConstantSize: MemoryLayout<SplitKStage1PC>.size
        )
        let stage2Pipe = try pipelines.pipeline(
          named: "gqa_attention_splitk_stage2",
          bindingCount: 3,
          pushConstantSize: MemoryLayout<SplitKStage2PC>.size
        )
        let (qVk, kVk, vVk, pOutVk, pLSEVk, oVk) = try device.lookupBuffers(
          q.buffer, k.buffer, v.buffer, partialOutBuf, partialLSEBuf, output.buffer
        )
        try stage1Pipe.dispatch5(
          qVk, kVk, vVk, pOutVk, pLSEVk,
          pushConstants: SplitKStage1PC(
            totalKVLen: UInt32(totalKVLen),
            validKeyCount: UInt32(validKeyCount),
            numQHeads: UInt32(numQHeads),
            numKVHeads: UInt32(numKVHeads),
            headDim: UInt32(headDim),
            qOffset: UInt32(q.byteOffset / 4),
            kOffset: UInt32(k.byteOffset / kvOffsetDivisor),
            vOffset: UInt32(v.byteOffset / kvOffsetDivisor),
            scale: scale,
            kvIsF16: kvMode,
            numSplits: UInt32(numSplits)
          ),
          groupCountX: UInt32(useGQA8SplitK ? numKVHeads : numQHeads),
          groupCountY: UInt32(numSplits),
          writeBindingMask: (1 << 3) | (1 << 4)
        )
        try stage2Pipe.dispatch3(
          pOutVk, pLSEVk, oVk,
          pushConstants: SplitKStage2PC(
            numQHeads: UInt32(numQHeads),
            headDim: UInt32(headDim),
            outOffset: UInt32(output.byteOffset / 4),
            numSplits: UInt32(numSplits)
          ),
          groupCountX: UInt32(numQHeads),
          writeBindingMask: (1 << 2)
        )
        return
      }

      let (qVk, kVk, vVk, oVk) = try device.lookupBuffers(
        q.buffer, k.buffer, v.buffer, output.buffer
      )

      struct GQAAttnPC {
        let seqLen: UInt32
        let totalKVLen: UInt32
        let pastLen: UInt32
        let numQHeads: UInt32
        let numKVHeads: UInt32
        let headDim: UInt32
        let qOffset: UInt32
        let kOffset: UInt32
        let vOffset: UInt32
        let outOffset: UInt32
        let scale: Float
        let kvIsF16: UInt32
      }
      // Prefill（seqLen >= 4）かつ FP16/Q8_0 KV・headDim == 256・GQA 比率 8（Qwen4: 16 Q / 2 KV）・Wave32 では、
      // 同一 kvHead を共有する 8 個の Q ヘッドを 1 Workgroup（8 ワープ）へ集約し、
      // TILE_KV=16 単位で K / V を uvec4 (128-bit) 共有メモリへ協調ロードしてグローバル読込を 1/8 へ削減する。
      let useGQA8 =
        (kvIsF16 || kvIsQ8)
        && seqLen >= 4
        && device.capabilities.subgroupSize == 32
        && headDim == 256
        && numKVHeads > 0
        && numQHeads == numKVHeads * 8
        && q.byteOffset.isMultiple(of: 16)
        && k.byteOffset.isMultiple(of: 16)
        && v.byteOffset.isMultiple(of: 16)
        && output.byteOffset.isMultiple(of: 16)

      let densePipeName: String
      if useGQA8 {
        densePipeName = kvIsQ8 ? "gqa_attention_gqa8_q8" : "gqa_attention_gqa8"
      } else {
        densePipeName = "gqa_attention"
      }
      let pipe = try pipelines.pipeline(
        named: densePipeName,
        bindingCount: 4,
        pushConstantSize: MemoryLayout<GQAAttnPC>.size
      )
      let pc = GQAAttnPC(
        seqLen: UInt32(seqLen),
        totalKVLen: UInt32(totalKVLen),
        pastLen: UInt32(pastLen),
        numQHeads: UInt32(numQHeads),
        numKVHeads: UInt32(numKVHeads),
        headDim: UInt32(headDim),
        qOffset: UInt32(q.byteOffset / 4),
        kOffset: UInt32(k.byteOffset / kvOffsetDivisor),
        vOffset: UInt32(v.byteOffset / kvOffsetDivisor),
        outOffset: UInt32(output.byteOffset / 4),
        scale: scale,
        kvIsF16: kvMode
      )
      try pipe.dispatch4(
        qVk, kVk, vVk, oVk,
        pushConstants: pc,
        groupCountX: UInt32(useGQA8 ? numKVHeads : numQHeads),
        groupCountY: UInt32(seqLen),
        writeBindingMask: (1 << 3)
      )
    }

    public func poolIndexerKeyGroups(
      rawKeys: DeviceBuffer,
      groupKeys: DeviceBuffer,
      startGroup: Int,
      groupCount: Int,
      compressRatio: Int,
      rowDim: Int
    ) throws {
      if groupCount <= 0 || rowDim <= 0 { return }
      guard startGroup >= 0, compressRatio > 0 else {
        throw VulkanError.invalidDispatch(
          reason:
            "poolIndexerKeyGroups invalid params (start=\(startGroup), ratio=\(compressRatio))."
        )
      }
      struct PoolPC {
        let startGroup: UInt32
        let groupCount: UInt32
        let compressRatio: UInt32
        let rowDim: UInt32
      }
      let pipe = try pipelines.pipeline(
        named: "indexer_pool_groups",
        bindingCount: 2,
        pushConstantSize: MemoryLayout<PoolPC>.size
      )
      let (rawVk, grpVk) = try device.lookupBuffers(rawKeys, groupKeys)
      try pipe.dispatch2(
        rawVk, grpVk,
        pushConstants: PoolPC(
          startGroup: UInt32(startGroup),
          groupCount: UInt32(groupCount),
          compressRatio: UInt32(compressRatio),
          rowDim: UInt32(rowDim)
        ),
        groupCountX: UInt32((rowDim + 127) / 128),
        groupCountY: UInt32(groupCount),
        writeBindingMask: (1 << 1)
      )
    }

    public func sparseCausalGQAAttention(
      q: TensorView,
      k: TensorView,
      v: TensorView,
      indexerQ: TensorView,
      indexerGroupK: TensorView,
      pastLen: Int,
      scale: Float,
      budget: Int,
      compressRatio: Int,
      output: TensorView
    ) throws {
      try requireFloat32(q, operation: "sparseCausalGQAAttention.q")
      try requireFloat32(indexerQ, operation: "sparseCausalGQAAttention.indexerQ")
      try requireFloat32(indexerGroupK, operation: "sparseCausalGQAAttention.indexerGroupK")
      try requireFloat32(output, operation: "sparseCausalGQAAttention.output")
      guard k.dtype == v.dtype, k.dtype == .float32 || k.dtype == .float16 || k.dtype == .int8
      else {
        throw BackendError.unsupportedDType(
          operation: "sparseCausalGQAAttention.kv", dtype: k.dtype)
      }
      let kvIsF16 = (k.dtype == .float16)
      let kvIsQ8 = (k.dtype == .int8)
      let kvMode: UInt32 = kvIsQ8 ? 2 : (kvIsF16 ? 1 : 0)
      let seqLen = q.shape.dimensions[0]
      let numQHeads = q.shape.dimensions[1]
      let headDim = q.shape.dimensions[2]
      let totalKVLen = k.shape.dimensions[0]
      let numKVHeads = k.shape.dimensions[1]
      if seqLen == 0 || numQHeads == 0 || totalKVLen == 0 { return }

      let idxNumHeads = indexerQ.shape.dimensions[1]
      let idxHeadDim = indexerQ.shape.dimensions[2]
      let idxNumKVHeads = indexerGroupK.shape.dimensions[1]
      let maxCompleteGroups = min(
        totalKVLen / max(1, compressRatio), indexerGroupK.shape.dimensions[0])
      let groupBudget = max(1, budget / max(1, compressRatio))
      guard headDim <= 512, compressRatio > 0, groupBudget <= 1024,
        idxNumHeads * idxHeadDim <= 1024,
        maxCompleteGroups > 0
      else {
        throw VulkanError.invalidDispatch(
          reason:
            "sparseCausalGQAAttention exceeds shader bounds (headDim=\(headDim), groups=\(maxCompleteGroups), groupBudget=\(groupBudget))."
        )
      }
      if kvIsF16 {
        guard headDim % 2 == 0, k.byteOffset % 4 == 0, v.byteOffset % 4 == 0 else {
          throw VulkanError.invalidDispatch(
            reason: "sparseCausalGQAAttention FP16 KV requires even headDim and 4B-aligned offsets."
          )
        }
      } else if kvIsQ8 {
        guard headDim % 32 == 0, k.byteOffset % 4 == 0, v.byteOffset % 4 == 0 else {
          throw VulkanError.invalidDispatch(
            reason:
              "sparseCausalGQAAttention Q8_0 KV requires headDim % 32 == 0 and 4B-aligned offsets."
          )
        }
      }

      // 1a. GPU 上で全因果完了グループの Lightning Indexer スコアを並列算出する。
      //     永続スクラッチバッファを再利用し、毎トークン 10 層分の確保・解放チャーンをゼロにする。
      let scoresBuf = try persistentScratchBuffer(
        .sparseScores,
        minBytes: seqLen * maxCompleteGroups * 4
      )

      struct ScorePC {
        let seqLen: UInt32
        let pastLen: UInt32
        let totalKVLen: UInt32
        let maxCompleteGroups: UInt32
        let idxNumHeads: UInt32
        let idxNumKVHeads: UInt32
        let idxHeadDim: UInt32
        let compressRatio: UInt32
        let qOffset: UInt32
        let kOffset: UInt32
      }
      let useVec4Score =
        device.capabilities.subgroupSize == 32
        && idxHeadDim == 128
        && idxNumKVHeads == 1
        && idxNumHeads <= 8
        && indexerQ.byteOffset.isMultiple(of: 16)
        && indexerGroupK.byteOffset.isMultiple(of: 16)
      let scorePipe = try pipelines.pipeline(
        named: useVec4Score ? "indexer_score_groups_vec4" : "indexer_score_groups",
        bindingCount: 3,
        pushConstantSize: MemoryLayout<ScorePC>.size
      )
      let (idxQVk, idxGrpKVk, scoresVk) = try device.lookupBuffers(
        indexerQ.buffer, indexerGroupK.buffer, scoresBuf
      )
      try scorePipe.dispatch3(
        idxQVk, idxGrpKVk, scoresVk,
        pushConstants: ScorePC(
          seqLen: UInt32(seqLen),
          pastLen: UInt32(pastLen),
          totalKVLen: UInt32(totalKVLen),
          maxCompleteGroups: UInt32(maxCompleteGroups),
          idxNumHeads: UInt32(idxNumHeads),
          idxNumKVHeads: UInt32(idxNumKVHeads),
          idxHeadDim: UInt32(idxHeadDim),
          compressRatio: UInt32(compressRatio),
          qOffset: UInt32(indexerQ.byteOffset / 4),
          kOffset: UInt32(indexerGroupK.byteOffset / 4)
        ),
        groupCountX: UInt32(
          useVec4Score ? (maxCompleteGroups + 3) / 4 : (maxCompleteGroups + 127) / 128),
        groupCountY: UInt32(seqLen),
        writeBindingMask: (1 << 2)
      )

      // 1b. 4 パス IEEE-754 Radix Top-K + Bitonic Sort で上位 groupBudget グループを昇順抽出する。
      let selectedGroupsBuf = try persistentScratchBuffer(
        .sparseSelected,
        minBytes: seqLen * groupBudget * 4
      )

      struct SelectPC {
        let seqLen: UInt32
        let pastLen: UInt32
        let totalKVLen: UInt32
        let maxCompleteGroups: UInt32
        let compressRatio: UInt32
        let budget: UInt32
        let groupBudget: UInt32
      }
      let selectPipe = try pipelines.pipeline(
        named: "indexer_select_groups",
        bindingCount: 2,
        pushConstantSize: MemoryLayout<SelectPC>.size
      )
      let (_, selVk) = try device.lookupBuffers(scoresBuf, selectedGroupsBuf)
      try selectPipe.dispatch2(
        scoresVk, selVk,
        pushConstants: SelectPC(
          seqLen: UInt32(seqLen),
          pastLen: UInt32(pastLen),
          totalKVLen: UInt32(totalKVLen),
          maxCompleteGroups: UInt32(maxCompleteGroups),
          compressRatio: UInt32(compressRatio),
          budget: UInt32(budget),
          groupBudget: UInt32(groupBudget)
        ),
        groupCountX: UInt32(seqLen),
        writeBindingMask: (1 << 1)
      )

      // 2. Decode（seqLen == 1）かつ Wave32 環境では選択トークン群を Split-K 並列化（最大 32 分割）して
      //    既存の gqa_attention_splitk_stage2 で厳密結合する。
      let kvOffsetDivisor = kvIsF16 ? 2 : 4
      let validTokens = min(pastLen + 1, totalKVLen)
      let completeGroups = validTokens / compressRatio
      let totalSelected =
        min(groupBudget, completeGroups) * compressRatio
        + (validTokens - completeGroups * compressRatio)
      if seqLen == 1, totalSelected >= 512,
        device.capabilities.subgroupSize == 32,
        headDim <= 256, headDim.isMultiple(of: 2),
        k.byteOffset.isMultiple(of: 4), v.byteOffset.isMultiple(of: 4)
      {
        let useGQA8SparseSplitK =
          (kvIsF16 || kvIsQ8)
          && headDim == 256
          && numKVHeads > 0
          && numQHeads == numKVHeads * 8
          && q.byteOffset.isMultiple(of: 16)
          && k.byteOffset.isMultiple(of: 16)
          && v.byteOffset.isMultiple(of: 16)
        let numSplits =
          useGQA8SparseSplitK
          ? min(32, max(8, totalSelected / 64))
          : min(32, max(4, totalSelected / 128))
        let partialOutBuf = try persistentScratchBuffer(
          .splitKPartialOut,
          minBytes: numQHeads * numSplits * headDim * 4
        )
        let partialLSEBuf = try persistentScratchBuffer(
          .splitKPartialLSE,
          minBytes: numQHeads * numSplits * 2 * 4
        )
        struct SparseSplitKStage1PC {
          let totalKVLen: UInt32
          let validTokens: UInt32
          let numQHeads: UInt32
          let numKVHeads: UInt32
          let headDim: UInt32
          let qOffset: UInt32
          let kOffset: UInt32
          let vOffset: UInt32
          let scale: Float
          let kvIsF16: UInt32
          let numSplits: UInt32
          let compressRatio: UInt32
          let groupBudget: UInt32
        }
        struct SplitKStage2PC {
          let numQHeads: UInt32
          let headDim: UInt32
          let outOffset: UInt32
          let numSplits: UInt32
        }
        let sparseSplitKStage1Name: String
        if useGQA8SparseSplitK {
          sparseSplitKStage1Name =
            kvIsQ8
            ? "gqa_attention_sparse_splitk_gqa8_stage1_q8"
            : "gqa_attention_sparse_splitk_gqa8_stage1"
        } else {
          sparseSplitKStage1Name = "gqa_attention_sparse_splitk_stage1"
        }
        let stage1Pipe = try pipelines.pipeline(
          named: sparseSplitKStage1Name,
          bindingCount: 6,
          pushConstantSize: MemoryLayout<SparseSplitKStage1PC>.size
        )
        let stage2Pipe = try pipelines.pipeline(
          named: "gqa_attention_splitk_stage2",
          bindingCount: 3,
          pushConstantSize: MemoryLayout<SplitKStage2PC>.size
        )
        let (qVk, kVk, vVk, pOutVk, pLSEVk, oVk) = try device.lookupBuffers(
          q.buffer, k.buffer, v.buffer, partialOutBuf, partialLSEBuf, output.buffer
        )
        try stage1Pipe.dispatch6(
          qVk, kVk, vVk, selVk, pOutVk, pLSEVk,
          pushConstants: SparseSplitKStage1PC(
            totalKVLen: UInt32(totalKVLen),
            validTokens: UInt32(validTokens),
            numQHeads: UInt32(numQHeads),
            numKVHeads: UInt32(numKVHeads),
            headDim: UInt32(headDim),
            qOffset: UInt32(q.byteOffset / 4),
            kOffset: UInt32(k.byteOffset / kvOffsetDivisor),
            vOffset: UInt32(v.byteOffset / kvOffsetDivisor),
            scale: scale,
            kvIsF16: kvMode,
            numSplits: UInt32(numSplits),
            compressRatio: UInt32(compressRatio),
            groupBudget: UInt32(groupBudget)
          ),
          groupCountX: UInt32(useGQA8SparseSplitK ? numKVHeads : numQHeads),
          groupCountY: UInt32(numSplits),
          writeBindingMask: (1 << 4) | (1 << 5)
        )
        try stage2Pipe.dispatch3(
          pOutVk, pLSEVk, oVk,
          pushConstants: SplitKStage2PC(
            numQHeads: UInt32(numQHeads),
            headDim: UInt32(headDim),
            outOffset: UInt32(output.byteOffset / 4),
            numSplits: UInt32(numSplits)
          ),
          groupCountX: UInt32(numQHeads),
          writeBindingMask: (1 << 2)
        )
        return
      }

      // 3. Prefill（seqLen > 1）または非 Wave32 汎用経路（Lavapipe 等）。
      //    GQA 比率 8・Wave32 の Prefill では 8 Q ヘッドを 1 WG へ集約し、
      //    selectedGroups と K / V のグローバル読込を 1/8 へ削減する。
      struct SparseGQAPC {
        let seqLen: UInt32
        let totalKVLen: UInt32
        let pastLen: UInt32
        let numQHeads: UInt32
        let numKVHeads: UInt32
        let headDim: UInt32
        let qOffset: UInt32
        let kOffset: UInt32
        let vOffset: UInt32
        let outOffset: UInt32
        let scale: Float
        let kvIsF16: UInt32
        let compressRatio: UInt32
        let groupBudget: UInt32
      }
      let useSparseGQA8 =
        (kvIsF16 || kvIsQ8)
        && seqLen >= 4
        && device.capabilities.subgroupSize == 32
        && headDim == 256
        && numKVHeads > 0
        && numQHeads == numKVHeads * 8
        && q.byteOffset.isMultiple(of: 16)
        && k.byteOffset.isMultiple(of: 16)
        && v.byteOffset.isMultiple(of: 16)
        && output.byteOffset.isMultiple(of: 16)
      let sparsePipeName: String
      if useSparseGQA8 {
        sparsePipeName = kvIsQ8 ? "gqa_attention_sparse_gqa8_q8" : "gqa_attention_sparse_gqa8"
      } else {
        sparsePipeName = "gqa_attention_sparse"
      }
      let sparsePipe = try pipelines.pipeline(
        named: sparsePipeName,
        bindingCount: 5,
        pushConstantSize: MemoryLayout<SparseGQAPC>.size
      )
      let (qVk, kVk, vVk, oVk) = try device.lookupBuffers(
        q.buffer, k.buffer, v.buffer, output.buffer
      )
      try sparsePipe.dispatch5(
        qVk, kVk, vVk, selVk, oVk,
        pushConstants: SparseGQAPC(
          seqLen: UInt32(seqLen),
          totalKVLen: UInt32(totalKVLen),
          pastLen: UInt32(pastLen),
          numQHeads: UInt32(numQHeads),
          numKVHeads: UInt32(numKVHeads),
          headDim: UInt32(headDim),
          qOffset: UInt32(q.byteOffset / 4),
          kOffset: UInt32(k.byteOffset / kvOffsetDivisor),
          vOffset: UInt32(v.byteOffset / kvOffsetDivisor),
          outOffset: UInt32(output.byteOffset / 4),
          scale: scale,
          kvIsF16: kvMode,
          compressRatio: UInt32(compressRatio),
          groupBudget: UInt32(groupBudget)
        ),
        groupCountX: UInt32(useSparseGQA8 ? numKVHeads : numQHeads),
        groupCountY: UInt32(seqLen),
        writeBindingMask: (1 << 4)
      )
    }

    public func gatedDeltaNetRecurrence(
      convOut: TensorView,
      rawA: TensorView,
      rawB: TensorView,
      aLog: TensorView,
      dtBias: TensorView,
      numKHeads: Int,
      numVHeads: Int,
      headKDim: Int,
      headVDim: Int,
      tiledKeyHeads: Bool,
      state: TensorView,
      output: TensorView
    ) throws {
      try requireFloat32(convOut, operation: "gatedDeltaNetRecurrence.convOut")
      try requireFloat32(state, operation: "gatedDeltaNetRecurrence.state")
      try requireFloat32(output, operation: "gatedDeltaNetRecurrence.output")
      let seqLen = convOut.shape.dimensions[0]
      if seqLen == 0 || numVHeads == 0 { return }
      guard headKDim <= 256 else {
        throw VulkanError.invalidDispatch(
          reason: "gatedDeltaNetRecurrence headKDim \(headKDim) exceeds shared memory limit 256."
        )
      }

      let convAlloc = try device.lookupAllocation(for: convOut.buffer)
      let aAlloc = try device.lookupAllocation(for: rawA.buffer)
      let bAlloc = try device.lookupAllocation(for: rawB.buffer)
      let aLogAlloc = try device.lookupAllocation(for: aLog.buffer)
      let dtAlloc = try device.lookupAllocation(for: dtBias.buffer)
      let stateAlloc = try device.lookupAllocation(for: state.buffer)
      let outAlloc = try device.lookupAllocation(for: output.buffer)

      struct DeltaNetPC {
        let seqLen: UInt32
        let numKHeads: UInt32
        let numVHeads: UInt32
        let headKDim: UInt32
        let headVDim: UInt32
        let qScale: Float
        let tiledKeyHeads: UInt32
        let rawAOffset: UInt32
        let rawBOffset: UInt32
        let convOffset: UInt32
        let outOffset: UInt32
      }
      let pipe = try pipelines.pipeline(
        named: "gated_deltanet_step",
        bindingCount: 7,
        pushConstantSize: MemoryLayout<DeltaNetPC>.size
      )
      let pc = DeltaNetPC(
        seqLen: UInt32(seqLen),
        numKHeads: UInt32(numKHeads),
        numVHeads: UInt32(numVHeads),
        headKDim: UInt32(headKDim),
        headVDim: UInt32(headVDim),
        qScale: 1.0 / sqrtf(Float(headKDim)),
        tiledKeyHeads: tiledKeyHeads ? 1 : 0,
        rawAOffset: UInt32(rawA.byteOffset / 4),
        rawBOffset: UInt32(rawB.byteOffset / 4),
        convOffset: UInt32(convOut.byteOffset / 4),
        outOffset: UInt32(output.byteOffset / 4)
      )
      try pipe.dispatch(
        buffers: [
          convAlloc.buffer,
          aAlloc.buffer,
          bAlloc.buffer,
          aLogAlloc.buffer,
          dtAlloc.buffer,
          stateAlloc.buffer,
          outAlloc.buffer,
        ],
        pushConstants: pc,
        groupCountX: UInt32(numVHeads),
        groupCountY: UInt32((headVDim + 31) / 32),
        writeBindingMask: (1 << 5) | (1 << 6)
      )
    }

    public func gatedDeltaNetRecurrenceWithSnapshots(
      convOut: TensorView,
      rawA: TensorView,
      rawB: TensorView,
      aLog: TensorView,
      dtBias: TensorView,
      numKHeads: Int,
      numVHeads: Int,
      headKDim: Int,
      headVDim: Int,
      tiledKeyHeads: Bool,
      state: TensorView,
      snapshotStates: [TensorView],
      output: TensorView
    ) throws {
      try requireFloat32(convOut, operation: "gatedDeltaNetRecurrenceWithSnapshots.convOut")
      try requireFloat32(state, operation: "gatedDeltaNetRecurrenceWithSnapshots.state")
      try requireFloat32(output, operation: "gatedDeltaNetRecurrenceWithSnapshots.output")
      let seqLen = convOut.shape.dimensions[0]
      if seqLen == 0 || numVHeads == 0 { return }
      // MTP 検証バッチ（seqLen = 2..4）では 1 ディスパッチで全ステップをレジスタ常駐実行し、
      // 各トークン直後の再帰状態を snap0..2 へ直接書き出して kv_cache_append コピーを完全排除する。
      guard (2...4).contains(seqLen), snapshotStates.count == seqLen - 1, headKDim <= 256 else {
        let convDim = convOut.shape.dimensions[1]
        let convRowShape = try TensorShape([1, convDim])
        let abRowShape = try TensorShape([1, numVHeads])
        let outRowShape = try TensorShape([numVHeads, headVDim])
        for t in 0..<seqLen {
          let stepConv = try TensorView(
            buffer: convOut.buffer, shape: convRowShape, dtype: .float32,
            byteOffset: convOut.byteOffset + t * convDim * 4)
          let stepA = try TensorView(
            buffer: rawA.buffer, shape: abRowShape, dtype: .float32,
            byteOffset: rawA.byteOffset + t * numVHeads * 4)
          let stepB = try TensorView(
            buffer: rawB.buffer, shape: abRowShape, dtype: .float32,
            byteOffset: rawB.byteOffset + t * numVHeads * 4)
          let stepOut = try TensorView(
            buffer: output.buffer, shape: outRowShape, dtype: .float32,
            byteOffset: output.byteOffset + t * numVHeads * headVDim * 4)
          try gatedDeltaNetRecurrence(
            convOut: stepConv,
            rawA: stepA,
            rawB: stepB,
            aLog: aLog,
            dtBias: dtBias,
            numKHeads: numKHeads,
            numVHeads: numVHeads,
            headKDim: headKDim,
            headVDim: headVDim,
            tiledKeyHeads: tiledKeyHeads,
            state: state,
            output: stepOut
          )
          if t < snapshotStates.count {
            try copyTensorSlice(
              srcK: state,
              srcV: nil,
              dstK: snapshotStates[t].buffer,
              dstV: nil,
              dstElementOffset: 0
            )
          }
        }
        return
      }

      let convAlloc = try device.lookupAllocation(for: convOut.buffer)
      let aAlloc = try device.lookupAllocation(for: rawA.buffer)
      let bAlloc = try device.lookupAllocation(for: rawB.buffer)
      let aLogAlloc = try device.lookupAllocation(for: aLog.buffer)
      let dtAlloc = try device.lookupAllocation(for: dtBias.buffer)
      let stateAlloc = try device.lookupAllocation(for: state.buffer)
      let outAlloc = try device.lookupAllocation(for: output.buffer)
      let snap0Alloc = try device.lookupAllocation(for: snapshotStates[0].buffer)
      let snap1Alloc =
        snapshotStates.count > 1
        ? try device.lookupAllocation(for: snapshotStates[1].buffer) : snap0Alloc
      let snap2Alloc =
        snapshotStates.count > 2
        ? try device.lookupAllocation(for: snapshotStates[2].buffer) : snap0Alloc

      struct DeltaNetPC {
        let seqLen: UInt32
        let numKHeads: UInt32
        let numVHeads: UInt32
        let headKDim: UInt32
        let headVDim: UInt32
        let qScale: Float
        let tiledKeyHeads: UInt32
        let rawAOffset: UInt32
        let rawBOffset: UInt32
        let convOffset: UInt32
        let outOffset: UInt32
      }
      let pipe = try pipelines.pipeline(
        named: "gated_deltanet_step_snap",
        bindingCount: 10,
        pushConstantSize: MemoryLayout<DeltaNetPC>.size
      )
      let pc = DeltaNetPC(
        seqLen: UInt32(seqLen),
        numKHeads: UInt32(numKHeads),
        numVHeads: UInt32(numVHeads),
        headKDim: UInt32(headKDim),
        headVDim: UInt32(headVDim),
        qScale: 1.0 / sqrtf(Float(headKDim)),
        tiledKeyHeads: tiledKeyHeads ? 1 : 0,
        rawAOffset: UInt32(rawA.byteOffset / 4),
        rawBOffset: UInt32(rawB.byteOffset / 4),
        convOffset: UInt32(convOut.byteOffset / 4),
        outOffset: UInt32(output.byteOffset / 4)
      )
      var writeMask: UInt32 = (1 << 5) | (1 << 6) | (1 << 7)
      if snapshotStates.count > 1 { writeMask |= (1 << 8) }
      if snapshotStates.count > 2 { writeMask |= (1 << 9) }
      try pipe.dispatch(
        buffers: [
          convAlloc.buffer,
          aAlloc.buffer,
          bAlloc.buffer,
          aLogAlloc.buffer,
          dtAlloc.buffer,
          stateAlloc.buffer,
          outAlloc.buffer,
          snap0Alloc.buffer,
          snap1Alloc.buffer,
          snap2Alloc.buffer,
        ],
        pushConstants: pc,
        groupCountX: UInt32(numVHeads),
        groupCountY: UInt32((headVDim + 31) / 32),
        writeBindingMask: writeMask
      )
    }

    public func elementwiseScale(input: TensorView, scale: Float, output: TensorView) throws {
      try dispatchUnary(
        input: input,
        output: output,
        op: 2,
        scale: scale,
        name: "elementwiseScale"
      )
    }

    public func elementwiseAddScaled(
      lhs: TensorView,
      rhs: TensorView,
      scale: Float,
      output: TensorView
    ) throws {
      try dispatchBinary(
        lhs: lhs,
        rhs: rhs,
        output: output,
        op: 3,
        alpha: scale,
        name: "elementwiseAddScaled"
      )
    }

    public func causalConv1DSiLU(
      input: TensorView,
      weight: TensorView,
      history: TensorView,
      kernelSize: Int,
      updateHistory: Bool,
      output: TensorView
    ) throws {
      try requireFloat32(input, operation: "causalConv1DSiLU.input")
      try requireFloat32(weight, operation: "causalConv1DSiLU.weight")
      try requireFloat32(history, operation: "causalConv1DSiLU.history")
      try requireFloat32(output, operation: "causalConv1DSiLU.output")
      let seqLen = input.shape.dimensions[0]
      let convDim = input.shape.dimensions[1]
      let histLen = max(0, kernelSize - 1)
      if seqLen == 0 || convDim == 0 { return }
      guard histLen <= 16 else {
        throw VulkanError.invalidDispatch(
          reason: "causalConv1DSiLU histLen \(histLen) exceeds register limit 16."
        )
      }

      let xAlloc = try device.lookupAllocation(for: input.buffer)
      let wAlloc = try device.lookupAllocation(for: weight.buffer)
      let hAlloc = try device.lookupAllocation(for: history.buffer)
      let yAlloc = try device.lookupAllocation(for: output.buffer)

      struct Conv1DPC {
        let seqLen: UInt32
        let convDim: UInt32
        let kernelSize: UInt32
        let histLen: UInt32
        let updateHistory: UInt32
        let xOffset: UInt32
        let yOffset: UInt32
      }
      let pipe = try pipelines.pipeline(
        named: "causal_conv1d_silu",
        bindingCount: 4,
        pushConstantSize: MemoryLayout<Conv1DPC>.size
      )
      let pc = Conv1DPC(
        seqLen: UInt32(seqLen),
        convDim: UInt32(convDim),
        kernelSize: UInt32(kernelSize),
        histLen: UInt32(histLen),
        updateHistory: updateHistory ? 1 : 0,
        xOffset: UInt32(input.byteOffset / 4),
        yOffset: UInt32(output.byteOffset / 4)
      )
      try pipe.dispatch(
        buffers: [xAlloc.buffer, wAlloc.buffer, hAlloc.buffer, yAlloc.buffer],
        pushConstants: pc,
        groupCountX: UInt32((convDim + 255) / 256),
        writeBindingMask: updateHistory ? ((1 << 2) | (1 << 3)) : (1 << 3)
      )
    }

    public func splitQGate(
      qGate: TensorView,
      headDim: Int,
      qOut: TensorView,
      gateOut: TensorView
    ) throws {
      try requireFloat32(qGate, operation: "splitQGate.qGate")
      try requireFloat32(qOut, operation: "splitQGate.qOut")
      try requireFloat32(gateOut, operation: "splitQGate.gateOut")
      let totalElements = qOut.shape.elementCount
      if totalElements == 0 { return }

      let srcAlloc = try device.lookupAllocation(for: qGate.buffer)
      let qAlloc = try device.lookupAllocation(for: qOut.buffer)
      let gAlloc = try device.lookupAllocation(for: gateOut.buffer)

      struct SplitPC {
        let totalElements: UInt32
        let headDim: UInt32
      }
      let pipe = try pipelines.pipeline(
        named: "split_q_gate",
        bindingCount: 3,
        pushConstantSize: MemoryLayout<SplitPC>.size
      )
      let pc = SplitPC(totalElements: UInt32(totalElements), headDim: UInt32(headDim))
      try pipe.dispatch(
        buffers: [srcAlloc.buffer, qAlloc.buffer, gAlloc.buffer],
        pushConstants: pc,
        groupCountX: UInt32((totalElements + 255) / 256),
        writeBindingMask: (1 << 1) | (1 << 2)
      )
    }

    public func copyTensorSlice(
      srcK: TensorView,
      srcV: TensorView?,
      dstK: DeviceBuffer,
      dstV: DeviceBuffer?,
      dstElementOffset: Int,
      dstDType: DType
    ) throws {
      let mode: UInt32
      let dispatchCount: Int
      let pcDstOffset: UInt32
      let pcSrcKOffset: UInt32
      let pcSrcVOffset: UInt32
      let elemCount = srcK.shape.elementCount
      if elemCount == 0 { return }

      switch (srcK.dtype, dstDType) {
      case (.float32, .float32):
        mode = 0
        dispatchCount = elemCount
        pcDstOffset = UInt32(dstElementOffset)
        pcSrcKOffset = UInt32(srcK.byteOffset / 4)
        pcSrcVOffset = UInt32((srcV?.byteOffset ?? 0) / 4)
      case (.float32, .float16):
        guard elemCount % 2 == 0, dstElementOffset % 2 == 0 else {
          throw VulkanError.invalidDispatch(
            reason:
              "copyTensorSlice FP32->FP16 requires even element count and offset (count=\(elemCount), dstOffset=\(dstElementOffset))."
          )
        }
        mode = 1
        dispatchCount = elemCount / 2
        pcDstOffset = UInt32(dstElementOffset / 2)
        pcSrcKOffset = UInt32(srcK.byteOffset / 4)
        pcSrcVOffset = UInt32((srcV?.byteOffset ?? 0) / 4)
      case (.float16, .float16):
        guard elemCount % 2 == 0, dstElementOffset % 2 == 0, srcK.byteOffset % 4 == 0 else {
          throw VulkanError.invalidDispatch(
            reason:
              "copyTensorSlice FP16->FP16 requires even element count/offset and 4-byte aligned srcOffset."
          )
        }
        mode = 2
        dispatchCount = elemCount / 2
        pcDstOffset = UInt32(dstElementOffset / 2)
        pcSrcKOffset = UInt32(srcK.byteOffset / 4)
        pcSrcVOffset = UInt32((srcV?.byteOffset ?? 0) / 4)
      case (.float32, .int8):
        let headDim = srcK.shape.dimensions[srcK.shape.rank - 1]
        guard headDim > 0, headDim.isMultiple(of: 32), dstElementOffset.isMultiple(of: headDim),
          srcK.byteOffset.isMultiple(of: 4), (srcV?.byteOffset ?? 0).isMultiple(of: 4)
        else {
          throw VulkanError.invalidDispatch(
            reason:
              "copyTensorSlice FP32->Q8_0 requires headDim % 32 == 0, dstElementOffset % headDim == 0, and 4B-aligned offsets."
          )
        }
        let numHeadRows = elemCount / headDim
        let numBlocks = headDim >> 5
        let scaleWords = (numBlocks + 1) >> 1
        let kSrcAlloc = try device.lookupAllocation(for: srcK.buffer)
        let kDstAlloc = try device.lookupAllocation(for: dstK)
        let copyBoth = (srcV != nil && dstV != nil)
        let vSrcBuf: VkBuffer
        let vDstBuf: VkBuffer
        if let srcV, let dstV {
          guard srcV.dtype == .float32 else {
            throw BackendError.unsupportedDType(
              operation: "copyTensorSlice.srcV", dtype: srcV.dtype)
          }
          vSrcBuf = try device.lookupAllocation(for: srcV.buffer).buffer
          vDstBuf = try device.lookupAllocation(for: dstV).buffer
        } else {
          vSrcBuf = kSrcAlloc.buffer
          vDstBuf = kDstAlloc.buffer
        }
        struct CopyQ8PC {
          let numHeadRows: UInt32
          let headDim: UInt32
          let dstHeadRowBase: UInt32
          let copyBoth: UInt32
          let srcKOffset: UInt32
          let srcVOffset: UInt32
        }
        let pipe = try pipelines.pipeline(
          named: "kv_cache_append_q8",
          bindingCount: 4,
          pushConstantSize: MemoryLayout<CopyQ8PC>.size
        )
        try pipe.dispatch4(
          kSrcAlloc.buffer,
          vSrcBuf,
          kDstAlloc.buffer,
          vDstBuf,
          pushConstants: CopyQ8PC(
            numHeadRows: UInt32(numHeadRows),
            headDim: UInt32(headDim),
            dstHeadRowBase: UInt32(dstElementOffset / headDim),
            copyBoth: copyBoth ? 1 : 0,
            srcKOffset: UInt32(srcK.byteOffset / 4),
            srcVOffset: UInt32((srcV?.byteOffset ?? 0) / 4)
          ),
          groupCountX: UInt32(scaleWords),
          groupCountY: UInt32(numHeadRows),
          groupCountZ: UInt32(copyBoth ? 2 : 1),
          writeBindingMask: copyBoth ? ((1 << 2) | (1 << 3)) : (1 << 2)
        )
        return
      case (.int8, .int8):
        let headDim = srcK.shape.dimensions[srcK.shape.rank - 1]
        guard headDim > 0, headDim.isMultiple(of: 32), dstElementOffset.isMultiple(of: headDim),
          srcK.byteOffset.isMultiple(of: 4), (srcV?.byteOffset ?? 0).isMultiple(of: 4)
        else {
          throw VulkanError.invalidDispatch(
            reason:
              "copyTensorSlice Q8_0->Q8_0 requires headDim % 32 == 0, dstElementOffset % headDim == 0, and 4B-aligned offsets."
          )
        }
        let numHeadRows = elemCount / headDim
        let rowU32 = Q8KVBlockLayout.headRowU32Count(headDim: headDim)
        mode = 0
        dispatchCount = numHeadRows * rowU32
        pcDstOffset = UInt32((dstElementOffset / headDim) * rowU32)
        pcSrcKOffset = UInt32(srcK.byteOffset / 4)
        pcSrcVOffset = UInt32((srcV?.byteOffset ?? 0) / 4)
      default:
        throw BackendError.unsupportedDType(operation: "copyTensorSlice", dtype: dstDType)
      }

      let kSrcAlloc = try device.lookupAllocation(for: srcK.buffer)
      let kDstAlloc = try device.lookupAllocation(for: dstK)
      let copyBoth: Bool = (srcV != nil && dstV != nil)
      let vSrcBuf: VkBuffer
      let vDstBuf: VkBuffer
      if let srcV, let dstV {
        guard srcV.dtype == srcK.dtype else {
          throw BackendError.unsupportedDType(operation: "copyTensorSlice.srcV", dtype: srcV.dtype)
        }
        vSrcBuf = try device.lookupAllocation(for: srcV.buffer).buffer
        vDstBuf = try device.lookupAllocation(for: dstV).buffer
      } else {
        vSrcBuf = kSrcAlloc.buffer
        vDstBuf = kDstAlloc.buffer
      }

      struct CopyPC {
        let count: UInt32
        let dstOffset: UInt32
        let copyBoth: UInt32
        let srcKOffset: UInt32
        let srcVOffset: UInt32
        let mode: UInt32
      }
      let useVec4Copy =
        (mode == 0 || mode == 2)
        && (dispatchCount & 3) == 0
        && (pcDstOffset & 3) == 0
        && (pcSrcKOffset & 3) == 0
        && (!copyBoth || (pcSrcVOffset & 3) == 0)
      let finalCount = useVec4Copy ? (dispatchCount >> 2) : dispatchCount
      let pipe = try pipelines.pipeline(
        named: useVec4Copy ? "kv_cache_append_vec4" : "kv_cache_append",
        bindingCount: 4,
        pushConstantSize: MemoryLayout<CopyPC>.size
      )
      let pc = CopyPC(
        count: UInt32(finalCount),
        dstOffset: useVec4Copy ? (pcDstOffset >> 2) : pcDstOffset,
        copyBoth: copyBoth ? 1 : 0,
        srcKOffset: useVec4Copy ? (pcSrcKOffset >> 2) : pcSrcKOffset,
        srcVOffset: useVec4Copy ? (pcSrcVOffset >> 2) : pcSrcVOffset,
        mode: mode
      )
      try pipe.dispatch(
        buffers: [kSrcAlloc.buffer, vSrcBuf, kDstAlloc.buffer, vDstBuf],
        pushConstants: pc,
        groupCountX: UInt32((finalCount + 255) / 256),
        writeBindingMask: copyBoth ? ((1 << 2) | (1 << 3)) : (1 << 2)
      )
    }

    public func gatherRows(
      src: TensorView,
      rowIndices: [UInt32],
      dst: TensorView
    ) throws {
      try requireFloat32(src, operation: "gatherRows.src")
      try requireFloat32(dst, operation: "gatherRows.dst")
      let numRows = rowIndices.count
      let rowWidth = src.shape.dimensions[src.shape.rank - 1]
      if numRows == 0 || rowWidth == 0 { return }

      let idxBuf = try allocate(bytes: numRows * 4, usage: .storage)
      defer { release(idxBuf) }
      try rowIndices.withUnsafeBytes { try upload($0, to: idxBuf, offset: 0) }

      let srcAlloc = try device.lookupAllocation(for: src.buffer)
      let idxAlloc = try device.lookupAllocation(for: idxBuf)
      let dstAlloc = try device.lookupAllocation(for: dst.buffer)

      struct GatherScatterPC {
        let numRows: UInt32
        let rowWidth: UInt32
        let op: UInt32
      }
      let pipe = try pipelines.pipeline(
        named: "gather_scatter_rows",
        bindingCount: 4,
        pushConstantSize: MemoryLayout<GatherScatterPC>.size
      )
      let pc = GatherScatterPC(numRows: UInt32(numRows), rowWidth: UInt32(rowWidth), op: 0)
      try pipe.dispatch(
        buffers: [srcAlloc.buffer, idxAlloc.buffer, srcAlloc.buffer, dstAlloc.buffer],
        pushConstants: pc,
        groupCountX: UInt32((rowWidth + 255) / 256),
        groupCountY: UInt32(numRows),
        writeBindingMask: (1 << 3)
      )
    }

    public func scatterAddWeightedRows(
      src: TensorView,
      rowIndices: [UInt32],
      weights: [Float],
      dst: TensorView
    ) throws {
      try requireFloat32(src, operation: "scatterAddWeightedRows.src")
      try requireFloat32(dst, operation: "scatterAddWeightedRows.dst")
      let numRows = rowIndices.count
      let rowWidth = src.shape.dimensions[src.shape.rank - 1]
      if numRows == 0 || rowWidth == 0 { return }

      let idxBuf = try allocate(bytes: numRows * 4, usage: .storage)
      defer { release(idxBuf) }
      try rowIndices.withUnsafeBytes { try upload($0, to: idxBuf, offset: 0) }

      let weightBuf = try allocate(bytes: numRows * 4, usage: .storage)
      defer { release(weightBuf) }
      try weights.withUnsafeBytes { try upload($0, to: weightBuf, offset: 0) }

      let srcAlloc = try device.lookupAllocation(for: src.buffer)
      let idxAlloc = try device.lookupAllocation(for: idxBuf)
      let wAlloc = try device.lookupAllocation(for: weightBuf)
      let dstAlloc = try device.lookupAllocation(for: dst.buffer)

      struct GatherScatterPC {
        let numRows: UInt32
        let rowWidth: UInt32
        let op: UInt32
      }
      let pipe = try pipelines.pipeline(
        named: "gather_scatter_rows",
        bindingCount: 4,
        pushConstantSize: MemoryLayout<GatherScatterPC>.size
      )
      let pc = GatherScatterPC(numRows: UInt32(numRows), rowWidth: UInt32(rowWidth), op: 1)
      try pipe.dispatch(
        buffers: [srcAlloc.buffer, idxAlloc.buffer, wAlloc.buffer, dstAlloc.buffer],
        pushConstants: pc,
        groupCountX: UInt32((rowWidth + 255) / 256),
        groupCountY: UInt32(numRows),
        writeBindingMask: (1 << 3)
      )
    }

    public func scaleRows(
      src: TensorView,
      rowWeights: [Float],
      dst: TensorView
    ) throws {
      try requireFloat32(src, operation: "scaleRows.src")
      try requireFloat32(dst, operation: "scaleRows.dst")
      let numRows = rowWeights.count
      let rowWidth = src.shape.dimensions[src.shape.rank - 1]
      if numRows == 0 || rowWidth == 0 { return }

      let weightBuf = try allocate(bytes: numRows * 4, usage: .storage)
      defer { release(weightBuf) }
      try rowWeights.withUnsafeBytes { try upload($0, to: weightBuf, offset: 0) }

      let srcAlloc = try device.lookupAllocation(for: src.buffer)
      let wAlloc = try device.lookupAllocation(for: weightBuf)
      let dstAlloc = try device.lookupAllocation(for: dst.buffer)

      struct GatherScatterPC {
        let numRows: UInt32
        let rowWidth: UInt32
        let op: UInt32
      }
      let pipe = try pipelines.pipeline(
        named: "gather_scatter_rows",
        bindingCount: 4,
        pushConstantSize: MemoryLayout<GatherScatterPC>.size
      )
      let pc = GatherScatterPC(numRows: UInt32(numRows), rowWidth: UInt32(rowWidth), op: 2)
      try pipe.dispatch(
        buffers: [srcAlloc.buffer, srcAlloc.buffer, wAlloc.buffer, dstAlloc.buffer],
        pushConstants: pc,
        groupCountX: UInt32((rowWidth + 255) / 256),
        groupCountY: UInt32(numRows),
        writeBindingMask: (1 << 3)
      )
    }

    public func scaleRows(
      src: TensorView,
      rowWeights: TensorView,
      dst: TensorView
    ) throws {
      try requireMatchingFloat32(src, dst, operation: "scaleRows.tensor")
      try requireFloat32(rowWeights, operation: "scaleRows.weights")
      let numRows = src.shape.dimensions[0]
      let rowWidth = src.shape.dimensions[src.shape.rank - 1]
      if numRows == 0 || rowWidth == 0 { return }

      let srcAlloc = try device.lookupAllocation(for: src.buffer)
      let wAlloc = try device.lookupAllocation(for: rowWeights.buffer)
      let dstAlloc = try device.lookupAllocation(for: dst.buffer)

      struct GatherScatterPC {
        let numRows: UInt32
        let rowWidth: UInt32
        let op: UInt32
      }
      let pipe = try pipelines.pipeline(
        named: "gather_scatter_rows",
        bindingCount: 4,
        pushConstantSize: MemoryLayout<GatherScatterPC>.size
      )
      let pc = GatherScatterPC(numRows: UInt32(numRows), rowWidth: UInt32(rowWidth), op: 2)
      try pipe.dispatch(
        buffers: [srcAlloc.buffer, srcAlloc.buffer, wAlloc.buffer, dstAlloc.buffer],
        pushConstants: pc,
        groupCountX: UInt32((rowWidth + 255) / 256),
        groupCountY: UInt32(numRows),
        writeBindingMask: (1 << 3)
      )
    }

    public func sigmoidScaleRows(
      src: TensorView,
      rowLogits: TensorView,
      dst: TensorView
    ) throws {
      try requireMatchingFloat32(src, dst, operation: "sigmoidScaleRows.tensor")
      try requireFloat32(rowLogits, operation: "sigmoidScaleRows.logits")
      let numRows = src.shape.dimensions[0]
      let rowWidth = src.shape.dimensions[src.shape.rank - 1]
      if numRows == 0 || rowWidth == 0 { return }

      let srcAlloc = try device.lookupAllocation(for: src.buffer)
      let wAlloc = try device.lookupAllocation(for: rowLogits.buffer)
      let dstAlloc = try device.lookupAllocation(for: dst.buffer)

      struct GatherScatterPC {
        let numRows: UInt32
        let rowWidth: UInt32
        let op: UInt32
      }
      let pipe = try pipelines.pipeline(
        named: "gather_scatter_rows",
        bindingCount: 4,
        pushConstantSize: MemoryLayout<GatherScatterPC>.size
      )
      let pc = GatherScatterPC(numRows: UInt32(numRows), rowWidth: UInt32(rowWidth), op: 3)
      try pipe.dispatch(
        buffers: [srcAlloc.buffer, srcAlloc.buffer, wAlloc.buffer, dstAlloc.buffer],
        pushConstants: pc,
        groupCountX: UInt32((rowWidth + 255) / 256),
        groupCountY: UInt32(numRows),
        writeBindingMask: (1 << 3)
      )
    }

    public func rmsNormSiLUMul(
      input: TensorView,
      weight: TensorView,
      gate: TensorView,
      eps: Float,
      weightOffset: Float,
      output: TensorView
    ) throws {
      try requireMatchingFloat32(input, output, operation: "rmsNormSiLUMul")
      try requireMatchingFloat32(input, gate, operation: "rmsNormSiLUMul.gate")
      guard !input.shape.dimensions.isEmpty else { return }
      let rowWidth = input.shape.dimensions[input.shape.rank - 1]
      let numRows = input.shape.elementCount / max(rowWidth, 1)
      if numRows == 0 || rowWidth == 0 { return }

      let wDtypeMode: UInt32
      switch weight.dtype {
      case .float32: wDtypeMode = 0
      case .bfloat16: wDtypeMode = 1
      case .float16: wDtypeMode = 2
      default:
        throw BackendError.unsupportedDType(operation: "rmsNormSiLUMul.weight", dtype: weight.dtype)
      }

      let xAlloc = try device.lookupAllocation(for: input.buffer)
      let wAlloc = try device.lookupAllocation(for: weight.buffer)
      let zAlloc = try device.lookupAllocation(for: gate.buffer)
      let yAlloc = try device.lookupAllocation(for: output.buffer)

      struct GDNNormSiLUPC {
        let numRows: UInt32
        let rowWidth: UInt32
        let xOffset: UInt32
        let wByteOffset: UInt32
        let zOffset: UInt32
        let yOffset: UInt32
        let wDtypeMode: UInt32
        let eps: Float
        let weightOffset: Float
      }
      let pipe = try pipelines.pipeline(
        named: "gdn_rmsnorm_silu_mul",
        bindingCount: 4,
        pushConstantSize: MemoryLayout<GDNNormSiLUPC>.size
      )
      let pc = GDNNormSiLUPC(
        numRows: UInt32(numRows),
        rowWidth: UInt32(rowWidth),
        xOffset: UInt32(input.byteOffset / 4),
        wByteOffset: UInt32(weight.byteOffset),
        zOffset: UInt32(gate.byteOffset / 4),
        yOffset: UInt32(output.byteOffset / 4),
        wDtypeMode: wDtypeMode,
        eps: eps,
        weightOffset: weightOffset
      )
      try pipe.dispatch(
        buffers: [xAlloc.buffer, wAlloc.buffer, zAlloc.buffer, yAlloc.buffer],
        pushConstants: pc,
        groupCountX: UInt32(numRows),
        writeBindingMask: (1 << 3)
      )
    }

    public func moeRouterTopK(
      logits: TensorView,
      topK: Int,
      normalizeWeights: Bool
    ) throws -> (indices: [Int], weights: [Float]) {
      try requireFloat32(logits, operation: "moeRouterTopK")
      let numExperts = logits.shape.dimensions[logits.shape.rank - 1]
      let seqLen = logits.shape.elementCount / max(numExperts, 1)
      let k = min(topK, min(numExperts, 16))
      guard seqLen > 0, k > 0 else { return ([], []) }

      let packedCount = seqLen * 2 * k
      let outBuf = try allocate(bytes: packedCount * MemoryLayout<UInt32>.stride, usage: .storage)
      defer { release(outBuf) }

      try moeRouterTopKDevice(
        logits: logits, topK: k, normalizeWeights: normalizeWeights, outPacked: outBuf)

      var packed = [UInt32](repeating: 0, count: packedCount)
      try packed.withUnsafeMutableBytes { dst in
        try download(from: outBuf, offset: 0, into: dst)
      }

      var indices = [Int](repeating: 0, count: seqLen * k)
      var weights = [Float](repeating: 0, count: seqLen * k)
      for row in 0..<seqLen {
        let srcBase = row * 2 * k
        let dstBase = row * k
        for j in 0..<k {
          indices[dstBase + j] = Int(packed[srcBase + j])
          weights[dstBase + j] = Float(bitPattern: packed[srcBase + k + j])
        }
      }
      return (indices, weights)
    }

    public func moeRouterTopKAndHidden(
      logits: TensorView,
      hiddenStates: TensorView,
      topK: Int,
      normalizeWeights: Bool
    ) throws -> (indices: [Int], weights: [Float], hidden: [Float]) {
      try requireFloat32(logits, operation: "moeRouterTopKAndHidden.logits")
      try requireFloat32(hiddenStates, operation: "moeRouterTopKAndHidden.hidden")
      let numExperts = logits.shape.dimensions[logits.shape.rank - 1]
      let seqLen = logits.shape.elementCount / max(numExperts, 1)
      let k = min(topK, min(numExperts, 16))
      guard seqLen > 0, k > 0 else { return ([], [], []) }

      let packedCount = seqLen * 2 * k
      let outBuf = try allocate(bytes: packedCount * MemoryLayout<UInt32>.stride, usage: .storage)
      defer { release(outBuf) }

      try moeRouterTopKDevice(
        logits: logits, topK: k, normalizeWeights: normalizeWeights, outPacked: outBuf)

      var packed = [UInt32](repeating: 0, count: packedCount)
      var hidden = [Float](repeating: 0, count: hiddenStates.shape.elementCount)
      try packed.withUnsafeMutableBytes { packedDst in
        try hidden.withUnsafeMutableBytes { hiddenDst in
          try device.downloadPair(
            firstBuffer: outBuf,
            firstOffset: 0,
            firstDest: packedDst,
            secondBuffer: hiddenStates.buffer,
            secondOffset: hiddenStates.byteOffset,
            secondDest: hiddenDst
          )
        }
      }

      var indices = [Int](repeating: 0, count: seqLen * k)
      var weights = [Float](repeating: 0, count: seqLen * k)
      for row in 0..<seqLen {
        let srcBase = row * 2 * k
        let dstBase = row * k
        for j in 0..<k {
          indices[dstBase + j] = Int(packed[srcBase + j])
          weights[dstBase + j] = Float(bitPattern: packed[srcBase + k + j])
        }
      }
      return (indices, weights, hidden)
    }

    public func concatMTPEmbedHidden(
      normEmbed: TensorView,
      normHidden: TensorView,
      hcCount: Int,
      embedFirst: Bool,
      output: TensorView
    ) throws {
      try requireFloat32(normEmbed, operation: "concatMTPEmbedHidden.embed")
      try requireFloat32(normHidden, operation: "concatMTPEmbedHidden.hidden")
      try requireFloat32(output, operation: "concatMTPEmbedHidden.output")
      let seqLen = normEmbed.shape.dimensions[0]
      let hiddenSize = normEmbed.shape.dimensions[1]
      if seqLen == 0 || hiddenSize == 0 || hcCount == 0 { return }

      let eAlloc = try device.lookupAllocation(for: normEmbed.buffer)
      let hAlloc = try device.lookupAllocation(for: normHidden.buffer)
      let oAlloc = try device.lookupAllocation(for: output.buffer)

      struct ConcatEHPC {
        let seqLen: UInt32
        let hcCount: UInt32
        let hiddenSize: UInt32
        let embedFirst: UInt32
      }
      let pipe = try pipelines.pipeline(
        named: "mtp_concat_eh",
        bindingCount: 3,
        pushConstantSize: MemoryLayout<ConcatEHPC>.size
      )
      let pc = ConcatEHPC(
        seqLen: UInt32(seqLen),
        hcCount: UInt32(hcCount),
        hiddenSize: UInt32(hiddenSize),
        embedFirst: embedFirst ? 1 : 0
      )
      try pipe.dispatch(
        buffers: [eAlloc.buffer, hAlloc.buffer, oAlloc.buffer],
        pushConstants: pc,
        groupCountX: UInt32((hiddenSize + 255) / 256),
        groupCountY: UInt32(seqLen * hcCount),
        writeBindingMask: (1 << 2)
      )
    }

    public func hyperConnectionExpandStreams(
      embeddings: TensorView,
      hcCount: Int,
      output: TensorView
    ) throws {
      try requireFloat32(embeddings, operation: "hyperConnectionExpandStreams.embeddings")
      try requireFloat32(output, operation: "hyperConnectionExpandStreams.output")
      guard embeddings.shape.rank == 2, hcCount > 0 else {
        throw BackendError.shapeMismatch(
          operation: "hyperConnectionExpandStreams",
          expected: "[seqLen, hiddenSize] with hcCount > 0",
          actual: "\(embeddings.shape), hcCount=\(hcCount)"
        )
      }
      let seqLen = embeddings.shape.dimensions[0]
      let hiddenSize = embeddings.shape.dimensions[1]
      let total = seqLen * hcCount * hiddenSize
      guard output.shape.dimensions == [seqLen, hcCount * hiddenSize] else {
        throw BackendError.shapeMismatch(
          operation: "hyperConnectionExpandStreams.output",
          expected: "[\(seqLen), \(hcCount * hiddenSize)]",
          actual: "\(output.shape)"
        )
      }
      if total == 0 { return }

      let xAlloc = try device.lookupAllocation(for: embeddings.buffer)
      let yAlloc = try device.lookupAllocation(for: output.buffer)
      struct ExpandPC {
        let seqLen: UInt32
        let hcCount: UInt32
        let hiddenSize: UInt32
        let xOffset: UInt32
        let yOffset: UInt32
      }
      let pipe = try pipelines.pipeline(
        named: "hc_expand_streams",
        bindingCount: 2,
        pushConstantSize: MemoryLayout<ExpandPC>.size
      )
      let pc = ExpandPC(
        seqLen: UInt32(seqLen),
        hcCount: UInt32(hcCount),
        hiddenSize: UInt32(hiddenSize),
        xOffset: UInt32(embeddings.byteOffset / 4),
        yOffset: UInt32(output.byteOffset / 4)
      )
      try pipe.dispatch(
        buffers: [xAlloc.buffer, yAlloc.buffer],
        pushConstants: pc,
        groupCountX: UInt32((total + 255) / 256),
        writeBindingMask: (1 << 1)
      )
    }

    public func pleGatedValue(
      keyNormed: TensorView,
      queryNormed: TensorView,
      value: TensorView,
      hcCount: Int,
      output: TensorView
    ) throws {
      try requireFloat32(keyNormed, operation: "pleGatedValue.keyNormed")
      try requireFloat32(queryNormed, operation: "pleGatedValue.queryNormed")
      try requireFloat32(value, operation: "pleGatedValue.value")
      try requireFloat32(output, operation: "pleGatedValue.output")
      guard value.shape.rank == 2, hcCount > 0 else {
        throw BackendError.shapeMismatch(
          operation: "pleGatedValue",
          expected: "[seqLen, hiddenSize]",
          actual: "\(value.shape)"
        )
      }
      let seqLen = value.shape.dimensions[0]
      let hiddenSize = value.shape.dimensions[1]
      let hcWidth = hcCount * hiddenSize
      guard keyNormed.shape.dimensions == [seqLen, hcWidth],
        queryNormed.shape.dimensions == [seqLen, hcWidth],
        output.shape.dimensions == [seqLen, hcWidth]
      else {
        throw BackendError.shapeMismatch(
          operation: "pleGatedValue",
          expected: "[\(seqLen), \(hcWidth)]",
          actual: "k=\(keyNormed.shape), q=\(queryNormed.shape), out=\(output.shape)"
        )
      }
      if seqLen == 0 || hiddenSize == 0 { return }

      let kAlloc = try device.lookupAllocation(for: keyNormed.buffer)
      let qAlloc = try device.lookupAllocation(for: queryNormed.buffer)
      let vAlloc = try device.lookupAllocation(for: value.buffer)
      let oAlloc = try device.lookupAllocation(for: output.buffer)
      struct PLEGatedPC {
        let seqLen: UInt32
        let hcCount: UInt32
        let hiddenSize: UInt32
        let kOffset: UInt32
        let qOffset: UInt32
        let vOffset: UInt32
        let outOffset: UInt32
        let invSqrtH: Float
      }
      let pipe = try pipelines.pipeline(
        named: "ple_gated_value",
        bindingCount: 4,
        pushConstantSize: MemoryLayout<PLEGatedPC>.size
      )
      let pc = PLEGatedPC(
        seqLen: UInt32(seqLen),
        hcCount: UInt32(hcCount),
        hiddenSize: UInt32(hiddenSize),
        kOffset: UInt32(keyNormed.byteOffset / 4),
        qOffset: UInt32(queryNormed.byteOffset / 4),
        vOffset: UInt32(value.byteOffset / 4),
        outOffset: UInt32(output.byteOffset / 4),
        invSqrtH: 1.0 / sqrtf(Float(hiddenSize))
      )
      try pipe.dispatch(
        buffers: [kAlloc.buffer, qAlloc.buffer, vAlloc.buffer, oAlloc.buffer],
        pushConstants: pc,
        groupCountX: UInt32(hcCount),
        groupCountY: UInt32(seqLen),
        writeBindingMask: (1 << 3)
      )
    }

    public func pleDilatedConv1DSiLUAdd(
      input: TensorView,
      weight: TensorView,
      history: TensorView,
      residual: TensorView,
      kernelSize: Int,
      dilation: Int,
      updateHistory: Bool,
      output: TensorView
    ) throws {
      try requireFloat32(input, operation: "pleDilatedConv1DSiLUAdd.input")
      try requireFloat32(weight, operation: "pleDilatedConv1DSiLUAdd.weight")
      try requireFloat32(history, operation: "pleDilatedConv1DSiLUAdd.history")
      try requireFloat32(residual, operation: "pleDilatedConv1DSiLUAdd.residual")
      try requireFloat32(output, operation: "pleDilatedConv1DSiLUAdd.output")
      guard input.shape.rank == 2, history.shape.rank == 2 else {
        throw BackendError.shapeMismatch(
          operation: "pleDilatedConv1DSiLUAdd",
          expected: "rank-2 tensors",
          actual: "input=\(input.shape), history=\(history.shape)"
        )
      }
      let seqLen = input.shape.dimensions[0]
      let hcWidth = input.shape.dimensions[1]
      let histLen = history.shape.dimensions[1]
      guard histLen <= 32,
        weight.shape.dimensions == [hcWidth, kernelSize],
        history.shape.dimensions == [hcWidth, histLen],
        residual.shape.dimensions == [seqLen, hcWidth],
        output.shape.dimensions == [seqLen, hcWidth],
        input.byteOffset.isMultiple(of: 4), weight.byteOffset == 0,
        history.byteOffset == 0, residual.byteOffset.isMultiple(of: 4),
        output.byteOffset.isMultiple(of: 4)
      else {
        throw VulkanError.invalidDispatch(
          reason: "pleDilatedConv1DSiLUAdd の形状またはオフセットが不正です"
        )
      }
      if seqLen == 0 || hcWidth == 0 { return }

      let xAlloc = try device.lookupAllocation(for: input.buffer)
      let wAlloc = try device.lookupAllocation(for: weight.buffer)
      let hAlloc = try device.lookupAllocation(for: history.buffer)
      let rAlloc = try device.lookupAllocation(for: residual.buffer)
      let yAlloc = try device.lookupAllocation(for: output.buffer)
      struct PLEConvPC {
        let seqLen: UInt32
        let hcWidth: UInt32
        let kernelSize: UInt32
        let dilation: UInt32
        let histLen: UInt32
        let updateHistory: UInt32
        let xOffset: UInt32
        let rOffset: UInt32
        let yOffset: UInt32
      }
      let pipe = try pipelines.pipeline(
        named: "ple_dilated_conv_silu_add",
        bindingCount: 5,
        pushConstantSize: MemoryLayout<PLEConvPC>.size
      )
      let pc = PLEConvPC(
        seqLen: UInt32(seqLen),
        hcWidth: UInt32(hcWidth),
        kernelSize: UInt32(kernelSize),
        dilation: UInt32(dilation),
        histLen: UInt32(histLen),
        updateHistory: updateHistory ? 1 : 0,
        xOffset: UInt32(input.byteOffset / 4),
        rOffset: UInt32(residual.byteOffset / 4),
        yOffset: UInt32(output.byteOffset / 4)
      )
      // binding 2 (history) と binding 4 (output) の両方へ書き込むため writeBindingMask を両方立てる。
      try pipe.dispatch(
        buffers: [xAlloc.buffer, wAlloc.buffer, hAlloc.buffer, rAlloc.buffer, yAlloc.buffer],
        pushConstants: pc,
        groupCountX: UInt32((hcWidth + 255) / 256),
        writeBindingMask: (1 << 2) | (1 << 4)
      )
    }

    public func argmaxRows(logits: TensorView) throws -> [Int] {
      try requireFloat32(logits, operation: "argmaxRows.logits")
      guard logits.shape.rank == 2, logits.byteOffset.isMultiple(of: 4) else {
        throw VulkanError.invalidDispatch(reason: "argmaxRows の形状またはオフセットが不正です")
      }
      let rows = logits.shape.dimensions[0]
      let cols = logits.shape.dimensions[1]
      if rows == 0 || cols == 0 { return [] }

      let outBuf = try device.allocateBuffer(bytes: rows * 4, usage: .storage)
      defer { device.releaseBuffer(outBuf) }

      if cols >= 4096 {
        // 大規模語彙（248,320 等）は 128 Workgroup × 256 スレッドで並列走査する 2 段リダクションで
        // 単一 Workgroup 走査（~300 us）を ~10 us へ短縮する。
        let numBlocks = min(128, (cols + 255) / 256)
        let partialBytes = rows * numBlocks * 4
        let partialValBuf = try device.allocateBuffer(bytes: partialBytes, usage: .storage)
        defer { device.releaseBuffer(partialValBuf) }
        let partialIdxBuf = try device.allocateBuffer(bytes: partialBytes, usage: .storage)
        defer { device.releaseBuffer(partialIdxBuf) }

        let (lBuf, pvBuf, piBuf, oBuf) = try device.lookupBuffers(
          logits.buffer, partialValBuf, partialIdxBuf, outBuf
        )
        struct ArgmaxStage1PC {
          let rows: UInt32
          let cols: UInt32
          let logitsOffset: UInt32
          let numBlocks: UInt32
        }
        struct ArgmaxStage2PC {
          let rows: UInt32
          let numBlocks: UInt32
        }
        let stage1Pipe = try pipelines.pipeline(
          named: "argmax_rows_stage1",
          bindingCount: 3,
          pushConstantSize: MemoryLayout<ArgmaxStage1PC>.size
        )
        try stage1Pipe.dispatch3(
          lBuf,
          pvBuf,
          piBuf,
          pushConstants: ArgmaxStage1PC(
            rows: UInt32(rows),
            cols: UInt32(cols),
            logitsOffset: UInt32(logits.byteOffset / 4),
            numBlocks: UInt32(numBlocks)
          ),
          groupCountX: UInt32(numBlocks),
          groupCountY: UInt32(rows),
          writeBindingMask: (1 << 1) | (1 << 2)
        )
        let stage2Pipe = try pipelines.pipeline(
          named: "argmax_rows_stage2",
          bindingCount: 3,
          pushConstantSize: MemoryLayout<ArgmaxStage2PC>.size
        )
        try stage2Pipe.dispatch3(
          pvBuf,
          piBuf,
          oBuf,
          pushConstants: ArgmaxStage2PC(
            rows: UInt32(rows),
            numBlocks: UInt32(numBlocks)
          ),
          groupCountX: UInt32(rows),
          writeBindingMask: (1 << 2)
        )
      } else {
        let (lBuf, oBuf) = try device.lookupBuffers(logits.buffer, outBuf)
        struct ArgmaxPC {
          let rows: UInt32
          let cols: UInt32
          let logitsOffset: UInt32
        }
        let pipe = try pipelines.pipeline(
          named: "argmax_rows",
          bindingCount: 2,
          pushConstantSize: MemoryLayout<ArgmaxPC>.size
        )
        try pipe.dispatch2(
          lBuf,
          oBuf,
          pushConstants: ArgmaxPC(
            rows: UInt32(rows),
            cols: UInt32(cols),
            logitsOffset: UInt32(logits.byteOffset / 4)
          ),
          groupCountX: UInt32(rows),
          writeBindingMask: (1 << 1)
        )
      }
      var rawIds = [UInt32](repeating: 0, count: rows)
      try rawIds.withUnsafeMutableBytes { dst in
        try device.download(from: outBuf, offset: 0, into: dst)
      }
      return rawIds.map(Int.init)
    }

    public func applyLogitPenalties(
      logits: TensorView,
      tokenIds: [UInt32],
      tokenCounts: [UInt32],
      rowAddedTokens: [UInt32],
      config: LogitPenaltyConfig
    ) throws {
      guard config.isActive else { return }
      try requireFloat32(logits, operation: "applyLogitPenalties.logits")
      guard logits.shape.rank == 2, logits.byteOffset.isMultiple(of: 4) else {
        throw VulkanError.invalidDispatch(
          reason: "applyLogitPenalties の形状またはオフセットが不正です")
      }
      guard tokenIds.count == tokenCounts.count else {
        throw BackendError.shapeMismatch(
          operation: "applyLogitPenalties",
          expected: "tokenIds.count == tokenCounts.count",
          actual: "\(tokenIds.count) vs \(tokenCounts.count)"
        )
      }
      let rows = logits.shape.dimensions[0]
      let vocabSize = logits.shape.dimensions[1]
      let uniqueCount = tokenIds.count
      if rows == 0 || vocabSize == 0 || uniqueCount == 0 { return }

      var packedPairs = [UInt32](repeating: 0, count: uniqueCount * 2)
      for i in 0..<uniqueCount {
        packedPairs[i * 2] = tokenIds[i]
        packedPairs[i * 2 + 1] = tokenCounts[i]
      }
      let pairsBytes = packedPairs.count * MemoryLayout<UInt32>.stride
      let pairsBuf = try persistentScratchBuffer(.logitPenaltyPairs, minBytes: pairsBytes)
      try packedPairs.withUnsafeBytes { raw in
        try device.upload(raw, to: pairsBuf, offset: 0)
      }

      struct PenaltyPC {
        let numRows: UInt32
        let vocabSize: UInt32
        let uniqueCount: UInt32
        let logitsOffset: UInt32
        let presencePenalty: Float
        let frequencyPenalty: Float
        let repetitionPenalty: Float
        let rowAddedCount: UInt32
        let r0: UInt32
        let r1: UInt32
        let r2: UInt32
        let r3: UInt32
        let r4: UInt32
        let r5: UInt32
        let r6: UInt32
        let r7: UInt32
      }

      let pipe = try pipelines.pipeline(
        named: "apply_logit_penalties",
        bindingCount: 2,
        pushConstantSize: MemoryLayout<PenaltyPC>.size
      )
      let (pairsVk, logitsVk) = try device.lookupBuffers(pairsBuf, logits.buffer)

      if rowAddedTokens.count <= 8 {
        let added =
          rowAddedTokens
          + Array(repeating: UInt32.max, count: max(0, 8 - rowAddedTokens.count))
        try pipe.dispatch2(
          pairsVk,
          logitsVk,
          pushConstants: PenaltyPC(
            numRows: UInt32(rows),
            vocabSize: UInt32(vocabSize),
            uniqueCount: UInt32(uniqueCount),
            logitsOffset: UInt32(logits.byteOffset / 4),
            presencePenalty: config.presencePenalty,
            frequencyPenalty: config.frequencyPenalty,
            repetitionPenalty: config.repetitionPenalty,
            rowAddedCount: UInt32(rowAddedTokens.count),
            r0: added[0], r1: added[1], r2: added[2], r3: added[3],
            r4: added[4], r5: added[5], r6: added[6], r7: added[7]
          ),
          groupCountX: UInt32((uniqueCount + 255) / 256),
          groupCountY: UInt32(rows),
          writeBindingMask: (1 << 1)
        )
        return
      }

      // rowAddedTokens > 8 の稀な大バッチ時は、行ごとに累積カウントを更新して安全に適用する。
      var counts = tokenCounts
      for row in 0..<rows {
        if row > 0 && row - 1 < rowAddedTokens.count {
          let addedTok = rowAddedTokens[row - 1]
          for i in 0..<uniqueCount where tokenIds[i] == addedTok {
            counts[i] &+= 1
            packedPairs[i * 2 + 1] = counts[i]
          }
          try packedPairs.withUnsafeBytes { raw in
            try device.upload(raw, to: pairsBuf, offset: 0)
          }
        }
        try pipe.dispatch2(
          pairsVk,
          logitsVk,
          pushConstants: PenaltyPC(
            numRows: 1,
            vocabSize: UInt32(vocabSize),
            uniqueCount: UInt32(uniqueCount),
            logitsOffset: UInt32(logits.byteOffset / 4 + row * vocabSize),
            presencePenalty: config.presencePenalty,
            frequencyPenalty: config.frequencyPenalty,
            repetitionPenalty: config.repetitionPenalty,
            rowAddedCount: 0,
            r0: 0, r1: 0, r2: 0, r3: 0, r4: 0, r5: 0, r6: 0, r7: 0
          ),
          groupCountX: UInt32((uniqueCount + 255) / 256),
          groupCountY: 1,
          writeBindingMask: (1 << 1)
        )
      }
    }

    public func layerNorm(
      input: TensorView,
      weight: TensorView,
      bias: TensorView,
      eps: Float,
      output: TensorView
    ) throws {
      try requireFloat32(input, operation: "layerNorm.input")
      try requireFloat32(weight, operation: "layerNorm.weight")
      try requireFloat32(bias, operation: "layerNorm.bias")
      try requireFloat32(output, operation: "layerNorm.output")
      guard input.shape.rank == 2, output.shape == input.shape,
        weight.shape.rank == 1, bias.shape.rank == 1,
        input.byteOffset.isMultiple(of: 4), weight.byteOffset.isMultiple(of: 4),
        bias.byteOffset.isMultiple(of: 4), output.byteOffset.isMultiple(of: 4)
      else {
        throw VulkanError.invalidDispatch(reason: "layerNorm の形状またはオフセットが不正です")
      }
      let rows = input.shape.dimensions[0]
      let dim = input.shape.dimensions[1]
      guard weight.shape.dimensions[0] == dim, bias.shape.dimensions[0] == dim else {
        throw BackendError.shapeMismatch(
          operation: "layerNorm.weightBias",
          expected: "[\(dim)]",
          actual: "\(weight.shape), \(bias.shape)"
        )
      }
      if rows == 0 || dim == 0 { return }

      struct LayerNormPC {
        let rows: UInt32
        let dim: UInt32
        let xOffset: UInt32
        let wOffset: UInt32
        let bOffset: UInt32
        let yOffset: UInt32
        let eps: Float
      }

      let pipe = try pipelines.pipeline(
        named: "layernorm_bias",
        bindingCount: 4,
        pushConstantSize: MemoryLayout<LayerNormPC>.size
      )
      let (xVk, wVk, bVk, yVk) = try device.lookupBuffers(
        input.buffer, weight.buffer, bias.buffer, output.buffer
      )
      try pipe.dispatch4(
        xVk, wVk, bVk, yVk,
        pushConstants: LayerNormPC(
          rows: UInt32(rows),
          dim: UInt32(dim),
          xOffset: UInt32(input.byteOffset / 4),
          wOffset: UInt32(weight.byteOffset / 4),
          bOffset: UInt32(bias.byteOffset / 4),
          yOffset: UInt32(output.byteOffset / 4),
          eps: eps
        ),
        groupCountX: UInt32(rows),
        writeBindingMask: (1 << 3)
      )
    }

    public func addBiasPostLinear(
      data: TensorView,
      bias: TensorView,
      residual: TensorView?,
      applyGELU: Bool
    ) throws {
      try requireFloat32(data, operation: "addBiasPostLinear.data")
      try requireFloat32(bias, operation: "addBiasPostLinear.bias")
      guard data.shape.rank == 2, bias.shape.rank == 1,
        data.byteOffset.isMultiple(of: 4), bias.byteOffset.isMultiple(of: 4)
      else {
        throw VulkanError.invalidDispatch(reason: "addBiasPostLinear の形状またはオフセットが不正です")
      }
      let rows = data.shape.dimensions[0]
      let cols = data.shape.dimensions[1]
      guard bias.shape.dimensions[0] == cols else {
        throw BackendError.shapeMismatch(
          operation: "addBiasPostLinear.bias",
          expected: "[\(cols)]",
          actual: "\(bias.shape)"
        )
      }
      if let residual {
        try requireFloat32(residual, operation: "addBiasPostLinear.residual")
        guard residual.shape == data.shape, residual.byteOffset.isMultiple(of: 4) else {
          throw BackendError.shapeMismatch(
            operation: "addBiasPostLinear.residual",
            expected: "\(data.shape)",
            actual: "\(residual.shape)"
          )
        }
        if applyGELU {
          throw BackendError.shapeMismatch(
            operation: "addBiasPostLinear",
            expected: "residual == nil or applyGELU == false",
            actual: "residual != nil && applyGELU == true"
          )
        }
      }
      if rows == 0 || cols == 0 { return }

      struct BiasPC {
        let rows: UInt32
        let cols: UInt32
        let dataOffset: UInt32
        let biasOffset: UInt32
        let resOffset: UInt32
        let mode: UInt32
      }

      let mode: UInt32 = (residual != nil) ? 2 : (applyGELU ? 1 : 0)
      let resBuffer = residual?.buffer ?? data.buffer
      let resOffset = UInt32((residual?.byteOffset ?? data.byteOffset) / 4)
      let writeMask: UInt32 = (residual != nil) ? (1 << 2) : (1 << 0)

      let pipe = try pipelines.pipeline(
        named: "bias_gelu_add",
        bindingCount: 3,
        pushConstantSize: MemoryLayout<BiasPC>.size
      )
      let (dVk, bVk, rVk) = try device.lookupBuffers(data.buffer, bias.buffer, resBuffer)
      try pipe.dispatch3(
        dVk, bVk, rVk,
        pushConstants: BiasPC(
          rows: UInt32(rows),
          cols: UInt32(cols),
          dataOffset: UInt32(data.byteOffset / 4),
          biasOffset: UInt32(bias.byteOffset / 4),
          resOffset: resOffset,
          mode: mode
        ),
        groupCountX: UInt32((cols + 255) / 256),
        groupCountY: UInt32(rows),
        writeBindingMask: writeMask
      )
    }

    public func visionRoPE2D(
      qkv: TensorView,
      cosTable: TensorView,
      sinTable: TensorView,
      numHeads: Int,
      headDim: Int
    ) throws {
      try requireFloat32(qkv, operation: "visionRoPE2D.qkv")
      try requireFloat32(cosTable, operation: "visionRoPE2D.cosTable")
      try requireFloat32(sinTable, operation: "visionRoPE2D.sinTable")
      let embd = numHeads * headDim
      let halfDim = headDim / 2
      guard qkv.shape.rank == 2, qkv.shape.dimensions[1] == embd * 3,
        headDim % 2 == 0, cosTable.shape.rank == 2, sinTable.shape == cosTable.shape,
        qkv.byteOffset.isMultiple(of: 4), cosTable.byteOffset.isMultiple(of: 4),
        sinTable.byteOffset.isMultiple(of: 4)
      else {
        throw VulkanError.invalidDispatch(reason: "visionRoPE2D の形状またはオフセットが不正です")
      }
      let nPos = qkv.shape.dimensions[0]
      guard cosTable.shape.dimensions[0] == nPos, cosTable.shape.dimensions[1] == halfDim else {
        throw BackendError.shapeMismatch(
          operation: "visionRoPE2D.trig",
          expected: "[\(nPos), \(halfDim)]",
          actual: "\(cosTable.shape)"
        )
      }
      if nPos == 0 || embd == 0 { return }

      struct VisionRoPEPC {
        let nPos: UInt32
        let embd: UInt32
        let numHeads: UInt32
        let headDim: UInt32
        let qkvOffset: UInt32
        let cosOffset: UInt32
        let sinOffset: UInt32
      }

      let pipe = try pipelines.pipeline(
        named: "vision_rope_2d",
        bindingCount: 3,
        pushConstantSize: MemoryLayout<VisionRoPEPC>.size
      )
      let (qkvVk, cosVk, sinVk) = try device.lookupBuffers(
        qkv.buffer, cosTable.buffer, sinTable.buffer
      )
      let total = nPos * numHeads * halfDim
      try pipe.dispatch3(
        qkvVk, cosVk, sinVk,
        pushConstants: VisionRoPEPC(
          nPos: UInt32(nPos),
          embd: UInt32(embd),
          numHeads: UInt32(numHeads),
          headDim: UInt32(headDim),
          qkvOffset: UInt32(qkv.byteOffset / 4),
          cosOffset: UInt32(cosTable.byteOffset / 4),
          sinOffset: UInt32(sinTable.byteOffset / 4)
        ),
        groupCountX: UInt32((total + 255) / 256),
        writeBindingMask: (1 << 0)
      )
    }

    public func visionBidirectionalAttention(
      qkv: TensorView,
      output: TensorView,
      numHeads: Int,
      headDim: Int,
      scale: Float
    ) throws {
      try requireFloat32(qkv, operation: "visionBidirectionalAttention.qkv")
      try requireFloat32(output, operation: "visionBidirectionalAttention.output")
      let embd = numHeads * headDim
      guard qkv.shape.rank == 2, output.shape.rank == 2,
        qkv.shape.dimensions[1] == embd * 3,
        output.shape.dimensions[0] == qkv.shape.dimensions[0],
        output.shape.dimensions[1] == embd,
        qkv.byteOffset.isMultiple(of: 4), output.byteOffset.isMultiple(of: 4)
      else {
        throw VulkanError.invalidDispatch(
          reason: "visionBidirectionalAttention の形状またはオフセットが不正です"
        )
      }
      let nPos = qkv.shape.dimensions[0]
      if nPos == 0 || embd == 0 { return }

      struct VisionAttnPC {
        let nPos: UInt32
        let embd: UInt32
        let numHeads: UInt32
        let headDim: UInt32
        let qkvOffset: UInt32
        let outOffset: UInt32
        let scale: Float
      }

      let useCoopMat =
        dispatcher.cooperativeMatrixTile16Enabled && headDim <= 80 && nPos >= 16
      let pipe = try pipelines.pipeline(
        named: useCoopMat ? "vision_bidirectional_attn_coopmat" : "vision_bidirectional_attn",
        bindingCount: 2,
        pushConstantSize: MemoryLayout<VisionAttnPC>.size
      )
      let (qkvVk, outVk) = try device.lookupBuffers(qkv.buffer, output.buffer)
      let qTile = useCoopMat ? 64 : 32
      try pipe.dispatch2(
        qkvVk, outVk,
        pushConstants: VisionAttnPC(
          nPos: UInt32(nPos),
          embd: UInt32(embd),
          numHeads: UInt32(numHeads),
          headDim: UInt32(headDim),
          qkvOffset: UInt32(qkv.byteOffset / 4),
          outOffset: UInt32(output.byteOffset / 4),
          scale: scale
        ),
        groupCountX: UInt32((nPos + qTile - 1) / qTile),
        groupCountY: UInt32(numHeads),
        writeBindingMask: (1 << 1)
      )
    }

    public func topKRows(
      logits: TensorView,
      k: Int,
      temperature: Float
    ) throws -> [TopKRowResult] {
      try requireFloat32(logits, operation: "topKRows.logits")
      guard logits.shape.rank == 2, logits.byteOffset.isMultiple(of: 4) else {
        throw VulkanError.invalidDispatch(reason: "topKRows の形状またはオフセットが不正です")
      }
      let rows = logits.shape.dimensions[0]
      let cols = logits.shape.dimensions[1]
      if rows == 0 || cols == 0 || k <= 0 { return [] }
      let effectiveK = min(k, cols)
      let invTemp: Float = temperature > 0 ? (1.0 / temperature) : 1.0

      // GPU 2 段階 Top-K カーネルは共有メモリ上限（K <= 128）に対応。超過時は CPU フォールバック。
      guard effectiveK <= 128 else {
        let values = try downloadFloat32(logits)
        var results: [TopKRowResult] = []
        results.reserveCapacity(rows)
        for r in 0..<rows {
          let base = r * cols
          var maxScaled = -Float.infinity
          var sumExp: Float = 0
          var pairs: [(id: Int, val: Float)] = []
          pairs.reserveCapacity(cols)
          for c in 0..<cols {
            let v = values[base + c]
            if v.isNaN { continue }
            let s = v * invTemp
            if s > maxScaled {
              sumExp = maxScaled.isInfinite ? 1.0 : (sumExp * expf(maxScaled - s) + 1.0)
              maxScaled = s
            } else {
              sumExp += expf(s - maxScaled)
            }
            pairs.append((id: c, val: v))
          }
          pairs.sort { lhs, rhs in
            if lhs.val != rhs.val { return lhs.val > rhs.val }
            return lhs.id < rhs.id
          }
          let top = pairs.prefix(effectiveK)
          results.append(
            TopKRowResult(
              tokenIds: top.map(\.id),
              logits: top.map(\.val),
              maxScaled: maxScaled,
              sumExp: sumExp
            ))
        }
        return results
      }

      let numBlocks = min(64, max(1, (cols + 255) / 256))
      let partialCount = rows * numBlocks * effectiveK
      let statCount = rows * numBlocks
      let rowPackedWords = 2 + effectiveK * 2
      let packedBytes = rows * rowPackedWords * 4

      let partialValBuf = try device.allocateBuffer(bytes: partialCount * 4, usage: .storage)
      defer { device.releaseBuffer(partialValBuf) }
      let partialIdxBuf = try device.allocateBuffer(bytes: partialCount * 4, usage: .storage)
      defer { device.releaseBuffer(partialIdxBuf) }
      let partialMaxBuf = try device.allocateBuffer(bytes: statCount * 4, usage: .storage)
      defer { device.releaseBuffer(partialMaxBuf) }
      let partialSumBuf = try device.allocateBuffer(bytes: statCount * 4, usage: .storage)
      defer { device.releaseBuffer(partialSumBuf) }
      let outPackedBuf = try device.allocateBuffer(bytes: packedBytes, usage: .storage)
      defer { device.releaseBuffer(outPackedBuf) }

      let (lVk, pvVk, piVk, pmVk, psVk, outVk) = try device.lookupBuffers(
        logits.buffer, partialValBuf, partialIdxBuf, partialMaxBuf, partialSumBuf, outPackedBuf
      )

      struct TopKStage1PC {
        let rows: UInt32
        let cols: UInt32
        let logitsOffset: UInt32
        let numBlocks: UInt32
        let k: UInt32
        let invTemp: Float
      }
      struct TopKStage2PC {
        let rows: UInt32
        let numBlocks: UInt32
        let k: UInt32
      }
      let stage1Pipe = try pipelines.pipeline(
        named: "topk_rows_stage1",
        bindingCount: 5,
        pushConstantSize: MemoryLayout<TopKStage1PC>.size
      )
      try stage1Pipe.dispatch5(
        lVk, pvVk, piVk, pmVk, psVk,
        pushConstants: TopKStage1PC(
          rows: UInt32(rows),
          cols: UInt32(cols),
          logitsOffset: UInt32(logits.byteOffset / 4),
          numBlocks: UInt32(numBlocks),
          k: UInt32(effectiveK),
          invTemp: invTemp
        ),
        groupCountX: UInt32(numBlocks),
        groupCountY: UInt32(rows),
        writeBindingMask: (1 << 1) | (1 << 2) | (1 << 3) | (1 << 4)
      )

      let stage2Pipe = try pipelines.pipeline(
        named: "topk_rows_stage2",
        bindingCount: 5,
        pushConstantSize: MemoryLayout<TopKStage2PC>.size
      )
      try stage2Pipe.dispatch5(
        pvVk, piVk, pmVk, psVk, outVk,
        pushConstants: TopKStage2PC(
          rows: UInt32(rows),
          numBlocks: UInt32(numBlocks),
          k: UInt32(effectiveK)
        ),
        groupCountX: UInt32(rows),
        writeBindingMask: (1 << 4)
      )

      var packed = [UInt32](repeating: 0, count: rows * rowPackedWords)
      try packed.withUnsafeMutableBytes { dst in
        try device.download(from: outPackedBuf, offset: 0, into: dst)
      }

      var results: [TopKRowResult] = []
      results.reserveCapacity(rows)
      for r in 0..<rows {
        let base = r * rowPackedWords
        let maxScaled = Float(bitPattern: packed[base])
        let sumExp = Float(bitPattern: packed[base + 1])
        var ids: [Int] = []
        var vals: [Float] = []
        ids.reserveCapacity(effectiveK)
        vals.reserveCapacity(effectiveK)
        for i in 0..<effectiveK {
          let rawId = packed[base + 2 + i * 2]
          if rawId == 0xFFFF_FFFF { break }
          ids.append(Int(rawId))
          vals.append(Float(bitPattern: packed[base + 2 + i * 2 + 1]))
        }
        results.append(
          TopKRowResult(
            tokenIds: ids,
            logits: vals,
            maxScaled: maxScaled,
            sumExp: sumExp
          ))
      }
      return results
    }

    public func splitLastDim(
      input: TensorView,
      firstCols: Int,
      first: TensorView,
      second: TensorView
    ) throws {
      try requireFloat32(input, operation: "splitLastDim.input")
      try requireFloat32(first, operation: "splitLastDim.first")
      try requireFloat32(second, operation: "splitLastDim.second")
      guard input.shape.rank == 2 else {
        throw BackendError.shapeMismatch(
          operation: "splitLastDim",
          expected: "rank 2",
          actual: "\(input.shape)"
        )
      }
      let rows = input.shape.dimensions[0]
      let totalCols = input.shape.dimensions[1]
      let secondCols = totalCols - firstCols
      guard firstCols >= 0, secondCols >= 0,
        first.shape.dimensions == [rows, firstCols],
        second.shape.dimensions == [rows, secondCols]
      else {
        throw BackendError.shapeMismatch(
          operation: "splitLastDim",
          expected: "[\(rows), \(firstCols)] + [\(rows), \(secondCols)]",
          actual: "\(first.shape) + \(second.shape)"
        )
      }
      let total = rows * totalCols
      if total == 0 { return }
      let (srcBuf, dstABuf, dstBBuf) = try device.lookupBuffers(
        input.buffer, first.buffer, second.buffer
      )
      struct SplitColsPC {
        let rows: UInt32
        let firstCols: UInt32
        let secondCols: UInt32
        let srcOffset: UInt32
        let dstAOffset: UInt32
        let dstBOffset: UInt32
      }
      if firstCols.isMultiple(of: 4),
        secondCols.isMultiple(of: 4),
        input.byteOffset.isMultiple(of: 16),
        first.byteOffset.isMultiple(of: 16),
        second.byteOffset.isMultiple(of: 16)
      {
        let first4 = firstCols / 4
        let second4 = secondCols / 4
        let totalCols4 = first4 + second4
        let pipe = try pipelines.pipeline(
          named: "split_columns_vec4",
          bindingCount: 3,
          pushConstantSize: MemoryLayout<SplitColsPC>.size
        )
        try pipe.dispatch3(
          srcBuf,
          dstABuf,
          dstBBuf,
          pushConstants: SplitColsPC(
            rows: UInt32(rows),
            firstCols: UInt32(first4),
            secondCols: UInt32(second4),
            srcOffset: UInt32(input.byteOffset / 16),
            dstAOffset: UInt32(first.byteOffset / 16),
            dstBOffset: UInt32(second.byteOffset / 16)
          ),
          groupCountX: UInt32((totalCols4 + 255) / 256),
          groupCountY: UInt32(rows),
          writeBindingMask: (1 << 1) | (1 << 2),
          timingLabel: device.isGPUTimingEnabled
            ? "split_columns_vec4[\(rows)x\(firstCols)+\(secondCols)]" : nil
        )
        return
      }
      let pipe = try pipelines.pipeline(
        named: "split_columns",
        bindingCount: 3,
        pushConstantSize: MemoryLayout<SplitColsPC>.size
      )
      try pipe.dispatch3(
        srcBuf,
        dstABuf,
        dstBBuf,
        pushConstants: SplitColsPC(
          rows: UInt32(rows),
          firstCols: UInt32(firstCols),
          secondCols: UInt32(secondCols),
          srcOffset: UInt32(input.byteOffset / 4),
          dstAOffset: UInt32(first.byteOffset / 4),
          dstBOffset: UInt32(second.byteOffset / 4)
        ),
        groupCountX: UInt32((total + 255) / 256),
        writeBindingMask: (1 << 1) | (1 << 2),
        timingLabel: device.isGPUTimingEnabled
          ? "split_columns[\(rows)x\(firstCols)+\(secondCols)]" : nil
      )
    }

    public func fusedAttnQKVSplitNormRoPE(
      qkvCombined: TensorView,
      qNormWeight: TensorView,
      kNormWeight: TensorView,
      numHeads: Int,
      numKVHeads: Int,
      headDim: Int,
      rotaryDim: Int,
      posBase: Int,
      ropeTheta: Double,
      eps: Float,
      weightOffset: Float,
      qOut: TensorView,
      kOut: TensorView,
      vOut: TensorView,
      gateOut: TensorView
    ) throws {
      try requireFloat32(qkvCombined, operation: "fusedAttnQKVSplitNormRoPE.qkv")
      try requireFloat32(qNormWeight, operation: "fusedAttnQKVSplitNormRoPE.qNorm")
      try requireFloat32(kNormWeight, operation: "fusedAttnQKVSplitNormRoPE.kNorm")
      try requireFloat32(qOut, operation: "fusedAttnQKVSplitNormRoPE.qOut")
      try requireFloat32(kOut, operation: "fusedAttnQKVSplitNormRoPE.kOut")
      try requireFloat32(vOut, operation: "fusedAttnQKVSplitNormRoPE.vOut")
      try requireFloat32(gateOut, operation: "fusedAttnQKVSplitNormRoPE.gateOut")

      let rowStride = (numHeads * 2 + numKVHeads * 2) * headDim
      guard qkvCombined.shape.rank == 2, qkvCombined.shape.dimensions[1] == rowStride else {
        throw BackendError.shapeMismatch(
          operation: "fusedAttnQKVSplitNormRoPE",
          expected: "[seqLen, \(rowStride)]",
          actual: "\(qkvCombined.shape)"
        )
      }
      let seqLen = qkvCombined.shape.dimensions[0]
      if seqLen == 0 { return }

      let (qkvBuf, qnBuf, knBuf) = try device.lookupBuffers(
        qkvCombined.buffer, qNormWeight.buffer, kNormWeight.buffer
      )
      let (qBuf, kBuf, vBuf, gBuf) = try device.lookupBuffers(
        qOut.buffer, kOut.buffer, vOut.buffer, gateOut.buffer
      )

      struct FusedAttnPC {
        let seqLen: UInt32
        let numHeads: UInt32
        let numKVHeads: UInt32
        let headDim: UInt32
        let rotaryDim: UInt32
        let posBase: Int32
        let logRopeTheta: Float
        let eps: Float
        let weightOffset: Float
        let qkvOffset: UInt32
        let qNormOffset: UInt32
        let kNormOffset: UInt32
        let qOutOffset: UInt32
        let kOutOffset: UInt32
        let vOutOffset: UInt32
        let gateOutOffset: UInt32
      }
      let pipe = try pipelines.pipeline(
        named: "attn_qkv_split_norm_rope",
        bindingCount: 7,
        pushConstantSize: MemoryLayout<FusedAttnPC>.size
      )
      try pipe.dispatch(
        buffers: [qkvBuf, qnBuf, knBuf, qBuf, kBuf, vBuf, gBuf],
        pushConstants: FusedAttnPC(
          seqLen: UInt32(seqLen),
          numHeads: UInt32(numHeads),
          numKVHeads: UInt32(numKVHeads),
          headDim: UInt32(headDim),
          rotaryDim: UInt32(rotaryDim),
          posBase: Int32(posBase),
          logRopeTheta: Float(log(ropeTheta)),
          eps: eps,
          weightOffset: weightOffset,
          qkvOffset: UInt32(qkvCombined.byteOffset / 4),
          qNormOffset: UInt32(qNormWeight.byteOffset / 4),
          kNormOffset: UInt32(kNormWeight.byteOffset / 4),
          qOutOffset: UInt32(qOut.byteOffset / 4),
          kOutOffset: UInt32(kOut.byteOffset / 4),
          vOutOffset: UInt32(vOut.byteOffset / 4),
          gateOutOffset: UInt32(gateOut.byteOffset / 4)
        ),
        groupCountX: UInt32(numHeads + numKVHeads * 2),
        groupCountY: UInt32(seqLen),
        groupCountZ: 1,
        writeBindingMask: (1 << 3) | (1 << 4) | (1 << 5) | (1 << 6)
      )
    }

    // MARK: - 内部ヘルパ

    private func dispatchUnary(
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

    private func dispatchBinary(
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

    private func requireFloat32(_ view: TensorView, operation: String) throws {
      guard view.dtype == .float32 else {
        throw BackendError.unsupportedDType(operation: operation, dtype: view.dtype)
      }
    }

    private func requireMatchingFloat32(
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

    private func dtypeMode(_ dtype: DType, operation: String) throws -> UInt32 {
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
