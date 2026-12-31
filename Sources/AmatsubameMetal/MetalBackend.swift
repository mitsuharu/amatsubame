import AmatsubameBackend
import AmatsubameCore
import Foundation

#if os(macOS) && canImport(Metal)
  import Darwin
  import Metal

  public final class MetalBackend: ComputeBackend, @unchecked Sendable {
    public let device: MetalDevice
    internal let pipelines: MetalPipelineCache

    public var capabilities: DeviceCapabilities { device.capabilities }

    // 再利用可能な永続スクラッチバッファ（Split-K Attention / Sparse Indexer / Penalties 等）。
    private let scratchLock = NSLock()
    private var scratchSlots: [String: (buffer: DeviceBuffer, capacity: Int)] = [:]

    deinit {
      scratchLock.lock()
      let bufs = scratchSlots.values.map(\.buffer)
      scratchSlots.removeAll()
      scratchLock.unlock()
      for b in bufs {
        device.releaseBuffer(b)
      }
    }

    internal func persistentScratch(_ key: String, minBytes: Int) throws -> DeviceBuffer {
      let needed = max(256, minBytes)
      scratchLock.lock()
      if let cur = scratchSlots[key], cur.capacity >= needed {
        scratchLock.unlock()
        return cur.buffer
      }
      scratchLock.unlock()
      let created = try device.allocateBuffer(bytes: needed, usage: .storage)
      scratchLock.lock()
      let old = scratchSlots[key]?.buffer
      scratchSlots[key] = (created, needed)
      scratchLock.unlock()
      if let old { device.releaseBuffer(old) }
      return created
    }

    public init(device: MetalDevice) throws {
      self.device = device
      self.pipelines = try MetalPipelineCache(device: device)
    }

    public convenience init(enableGPUTiming: Bool? = nil) throws {
      let dev = try MetalDevice(enableGPUTiming: enableGPUTiming)
      try self.init(device: dev)
    }

    public func readProfileCounters() -> BackendProfileCounters {
      device.readProfileCounters()
    }

    public func consumeGPUTimingSummary() -> [(name: String, calls: UInt64, ms: Double)] {
      device.consumeGPUTimingSummary()
    }

    // MARK: - メモリ管理・ゼロコピーマッピング・転送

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
      try device.upload(data, to: buffer, offset: offset)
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

    public func clearBuffer(_ buffer: DeviceBuffer, offset: Int, byteCount: Int) throws {
      try device.clearBuffer(buffer, offset: offset, byteCount: byteCount)
    }

    public func kickPendingWork() throws {
      try device.kickPendingWork()
    }

    public func tryMapReadOnlyHostSlice(
      fileBase: UnsafeRawPointer,
      fileByteCount: Int,
      tensorOffset: Int,
      tensorByteLength: Int,
      owner: AnyObject
    ) throws -> (buffer: DeviceBuffer, byteOffset: Int)? {
      try device.tryMapReadOnlyHostSlice(
        fileBase: fileBase,
        fileByteCount: fileByteCount,
        tensorOffset: tensorOffset,
        tensorByteLength: tensorByteLength,
        owner: owner
      )
    }

    // MARK: - フォーマットコード・ヘルパ

    internal static func formatCode(for format: QuantFormat) -> UInt32? {
      switch format {
      case .none(.float32): return 0
      case .none(.float16): return 1
      case .none(.bfloat16): return 2
      case .ggmlQ80: return 3
      case .ggmlQ4K: return 4
      case .ggmlQ5K: return 5
      case .ggmlQ6K: return 6
      case .ggmlQ2K: return 7
      case .ggmlQ3K: return 8
      case .ggmlIQ4NL: return 9
      case .ggmlIQ4XS: return 10
      case .ggmlIQ2XXS: return 11
      case .ggmlIQ2XS: return 12
      case .ggmlIQ2S: return 13
      case .ggmlIQ3XXS: return 14
      case .ggmlIQ3S: return 15
      case .ggmlMXFP4: return 16
      case .ggmlNVFP4: return 17
      default: return nil
      }
    }

    internal static func dtypeCode(_ dtype: DType) throws -> UInt32 {
      switch dtype {
      case .float32: return 0
      case .bfloat16: return 1
      case .float16: return 2
      default:
        throw BackendError.unsupportedDType(operation: "MetalBackend", dtype: dtype)
      }
    }

    internal func requireFloat32(_ view: TensorView, operation: String) throws {
      guard view.dtype == .float32 else {
        throw BackendError.unsupportedDType(operation: operation, dtype: view.dtype)
      }
      guard view.byteOffset.isMultiple(of: 4) else {
        throw MetalError.invalidDispatch(
          reason: "\(operation): float32 byteOffset \(view.byteOffset) is not 4-byte aligned."
        )
      }
    }

    // MARK: - 基本演算 14 プリミティブ + コア補助カーネル

    public func rmsNorm(
      input: TensorView,
      weight: TensorView,
      eps: Float,
      weightOffset: Float,
      groupSize: Int?,
      output: TensorView
    ) throws {
      try requireFloat32(input, operation: "rmsNorm.input")
      try requireFloat32(output, operation: "rmsNorm.output")
      guard input.shape == output.shape, let cols = input.shape.dimensions.last, cols > 0 else {
        throw BackendError.shapeMismatch(
          operation: "rmsNorm", expected: "\(input.shape)", actual: "\(output.shape)"
        )
      }
      let rows = input.shape.elementCount / cols
      let gSize = groupSize ?? cols
      guard gSize > 0, cols.isMultiple(of: gSize) else {
        throw BackendError.shapeMismatch(
          operation: "rmsNorm.groupSize", expected: "divisor of \(cols)", actual: "\(gSize)"
        )
      }
      let wDType = try Self.dtypeCode(weight.dtype)
      let xAlloc = try device.lookupAllocation(input.buffer)
      let wAlloc = try device.lookupAllocation(weight.buffer)
      let yAlloc = try device.lookupAllocation(output.buffer)

      struct RMSNormParams {
        var rows: UInt32
        var cols: UInt32
        var groupSize: UInt32
        var weightCount: UInt32
        var weightDType: UInt32
        var eps: Float
        var weightOffset: Float
        var xOffset: UInt32
        var wOffset: UInt32
        var yOffset: UInt32
      }
      var pc = RMSNormParams(
        rows: UInt32(rows),
        cols: UInt32(cols),
        groupSize: UInt32(gSize),
        weightCount: UInt32(weight.shape.elementCount),
        weightDType: wDType,
        eps: eps,
        weightOffset: weightOffset,
        xOffset: UInt32(input.byteOffset / 4),
        wOffset: UInt32(weight.byteOffset),
        yOffset: UInt32(output.byteOffset / 4)
      )
      let groupsPerRow = cols / gSize
      if rows >= 8 && cols >= 1024 && pipelines.hasMetal4TensorKernels {
        let elemCount = rows * cols
        let halfBuf = try persistentScratch("gemm_m4_a_half", minBytes: elemCount * 2)
        let halfAlloc = try device.lookupAllocation(halfBuf)
        let pso = try pipelines.pipeline(named: "rmsnorm_f16shadow_f32")
        try device.encodeCompute(
          label: "rmsnorm_f16shadow",
          pipeline: pso,
          gridGroups: MTLSize(width: groupsPerRow, height: rows, depth: 1),
          threadgroupSize: MTLSize(width: 256, height: 1, depth: 1),
          touchedIDs: [input.buffer.id, weight.buffer.id, output.buffer.id, halfBuf.id],
          readIDs: [input.buffer.id, weight.buffer.id],
          writeIDs: [output.buffer.id, halfBuf.id]
        ) { enc in
          enc.setBuffer(xAlloc.mtlBuffer, offset: 0, index: 0)
          enc.setBuffer(wAlloc.mtlBuffer, offset: 0, index: 1)
          enc.setBuffer(yAlloc.mtlBuffer, offset: 0, index: 2)
          enc.setBuffer(halfAlloc.mtlBuffer, offset: 0, index: 3)
          enc.setBytes(&pc, length: MemoryLayout<RMSNormParams>.stride, index: 4)
        }
        device.recordHalfCastCache(
          bufId: output.buffer.id, byteOffset: output.byteOffset, elemCount: elemCount)
      } else {
        let pso = try pipelines.pipeline(named: "rmsnorm_f32")
        try device.encodeCompute(
          label: "rmsnorm",
          pipeline: pso,
          gridGroups: MTLSize(width: groupsPerRow, height: rows, depth: 1),
          threadgroupSize: MTLSize(width: 256, height: 1, depth: 1),
          touchedIDs: [input.buffer.id, weight.buffer.id, output.buffer.id]
        ) { enc in
          enc.setBuffer(xAlloc.mtlBuffer, offset: 0, index: 0)
          enc.setBuffer(wAlloc.mtlBuffer, offset: 0, index: 1)
          enc.setBuffer(yAlloc.mtlBuffer, offset: 0, index: 2)
          enc.setBytes(&pc, length: MemoryLayout<RMSNormParams>.stride, index: 3)
        }
      }
    }

    /// 入力 FP32 テンソルを共通スクラッチ `gemm_m4_a_half` へ FP16 変換（キャッシュヒット時はスキップ）。
    internal func ensureHalfInputBuffer(
      for input: TensorView,
      elemCount: Int
    ) throws -> DeviceBuffer {
      let aHalfBuf = try persistentScratch("gemm_m4_a_half", minBytes: elemCount * 2)
      if !device.isHalfCastCacheHit(
        bufId: input.buffer.id, byteOffset: input.byteOffset, elemCount: elemCount)
      {
        let xAlloc = try device.lookupAllocation(input.buffer)
        let aHalfAlloc = try device.lookupAllocation(aHalfBuf)
        struct CastF16Params {
          var count: UInt32
          var srcOffset: UInt32
        }
        var castPC = CastF16Params(
          count: UInt32(elemCount), srcOffset: UInt32(input.byteOffset / 4))
        let castPSO = try pipelines.pipeline(named: "cast_f32_to_f16_vec4")
        let vec4Groups = ((elemCount + 3) / 4 + 255) / 256
        try device.encodeCompute(
          label: "cast_f32_to_f16",
          pipeline: castPSO,
          gridGroups: MTLSize(width: vec4Groups, height: 1, depth: 1),
          threadgroupSize: MTLSize(width: 256, height: 1, depth: 1),
          touchedIDs: [input.buffer.id, aHalfBuf.id],
          readIDs: [input.buffer.id],
          writeIDs: [aHalfBuf.id]
        ) { enc in
          enc.setBuffer(xAlloc.mtlBuffer, offset: 0, index: 0)
          enc.setBuffer(aHalfAlloc.mtlBuffer, offset: 0, index: 1)
          enc.setBytes(&castPC, length: MemoryLayout<CastF16Params>.stride, index: 2)
        }
        device.recordHalfCastCache(
          bufId: input.buffer.id, byteOffset: input.byteOffset, elemCount: elemCount)
      }
      return aHalfBuf
    }

    public func linear(
      input: TensorView,
      weight: MatrixWeightView,
      output: TensorView
    ) throws {
      try requireFloat32(input, operation: "linear.input")
      try requireFloat32(output, operation: "linear.output")
      guard let inF = input.shape.dimensions.last, inF == weight.inFeatures else {
        throw BackendError.shapeMismatch(
          operation: "linear.inFeatures",
          expected: "\(weight.inFeatures)",
          actual: "\(input.shape)"
        )
      }
      let rows = input.shape.elementCount / inF
      guard output.shape.elementCount == rows * weight.outFeatures else {
        throw BackendError.shapeMismatch(
          operation: "linear.output",
          expected: "[\(rows), \(weight.outFeatures)]",
          actual: "\(output.shape)"
        )
      }
      if rows == 0 || weight.outFeatures == 0 { return }

      guard let fmtCode = Self.formatCode(for: weight.quantFormat) else {
        // 未対応フォーマット（FP8 等）は安全にホスト参照経路へフォールバック。
        let xHost = try downloadFloat32(input)
        var wRaw = [UInt8](repeating: 0, count: weight.byteLength)
        try wRaw.withUnsafeMutableBytes { dst in
          try download(from: weight.buffer, offset: weight.byteOffset, into: dst)
        }
        let rowBytes = try weight.quantFormat.byteCount(forElementCount: inF)
        var outHost = [Float](repeating: 0, count: rows * weight.outFeatures)
        try wRaw.withUnsafeBytes { raw in
          var rowBuf = [Float](repeating: 0, count: inF)
          for o in 0..<weight.outFeatures {
            let slice = UnsafeRawBufferPointer(rebasing: raw[(o * rowBytes)..<((o + 1) * rowBytes)])
            try rowBuf.withUnsafeMutableBufferPointer { dst in
              try GGMLDequantizer.dequantizeRow(
                bytes: slice, elementCount: inF, format: weight.quantFormat, into: dst.baseAddress!
              )
            }
            for r in 0..<rows {
              var s: Float = 0
              let xBase = r * inF
              for k in 0..<inF { s += xHost[xBase + k] * rowBuf[k] }
              outHost[r * weight.outFeatures + o] = s
            }
          }
        }
        try outHost.withUnsafeBytes { try upload($0, to: output.buffer, offset: output.byteOffset) }
        return
      }

      let rowBytes = try weight.quantFormat.byteCount(forElementCount: inF)
      let xAlloc = try device.lookupAllocation(input.buffer)
      let wAlloc = try device.lookupAllocation(weight.buffer)
      let yAlloc = try device.lookupAllocation(output.buffer)

      struct LinearParams {
        var rows: UInt32
        var outFeatures: UInt32
        var inFeatures: UInt32
        var rowByteSize: UInt32
        var formatCode: UInt32
        var xOffset: UInt32
        var wByteOffset: UInt32
        var yOffset: UInt32
      }
      var pc = LinearParams(
        rows: UInt32(rows),
        outFeatures: UInt32(weight.outFeatures),
        inFeatures: UInt32(inF),
        rowByteSize: UInt32(rowBytes),
        formatCode: fmtCode,
        xOffset: UInt32(input.byteOffset / 4),
        wByteOffset: UInt32(weight.byteOffset),
        yOffset: UInt32(output.byteOffset / 4)
      )

      // Apple M5+ Metal 4 ハードウェア Neural Accelerator (`mpp::tensor_ops::matmul2d`, BK=64 + devHalfA) 経路:
      // 入力 A を 1 回だけ FP16 変換してキャッシュ再利用し、連続する同入力射影（Q/K/V, QKV/Z/A/B,
      // Router/SharedGate/SharedUp 等）の冗長な FP16 変換を削減する。
      if rows >= 8, inF.isMultiple(of: 64), pipelines.hasMetal4TensorKernels,
        let m4Names = Self.denseGemmM4KernelNames(for: fmtCode)
      {
        let elemCount = rows * inF
        let aHalfBuf = try ensureHalfInputBuffer(for: input, elemCount: elemCount)
        let aHalfAlloc = try device.lookupAllocation(aHalfBuf)

        let kName: String
        let m4Grid: MTLSize
        if rows >= 32, weight.outFeatures <= 512, inF >= 2048,
          let n32 = Self.denseGemmM432x32KernelName(for: fmtCode)
        {
          kName = n32
          m4Grid = MTLSize(
            width: (weight.outFeatures + 31) / 32,
            height: (rows + 31) / 32,
            depth: 1
          )
        } else {
          let m64GridCount = ((weight.outFeatures + 63) / 64) * ((rows + 63) / 64)
          let useBM32 = (rows <= 64) || (m64GridCount < 36)
          kName = useBM32 ? m4Names.bm32 : m4Names.bm64
          let bm = useBM32 ? 32 : 64
          m4Grid = MTLSize(
            width: (weight.outFeatures + 63) / 64,
            height: (rows + bm - 1) / bm,
            depth: 1
          )
        }
        let pso = try pipelines.pipeline(named: kName)
        try device.encodeCompute(
          label: "gemm_m4_\(weight.quantFormat.displayName)[\(weight.outFeatures)x\(inF)]",
          pipeline: pso,
          gridGroups: m4Grid,
          threadgroupSize: MTLSize(width: 128, height: 1, depth: 1),
          touchedIDs: [aHalfBuf.id, weight.buffer.id, output.buffer.id],
          readIDs: [aHalfBuf.id, weight.buffer.id],
          writeIDs: [output.buffer.id]
        ) { enc in
          enc.setBuffer(aHalfAlloc.mtlBuffer, offset: 0, index: 0)
          enc.setBuffer(wAlloc.mtlBuffer, offset: 0, index: 1)
          enc.setBuffer(yAlloc.mtlBuffer, offset: 0, index: 2)
          enc.setBuffer(device.iqGridBuffer, offset: 0, index: 3)
          enc.setBytes(&pc, length: MemoryLayout<LinearParams>.stride, index: 4)
        }
        return
      }

      // Apple Silicon Metal 3 simdgroup_half8x8 フォールバック経路（M1〜M4 / macOS 14〜15）:
      if rows >= 8, inF.isMultiple(of: 32), let sgName = Self.denseGemmKernelName(for: fmtCode) {
        let pso = try pipelines.pipeline(named: sgName)
        let sgGrid = MTLSize(
          width: (weight.outFeatures + 63) / 64,
          height: (rows + 63) / 64,
          depth: 1
        )
        try device.encodeCompute(
          label: "gemm_sg_\(weight.quantFormat.displayName)[\(weight.outFeatures)x\(inF)]",
          pipeline: pso,
          gridGroups: sgGrid,
          threadgroupSize: MTLSize(width: 256, height: 1, depth: 1),
          touchedIDs: [input.buffer.id, weight.buffer.id, output.buffer.id]
        ) { enc in
          enc.setBuffer(xAlloc.mtlBuffer, offset: 0, index: 0)
          enc.setBuffer(wAlloc.mtlBuffer, offset: 0, index: 1)
          enc.setBuffer(yAlloc.mtlBuffer, offset: 0, index: 2)
          enc.setBuffer(device.iqGridBuffer, offset: 0, index: 3)
          enc.setBytes(&pc, length: MemoryLayout<LinearParams>.stride, index: 4)
        }
        return
      }

      // Decode (rows == 1) 向け Q4_K / Q5_K / Q6_K 特殊化 2-Col/Simdgroup 高速経路
      // （Apple M5 実測では 2-Col/Simdgroup がレジスタ占有率最適点。4-Col はスピルで退行）
      if rows == 1, fmtCode == 4 || fmtCode == 5 || fmtCode == 6 {
        let decName =
          (fmtCode == 4)
          ? "linear_q4_k_decode_f32"
          : ((fmtCode == 5) ? "linear_q5_k_decode_f32" : "linear_q6_k_decode_f32")
        let pso = try pipelines.pipeline(named: decName)
        try device.encodeCompute(
          label: "linear_\(weight.quantFormat.displayName)[\(weight.outFeatures)x\(inF)]",
          pipeline: pso,
          gridGroups: MTLSize(width: (weight.outFeatures + 3) / 4, height: 1, depth: 1),
          threadgroupSize: MTLSize(width: 64, height: 1, depth: 1),
          touchedIDs: [input.buffer.id, weight.buffer.id, output.buffer.id],
          readIDs: [input.buffer.id, weight.buffer.id],
          writeIDs: [output.buffer.id]
        ) { enc in
          enc.setBuffer(xAlloc.mtlBuffer, offset: 0, index: 0)
          enc.setBuffer(wAlloc.mtlBuffer, offset: 0, index: 1)
          enc.setBuffer(yAlloc.mtlBuffer, offset: 0, index: 2)
          enc.setBytes(&pc, length: MemoryLayout<LinearParams>.stride, index: 3)
        }
        return
      }

      let gridX = (weight.outFeatures + 3) / 4
      let gridY = (rows + 3) / 4
      let grid = MTLSize(width: gridX, height: gridY, depth: 1)
      let tg = MTLSize(width: 128, height: 1, depth: 1)

      if fmtCode == 0, rows == 1 {
        let pso = try pipelines.pipeline(named: "linear_f32_decode_f32")
        try device.encodeCompute(
          label: "linear_F32",
          pipeline: pso,
          gridGroups: MTLSize(width: (weight.outFeatures + 3) / 4, height: 1, depth: 1),
          threadgroupSize: MTLSize(width: 64, height: 1, depth: 1),
          touchedIDs: [input.buffer.id, weight.buffer.id, output.buffer.id],
          readIDs: [input.buffer.id, weight.buffer.id],
          writeIDs: [output.buffer.id]
        ) { enc in
          enc.setBuffer(xAlloc.mtlBuffer, offset: 0, index: 0)
          enc.setBuffer(wAlloc.mtlBuffer, offset: 0, index: 1)
          enc.setBuffer(yAlloc.mtlBuffer, offset: 0, index: 2)
          enc.setBytes(&pc, length: MemoryLayout<LinearParams>.stride, index: 3)
        }
      } else if fmtCode == 2, rows == 1 {
        let pso = try pipelines.pipeline(named: "linear_bf16_decode_f32")
        try device.encodeCompute(
          label: "linear_BF16",
          pipeline: pso,
          gridGroups: MTLSize(width: (weight.outFeatures + 3) / 4, height: 1, depth: 1),
          threadgroupSize: MTLSize(width: 64, height: 1, depth: 1),
          touchedIDs: [input.buffer.id, weight.buffer.id, output.buffer.id],
          readIDs: [input.buffer.id, weight.buffer.id],
          writeIDs: [output.buffer.id]
        ) { enc in
          enc.setBuffer(xAlloc.mtlBuffer, offset: 0, index: 0)
          enc.setBuffer(wAlloc.mtlBuffer, offset: 0, index: 1)
          enc.setBuffer(yAlloc.mtlBuffer, offset: 0, index: 2)
          enc.setBytes(&pc, length: MemoryLayout<LinearParams>.stride, index: 3)
        }
      } else if fmtCode <= 2 {
        let pso = try pipelines.pipeline(named: "linear_float_f32")
        try device.encodeCompute(
          label: "linear_\(weight.quantFormat.displayName)",
          pipeline: pso,
          gridGroups: grid,
          threadgroupSize: tg,
          touchedIDs: [input.buffer.id, weight.buffer.id, output.buffer.id],
          readIDs: [input.buffer.id, weight.buffer.id],
          writeIDs: [output.buffer.id]
        ) { enc in
          enc.setBuffer(xAlloc.mtlBuffer, offset: 0, index: 0)
          enc.setBuffer(wAlloc.mtlBuffer, offset: 0, index: 1)
          enc.setBuffer(yAlloc.mtlBuffer, offset: 0, index: 2)
          enc.setBytes(&pc, length: MemoryLayout<LinearParams>.stride, index: 3)
        }
      } else if fmtCode == 3 {
        if rows == 1 && weight.outFeatures <= 512 && inF >= 4096 {
          let pso = try pipelines.pipeline(named: "linear_q8_0_decode_1col_f32")
          try device.encodeCompute(
            label: "linear_Q8_0[\(weight.outFeatures)x\(inF)]",
            pipeline: pso,
            gridGroups: MTLSize(width: (weight.outFeatures + 1) / 2, height: 1, depth: 1),
            threadgroupSize: MTLSize(width: 128, height: 1, depth: 1),
            touchedIDs: [input.buffer.id, weight.buffer.id, output.buffer.id],
            readIDs: [input.buffer.id, weight.buffer.id],
            writeIDs: [output.buffer.id]
          ) { enc in
            enc.setBuffer(xAlloc.mtlBuffer, offset: 0, index: 0)
            enc.setBuffer(wAlloc.mtlBuffer, offset: 0, index: 1)
            enc.setBuffer(yAlloc.mtlBuffer, offset: 0, index: 2)
            enc.setBytes(&pc, length: MemoryLayout<LinearParams>.stride, index: 3)
          }
        } else if rows == 1 {
          let pso = try pipelines.pipeline(named: "linear_q8_0_decode_f32")
          try device.encodeCompute(
            label: "linear_Q8_0[\(weight.outFeatures)x\(inF)]",
            pipeline: pso,
            gridGroups: MTLSize(width: (weight.outFeatures + 3) / 4, height: 1, depth: 1),
            threadgroupSize: MTLSize(width: 64, height: 1, depth: 1),
            touchedIDs: [input.buffer.id, weight.buffer.id, output.buffer.id],
            readIDs: [input.buffer.id, weight.buffer.id],
            writeIDs: [output.buffer.id]
          ) { enc in
            enc.setBuffer(xAlloc.mtlBuffer, offset: 0, index: 0)
            enc.setBuffer(wAlloc.mtlBuffer, offset: 0, index: 1)
            enc.setBuffer(yAlloc.mtlBuffer, offset: 0, index: 2)
            enc.setBytes(&pc, length: MemoryLayout<LinearParams>.stride, index: 3)
          }
        } else {
          let pso = try pipelines.pipeline(named: "linear_q8_0_f32")
          try device.encodeCompute(
            label: "linear_Q8_0[\(weight.outFeatures)x\(inF)]",
            pipeline: pso,
            gridGroups: grid,
            threadgroupSize: tg,
            touchedIDs: [input.buffer.id, weight.buffer.id, output.buffer.id],
            readIDs: [input.buffer.id, weight.buffer.id],
            writeIDs: [output.buffer.id]
          ) { enc in
            enc.setBuffer(xAlloc.mtlBuffer, offset: 0, index: 0)
            enc.setBuffer(wAlloc.mtlBuffer, offset: 0, index: 1)
            enc.setBuffer(yAlloc.mtlBuffer, offset: 0, index: 2)
            enc.setBytes(&pc, length: MemoryLayout<LinearParams>.stride, index: 3)
          }
        }
      } else {
        let pso = try pipelines.pipeline(named: "linear_quant_f32")
        try device.encodeCompute(
          label: "linear_\(weight.quantFormat.displayName)[\(weight.outFeatures)x\(inF)]",
          pipeline: pso,
          gridGroups: grid,
          threadgroupSize: tg,
          touchedIDs: [input.buffer.id, weight.buffer.id, output.buffer.id],
          readIDs: [input.buffer.id, weight.buffer.id],
          writeIDs: [output.buffer.id]
        ) { enc in
          enc.setBuffer(xAlloc.mtlBuffer, offset: 0, index: 0)
          enc.setBuffer(wAlloc.mtlBuffer, offset: 0, index: 1)
          enc.setBuffer(yAlloc.mtlBuffer, offset: 0, index: 2)
          enc.setBuffer(device.iqGridBuffer, offset: 0, index: 3)
          enc.setBytes(&pc, length: MemoryLayout<LinearParams>.stride, index: 4)
        }
      }
    }

    internal static func denseGemmM432x32KernelName(for fmtCode: UInt32) -> String? {
      switch fmtCode {
      case 0: return "gemm_m4_32x32_f32"
      case 1: return "gemm_m4_32x32_f16"
      case 2: return "gemm_m4_32x32_bf16"
      case 3: return "gemm_m4_32x32_q8_0"
      case 4: return "gemm_m4_32x32_q4_k"
      case 5: return "gemm_m4_32x32_q5_k"
      case 6: return "gemm_m4_32x32_q6_k"
      default: return nil
      }
    }

    internal static func denseGemmM4KernelNames(for fmtCode: UInt32) -> (
      bm64: String, bm32: String
    )? {
      switch fmtCode {
      case 0: return ("gemm_m4_64_f32", "gemm_m4_32_f32")
      case 1: return ("gemm_m4_64_f16", "gemm_m4_32_f16")
      case 2: return ("gemm_m4_64_bf16", "gemm_m4_32_bf16")
      case 3: return ("gemm_m4_64_q8_0", "gemm_m4_32_q8_0")
      case 4: return ("gemm_m4_64_q4_k", "gemm_m4_32_q4_k")
      case 5: return ("gemm_m4_64_q5_k", "gemm_m4_32_q5_k")
      case 6: return ("gemm_m4_64_q6_k", "gemm_m4_32_q6_k")
      case 9: return ("gemm_m4_64_iq4_nl", "gemm_m4_32_iq4_nl")
      case 10: return ("gemm_m4_64_iq4_xs", "gemm_m4_32_iq4_xs")
      case 13: return ("gemm_m4_64_iq2_s", "gemm_m4_32_iq2_s")
      case 14: return ("gemm_m4_64_iq3_xxs", "gemm_m4_32_iq3_xxs")
      case 15: return ("gemm_m4_64_iq3_s", "gemm_m4_32_iq3_s")
      default: return nil
      }
    }

    internal static func moeGemmM4KernelNames(for fmtCode: UInt32, bm: Int) -> (
      gu: String, dn: String
    )? {
      let sz = "\(bm)"
      switch fmtCode {
      case 0: return ("moe_gu_m4_\(sz)_f32", "moe_dn_m4_\(sz)_f32")
      case 1: return ("moe_gu_m4_\(sz)_f16", "moe_dn_m4_\(sz)_f16")
      case 2: return ("moe_gu_m4_\(sz)_bf16", "moe_dn_m4_\(sz)_bf16")
      case 3: return ("moe_gu_m4_\(sz)_q8_0", "moe_dn_m4_\(sz)_q8_0")
      case 4: return ("moe_gu_m4_\(sz)_q4_k", "moe_dn_m4_\(sz)_q4_k")
      case 5: return ("moe_gu_m4_\(sz)_q5_k", "moe_dn_m4_\(sz)_q5_k")
      case 6: return ("moe_gu_m4_\(sz)_q6_k", "moe_dn_m4_\(sz)_q6_k")
      case 9: return ("moe_gu_m4_\(sz)_iq4_nl", "moe_dn_m4_\(sz)_iq4_nl")
      case 10: return ("moe_gu_m4_\(sz)_iq4_xs", "moe_dn_m4_\(sz)_iq4_xs")
      case 13: return ("moe_gu_m4_\(sz)_iq2_s", "moe_dn_m4_\(sz)_iq2_s")
      case 14: return ("moe_gu_m4_\(sz)_iq3_xxs", "moe_dn_m4_\(sz)_iq3_xxs")
      case 15: return ("moe_gu_m4_\(sz)_iq3_s", "moe_dn_m4_\(sz)_iq3_s")
      default: return nil
      }
    }

    internal static func denseGemmKernelName(for fmtCode: UInt32) -> String? {
      switch fmtCode {
      case 0: return "gemm_sg_f32"
      case 1: return "gemm_sg_f16"
      case 2: return "gemm_sg_bf16"
      case 3: return "gemm_sg_q8_0"
      case 4: return "gemm_sg_q4_k"
      case 5: return "gemm_sg_q5_k"
      case 6: return "gemm_sg_q6_k"
      case 9: return "gemm_sg_iq4_nl"
      case 10: return "gemm_sg_iq4_xs"
      case 13: return "gemm_sg_iq2_s"
      case 14: return "gemm_sg_iq3_xxs"
      case 15: return "gemm_sg_iq3_s"
      default: return nil
      }
    }

    internal static func moeGemmKernelNames(for fmtCode: UInt32) -> (gu: String, dn: String)? {
      switch fmtCode {
      case 0: return ("moe_gu_sg_f32", "moe_dn_sg_f32")
      case 1: return ("moe_gu_sg_f16", "moe_dn_sg_f16")
      case 2: return ("moe_gu_sg_bf16", "moe_dn_sg_bf16")
      case 3: return ("moe_gu_sg_q8_0", "moe_dn_sg_q8_0")
      case 4: return ("moe_gu_sg_q4_k", "moe_dn_sg_q4_k")
      case 5: return ("moe_gu_sg_q5_k", "moe_dn_sg_q5_k")
      case 6: return ("moe_gu_sg_q6_k", "moe_dn_sg_q6_k")
      case 9: return ("moe_gu_sg_iq4_nl", "moe_dn_sg_iq4_nl")
      case 10: return ("moe_gu_sg_iq4_xs", "moe_dn_sg_iq4_xs")
      case 13: return ("moe_gu_sg_iq2_s", "moe_dn_sg_iq2_s")
      case 14: return ("moe_gu_sg_iq3_xxs", "moe_dn_sg_iq3_xxs")
      case 15: return ("moe_gu_sg_iq3_s", "moe_dn_sg_iq3_s")
      default: return nil
      }
    }

    internal func linearGateUpSiLU(
      input: TensorView,
      gateWeight: MatrixWeightView,
      upWeight: MatrixWeightView,
      output: TensorView
    ) throws {
      try requireFloat32(input, operation: "linearGateUpSiLU.input")
      try requireFloat32(output, operation: "linearGateUpSiLU.output")
      let inF = gateWeight.inFeatures
      let outF = gateWeight.outFeatures
      let rows = input.shape.elementCount / inF
      if rows == 0 || outF == 0 { return }
      guard let gFmt = Self.formatCode(for: gateWeight.quantFormat),
        let uFmt = Self.formatCode(for: upWeight.quantFormat)
      else {
        let gBuf = try allocateTensor(shape: output.shape)
        let uBuf = try allocateTensor(shape: output.shape)
        defer {
          release(gBuf.buffer)
          release(uBuf.buffer)
        }
        try linear(input: input, weight: gateWeight, output: gBuf)
        try linear(input: input, weight: upWeight, output: uBuf)
        try siluMul(gate: gBuf, up: uBuf, output: output)
        return
      }
      let gRowBytes = try gateWeight.quantFormat.byteCount(forElementCount: inF)
      let uRowBytes = try upWeight.quantFormat.byteCount(forElementCount: inF)
      let xA = try device.lookupAllocation(input.buffer)
      let gA = try device.lookupAllocation(gateWeight.buffer)
      let uA = try device.lookupAllocation(upWeight.buffer)
      let yA = try device.lookupAllocation(output.buffer)
      struct DenseGateUpParams {
        var rows: UInt32
        var outFeatures: UInt32
        var inFeatures: UInt32
        var gateRowByteSize: UInt32
        var upRowByteSize: UInt32
        var gateFormatCode: UInt32
        var upFormatCode: UInt32
        var xOffset: UInt32
        var gateByteOffset: UInt32
        var upByteOffset: UInt32
        var yOffset: UInt32
      }
      var pc = DenseGateUpParams(
        rows: UInt32(rows),
        outFeatures: UInt32(outF),
        inFeatures: UInt32(inF),
        gateRowByteSize: UInt32(gRowBytes),
        upRowByteSize: UInt32(uRowBytes),
        gateFormatCode: gFmt,
        upFormatCode: uFmt,
        xOffset: UInt32(input.byteOffset / 4),
        gateByteOffset: UInt32(gateWeight.byteOffset),
        upByteOffset: UInt32(upWeight.byteOffset),
        yOffset: UInt32(output.byteOffset / 4)
      )
      if gFmt == uFmt {
        let specName: String? =
          switch gFmt {
          case 3: "linear_gu_silu_q8_0"
          case 4: "linear_gu_silu_q4_k"
          case 5: "linear_gu_silu_q5_k"
          case 6: "linear_gu_silu_q6_k"
          default: nil
          }
        if let specName {
          let pso = try pipelines.pipeline(named: specName)
          try device.encodeCompute(
            label: "linear_gate_up_silu",
            pipeline: pso,
            gridGroups: MTLSize(width: (outF + 7) / 8, height: rows, depth: 1),
            threadgroupSize: MTLSize(width: 128, height: 1, depth: 1),
            touchedIDs: [
              input.buffer.id, gateWeight.buffer.id, upWeight.buffer.id, output.buffer.id,
            ],
            readIDs: [input.buffer.id, gateWeight.buffer.id, upWeight.buffer.id],
            writeIDs: [output.buffer.id]
          ) { enc in
            enc.setBuffer(xA.mtlBuffer, offset: 0, index: 0)
            enc.setBuffer(gA.mtlBuffer, offset: 0, index: 1)
            enc.setBuffer(uA.mtlBuffer, offset: 0, index: 2)
            enc.setBuffer(yA.mtlBuffer, offset: 0, index: 3)
            enc.setBytes(&pc, length: MemoryLayout<DenseGateUpParams>.stride, index: 4)
          }
          return
        }
      }
      let pso = try pipelines.pipeline(named: "linear_gate_up_silu_f32")
      try device.encodeCompute(
        label: "linear_gate_up_silu",
        pipeline: pso,
        gridGroups: MTLSize(width: (outF + 3) / 4, height: rows, depth: 1),
        threadgroupSize: MTLSize(width: 128, height: 1, depth: 1),
        touchedIDs: [
          input.buffer.id, gateWeight.buffer.id, upWeight.buffer.id, output.buffer.id,
        ]
      ) { enc in
        enc.setBuffer(xA.mtlBuffer, offset: 0, index: 0)
        enc.setBuffer(gA.mtlBuffer, offset: 0, index: 1)
        enc.setBuffer(uA.mtlBuffer, offset: 0, index: 2)
        enc.setBuffer(yA.mtlBuffer, offset: 0, index: 3)
        enc.setBuffer(device.iqGridBuffer, offset: 0, index: 4)
        enc.setBytes(&pc, length: MemoryLayout<DenseGateUpParams>.stride, index: 5)
      }
    }

    private func dispatchUnary(
      input: TensorView,
      output: TensorView,
      op: UInt32,
      p0: Float = 0,
      p1: Float = 0,
      label: String
    ) throws {
      try requireFloat32(input, operation: "\(label).input")
      try requireFloat32(output, operation: "\(label).output")
      let count = input.shape.elementCount
      guard count == output.shape.elementCount else {
        throw BackendError.shapeMismatch(
          operation: label, expected: "\(input.shape)", actual: "\(output.shape)"
        )
      }
      if count == 0 { return }
      let xAlloc = try device.lookupAllocation(input.buffer)
      let yAlloc = try device.lookupAllocation(output.buffer)
      struct UnaryParams {
        var count: UInt32
        var op: UInt32
        var p0: Float
        var p1: Float
        var xOffset: UInt32
        var yOffset: UInt32
      }
      var pc = UnaryParams(
        count: UInt32(count),
        op: op,
        p0: p0,
        p1: p1,
        xOffset: UInt32(input.byteOffset / 4),
        yOffset: UInt32(output.byteOffset / 4)
      )
      let pso = try pipelines.pipeline(named: "elementwise_unary_f32")
      try device.encodeCompute(
        label: label,
        pipeline: pso,
        gridGroups: MTLSize(width: (count + 255) / 256, height: 1, depth: 1),
        threadgroupSize: MTLSize(width: 256, height: 1, depth: 1),
        touchedIDs: [input.buffer.id, output.buffer.id]
      ) { enc in
        enc.setBuffer(xAlloc.mtlBuffer, offset: 0, index: 0)
        enc.setBuffer(yAlloc.mtlBuffer, offset: 0, index: 1)
        enc.setBytes(&pc, length: MemoryLayout<UnaryParams>.stride, index: 2)
      }
    }

    private func dispatchBinary(
      lhs: TensorView,
      rhs: TensorView,
      output: TensorView,
      op: UInt32,
      scale: Float = 1.0,
      label: String
    ) throws {
      try requireFloat32(lhs, operation: "\(label).lhs")
      try requireFloat32(rhs, operation: "\(label).rhs")
      try requireFloat32(output, operation: "\(label).output")
      let count = lhs.shape.elementCount
      guard count == rhs.shape.elementCount, count == output.shape.elementCount else {
        throw BackendError.shapeMismatch(
          operation: label, expected: "\(lhs.shape)", actual: "\(rhs.shape) / \(output.shape)"
        )
      }
      if count == 0 { return }
      let aAlloc = try device.lookupAllocation(lhs.buffer)
      let bAlloc = try device.lookupAllocation(rhs.buffer)
      let yAlloc = try device.lookupAllocation(output.buffer)
      struct BinaryParams {
        var count: UInt32
        var op: UInt32
        var scale: Float
        var aOffset: UInt32
        var bOffset: UInt32
        var yOffset: UInt32
      }
      var pc = BinaryParams(
        count: UInt32(count),
        op: op,
        scale: scale,
        aOffset: UInt32(lhs.byteOffset / 4),
        bOffset: UInt32(rhs.byteOffset / 4),
        yOffset: UInt32(output.byteOffset / 4)
      )
      let pso = try pipelines.pipeline(named: "elementwise_binary_f32")
      try device.encodeCompute(
        label: label,
        pipeline: pso,
        gridGroups: MTLSize(width: (count + 255) / 256, height: 1, depth: 1),
        threadgroupSize: MTLSize(width: 256, height: 1, depth: 1),
        touchedIDs: [lhs.buffer.id, rhs.buffer.id, output.buffer.id]
      ) { enc in
        enc.setBuffer(aAlloc.mtlBuffer, offset: 0, index: 0)
        enc.setBuffer(bAlloc.mtlBuffer, offset: 0, index: 1)
        enc.setBuffer(yAlloc.mtlBuffer, offset: 0, index: 2)
        enc.setBytes(&pc, length: MemoryLayout<BinaryParams>.stride, index: 3)
      }
    }

    public func silu(input: TensorView, output: TensorView) throws {
      try dispatchUnary(input: input, output: output, op: 0, label: "silu")
    }

    public func sigmoid(input: TensorView, output: TensorView) throws {
      try dispatchUnary(input: input, output: output, op: 1, label: "sigmoid")
    }

    public func elementwiseScale(input: TensorView, scale: Float, output: TensorView) throws {
      try dispatchUnary(input: input, output: output, op: 2, p0: scale, label: "elementwiseScale")
    }

    public func scaledSilu(input: TensorView, scale: Float, output: TensorView) throws {
      try dispatchUnary(input: input, output: output, op: 3, p0: scale, label: "scaledSilu")
    }

    public func scaledSigmoidScale(
      input: TensorView,
      preScale: Float,
      postScale: Float,
      output: TensorView
    ) throws {
      try dispatchUnary(
        input: input, output: output, op: 4, p0: preScale, p1: postScale,
        label: "scaledSigmoidScale"
      )
    }

    public func elementwiseAdd(lhs: TensorView, rhs: TensorView, output: TensorView) throws {
      try dispatchBinary(lhs: lhs, rhs: rhs, output: output, op: 0, label: "elementwiseAdd")
    }

    public func elementwiseMul(lhs: TensorView, rhs: TensorView, output: TensorView) throws {
      try dispatchBinary(lhs: lhs, rhs: rhs, output: output, op: 1, label: "elementwiseMul")
    }

    public func siluMul(gate: TensorView, up: TensorView, output: TensorView) throws {
      try dispatchBinary(lhs: gate, rhs: up, output: output, op: 2, label: "siluMul")
    }

    public func sigmoidMul(lhs: TensorView, gate: TensorView, output: TensorView) throws {
      try dispatchBinary(lhs: lhs, rhs: gate, output: output, op: 3, label: "sigmoidMul")
    }

    public func elementwiseAddScaled(
      lhs: TensorView,
      rhs: TensorView,
      scale: Float,
      output: TensorView
    ) throws {
      try dispatchBinary(
        lhs: lhs, rhs: rhs, output: output, op: 4, scale: scale, label: "elementwiseAddScaled"
      )
    }

    public func softmax(input: TensorView, output: TensorView) throws {
      try requireFloat32(input, operation: "softmax.input")
      try requireFloat32(output, operation: "softmax.output")
      guard input.shape == output.shape, let cols = input.shape.dimensions.last, cols > 0 else {
        throw BackendError.shapeMismatch(
          operation: "softmax", expected: "\(input.shape)", actual: "\(output.shape)"
        )
      }
      let rows = input.shape.elementCount / cols
      let xAlloc = try device.lookupAllocation(input.buffer)
      let yAlloc = try device.lookupAllocation(output.buffer)
      struct SoftmaxParams {
        var rows: UInt32
        var cols: UInt32
        var xOffset: UInt32
        var yOffset: UInt32
      }
      var pc = SoftmaxParams(
        rows: UInt32(rows),
        cols: UInt32(cols),
        xOffset: UInt32(input.byteOffset / 4),
        yOffset: UInt32(output.byteOffset / 4)
      )
      let pso = try pipelines.pipeline(named: "softmax_f32")
      try device.encodeCompute(
        label: "softmax",
        pipeline: pso,
        gridGroups: MTLSize(width: rows, height: 1, depth: 1),
        threadgroupSize: MTLSize(width: 256, height: 1, depth: 1),
        touchedIDs: [input.buffer.id, output.buffer.id]
      ) { enc in
        enc.setBuffer(xAlloc.mtlBuffer, offset: 0, index: 0)
        enc.setBuffer(yAlloc.mtlBuffer, offset: 0, index: 1)
        enc.setBytes(&pc, length: MemoryLayout<SoftmaxParams>.stride, index: 2)
      }
    }

    public func applyPartialRoPE(
      tensor: TensorView,
      positions: [Int],
      rotaryDim: Int,
      ropeTheta: Double,
      output: TensorView
    ) throws {
      try requireFloat32(tensor, operation: "applyPartialRoPE.tensor")
      try requireFloat32(output, operation: "applyPartialRoPE.output")
      guard tensor.shape.rank == 3, tensor.shape == output.shape else {
        throw BackendError.shapeMismatch(
          operation: "applyPartialRoPE", expected: "3D matching shapes",
          actual: "\(tensor.shape) vs \(output.shape)"
        )
      }
      let seqLen = tensor.shape.dimensions[0]
      let numHeads = tensor.shape.dimensions[1]
      let headDim = tensor.shape.dimensions[2]
      guard positions.count == seqLen else {
        throw BackendError.shapeMismatch(
          operation: "applyPartialRoPE.positions", expected: "\(seqLen)",
          actual: "\(positions.count)"
        )
      }
      if seqLen == 0 || numHeads == 0 || headDim == 0 { return }

      let posU32 = positions.map { Int32($0) }
      let posBuf = try allocate(bytes: posU32.count * 4, usage: .storage)
      defer { release(posBuf) }
      try posU32.withUnsafeBytes { try upload($0, to: posBuf, offset: 0) }

      let xAlloc = try device.lookupAllocation(tensor.buffer)
      let pAlloc = try device.lookupAllocation(posBuf)
      let yAlloc = try device.lookupAllocation(output.buffer)
      struct PartialRoPEParams {
        var seqLen: UInt32
        var numHeads: UInt32
        var headDim: UInt32
        var rotaryDim: UInt32
        var logRopeTheta: Float
        var xOffset: UInt32
        var yOffset: UInt32
      }
      var pc = PartialRoPEParams(
        seqLen: UInt32(seqLen),
        numHeads: UInt32(numHeads),
        headDim: UInt32(headDim),
        rotaryDim: UInt32(rotaryDim),
        logRopeTheta: Float(log(ropeTheta)),
        xOffset: UInt32(tensor.byteOffset / 4),
        yOffset: UInt32(output.byteOffset / 4)
      )
      let pso = try pipelines.pipeline(named: "partial_rope_f32")
      try device.encodeCompute(
        label: "partial_rope",
        pipeline: pso,
        gridGroups: MTLSize(width: (headDim + 63) / 64, height: numHeads, depth: seqLen),
        threadgroupSize: MTLSize(width: 64, height: 1, depth: 1),
        touchedIDs: [tensor.buffer.id, posBuf.id, output.buffer.id]
      ) { enc in
        enc.setBuffer(xAlloc.mtlBuffer, offset: 0, index: 0)
        enc.setBuffer(pAlloc.mtlBuffer, offset: 0, index: 1)
        enc.setBuffer(yAlloc.mtlBuffer, offset: 0, index: 2)
        enc.setBytes(&pc, length: MemoryLayout<PartialRoPEParams>.stride, index: 3)
      }
    }

    public func embeddingLookup(
      table: TensorView,
      tokenIds: [Int],
      output: TensorView
    ) throws {
      try requireFloat32(output, operation: "embeddingLookup.output")
      guard table.shape.rank == 2 else {
        throw BackendError.shapeMismatch(
          operation: "embeddingLookup.table", expected: "rank 2", actual: "\(table.shape)"
        )
      }
      let vocabSize = table.shape.dimensions[0]
      let hiddenSize = table.shape.dimensions[1]
      let seqLen = tokenIds.count
      if seqLen == 0 { return }
      for tok in tokenIds {
        guard tok >= 0 && tok < vocabSize else {
          throw BackendError.outOfBoundsAccess(offset: tok, length: 1, capacity: vocabSize)
        }
      }
      let tDType = try Self.dtypeCode(table.dtype)
      let idsU32 = tokenIds.map { UInt32($0) }
      let idBuf = try allocate(bytes: idsU32.count * 4, usage: .storage)
      defer { release(idBuf) }
      try idsU32.withUnsafeBytes { try upload($0, to: idBuf, offset: 0) }

      let tAlloc = try device.lookupAllocation(table.buffer)
      let idAlloc = try device.lookupAllocation(idBuf)
      let yAlloc = try device.lookupAllocation(output.buffer)
      struct EmbedParams {
        var seqLen: UInt32
        var hiddenSize: UInt32
        var tableDType: UInt32
        var tableByteOffset: UInt32
        var yOffset: UInt32
      }
      var pc = EmbedParams(
        seqLen: UInt32(seqLen),
        hiddenSize: UInt32(hiddenSize),
        tableDType: tDType,
        tableByteOffset: UInt32(table.byteOffset),
        yOffset: UInt32(output.byteOffset / 4)
      )
      let pso = try pipelines.pipeline(named: "embedding_lookup_f32")
      try device.encodeCompute(
        label: "embedding_lookup",
        pipeline: pso,
        gridGroups: MTLSize(width: (hiddenSize + 255) / 256, height: seqLen, depth: 1),
        threadgroupSize: MTLSize(width: 256, height: 1, depth: 1),
        touchedIDs: [table.buffer.id, idBuf.id, output.buffer.id]
      ) { enc in
        enc.setBuffer(tAlloc.mtlBuffer, offset: 0, index: 0)
        enc.setBuffer(idAlloc.mtlBuffer, offset: 0, index: 1)
        enc.setBuffer(yAlloc.mtlBuffer, offset: 0, index: 2)
        enc.setBytes(&pc, length: MemoryLayout<EmbedParams>.stride, index: 3)
      }
    }

    public func quantizedEmbeddingLookup(
      table: MatrixWeightView,
      tokenIds: [Int],
      output: TensorView
    ) throws {
      try requireFloat32(output, operation: "quantizedEmbeddingLookup.output")
      let seqLen = tokenIds.count
      if seqLen == 0 { return }
      guard let fmtCode = Self.formatCode(for: table.quantFormat), fmtCode >= 3 && fmtCode <= 10
      else {
        throw BackendError.unsupportedQuantFormat(
          operation: "quantizedEmbeddingLookup", format: table.quantFormat
        )
      }
      for tok in tokenIds {
        guard tok >= 0 && tok < table.outFeatures else {
          throw BackendError.outOfBoundsAccess(offset: tok, length: 1, capacity: table.outFeatures)
        }
      }
      let rowBytes = try table.quantFormat.byteCount(forElementCount: table.inFeatures)
      let idsU32 = tokenIds.map { UInt32($0) }
      let idBuf = try allocate(bytes: idsU32.count * 4, usage: .storage)
      defer { release(idBuf) }
      try idsU32.withUnsafeBytes { try upload($0, to: idBuf, offset: 0) }

      let tAlloc = try device.lookupAllocation(table.buffer)
      let idAlloc = try device.lookupAllocation(idBuf)
      let yAlloc = try device.lookupAllocation(output.buffer)
      struct QuantEmbedParams {
        var seqLen: UInt32
        var hiddenSize: UInt32
        var formatCode: UInt32
        var rowByteSize: UInt32
        var tableByteOffset: UInt32
        var yOffset: UInt32
      }
      var pc = QuantEmbedParams(
        seqLen: UInt32(seqLen),
        hiddenSize: UInt32(table.inFeatures),
        formatCode: fmtCode,
        rowByteSize: UInt32(rowBytes),
        tableByteOffset: UInt32(table.byteOffset),
        yOffset: UInt32(output.byteOffset / 4)
      )
      let pso = try pipelines.pipeline(named: "quantized_embedding_lookup_f32")
      try device.encodeCompute(
        label: "quantized_embedding_lookup",
        pipeline: pso,
        gridGroups: MTLSize(width: (table.inFeatures + 255) / 256, height: seqLen, depth: 1),
        threadgroupSize: MTLSize(width: 256, height: 1, depth: 1),
        touchedIDs: [table.buffer.id, idBuf.id, output.buffer.id]
      ) { enc in
        enc.setBuffer(tAlloc.mtlBuffer, offset: 0, index: 0)
        enc.setBuffer(idAlloc.mtlBuffer, offset: 0, index: 1)
        enc.setBuffer(yAlloc.mtlBuffer, offset: 0, index: 2)
        enc.setBytes(&pc, length: MemoryLayout<QuantEmbedParams>.stride, index: 3)
      }
    }

    // MARK: - Split / Gather / Scatter / Scale / KV Append

    public func splitLastDim(
      input: TensorView,
      firstCols: Int,
      first: TensorView,
      second: TensorView
    ) throws {
      try splitLastDim(
        input: input, firstCols: firstCols, firstSiluScale: 0, first: first, second: second
      )
    }

    public func splitLastDim(
      input: TensorView,
      firstCols: Int,
      firstSiluScale: Float,
      first: TensorView,
      second: TensorView
    ) throws {
      try requireFloat32(input, operation: "splitLastDim.input")
      try requireFloat32(first, operation: "splitLastDim.first")
      try requireFloat32(second, operation: "splitLastDim.second")
      guard let totalCols = input.shape.dimensions.last, totalCols > firstCols, firstCols > 0 else {
        throw BackendError.shapeMismatch(
          operation: "splitLastDim", expected: "cols > \(firstCols)", actual: "\(input.shape)"
        )
      }
      let rows = input.shape.elementCount / totalCols
      let secondCols = totalCols - firstCols
      if rows == 0 { return }
      let inAlloc = try device.lookupAllocation(input.buffer)
      let fAlloc = try device.lookupAllocation(first.buffer)
      let sAlloc = try device.lookupAllocation(second.buffer)
      struct SplitLastDimParams {
        var rows: UInt32
        var totalCols: UInt32
        var firstCols: UInt32
        var secondCols: UInt32
        var firstSiluScale: Float
        var inOffset: UInt32
        var firstOffset: UInt32
        var secondOffset: UInt32
      }
      var pc = SplitLastDimParams(
        rows: UInt32(rows),
        totalCols: UInt32(totalCols),
        firstCols: UInt32(firstCols),
        secondCols: UInt32(secondCols),
        firstSiluScale: firstSiluScale,
        inOffset: UInt32(input.byteOffset / 4),
        firstOffset: UInt32(first.byteOffset / 4),
        secondOffset: UInt32(second.byteOffset / 4)
      )
      let pso = try pipelines.pipeline(named: "split_last_dim_f32")
      try device.encodeCompute(
        label: "split_last_dim",
        pipeline: pso,
        gridGroups: MTLSize(width: (totalCols + 255) / 256, height: rows, depth: 1),
        threadgroupSize: MTLSize(width: 256, height: 1, depth: 1),
        touchedIDs: [input.buffer.id, first.buffer.id, second.buffer.id]
      ) { enc in
        enc.setBuffer(inAlloc.mtlBuffer, offset: 0, index: 0)
        enc.setBuffer(fAlloc.mtlBuffer, offset: 0, index: 1)
        enc.setBuffer(sAlloc.mtlBuffer, offset: 0, index: 2)
        enc.setBytes(&pc, length: MemoryLayout<SplitLastDimParams>.stride, index: 3)
      }
    }

    public func splitLastDim4(
      input: TensorView,
      first: TensorView,
      second: TensorView,
      third: TensorView,
      fourth: TensorView
    ) throws {
      try requireFloat32(input, operation: "splitLastDim4.input")
      guard let totalCols = input.shape.dimensions.last,
        let c0 = first.shape.dimensions.last,
        let c1 = second.shape.dimensions.last,
        let c2 = third.shape.dimensions.last,
        let c3 = fourth.shape.dimensions.last,
        c0 + c1 + c2 + c3 == totalCols
      else {
        throw BackendError.shapeMismatch(
          operation: "splitLastDim4", expected: "sum == lastDim", actual: "\(input.shape)"
        )
      }
      let rows = input.shape.elementCount / totalCols
      if rows == 0 { return }
      let inAlloc = try device.lookupAllocation(input.buffer)
      let a0 = try device.lookupAllocation(first.buffer)
      let a1 = try device.lookupAllocation(second.buffer)
      let a2 = try device.lookupAllocation(third.buffer)
      let a3 = try device.lookupAllocation(fourth.buffer)
      struct SplitLastDim4Params {
        var rows: UInt32
        var totalCols: UInt32
        var c0: UInt32
        var c1: UInt32
        var c2: UInt32
        var c3: UInt32
        var inOffset: UInt32
        var o0: UInt32
        var o1: UInt32
        var o2: UInt32
        var o3: UInt32
      }
      var pc = SplitLastDim4Params(
        rows: UInt32(rows),
        totalCols: UInt32(totalCols),
        c0: UInt32(c0),
        c1: UInt32(c1),
        c2: UInt32(c2),
        c3: UInt32(c3),
        inOffset: UInt32(input.byteOffset / 4),
        o0: UInt32(first.byteOffset / 4),
        o1: UInt32(second.byteOffset / 4),
        o2: UInt32(third.byteOffset / 4),
        o3: UInt32(fourth.byteOffset / 4)
      )
      let pso = try pipelines.pipeline(named: "split_last_dim4_f32")
      try device.encodeCompute(
        label: "split_last_dim4",
        pipeline: pso,
        gridGroups: MTLSize(width: (totalCols + 255) / 256, height: rows, depth: 1),
        threadgroupSize: MTLSize(width: 256, height: 1, depth: 1),
        touchedIDs: [
          input.buffer.id, first.buffer.id, second.buffer.id, third.buffer.id, fourth.buffer.id,
        ]
      ) { enc in
        enc.setBuffer(inAlloc.mtlBuffer, offset: 0, index: 0)
        enc.setBuffer(a0.mtlBuffer, offset: 0, index: 1)
        enc.setBuffer(a1.mtlBuffer, offset: 0, index: 2)
        enc.setBuffer(a2.mtlBuffer, offset: 0, index: 3)
        enc.setBuffer(a3.mtlBuffer, offset: 0, index: 4)
        enc.setBytes(&pc, length: MemoryLayout<SplitLastDim4Params>.stride, index: 5)
      }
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
      let headCount = qOut.shape.elementCount / headDim
      if headCount == 0 || headDim == 0 { return }
      let inAlloc = try device.lookupAllocation(qGate.buffer)
      let qAlloc = try device.lookupAllocation(qOut.buffer)
      let gAlloc = try device.lookupAllocation(gateOut.buffer)
      struct SplitQGateParams {
        var headCount: UInt32
        var headDim: UInt32
        var qGateOffset: UInt32
        var qOffset: UInt32
        var gateOffset: UInt32
      }
      var pc = SplitQGateParams(
        headCount: UInt32(headCount),
        headDim: UInt32(headDim),
        qGateOffset: UInt32(qGate.byteOffset / 4),
        qOffset: UInt32(qOut.byteOffset / 4),
        gateOffset: UInt32(gateOut.byteOffset / 4)
      )
      let pso = try pipelines.pipeline(named: "split_q_gate_f32")
      try device.encodeCompute(
        label: "split_q_gate",
        pipeline: pso,
        gridGroups: MTLSize(width: (headDim + 127) / 128, height: headCount, depth: 1),
        threadgroupSize: MTLSize(width: 128, height: 1, depth: 1),
        touchedIDs: [qGate.buffer.id, qOut.buffer.id, gateOut.buffer.id]
      ) { enc in
        enc.setBuffer(inAlloc.mtlBuffer, offset: 0, index: 0)
        enc.setBuffer(qAlloc.mtlBuffer, offset: 0, index: 1)
        enc.setBuffer(gAlloc.mtlBuffer, offset: 0, index: 2)
        enc.setBytes(&pc, length: MemoryLayout<SplitQGateParams>.stride, index: 3)
      }
    }

    public func copyTensorSlice(
      srcK: TensorView,
      srcV: TensorView?,
      dstK: DeviceBuffer,
      dstV: DeviceBuffer?,
      dstElementOffset: Int,
      dstDType: DType
    ) throws {
      let count = srcK.shape.elementCount
      if count == 0 { return }
      let hasV = (srcV != nil && dstV != nil)

      // 同一 DType 間（KV キャッシュ拡張時の F16->F16 / Q8->Q8 / F32->F32 コピー等）は
      // ハードウェア Blit コピーで高速かつ型安全に転送する。
      if srcK.dtype == dstDType {
        let headDim = srcK.shape.dimensions.last ?? count
        let byteCount: Int
        let dstByteOffset: Int
        switch dstDType {
        case .float32:
          byteCount = count * 4
          dstByteOffset = dstElementOffset * 4
        case .float16, .bfloat16:
          byteCount = count * 2
          dstByteOffset = dstElementOffset * 2
        case .int8:
          let blocksPerRow = headDim / 32
          let scaleBytes = (blocksPerRow * 2 + 15) & ~15
          let rowStride = headDim + scaleBytes
          byteCount = (count / headDim) * rowStride
          dstByteOffset = (dstElementOffset / headDim) * rowStride
        default:
          throw BackendError.unsupportedDType(
            operation: "copyTensorSlice.dstDType", dtype: dstDType)
        }
        try device.copyBuffer(
          from: srcK.buffer,
          sourceOffset: srcK.byteOffset,
          to: dstK,
          destinationOffset: dstByteOffset,
          byteCount: byteCount
        )
        if hasV, let srcV, let dstV {
          try device.copyBuffer(
            from: srcV.buffer,
            sourceOffset: srcV.byteOffset,
            to: dstV,
            destinationOffset: dstByteOffset,
            byteCount: byteCount
          )
        }
        return
      }

      try requireFloat32(srcK, operation: "copyTensorSlice.srcK")
      let skAlloc = try device.lookupAllocation(srcK.buffer)
      let svAlloc = hasV ? try device.lookupAllocation(srcV!.buffer) : skAlloc
      let dkAlloc = try device.lookupAllocation(dstK)
      let dvAlloc = hasV ? try device.lookupAllocation(dstV!) : dkAlloc
      let headDim = srcK.shape.dimensions.last ?? count
      let dTypeCode: UInt32
      switch dstDType {
      case .float32: dTypeCode = 0
      case .float16: dTypeCode = 1
      case .int8: dTypeCode = 2
      default:
        throw BackendError.unsupportedDType(operation: "copyTensorSlice.dstDType", dtype: dstDType)
      }
      struct KVAppendParams {
        var count: UInt32
        var hasV: UInt32
        var dstDType: UInt32
        var headDim: UInt32
        var srcKOffset: UInt32
        var srcVOffset: UInt32
        var dstElementOffset: UInt32
      }
      var pc = KVAppendParams(
        count: UInt32(count),
        hasV: hasV ? 1 : 0,
        dstDType: dTypeCode,
        headDim: UInt32(headDim),
        srcKOffset: UInt32(srcK.byteOffset / 4),
        srcVOffset: UInt32((srcV?.byteOffset ?? 0) / 4),
        dstElementOffset: UInt32(dstElementOffset)
      )
      var touched = [srcK.buffer.id, dstK.id]
      if hasV {
        touched.append(srcV!.buffer.id)
        touched.append(dstV!.id)
      }
      if dTypeCode == 2 {
        let totalRows = count / headDim
        let blocksPerRow = headDim / 32
        let pso = try pipelines.pipeline(named: "kv_cache_append_q8")
        try device.encodeCompute(
          label: "kv_cache_append_q8",
          pipeline: pso,
          gridGroups: MTLSize(width: totalRows, height: blocksPerRow, depth: 1),
          threadgroupSize: MTLSize(width: 32, height: 1, depth: 1),
          touchedIDs: touched
        ) { enc in
          enc.setBuffer(skAlloc.mtlBuffer, offset: 0, index: 0)
          enc.setBuffer(svAlloc.mtlBuffer, offset: 0, index: 1)
          enc.setBuffer(dkAlloc.mtlBuffer, offset: 0, index: 2)
          enc.setBuffer(dvAlloc.mtlBuffer, offset: 0, index: 3)
          enc.setBytes(&pc, length: MemoryLayout<KVAppendParams>.stride, index: 4)
        }
      } else {
        let pso = try pipelines.pipeline(named: "kv_cache_append_f32_f16")
        try device.encodeCompute(
          label: "kv_cache_append",
          pipeline: pso,
          gridGroups: MTLSize(width: (count + 255) / 256, height: 1, depth: 1),
          threadgroupSize: MTLSize(width: 256, height: 1, depth: 1),
          touchedIDs: touched
        ) { enc in
          enc.setBuffer(skAlloc.mtlBuffer, offset: 0, index: 0)
          enc.setBuffer(svAlloc.mtlBuffer, offset: 0, index: 1)
          enc.setBuffer(dkAlloc.mtlBuffer, offset: 0, index: 2)
          enc.setBuffer(dvAlloc.mtlBuffer, offset: 0, index: 3)
          enc.setBytes(&pc, length: MemoryLayout<KVAppendParams>.stride, index: 4)
        }
      }
    }

    public func gatherRows(src: TensorView, rowIndices: [UInt32], dst: TensorView) throws {
      try requireFloat32(src, operation: "gatherRows.src")
      try requireFloat32(dst, operation: "gatherRows.dst")
      let numRows = rowIndices.count
      guard numRows > 0, let cols = src.shape.dimensions.last, cols > 0 else { return }
      let idxBuf = try allocate(bytes: numRows * 4, usage: .storage)
      defer { release(idxBuf) }
      try rowIndices.withUnsafeBytes { try upload($0, to: idxBuf, offset: 0) }
      let sAlloc = try device.lookupAllocation(src.buffer)
      let iAlloc = try device.lookupAllocation(idxBuf)
      let dAlloc = try device.lookupAllocation(dst.buffer)
      struct GatherScatterParams {
        var numRows: UInt32
        var cols: UInt32
        var srcOffset: UInt32
        var dstOffset: UInt32
      }
      var pc = GatherScatterParams(
        numRows: UInt32(numRows),
        cols: UInt32(cols),
        srcOffset: UInt32(src.byteOffset / 4),
        dstOffset: UInt32(dst.byteOffset / 4)
      )
      let pso = try pipelines.pipeline(named: "gather_rows_f32")
      try device.encodeCompute(
        label: "gather_rows",
        pipeline: pso,
        gridGroups: MTLSize(width: (cols + 255) / 256, height: numRows, depth: 1),
        threadgroupSize: MTLSize(width: 256, height: 1, depth: 1),
        touchedIDs: [src.buffer.id, idxBuf.id, dst.buffer.id]
      ) { enc in
        enc.setBuffer(sAlloc.mtlBuffer, offset: 0, index: 0)
        enc.setBuffer(iAlloc.mtlBuffer, offset: 0, index: 1)
        enc.setBuffer(dAlloc.mtlBuffer, offset: 0, index: 2)
        enc.setBytes(&pc, length: MemoryLayout<GatherScatterParams>.stride, index: 3)
      }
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
      guard numRows > 0, let cols = src.shape.dimensions.last, cols > 0 else { return }
      let idxBuf = try allocate(bytes: numRows * 4, usage: .storage)
      defer { release(idxBuf) }
      try rowIndices.withUnsafeBytes { try upload($0, to: idxBuf, offset: 0) }
      let wBuf = try allocate(bytes: weights.count * 4, usage: .storage)
      defer { release(wBuf) }
      try weights.withUnsafeBytes { try upload($0, to: wBuf, offset: 0) }

      let sAlloc = try device.lookupAllocation(src.buffer)
      let iAlloc = try device.lookupAllocation(idxBuf)
      let wAlloc = try device.lookupAllocation(wBuf)
      let dAlloc = try device.lookupAllocation(dst.buffer)
      struct GatherScatterParams {
        var numRows: UInt32
        var cols: UInt32
        var srcOffset: UInt32
        var dstOffset: UInt32
      }
      var pc = GatherScatterParams(
        numRows: UInt32(numRows),
        cols: UInt32(cols),
        srcOffset: UInt32(src.byteOffset / 4),
        dstOffset: UInt32(dst.byteOffset / 4)
      )
      let pso = try pipelines.pipeline(named: "scatter_add_weighted_rows_f32")
      try device.encodeCompute(
        label: "scatter_add_weighted_rows",
        pipeline: pso,
        gridGroups: MTLSize(width: (cols + 255) / 256, height: 1, depth: 1),
        threadgroupSize: MTLSize(width: 256, height: 1, depth: 1),
        touchedIDs: [src.buffer.id, idxBuf.id, wBuf.id, dst.buffer.id]
      ) { enc in
        enc.setBuffer(sAlloc.mtlBuffer, offset: 0, index: 0)
        enc.setBuffer(iAlloc.mtlBuffer, offset: 0, index: 1)
        enc.setBuffer(wAlloc.mtlBuffer, offset: 0, index: 2)
        enc.setBuffer(dAlloc.mtlBuffer, offset: 0, index: 3)
        enc.setBytes(&pc, length: MemoryLayout<GatherScatterParams>.stride, index: 4)
      }
    }

    public func scaleRows(src: TensorView, rowWeights: [Float], dst: TensorView) throws {
      let wBuf = try allocate(bytes: max(4, rowWeights.count * 4), usage: .storage)
      defer { release(wBuf) }
      try rowWeights.withUnsafeBytes { try upload($0, to: wBuf, offset: 0) }
      let wView = try TensorView(
        buffer: wBuf, shape: TensorShape([rowWeights.count]), dtype: .float32)
      try scaleRows(src: src, rowWeights: wView, dst: dst)
    }

    public func scaleRows(src: TensorView, rowWeights: TensorView, dst: TensorView) throws {
      try dispatchScaleRows(src: src, weights: rowWeights, dst: dst, applySigmoid: false)
    }

    public func sigmoidScaleRows(src: TensorView, rowLogits: TensorView, dst: TensorView) throws {
      try dispatchScaleRows(src: src, weights: rowLogits, dst: dst, applySigmoid: true)
    }

    private func dispatchScaleRows(
      src: TensorView,
      weights: TensorView,
      dst: TensorView,
      applySigmoid: Bool
    ) throws {
      try requireFloat32(src, operation: "scaleRows.src")
      try requireFloat32(weights, operation: "scaleRows.weights")
      try requireFloat32(dst, operation: "scaleRows.dst")
      guard let cols = src.shape.dimensions.last, cols > 0 else { return }
      let numRows = src.shape.elementCount / cols
      if numRows == 0 { return }
      let sAlloc = try device.lookupAllocation(src.buffer)
      let wAlloc = try device.lookupAllocation(weights.buffer)
      let dAlloc = try device.lookupAllocation(dst.buffer)
      struct ScaleRowsParams {
        var numRows: UInt32
        var cols: UInt32
        var applySigmoid: UInt32
        var srcOffset: UInt32
        var weightOffset: UInt32
        var dstOffset: UInt32
      }
      var pc = ScaleRowsParams(
        numRows: UInt32(numRows),
        cols: UInt32(cols),
        applySigmoid: applySigmoid ? 1 : 0,
        srcOffset: UInt32(src.byteOffset / 4),
        weightOffset: UInt32(weights.byteOffset / 4),
        dstOffset: UInt32(dst.byteOffset / 4)
      )
      let pso = try pipelines.pipeline(named: "scale_rows_f32")
      try device.encodeCompute(
        label: applySigmoid ? "sigmoid_scale_rows" : "scale_rows",
        pipeline: pso,
        gridGroups: MTLSize(width: (cols + 255) / 256, height: numRows, depth: 1),
        threadgroupSize: MTLSize(width: 256, height: 1, depth: 1),
        touchedIDs: [src.buffer.id, weights.buffer.id, dst.buffer.id]
      ) { enc in
        enc.setBuffer(sAlloc.mtlBuffer, offset: 0, index: 0)
        enc.setBuffer(wAlloc.mtlBuffer, offset: 0, index: 1)
        enc.setBuffer(dAlloc.mtlBuffer, offset: 0, index: 2)
        enc.setBytes(&pc, length: MemoryLayout<ScaleRowsParams>.stride, index: 3)
      }
    }
  }
#else
  public final class MetalBackend: ComputeBackend, @unchecked Sendable {
    public var capabilities: DeviceCapabilities {
      DeviceCapabilities(
        deviceName: "Metal (Unavailable)",
        vramBytes: 0,
        maxKernelTier: .baselineCompute
      )
    }

    public init(enableGPUTiming: Bool? = nil) throws {
      throw MetalError.unsupportedPlatform
    }

    public func allocate(bytes: Int, usage: BufferUsage) throws -> DeviceBuffer {
      throw MetalError.unsupportedPlatform
    }

    public func release(_ buffer: DeviceBuffer) {}

    public func upload(_ data: UnsafeRawBufferPointer, to buffer: DeviceBuffer, offset: Int) throws
    {
      throw MetalError.unsupportedPlatform
    }

    public func download(
      from buffer: DeviceBuffer,
      offset: Int,
      into dest: UnsafeMutableRawBufferPointer
    ) throws {
      throw MetalError.unsupportedPlatform
    }

    public func rmsNorm(
      input: TensorView,
      weight: TensorView,
      eps: Float,
      weightOffset: Float,
      groupSize: Int?,
      output: TensorView
    ) throws {
      throw MetalError.unsupportedPlatform
    }

    public func linear(input: TensorView, weight: MatrixWeightView, output: TensorView) throws {
      throw MetalError.unsupportedPlatform
    }

    public func silu(input: TensorView, output: TensorView) throws {
      throw MetalError.unsupportedPlatform
    }

    public func sigmoid(input: TensorView, output: TensorView) throws {
      throw MetalError.unsupportedPlatform
    }

    public func siluMul(gate: TensorView, up: TensorView, output: TensorView) throws {
      throw MetalError.unsupportedPlatform
    }

    public func softmax(input: TensorView, output: TensorView) throws {
      throw MetalError.unsupportedPlatform
    }

    public func elementwiseAdd(lhs: TensorView, rhs: TensorView, output: TensorView) throws {
      throw MetalError.unsupportedPlatform
    }

    public func elementwiseMul(lhs: TensorView, rhs: TensorView, output: TensorView) throws {
      throw MetalError.unsupportedPlatform
    }

    public func embeddingLookup(table: TensorView, tokenIds: [Int], output: TensorView) throws {
      throw MetalError.unsupportedPlatform
    }

    public func applyPartialRoPE(
      tensor: TensorView,
      positions: [Int],
      rotaryDim: Int,
      ropeTheta: Double,
      output: TensorView
    ) throws {
      throw MetalError.unsupportedPlatform
    }
  }
#endif
