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

// 数値精度の基準となる純 Swift 参照実装バックエンド。
// 全演算を FP32 累積で実行し、VulkanBackend の Golden 比較基準（Oracle）として機能する。
public final class CPUBackend: ComputeBackend, @unchecked Sendable {
  public static let backendTag = "cpu"

  public let capabilities: DeviceCapabilities

  private let lock = NSLock()
  private var nextBufferId: UInt64 = 1
  private var buffers: [UInt64: StorageBox] = [:]

  // バッファ解放後もロック外で安全に参照できるよう個別の参照型に包む。
  private final class StorageBox {
    var bytes: [UInt8]
    init(count: Int) {
      self.bytes = [UInt8](repeating: 0, count: count)
    }
  }

  public init(deviceName: String = "CPU Reference Backend") {
    self.capabilities = DeviceCapabilities(
      deviceName: deviceName,
      vramBytes: 0,
      maxKernelTier: .baselineCompute,
      subgroupSize: 1,
      supportsFloat16: true,
      supportsBFloat16: true,
      supportsCooperativeMatrix: false,
      supportsFloat8: false,
      supportsFloat4: false
    )
  }

  // MARK: - メモリ管理・転送

  public func allocate(bytes: Int, usage: BufferUsage) throws -> DeviceBuffer {
    guard bytes >= 0 else {
      throw BackendError.outOfBoundsAccess(offset: 0, length: bytes, capacity: 0)
    }
    lock.lock()
    let id = nextBufferId
    nextBufferId &+= 1
    buffers[id] = StorageBox(count: bytes)
    lock.unlock()
    return DeviceBuffer(id: id, byteCount: bytes, usage: usage, backendTag: Self.backendTag)
  }

  public func release(_ buffer: DeviceBuffer) {
    guard buffer.backendTag == Self.backendTag else { return }
    lock.lock()
    buffers.removeValue(forKey: buffer.id)
    lock.unlock()
  }

  public func upload(_ data: UnsafeRawBufferPointer, to buffer: DeviceBuffer, offset: Int) throws {
    let box = try resolveBox(for: buffer)
    let (end, overflow) = offset.addingReportingOverflow(data.count)
    guard offset >= 0, !overflow, end <= buffer.byteCount else {
      throw BackendError.outOfBoundsAccess(
        offset: offset,
        length: data.count,
        capacity: buffer.byteCount
      )
    }
    guard data.count > 0 else { return }
    lock.lock()
    box.bytes.withUnsafeMutableBytes { dst in
      UnsafeMutableRawBufferPointer(rebasing: dst[offset..<(offset + data.count)])
        .copyMemory(from: data)
    }
    lock.unlock()
  }

  public func download(
    from buffer: DeviceBuffer,
    offset: Int,
    into dest: UnsafeMutableRawBufferPointer
  ) throws {
    let box = try resolveBox(for: buffer)
    let (end, overflow) = offset.addingReportingOverflow(dest.count)
    guard offset >= 0, !overflow, end <= buffer.byteCount else {
      throw BackendError.outOfBoundsAccess(
        offset: offset,
        length: dest.count,
        capacity: buffer.byteCount
      )
    }
    guard dest.count > 0 else { return }
    lock.lock()
    box.bytes.withUnsafeBytes { src in
      let slice = UnsafeRawBufferPointer(rebasing: src[offset..<(offset + dest.count)])
      dest.copyMemory(from: slice)
    }
    lock.unlock()
  }

  public func clearBuffer(_ buffer: DeviceBuffer, offset: Int, byteCount: Int) throws {
    let box = try resolveBox(for: buffer)
    let (end, overflow) = offset.addingReportingOverflow(byteCount)
    guard offset >= 0, byteCount >= 0, !overflow, end <= buffer.byteCount else {
      throw BackendError.outOfBoundsAccess(
        offset: offset,
        length: byteCount,
        capacity: buffer.byteCount
      )
    }
    guard byteCount > 0 else { return }
    lock.lock()
    box.bytes.withUnsafeMutableBytes { dst in
      if let base = dst.baseAddress {
        memset(base.advanced(by: offset), 0, byteCount)
      }
    }
    lock.unlock()
  }

  // MARK: - 基本演算プリミティブ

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

    let x = try readAsFloat32Array(input)
    let w = try readAsFloat32Array(weight)
    var out = [Float](repeating: 0, count: x.count)
    let rows = x.count / lastDim
    let groupsPerRow = lastDim / effectiveGroupSize

    for row in 0..<rows {
      let rowBase = row * lastDim
      for group in 0..<groupsPerRow {
        let groupOffset = group * effectiveGroupSize
        let base = rowBase + groupOffset
        var sumSq: Float = 0
        for i in 0..<effectiveGroupSize {
          let v = x[base + i]
          sumSq += v * v
        }
        let invRms = 1.0 / sqrtf(sumSq / Float(effectiveGroupSize) + eps)
        for i in 0..<effectiveGroupSize {
          let scale = weightOffset + w[groupOffset + i]
          out[base + i] = x[base + i] * invRms * scale
        }
      }
    }

    try writeFloat32Array(out, to: output)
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

    let x = try readAsFloat32Array(input)
    let rows = x.count / inDim
    let outFeatures = weight.outFeatures
    let rowWeightBytes = try weight.quantFormat.byteCount(forElementCount: inDim)
    let box = try resolveBox(for: weight.buffer)
    var y = [Float](repeating: 0, count: rows * outFeatures)

    // FP8 ブロック量子化（.fp8Block128）に別テンソルの 2D FP32 スケールが付与されている場合は先に読み出す。
    var blockScales: [Float]? = nil
    let scaleCols = (inDim + weight.scaleBlockCols - 1) / weight.scaleBlockCols
    if weight.quantFormat == .fp8Block128, let scaleBuf = weight.scaleBuffer {
      let scaleRows = (outFeatures + weight.scaleBlockRows - 1) / weight.scaleBlockRows
      let scaleView = try TensorView(
        buffer: scaleBuf,
        shape: try TensorShape([scaleRows, scaleCols]),
        dtype: .float32,
        byteOffset: weight.scaleByteOffset
      )
      blockScales = try readAsFloat32Array(scaleView)
    }

    // 非スケール付きの標準フォーマットはゼロコピー並列 SIMD8 融合カーネルで高速実行する。
    if blockScales == nil {
      let fastRan: Bool = {
        lock.lock()
        defer { lock.unlock() }
        return box.bytes.withUnsafeBytes { raw in
          guard let wBase = raw.baseAddress?.assumingMemoryBound(to: UInt8.self) else {
            return false
          }
          let wPtr = wBase.advanced(by: weight.byteOffset)
          return x.withUnsafeBufferPointer { xBuf in
            y.withUnsafeMutableBufferPointer { yBuf in
              guard let xPtr = xBuf.baseAddress, let yPtr = yBuf.baseAddress else { return false }
              return FastCPUQuantGEMM.matmul(
                x: xPtr,
                rows: rows,
                inFeatures: inDim,
                weights: wPtr,
                outFeatures: outFeatures,
                format: weight.quantFormat,
                rowWeightBytes: rowWeightBytes,
                output: yPtr
              )
            }
          }
        }
      }()
      if fastRan {
        try writeFloat32Array(y, to: output)
        return
      }
    }

    // 各出力行ごとにオンザフライでデクォンタイズし、巨大重み行列全体の FP32 展開を避ける。
    for o in 0..<outFeatures {
      let rowOffset = weight.byteOffset + o * rowWeightBytes
      var wRow: [Float] = try {
        lock.lock()
        defer { lock.unlock() }
        return try box.bytes.withUnsafeBytes { raw in
          let rowEnd = rowOffset + rowWeightBytes
          let slice = UnsafeRawBufferPointer(rebasing: raw[rowOffset..<rowEnd])
          do {
            return try GGMLDequantizer.dequantizeRow(
              bytes: slice,
              elementCount: inDim,
              format: weight.quantFormat
            )
          } catch is AmatsubameError {
            throw BackendError.unsupportedQuantFormat(
              operation: "linear",
              format: weight.quantFormat
            )
          }
        }
      }()

      if let scales = blockScales {
        let scaleRow = o / weight.scaleBlockRows
        for k in 0..<inDim {
          let scaleCol = k / weight.scaleBlockCols
          wRow[k] *= scales[scaleRow * scaleCols + scaleCol]
        }
      }

      for r in 0..<rows {
        let xBase = r * inDim
        var acc: Float = 0
        for k in 0..<inDim {
          acc += x[xBase + k] * wRow[k]
        }
        y[r * outFeatures + o] = acc
      }
    }

    try writeFloat32Array(y, to: output)
  }

  public func silu(input: TensorView, output: TensorView) throws {
    try requireMatchingFloat32(input, output, operation: "silu")
    let x = try readAsFloat32Array(input)
    var out = [Float](repeating: 0, count: x.count)
    for i in 0..<x.count {
      let v = x[i]
      out[i] = v / (1.0 + expf(-v))
    }
    try writeFloat32Array(out, to: output)
  }

  public func sigmoid(input: TensorView, output: TensorView) throws {
    try requireMatchingFloat32(input, output, operation: "sigmoid")
    let x = try readAsFloat32Array(input)
    var out = [Float](repeating: 0, count: x.count)
    for i in 0..<x.count {
      out[i] = 1.0 / (1.0 + expf(-x[i]))
    }
    try writeFloat32Array(out, to: output)
  }

  public func siluMul(gate: TensorView, up: TensorView, output: TensorView) throws {
    try requireMatchingFloat32(gate, up, operation: "siluMul.inputs")
    try requireMatchingFloat32(gate, output, operation: "siluMul.output")
    let g = try readAsFloat32Array(gate)
    let u = try readAsFloat32Array(up)
    var out = [Float](repeating: 0, count: g.count)
    for i in 0..<g.count {
      let gv = g[i]
      out[i] = (gv / (1.0 + expf(-gv))) * u[i]
    }
    try writeFloat32Array(out, to: output)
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
    guard lastDim > 0 else {
      try writeFloat32Array([], to: output)
      return
    }
    let x = try readAsFloat32Array(input)
    var out = [Float](repeating: 0, count: x.count)
    let rows = x.count / lastDim

    for row in 0..<rows {
      let base = row * lastDim
      var maxVal = -Float.infinity
      for i in 0..<lastDim {
        if x[base + i] > maxVal {
          maxVal = x[base + i]
        }
      }
      var sumExp: Float = 0
      for i in 0..<lastDim {
        let e = expf(x[base + i] - maxVal)
        out[base + i] = e
        sumExp += e
      }
      let invSum = 1.0 / sumExp
      for i in 0..<lastDim {
        out[base + i] *= invSum
      }
    }

    try writeFloat32Array(out, to: output)
  }

  public func elementwiseAdd(lhs: TensorView, rhs: TensorView, output: TensorView) throws {
    try requireMatchingFloat32(lhs, rhs, operation: "elementwiseAdd.inputs")
    try requireMatchingFloat32(lhs, output, operation: "elementwiseAdd.output")
    let a = try readAsFloat32Array(lhs)
    let b = try readAsFloat32Array(rhs)
    var out = [Float](repeating: 0, count: a.count)
    for i in 0..<a.count {
      out[i] = a[i] + b[i]
    }
    try writeFloat32Array(out, to: output)
  }

  public func elementwiseMul(lhs: TensorView, rhs: TensorView, output: TensorView) throws {
    try requireMatchingFloat32(lhs, rhs, operation: "elementwiseMul.inputs")
    try requireMatchingFloat32(lhs, output, operation: "elementwiseMul.output")
    let a = try readAsFloat32Array(lhs)
    let b = try readAsFloat32Array(rhs)
    var out = [Float](repeating: 0, count: a.count)
    for i in 0..<a.count {
      out[i] = a[i] * b[i]
    }
    try writeFloat32Array(out, to: output)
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

    let tableFloats = try readAsFloat32Array(table)
    var out = [Float](repeating: 0, count: tokenIds.count * dim)

    for (rowIndex, tokenId) in tokenIds.enumerated() {
      guard tokenId >= 0, tokenId < vocabSize else {
        throw BackendError.tokenIndexOutOfRange(tokenId: tokenId, vocabSize: vocabSize)
      }
      let srcBase = tokenId * dim
      let dstBase = rowIndex * dim
      for d in 0..<dim {
        out[dstBase + d] = tableFloats[srcBase + d]
      }
    }

    try writeFloat32Array(out, to: output)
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

    let half = rotaryDim / 2
    var invFreq = [Double](repeating: 0, count: half)
    for i in 0..<half {
      invFreq[i] = 1.0 / pow(ropeTheta, Double(2 * i) / Double(rotaryDim))
    }

    let x = try readAsFloat32Array(tensor)
    var out = x

    for t in 0..<seqLen {
      let pos = Double(positions[t])
      var cosVals = [Float](repeating: 0, count: half)
      var sinVals = [Float](repeating: 0, count: half)
      for i in 0..<half {
        let angle = pos * invFreq[i]
        cosVals[i] = Float(cos(angle))
        sinVals[i] = Float(sin(angle))
      }

      for h in 0..<numHeads {
        let base = (t * numHeads + h) * headDim
        for i in 0..<half {
          let x0 = x[base + i]
          let x1 = x[base + half + i]
          let c = cosVals[i]
          let s = sinVals[i]
          out[base + i] = x0 * c - x1 * s
          out[base + half + i] = x1 * c + x0 * s
        }
      }
    }

    try writeFloat32Array(out, to: output)
  }

  // MARK: - 内部ヘルパー

  private func resolveBox(for buffer: DeviceBuffer) throws -> StorageBox {
    guard buffer.backendTag == Self.backendTag else {
      throw BackendError.invalidBufferHandle(id: buffer.id, backend: buffer.backendTag)
    }
    lock.lock()
    let box = buffers[buffer.id]
    lock.unlock()
    guard let box else {
      throw BackendError.invalidBufferHandle(id: buffer.id, backend: buffer.backendTag)
    }
    return box
  }

  private func requireFloat32(_ view: TensorView, operation: String) throws {
    guard view.dtype == .float32 else {
      throw BackendError.unsupportedDType(operation: operation, dtype: view.dtype)
    }
  }

  private func requireMatchingFloat32(
    _ a: TensorView,
    _ b: TensorView,
    operation: String
  ) throws {
    try requireFloat32(a, operation: operation)
    try requireFloat32(b, operation: operation)
    guard a.shape == b.shape else {
      throw BackendError.shapeMismatch(
        operation: operation,
        expected: "\(a.shape)",
        actual: "\(b.shape)"
      )
    }
  }

  private func readAsFloat32Array(_ view: TensorView) throws -> [Float] {
    try readFloat32Elements(
      buffer: view.buffer,
      byteOffset: view.byteOffset,
      elementCount: view.shape.elementCount,
      dtype: view.dtype,
      operation: "readTensor"
    )
  }

  private func readFloat32Elements(
    buffer: DeviceBuffer,
    byteOffset: Int,
    elementCount: Int,
    dtype: DType,
    operation: String
  ) throws -> [Float] {
    let box = try resolveBox(for: buffer)
    var result = [Float](repeating: 0, count: elementCount)

    lock.lock()
    defer { lock.unlock() }

    switch dtype {
    case .float32:
      for i in 0..<elementCount {
        let off = byteOffset + i * 4
        let bits =
          UInt32(box.bytes[off])
          | (UInt32(box.bytes[off + 1]) << 8)
          | (UInt32(box.bytes[off + 2]) << 16)
          | (UInt32(box.bytes[off + 3]) << 24)
        result[i] = Float(bitPattern: bits)
      }
    case .bfloat16:
      for i in 0..<elementCount {
        let off = byteOffset + i * 2
        let bits = UInt16(box.bytes[off]) | (UInt16(box.bytes[off + 1]) << 8)
        result[i] = BFloat16Bits(bitPattern: bits).floatValue
      }
    case .float16:
      for i in 0..<elementCount {
        let off = byteOffset + i * 2
        let bits = UInt16(box.bytes[off]) | (UInt16(box.bytes[off + 1]) << 8)
        result[i] = Float16Bits(bitPattern: bits).floatValue
      }
    default:
      throw BackendError.unsupportedDType(operation: operation, dtype: dtype)
    }

    return result
  }

  private func writeFloat32Array(_ values: [Float], to view: TensorView) throws {
    try values.withUnsafeBytes { raw in
      try upload(raw, to: view.buffer, offset: view.byteOffset)
    }
  }
}
