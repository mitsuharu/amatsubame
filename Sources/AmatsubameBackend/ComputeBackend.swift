import AmatsubameCore

// CPUBackend・VulkanBackend・将来の MetalBackend が共通で実装する演算抽象化プロトコル。
public protocol ComputeBackend: Sendable {
  var capabilities: DeviceCapabilities { get }

  func allocate(bytes: Int, usage: BufferUsage) throws -> DeviceBuffer
  func release(_ buffer: DeviceBuffer)
  func upload(_ data: UnsafeRawBufferPointer, to buffer: DeviceBuffer, offset: Int) throws
  func download(
    from buffer: DeviceBuffer,
    offset: Int,
    into dest: UnsafeMutableRawBufferPointer
  ) throws

  // Qwen4MoeTextRMSNorm は (1.0 + weight) および group_size 指定を使うため両パラメータを持つ。
  func rmsNorm(
    input: TensorView,
    weight: TensorView,
    eps: Float,
    weightOffset: Float,
    groupSize: Int?,
    output: TensorView
  ) throws

  // Y = X * W^T（X: [..., inFeatures], W: [outFeatures, inFeatures], Y: [..., outFeatures]）
  func linear(
    input: TensorView,
    weight: MatrixWeightView,
    output: TensorView
  ) throws

  func silu(input: TensorView, output: TensorView) throws
  func sigmoid(input: TensorView, output: TensorView) throws
  func siluMul(gate: TensorView, up: TensorView, output: TensorView) throws
  func softmax(input: TensorView, output: TensorView) throws
  func elementwiseAdd(lhs: TensorView, rhs: TensorView, output: TensorView) throws
  func elementwiseMul(lhs: TensorView, rhs: TensorView, output: TensorView) throws

  func embeddingLookup(
    table: TensorView,
    tokenIds: [Int],
    output: TensorView
  ) throws

  // 先頭 rotaryDim 次元のみ NeoX 方式 rotate-half を適用する Partial RoPE。
  // tensor / output 形状: [seqLen, numHeads, headDim]
  func applyPartialRoPE(
    tensor: TensorView,
    positions: [Int],
    rotaryDim: Int,
    ropeTheta: Double,
    output: TensorView
  ) throws
}

extension ComputeBackend {
  public func allocateTensor(
    shape: TensorShape,
    dtype: DType = .float32,
    usage: BufferUsage = .storage
  ) throws -> TensorView {
    let bytes = try shape.byteCount(dtype: dtype)
    let buffer = try allocate(bytes: bytes, usage: usage)
    return try TensorView(buffer: buffer, shape: shape, dtype: dtype)
  }

  public func uploadFloat32(
    _ values: [Float],
    shape: TensorShape,
    usage: BufferUsage = .storage
  ) throws -> TensorView {
    guard values.count == shape.elementCount else {
      throw BackendError.shapeMismatch(
        operation: "uploadFloat32",
        expected: "\(shape.elementCount) elements",
        actual: "\(values.count) elements"
      )
    }
    let view = try allocateTensor(shape: shape, dtype: .float32, usage: usage)
    try values.withUnsafeBytes { raw in
      try upload(raw, to: view.buffer, offset: view.byteOffset)
    }
    return view
  }

  public func downloadFloat32(_ view: TensorView) throws -> [Float] {
    guard view.dtype == .float32 else {
      throw BackendError.unsupportedDType(operation: "downloadFloat32", dtype: view.dtype)
    }
    var result = [Float](repeating: 0, count: view.shape.elementCount)
    try result.withUnsafeMutableBytes { dest in
      try download(from: view.buffer, offset: view.byteOffset, into: dest)
    }
    return result
  }
}
