import AmatsubameCore
import Foundation

public struct BackendProfileCounters: Sendable, Equatable {
  // Windows の systemUptime は短いフェンス待ちを測るには分解能が不足する。
  #if os(Windows)
    private static let origin = ContinuousClock.now
    public static var seconds: Double {
      let elapsed = origin.duration(to: .now).components
      return Double(elapsed.seconds) + Double(elapsed.attoseconds) * 1e-18
    }
  #else
    public static var seconds: Double { ProcessInfo.processInfo.systemUptime }
  #endif
  public var queueSubmits: UInt64 = 0
  public var fenceWaits: UInt64 = 0
  public var fenceWaitMs: Double = 0
  public var hostUploadBytes: UInt64 = 0
  public var hostDownloadBytes: UInt64 = 0
  public var transferMs: Double = 0
  public init() {}
}

public struct BufferDownloadSegment: Sendable {
  public let buffer: DeviceBuffer
  public let offset: Int
  public let byteCount: Int

  public init(buffer: DeviceBuffer, offset: Int, byteCount: Int) {
    self.buffer = buffer
    self.offset = offset
    self.byteCount = byteCount
  }
}

// 第 1 層（最小基本演算プロトコル）:
// 将来の MetalBackend や第 2 モデルアーキテクチャを立ち上げる際に必須となる
// メモリ管理・転送・基本テンソル演算の 14 プリミティブのみを定義する。
// このプロトコルを実装して `ComputeBackend` 適合を宣言するだけで、
// Qwen4 / Vision / Sampling 固有の 36 演算はすべて `ComputeBackend+Defaults.swift` の
// 参照フォールバック経路で即座に動作し、後からホットスポット単位で最適化できる。
public protocol CoreComputeBackend: Sendable {
  func readProfileCounters() -> BackendProfileCounters
  func consumeGPUTimingSummary() -> [(name: String, calls: UInt64, ms: Double)]
  var capabilities: DeviceCapabilities { get }

  func allocate(bytes: Int, usage: BufferUsage) throws -> DeviceBuffer
  func release(_ buffer: DeviceBuffer)
  func upload(_ data: UnsafeRawBufferPointer, to buffer: DeviceBuffer, offset: Int) throws
  var supportsDirectStagingUpload: Bool { get }
  func uploadFromDirectReader(
    byteCount: Int,
    to buffer: DeviceBuffer,
    offset: Int,
    readChunk: (_ dst: UnsafeMutableRawPointer, _ srcOffset: Int, _ count: Int) throws -> Bool
  ) throws -> Bool
  func tryMapReadOnlyHostSlice(
    fileBase: UnsafeRawPointer,
    fileByteCount: Int,
    tensorOffset: Int,
    tensorByteLength: Int,
    owner: AnyObject
  ) throws -> (buffer: DeviceBuffer, byteOffset: Int)?
  func download(
    from buffer: DeviceBuffer,
    offset: Int,
    into dest: UnsafeMutableRawBufferPointer
  ) throws
  func downloadBatch(_ segments: [BufferDownloadSegment]) throws -> [Data]

  // 未送信の GPU コマンドバッチをフェンス待ちせずに非同期送信する（CPU 側処理との並列実行用）。
  func kickPendingWork() throws

  // コンパイル済みパイプラインキャッシュをディスクへ永続化する（非 Vulkan バックエンドでは 0 を返す no-op）。
  @discardableResult
  func flushPipelineCacheToDisk() -> Int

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

extension CoreComputeBackend {
  public func readProfileCounters() -> BackendProfileCounters { .init() }
  public func consumeGPUTimingSummary() -> [(name: String, calls: UInt64, ms: Double)] { [] }
  public func kickPendingWork() throws {
    // 既定実装は同期バックエンド（CPUBackend 等）向けの no-op。
  }

  @discardableResult
  public func flushPipelineCacheToDisk() -> Int { 0 }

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

  public var supportsDirectStagingUpload: Bool { false }

  public func uploadFromDirectReader(
    byteCount: Int,
    to buffer: DeviceBuffer,
    offset: Int,
    readChunk: (_ dst: UnsafeMutableRawPointer, _ srcOffset: Int, _ count: Int) throws -> Bool
  ) throws -> Bool {
    false
  }

  public func tryMapReadOnlyHostSlice(
    fileBase: UnsafeRawPointer,
    fileByteCount: Int,
    tensorOffset: Int,
    tensorByteLength: Int,
    owner: AnyObject
  ) throws -> (buffer: DeviceBuffer, byteOffset: Int)? {
    nil
  }

  public func downloadBatch(_ segments: [BufferDownloadSegment]) throws -> [Data] {
    try segments.map { seg in
      var data = Data(count: max(0, seg.byteCount))
      if seg.byteCount > 0 {
        try data.withUnsafeMutableBytes { raw in
          try download(from: seg.buffer, offset: seg.offset, into: raw)
        }
      }
      return data
    }
  }
}
