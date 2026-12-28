import AmatsubameCore

public struct TensorMetadata: Sendable, Hashable {
  public let name: String
  public let shape: TensorShape
  public let quantFormat: QuantFormat
  public let byteOffset: Int
  public let byteLength: Int
  public let shardName: String?

  public init(
    name: String,
    shape: TensorShape,
    quantFormat: QuantFormat,
    byteOffset: Int,
    byteLength: Int,
    shardName: String? = nil
  ) {
    self.name = name
    self.shape = shape
    self.quantFormat = quantFormat
    self.byteOffset = byteOffset
    self.byteLength = byteLength
    self.shardName = shardName
  }
}

// Safetensors と将来の Qwen4 限定 GGUF ローダーを共通インターフェースで扱うプロトコル。
public protocol WeightStore: Sendable {
  var tensorNames: [String] { get }
  func metadata(for name: String) -> TensorMetadata?
  func withTensorBytes<R>(
    for name: String,
    _ body: (UnsafeRawBufferPointer) throws -> R
  ) throws -> R

  // GGUF 変換時に RMSNorm の (1 + w) および ssm_a = -exp(A_log) が畳み込み済みかを示すフラグ。
  var usesGGUFFoldedWeights: Bool { get }

  /// 指定テンソル群の mmap ページキャッシュを先行ウォームアップする（発行バイト数を返す）。
  @discardableResult
  func prefetchTensors(
    _ names: [String],
    maxBytes: Int?,
    isCancelled: @Sendable () -> Bool
  ) -> Int

  /// Windows ReadFile 等の直接ファイル読み出し（mmap ページフォルト迂回）に対応しているか。
  var supportsDirectTensorRead: Bool { get }

  /// テンソルの任意バイト区間 `[offset, offset + count)` を直接 destination へ読み込む。
  /// 非対応または連結テンソルの場合は false を返す。
  func readTensorChunkDirect(
    for name: String,
    offset: Int,
    into destination: UnsafeMutableRawPointer,
    count: Int
  ) -> Bool
}

extension WeightStore {
  public var usesGGUFFoldedWeights: Bool { false }
  public var supportsDirectTensorRead: Bool { false }

  public func readTensorChunkDirect(
    for name: String,
    offset: Int,
    into destination: UnsafeMutableRawPointer,
    count: Int
  ) -> Bool {
    false
  }

  @discardableResult
  public func prefetchTensors(
    _ names: [String],
    maxBytes: Int? = nil,
    isCancelled: @Sendable () -> Bool = { false }
  ) -> Int {
    0
  }
  public var totalWeightBytes: Int {
    tensorNames.reduce(0) { sum, name in
      sum + (metadata(for: name)?.byteLength ?? 0)
    }
  }

  public func loadFloat32(for name: String) throws -> [Float] {
    guard let meta = metadata(for: name) else {
      throw WeightsError.tensorNotFound(name)
    }

    return try withTensorBytes(for: name) { raw in
      do {
        return try GGMLDequantizer.dequantizeRow(
          bytes: raw,
          elementCount: meta.shape.elementCount,
          format: meta.quantFormat
        )
      } catch is AmatsubameError {
        throw WeightsError.unsupportedFloatConversion(tensor: name, format: meta.quantFormat)
      }
    }
  }
}
