import AmatsubameCore

// バックエンド固有メモリを指す不透明ハンドル。
// backendTag により異なるバックエンド間での誤混用を実行時に検出できる。
public struct DeviceBuffer: Sendable, Hashable {
  public let id: UInt64
  public let byteCount: Int
  public let usage: BufferUsage
  public let backendTag: String

  public init(id: UInt64, byteCount: Int, usage: BufferUsage, backendTag: String) {
    self.id = id
    self.byteCount = byteCount
    self.usage = usage
    self.backendTag = backendTag
  }
}

public struct TensorView: Sendable, Hashable {
  public let buffer: DeviceBuffer
  public let shape: TensorShape
  public let dtype: DType
  public let byteOffset: Int
  public let byteLength: Int

  public init(
    buffer: DeviceBuffer,
    shape: TensorShape,
    dtype: DType,
    byteOffset: Int = 0
  ) throws {
    let requiredBytes = try shape.byteCount(dtype: dtype)
    let (end, overflow) = byteOffset.addingReportingOverflow(requiredBytes)
    guard byteOffset >= 0, !overflow, end <= buffer.byteCount else {
      throw BackendError.outOfBoundsAccess(
        offset: byteOffset,
        length: requiredBytes,
        capacity: buffer.byteCount
      )
    }
    self.buffer = buffer
    self.shape = shape
    self.dtype = dtype
    self.byteOffset = byteOffset
    self.byteLength = requiredBytes
  }
}

// 行優先 [outFeatures, inFeatures] の重み行列ビュー（密行列・量子化行列の両方を表現）。
// FP8 ブロック量子化（.fp8Block128）など別テンソルにスケールを持つ形式では scaleBuffer を併用する。
public struct MatrixWeightView: Sendable, Hashable {
  public let buffer: DeviceBuffer
  public let outFeatures: Int
  public let inFeatures: Int
  public let quantFormat: QuantFormat
  public let byteOffset: Int
  public let byteLength: Int
  public let scaleBuffer: DeviceBuffer?
  public let scaleByteOffset: Int
  public let scaleBlockRows: Int
  public let scaleBlockCols: Int

  public init(
    buffer: DeviceBuffer,
    outFeatures: Int,
    inFeatures: Int,
    quantFormat: QuantFormat,
    byteOffset: Int = 0,
    scaleBuffer: DeviceBuffer? = nil,
    scaleByteOffset: Int = 0,
    scaleBlockRows: Int = 128,
    scaleBlockCols: Int = 128
  ) throws {
    let shape = try TensorShape([outFeatures, inFeatures])
    let requiredBytes = try shape.byteCount(quantFormat: quantFormat)
    let (end, overflow) = byteOffset.addingReportingOverflow(requiredBytes)
    guard byteOffset >= 0, !overflow, end <= buffer.byteCount else {
      throw BackendError.outOfBoundsAccess(
        offset: byteOffset,
        length: requiredBytes,
        capacity: buffer.byteCount
      )
    }
    self.buffer = buffer
    self.outFeatures = outFeatures
    self.inFeatures = inFeatures
    self.quantFormat = quantFormat
    self.byteOffset = byteOffset
    self.byteLength = requiredBytes
    self.scaleBuffer = scaleBuffer
    self.scaleByteOffset = scaleByteOffset
    self.scaleBlockRows = scaleBlockRows
    self.scaleBlockCols = scaleBlockCols
  }
}
