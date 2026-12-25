import AmatsubameCore

// Swift 6 の非コピー所有型（~Copyable）によるデバイスバッファの自動寿命管理。
// スコープ脱出時（正常 return / throw 双方）に `deinit` が確実に `backend.release` を呼び、
// 手動 `defer { backend.release(...) }` の書き忘れや例外経路での VRAM リーク・二重解放を防ぐ。
public struct OwnedBuffer: ~Copyable, Sendable {
  private var storage: DeviceBuffer?
  private let backend: any CoreComputeBackend

  public init(buffer: DeviceBuffer, backend: any CoreComputeBackend) {
    self.storage = buffer
    self.backend = backend
  }

  public var buffer: DeviceBuffer {
    storage!
  }

  // 所有権を呼び出し側へ移譲し、`deinit` での解放を抑止する。
  // 既存ハンドルが非トリビアルな `any CoreComputeBackend` を保持するため、
  // `discard self` ではなく `storage = nil` で安全に二重解放を防ぐ。
  public consuming func take() -> DeviceBuffer {
    let released = storage!
    storage = nil
    return released
  }

  deinit {
    if let buf = storage {
      backend.release(buf)
    }
  }
}

// `TensorView` とその背後にある `DeviceBuffer` の単独所有権を束ねる `~Copyable` ラッパー。
public struct OwnedTensor: ~Copyable, Sendable {
  private var viewStorage: TensorView?
  private let backend: any CoreComputeBackend

  public init(view: TensorView, backend: any CoreComputeBackend) {
    self.viewStorage = view
    self.backend = backend
  }

  public var view: TensorView {
    viewStorage!
  }

  public var buffer: DeviceBuffer {
    viewStorage!.buffer
  }

  public var shape: TensorShape {
    viewStorage!.shape
  }

  public var dtype: DType {
    viewStorage!.dtype
  }

  public consuming func take() -> TensorView {
    let released = viewStorage!
    viewStorage = nil
    return released
  }

  deinit {
    if let view = viewStorage {
      backend.release(view.buffer)
    }
  }
}

// 1 回のフォワードパス等で確保される複数の中間スクラッチバッファをまとめて追跡し、
// スコープ終了時に LIFO 順で確実に解放するアリーナヘルパ。
public final class ScratchScope {
  private let backend: any CoreComputeBackend
  private var buffers: [DeviceBuffer] = []

  public init(backend: any CoreComputeBackend) {
    self.backend = backend
  }

  public var trackedCount: Int {
    buffers.count
  }

  public func track(_ buffer: DeviceBuffer) {
    buffers.append(buffer)
  }

  public func allocate(bytes: Int, usage: BufferUsage = .storage) throws -> DeviceBuffer {
    let buf = try backend.allocate(bytes: bytes, usage: usage)
    buffers.append(buf)
    return buf
  }

  public func allocateTensor(
    shape: TensorShape,
    dtype: DType = .float32,
    usage: BufferUsage = .storage
  ) throws -> TensorView {
    let view = try backend.allocateTensor(shape: shape, dtype: dtype, usage: usage)
    buffers.append(view.buffer)
    return view
  }

  public func uploadFloat32(
    _ values: [Float],
    shape: TensorShape,
    usage: BufferUsage = .storage
  ) throws -> TensorView {
    let view = try backend.uploadFloat32(values, shape: shape, usage: usage)
    buffers.append(view.buffer)
    return view
  }

  public func releaseAll() {
    while let buf = buffers.popLast() {
      backend.release(buf)
    }
  }

  deinit {
    releaseAll()
  }
}

extension CoreComputeBackend {
  public func allocateOwnedBuffer(
    bytes: Int,
    usage: BufferUsage = .storage
  ) throws -> OwnedBuffer {
    let buf = try allocate(bytes: bytes, usage: usage)
    return OwnedBuffer(buffer: buf, backend: self)
  }

  public func allocateOwnedTensor(
    shape: TensorShape,
    dtype: DType = .float32,
    usage: BufferUsage = .storage
  ) throws -> OwnedTensor {
    let view = try allocateTensor(shape: shape, dtype: dtype, usage: usage)
    return OwnedTensor(view: view, backend: self)
  }

  public func uploadOwnedFloat32(
    _ values: [Float],
    shape: TensorShape,
    usage: BufferUsage = .storage
  ) throws -> OwnedTensor {
    let view = try uploadFloat32(values, shape: shape, usage: usage)
    return OwnedTensor(view: view, backend: self)
  }

  // スコープ内で確保したすべての中間テンソルを、正常終了・throw のどちらでも
  // LIFO 順で確定的に解放する。
  public func withScratchScope<R>(_ body: (ScratchScope) throws -> R) rethrows -> R {
    let scope = ScratchScope(backend: self)
    defer { scope.releaseAll() }
    return try body(scope)
  }
}
