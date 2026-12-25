import AmatsubameBackend
import AmatsubameCPU
import AmatsubameCore
import Dispatch
import Foundation
import Testing

// 最小 14 プリミティブ（CoreComputeBackend）のみを CPUBackend へ委譲し、
// ComputeBackend の Qwen4 / Vision / Sampling 拡張メソッドを 1 つも上書きしない検証用バックエンド。
// バッファの確保・解放履歴も追跡し、OwnedBuffer / OwnedTensor / ScratchScope の寿命管理を検証する。
private final class MinimalCoreOnlyBackend: ComputeBackend, Sendable {
  private struct TrackingState: Sendable {
    var allocatedIds: [UInt64] = []
    var releasedIds: [UInt64] = []
  }

  private let inner = CPUBackend()
  private let tracking = LockedBox(TrackingState())

  var allocatedIds: [UInt64] { tracking.read().allocatedIds }
  var releasedIds: [UInt64] { tracking.read().releasedIds }
  var liveCount: Int {
    tracking.withLock { $0.allocatedIds.count - $0.releasedIds.count }
  }

  var capabilities: DeviceCapabilities { inner.capabilities }

  func allocate(bytes: Int, usage: BufferUsage) throws -> DeviceBuffer {
    let buf = try inner.allocate(bytes: bytes, usage: usage)
    tracking.withLock { $0.allocatedIds.append(buf.id) }
    return buf
  }

  func release(_ buffer: DeviceBuffer) {
    tracking.withLock { $0.releasedIds.append(buffer.id) }
    inner.release(buffer)
  }

  func upload(_ data: UnsafeRawBufferPointer, to buffer: DeviceBuffer, offset: Int) throws {
    try inner.upload(data, to: buffer, offset: offset)
  }

  func download(
    from buffer: DeviceBuffer,
    offset: Int,
    into dest: UnsafeMutableRawBufferPointer
  ) throws {
    try inner.download(from: buffer, offset: offset, into: dest)
  }

  func rmsNorm(
    input: TensorView,
    weight: TensorView,
    eps: Float,
    weightOffset: Float,
    groupSize: Int?,
    output: TensorView
  ) throws {
    try inner.rmsNorm(
      input: input,
      weight: weight,
      eps: eps,
      weightOffset: weightOffset,
      groupSize: groupSize,
      output: output
    )
  }

  func linear(input: TensorView, weight: MatrixWeightView, output: TensorView) throws {
    try inner.linear(input: input, weight: weight, output: output)
  }

  func silu(input: TensorView, output: TensorView) throws {
    try inner.silu(input: input, output: output)
  }

  func sigmoid(input: TensorView, output: TensorView) throws {
    try inner.sigmoid(input: input, output: output)
  }

  func siluMul(gate: TensorView, up: TensorView, output: TensorView) throws {
    try inner.siluMul(gate: gate, up: up, output: output)
  }

  func softmax(input: TensorView, output: TensorView) throws {
    try inner.softmax(input: input, output: output)
  }

  func elementwiseAdd(lhs: TensorView, rhs: TensorView, output: TensorView) throws {
    try inner.elementwiseAdd(lhs: lhs, rhs: rhs, output: output)
  }

  func elementwiseMul(lhs: TensorView, rhs: TensorView, output: TensorView) throws {
    try inner.elementwiseMul(lhs: lhs, rhs: rhs, output: output)
  }

  func embeddingLookup(table: TensorView, tokenIds: [Int], output: TensorView) throws {
    try inner.embeddingLookup(table: table, tokenIds: tokenIds, output: output)
  }

  func applyPartialRoPE(
    tensor: TensorView,
    positions: [Int],
    rotaryDim: Int,
    ropeTheta: Double,
    output: TensorView
  ) throws {
    try inner.applyPartialRoPE(
      tensor: tensor,
      positions: positions,
      rotaryDim: rotaryDim,
      ropeTheta: ropeTheta,
      output: output
    )
  }
}

private enum TestScopeError: Error {
  case boom
}

@Suite("OwnedTensor & 2-Tier ComputeBackend Tests")
struct OwnedTensorAndTierTests {
  @Test("OwnedBuffer releases deterministically on normal exit and thrown error")
  func ownedBufferLifecycle() throws {
    let backend = MinimalCoreOnlyBackend()

    do {
      let owned = try backend.allocateOwnedBuffer(bytes: 64)
      #expect(backend.liveCount == 1)
      #expect(owned.buffer.byteCount == 64)
    }
    #expect(backend.liveCount == 0)
    #expect(backend.releasedIds.count == 1)

    #expect(throws: TestScopeError.self) {
      let owned = try backend.allocateOwnedBuffer(bytes: 128)
      #expect(backend.liveCount == 1)
      _ = owned.buffer.id
      throw TestScopeError.boom
    }
    #expect(backend.liveCount == 0)
    #expect(backend.releasedIds.count == 2)
  }

  @Test("OwnedBuffer.take() transfers ownership without double-release")
  func ownedBufferTake() throws {
    let backend = MinimalCoreOnlyBackend()
    let escaped: DeviceBuffer
    do {
      let owned = try backend.allocateOwnedBuffer(bytes: 32)
      escaped = owned.take()
    }
    // take() 済みなのでスコープ脱出しても解放されない。
    #expect(backend.liveCount == 1)
    #expect(backend.releasedIds.isEmpty)

    backend.release(escaped)
    #expect(backend.liveCount == 0)
    #expect(backend.releasedIds == [escaped.id])
  }

  @Test("OwnedTensor uploads, reads, releases on error, and supports take()")
  func ownedTensorLifecycle() throws {
    let backend = MinimalCoreOnlyBackend()
    let shape = try TensorShape([4])

    do {
      let tensor = try backend.uploadOwnedFloat32([1.0, 2.0, 3.0, 4.0], shape: shape)
      let values = try backend.downloadFloat32(tensor.view)
      #expect(values == [1.0, 2.0, 3.0, 4.0])
      #expect(backend.liveCount == 1)
    }
    #expect(backend.liveCount == 0)

    let transferred: TensorView
    do {
      let tensor = try backend.allocateOwnedTensor(shape: shape)
      transferred = tensor.take()
    }
    #expect(backend.liveCount == 1)
    backend.release(transferred.buffer)
    #expect(backend.liveCount == 0)
  }

  @Test("withScratchScope releases tracked buffers in LIFO order on normal and error paths")
  func scratchScopeLIFO() throws {
    let backend = MinimalCoreOnlyBackend()
    let shape = try TensorShape([2, 2])

    let result = try backend.withScratchScope { scratch -> [Float] in
      let a = try scratch.uploadFloat32([1, 2, 3, 4], shape: shape)
      let b = try scratch.allocateTensor(shape: shape)
      let raw = try backend.allocate(bytes: 16, usage: .storage)
      scratch.track(raw)
      #expect(scratch.trackedCount == 3)
      try backend.elementwiseScale(input: a, scale: 3.0, output: b)
      return try backend.downloadFloat32(b)
    }
    #expect(result == [3, 6, 9, 12])
    #expect(backend.liveCount == 0)
    #expect(backend.releasedIds == backend.allocatedIds.reversed())

    #expect(throws: TestScopeError.self) {
      try backend.withScratchScope { scratch in
        _ = try scratch.allocateTensor(shape: shape)
        _ = try scratch.allocate(bytes: 32)
        throw TestScopeError.boom
      }
    }
    #expect(backend.liveCount == 0)
    #expect(backend.releasedIds.count == 5)
  }

  @Test("Minimal CoreComputeBackend inherits Qwen4 / Vision / Sampling defaults automatically")
  func twoTierCoreBackendDefaults() throws {
    let backend = MinimalCoreOnlyBackend()

    try backend.withScratchScope { scratch in
      // 1. Vision LayerNorm 既定フォールバック
      let x = try scratch.uploadFloat32([1, 2, 3, 4], shape: TensorShape([1, 4]))
      let w = try scratch.uploadFloat32([1, 1, 1, 1], shape: TensorShape([4]))
      let b = try scratch.uploadFloat32([0, 0, 0, 0], shape: TensorShape([4]))
      let lnOut = try scratch.allocateTensor(shape: TensorShape([1, 4]))
      try backend.layerNorm(input: x, weight: w, bias: b, eps: 1e-5, output: lnOut)
      let lnVals = try backend.downloadFloat32(lnOut)
      let mean = lnVals.reduce(0, +) / Float(lnVals.count)
      #expect(abs(mean) < 1e-5)

      // 2. Logit Penalty + Argmax 既定フォールバック
      let logits = try scratch.uploadFloat32([2.0, 5.0, 4.0, 1.0], shape: TensorShape([1, 4]))
      try backend.applyLogitPenalties(
        logits: logits,
        tokenIds: [1],
        tokenCounts: [1],
        rowAddedTokens: [],
        config: LogitPenaltyConfig(presencePenalty: 2.0)
      )
      let argmax = try backend.argmaxRows(logits: logits)
      // token 1 は 5.0 - 2.0 = 3.0 に減点されるため token 2 (4.0) が最大になる。
      #expect(argmax == [2])
    }
    #expect(backend.liveCount == 0)
  }

  @Test("LockedBox protects concurrent mutations safely")
  func lockedBoxConcurrency() {
    let counter = LockedBox(0)
    let iterations = 1_000
    DispatchQueue.concurrentPerform(iterations: iterations) { _ in
      counter.withLock { $0 += 1 }
    }
    #expect(counter.read() == iterations)
  }
}
