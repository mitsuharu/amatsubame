import AmatsubameBackend
import AmatsubameCPU
import AmatsubameCore
import AmatsubameModel
import AmatsubameWeights
import Foundation
import Testing

private final class ZeroUploadTrackingBackend: ComputeBackend, @unchecked Sendable {
  private let cpu = CPUBackend()
  private let lock = NSLock()
  private var _uploadedBytes: Int = 0
  private var _clearedBytes: Int = 0
  private var _clearCalls: Int = 0
  private var _kickCalls: Int = 0

  var capabilities: DeviceCapabilities {
    DeviceCapabilities(
      deviceName: "SimulatedGPU-ZeroFill-Spy",
      vramBytes: 64 * 1024 * 1024,
      maxKernelTier: cpu.capabilities.maxKernelTier
    )
  }

  var uploadedBytes: Int {
    lock.lock()
    defer { lock.unlock() }
    return _uploadedBytes
  }

  var clearedBytes: Int {
    lock.lock()
    defer { lock.unlock() }
    return _clearedBytes
  }

  var clearCalls: Int {
    lock.lock()
    defer { lock.unlock() }
    return _clearCalls
  }

  var kickCalls: Int {
    lock.lock()
    defer { lock.unlock() }
    return _kickCalls
  }

  func resetCounters() {
    lock.lock()
    _uploadedBytes = 0
    _clearedBytes = 0
    _clearCalls = 0
    _kickCalls = 0
    lock.unlock()
  }

  func allocate(bytes: Int, usage: BufferUsage) throws -> DeviceBuffer {
    try cpu.allocate(bytes: bytes, usage: usage)
  }

  func release(_ buffer: DeviceBuffer) {
    cpu.release(buffer)
  }

  func upload(_ data: UnsafeRawBufferPointer, to buffer: DeviceBuffer, offset: Int) throws {
    lock.lock()
    _uploadedBytes += data.count
    lock.unlock()
    try cpu.upload(data, to: buffer, offset: offset)
  }

  func clearBuffer(_ buffer: DeviceBuffer, offset: Int, byteCount: Int) throws {
    lock.lock()
    _clearedBytes += byteCount
    _clearCalls += 1
    lock.unlock()
    try cpu.clearBuffer(buffer, offset: offset, byteCount: byteCount)
  }

  func kickPendingWork() throws {
    lock.lock()
    _kickCalls += 1
    lock.unlock()
  }

  func download(
    from buffer: DeviceBuffer,
    offset: Int,
    into dest: UnsafeMutableRawBufferPointer
  ) throws {
    try cpu.download(from: buffer, offset: offset, into: dest)
  }

  func rmsNorm(
    input: TensorView,
    weight: TensorView,
    eps: Float,
    weightOffset: Float,
    groupSize: Int?,
    output: TensorView
  ) throws {
    try cpu.rmsNorm(
      input: input,
      weight: weight,
      eps: eps,
      weightOffset: weightOffset,
      groupSize: groupSize,
      output: output
    )
  }

  func linear(input: TensorView, weight: MatrixWeightView, output: TensorView) throws {
    try cpu.linear(input: input, weight: weight, output: output)
  }

  func silu(input: TensorView, output: TensorView) throws {
    try cpu.silu(input: input, output: output)
  }

  func sigmoid(input: TensorView, output: TensorView) throws {
    try cpu.sigmoid(input: input, output: output)
  }

  func siluMul(gate: TensorView, up: TensorView, output: TensorView) throws {
    try cpu.siluMul(gate: gate, up: up, output: output)
  }

  func softmax(input: TensorView, output: TensorView) throws {
    try cpu.softmax(input: input, output: output)
  }

  func elementwiseAdd(lhs: TensorView, rhs: TensorView, output: TensorView) throws {
    try cpu.elementwiseAdd(lhs: lhs, rhs: rhs, output: output)
  }

  func elementwiseMul(lhs: TensorView, rhs: TensorView, output: TensorView) throws {
    try cpu.elementwiseMul(lhs: lhs, rhs: rhs, output: output)
  }

  func embeddingLookup(table: TensorView, tokenIds: [Int], output: TensorView) throws {
    try cpu.embeddingLookup(table: table, tokenIds: tokenIds, output: output)
  }

  func applyPartialRoPE(
    tensor: TensorView,
    positions: [Int],
    rotaryDim: Int,
    ropeTheta: Double,
    output: TensorView
  ) throws {
    try cpu.applyPartialRoPE(
      tensor: tensor,
      positions: positions,
      rotaryDim: rotaryDim,
      ropeTheta: ropeTheta,
      output: output
    )
  }
}

@Suite("Phase 16-3: 遅延ゼロ状態・GPU clearBuffer 初期化・単一チャンク先行 Kick テスト")
struct Phase16ZeroInitAndNarrowCoopMatTests {
  private func tinyFixtureDirectory() throws -> URL {
    let base = try #require(Bundle.module.resourceURL)
    return base.appendingPathComponent("Fixtures").appendingPathComponent("tiny-qwen4")
  }

  @Test("GatedDeltaNetState と PLEState が初期ゼロ配列を遅延実体化し、インプレース変更と reset() を正確に扱う")
  func lazyZeroStateBackingAndEstimatedBytes() {
    var gdn = GatedDeltaNetState(
      convDim: 16,
      convKernelDim: 4,
      numVHeads: 4,
      headKDim: 8,
      headVDim: 8
    )
    #expect(gdn.isConvHistoryZero)
    #expect(gdn.isRecurrentStateZero)
    #expect(gdn.convHistoryElementCount == 48)
    #expect(gdn.recurrentElementCount == 256)

    var ple = PLEState(ngramSize: 3, eosTokenId: 2, hcWidth: 32, convKernelSize: 3)
    #expect(ple.isConvHistoryZero)
    #expect(ple.convHistoryElementCount == 192)

    // estimatedBytes 参照だけでは遅延ゼロ状態が崩れないこと
    let snap = Qwen4StepStateSnapshot(deltaNetStates: [0: gdn], pleStates: [1: ple])
    let expectedBytes =
      (48 + 256) * MemoryLayout<Float>.stride
      + 2 * MemoryLayout<Int>.stride
      + 192 * MemoryLayout<Float>.stride
    #expect(snap.estimatedBytes == expectedBytes)
    #expect(snap.deltaNetStates[0]?.isRecurrentStateZero == true)
    #expect(snap.pleStates[1]?.isConvHistoryZero == true)

    // サブスクリプト変更（_modify）で実配列へ移行し、reset() で再びゼロ保持へ戻ること
    gdn.recurrentState[17] = 3.25
    #expect(!gdn.isRecurrentStateZero)
    #expect(gdn.isConvHistoryZero)
    #expect(gdn.recurrentState[17] == 3.25)
    #expect(gdn.recurrentState[0] == 0)

    ple.convHistory[5] = -1.5
    #expect(!ple.isConvHistoryZero)
    #expect(ple.convHistory[5] == -1.5)

    gdn.reset()
    ple.reset()
    #expect(gdn.isConvHistoryZero)
    #expect(gdn.isRecurrentStateZero)
    #expect(ple.isConvHistoryZero)
    #expect(ple.previousTokens == [2, 2])
  }

  @Test("DeltaNetDeviceStateBox と PLEDeviceStateBox が初期ゼロ状態を upload ゼロ（clearBuffer のみ）で構築・復元する")
  func deviceStateBoxesUseClearBufferWithoutHostUploads() throws {
    let spy = ZeroUploadTrackingBackend()
    let gdnBox = DeltaNetDeviceStateBox(backend: spy)
    let pleBox = PLEDeviceStateBox(backend: spy)

    let initialGDN = GatedDeltaNetState(
      convDim: 16,
      convKernelDim: 4,
      numVHeads: 4,
      headKDim: 8,
      headVDim: 8
    )
    let initialPLE = PLEState(ngramSize: 3, eosTokenId: 2, hcWidth: 32, convKernelSize: 3)

    let devGDN = try gdnBox.getOrCreate(layerIndex: 0, initial: initialGDN)
    let devPLE = try pleBox.getOrCreate(layerIndex: 1, initial: initialPLE)

    #expect(spy.uploadedBytes == 0)
    #expect(spy.clearCalls == 3)
    #expect(spy.clearedBytes == (48 + 256 + 192) * 4)
    #expect(try spy.downloadFloat32(devGDN.convHistory).allSatisfy { $0 == 0 })
    #expect(try spy.downloadFloat32(devGDN.recurrentState).allSatisfy { $0 == 0 })
    #expect(try spy.downloadFloat32(devPLE).allSatisfy { $0 == 0 })

    // 非ゼロ値を書き込んだ後、ゼロ状態スナップショットからの restoreAllFromHost でも upload ゼロでクリアされること
    var nonZeroGDN = initialGDN
    nonZeroGDN.recurrentState = [Float](repeating: 1.0, count: initialGDN.recurrentElementCount)
    nonZeroGDN.convHistory = [Float](repeating: 2.0, count: initialGDN.convHistoryElementCount)
    #expect(try gdnBox.restoreAllFromHost([0: nonZeroGDN]))
    #expect(try spy.downloadFloat32(devGDN.recurrentState).first == 1.0)

    spy.resetCounters()
    #expect(try gdnBox.restoreAllFromHost([0: initialGDN]))
    #expect(try pleBox.restoreAllFromHost([1: initialPLE]))
    #expect(spy.uploadedBytes == 0)
    #expect(spy.clearCalls == 3)
    #expect(try spy.downloadFloat32(devGDN.recurrentState).allSatisfy { $0 == 0 })
    #expect(try spy.downloadFloat32(devGDN.convHistory).allSatisfy { $0 == 0 })
  }

  @Test("CPUBackend.clearBuffer が部分区間・0バイト・範囲外エラーを正確に処理し、単一/複数チャンク Prefill の結果が一致する")
  func clearBufferBoundariesAndChunkedPrefillKickConsistency() throws {
    let cpu = CPUBackend()
    let view = try cpu.uploadFloat32([1, 2, 3, 4, 5], shape: TensorShape([5]))
    defer { cpu.release(view.buffer) }

    try cpu.clearBuffer(view.buffer, offset: 4, byteCount: 0)
    #expect(try cpu.downloadFloat32(view) == [1, 2, 3, 4, 5])

    try cpu.clearBuffer(view.buffer, offset: 4, byteCount: 8)
    #expect(try cpu.downloadFloat32(view) == [1, 0, 0, 4, 5])

    #expect(throws: (any Error).self) {
      try cpu.clearBuffer(view.buffer, offset: 16, byteCount: 8)
    }

    let dir = try tinyFixtureDirectory()
    let config = try Qwen4Config.decode(
      from: Data(contentsOf: dir.appendingPathComponent("config.json"))
    )
    let weights = try SafetensorsWeightStore(url: dir.appendingPathComponent("model.safetensors"))

    let spy = ZeroUploadTrackingBackend()
    let spyModel = try Qwen4Model(config: config, from: weights, backend: spy)
    let refModel = try Qwen4Model(config: config, from: weights, backend: CPUBackend())
    let tokens = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]

    // 単一チャンク（seqLen == 10 > 4）では Layer 0 直後の先行 kickPendingWork() が発火し、出力が完全一致すること
    spy.resetCounters()
    var singleCache: Qwen4Cache? = spyModel.makeCache()
    let singleTok = try spyModel.forwardLastTokenGreedy(
      inputIds: tokens,
      cache: &singleCache,
      prefillChunkSize: 256
    )
    #expect(spy.kickCalls >= 1)

    var refCache: Qwen4Cache? = refModel.makeCache()
    let refTok = try refModel.forwardLastTokenGreedy(
      inputIds: tokens,
      cache: &refCache,
      prefillChunkSize: 256
    )
    #expect(singleTok == refTok)

    // 複数チャンク分割時（chunk=5 × 2）でも第 2 チャンクは前段飛行中を保護しつつ同一トークンを返すこと
    var chunkedCache: Qwen4Cache? = spyModel.makeCache()
    let chunkedTok = try spyModel.forwardLastTokenGreedy(
      inputIds: tokens,
      cache: &chunkedCache,
      prefillChunkSize: 5
    )
    #expect(chunkedTok == refTok)
  }
}
