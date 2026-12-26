import AmatsubameBackend
import AmatsubameCPU
import AmatsubameCore
import AmatsubameModel
import AmatsubameWeights
import Foundation
import Testing

private struct InMemoryWeightStore: WeightStore {
  struct Entry {
    let meta: TensorMetadata
    let bytes: Data
  }

  let entries: [String: Entry]

  var tensorNames: [String] { Array(entries.keys).sorted() }

  func metadata(for name: String) -> TensorMetadata? {
    entries[name]?.meta
  }

  func withTensorBytes<R>(
    for name: String,
    _ body: (UnsafeRawBufferPointer) throws -> R
  ) throws -> R {
    guard let entry = entries[name] else {
      throw ModelError.missingTensor(name)
    }
    return try entry.bytes.withUnsafeBytes(body)
  }
}

@Suite("Phase 14-1: Core Correctness & Safety Tests")
struct Phase14CoreCorrectnessTests {
  private func loadTinyModel() throws -> (Qwen4Model, Qwen4Config) {
    let base = try #require(Bundle.module.resourceURL)
    let dir = base.appendingPathComponent("Fixtures").appendingPathComponent("tiny-qwen4")
    let configData = try Data(contentsOf: dir.appendingPathComponent("config.json"))
    let config = try Qwen4Config.decode(from: configData)
    let store = try SafetensorsWeightStore(url: dir.appendingPathComponent("model.safetensors"))
    let model = try Qwen4Model(config: config, from: store, backend: CPUBackend())
    return (model, config)
  }

  @Test("LayerKVSnapshot.sliced(to:) preserves exact Q8_0 (.int8) head-row byte stride")
  func q8KVSnapshotSliceByteStride() throws {
    let seqLen = 10
    let numKVHeads = 2
    let headDim = 256
    let headRowBytes = Q8KVBlockLayout.headRowBytes(headDim: headDim)
    #expect(headRowBytes == 272)
    let tokenBytes = numKVHeads * headRowBytes

    let totalFloats = seqLen * numKVHeads * headDim
    let kFloats = (0..<totalFloats).map { Float(($0 % 31) - 15) * 0.1 }
    let vFloats = (0..<totalFloats).map { Float(($0 % 29) - 14) * 0.1 }
    let kQ8 = Q8KVBlockLayout.quantizeHeadRows(kFloats, headDim: headDim)
    let vQ8 = Q8KVBlockLayout.quantizeHeadRows(vFloats, headDim: headDim)
    let kData = kQ8.withUnsafeBytes { Data($0) }
    let vData = vQ8.withUnsafeBytes { Data($0) }
    #expect(kData.count == seqLen * tokenBytes)

    let snap = LayerKVSnapshot(
      seqLen: seqLen,
      numKVHeads: numKVHeads,
      headDim: headDim,
      storageDType: .int8,
      kRawBytes: kData,
      vRawBytes: vData
    )
    let sliced = snap.sliced(to: 4)
    #expect(sliced.seqLen == 4)
    #expect(sliced.kRawBytes.count == 4 * tokenBytes)
    #expect(sliced.vRawBytes.count == 4 * tokenBytes)

    // AttentionDeviceKVBox への生復元が成功し、サイズ不一致フォールバックにならないこと。
    let backend = CPUBackend()
    let box = AttentionDeviceKVBox(backend: backend, storageDType: .int8)
    let restored = try box.restoreLayerRaw(layerIndex: 3, snapshot: sliced)
    #expect(restored)
    #expect(box.seqLen(for: 3) == 4)

    // clearLayer が該当層の GPU KV エントリ自体を解放・削除すること。
    box.clearLayer(layerIndex: 3)
    #expect(!box.hasLayer(3))
    #expect(box.seqLen(for: 3) == nil)
  }

  @Test("restoreFromFullSnapshot clears stale device KV when falling back to host KV")
  func restoreClearsStaleDeviceKVOnFallback() throws {
    let backend = CPUBackend()
    let fullLayer = 3
    let numKV = 2
    let hd = 32
    let q8TokenBytes = numKV * Q8KVBlockLayout.headRowBytes(headDim: hd)
    let devBox = AttentionDeviceKVBox(backend: backend, storageDType: .int8)
    var cache = Qwen4Cache(
      kvCaches: [fullLayer: LayerKVCache(numKVHeads: numKV, headDim: hd)],
      deltaNetStates: [:],
      pleStates: [:],
      attentionDeviceKV: devBox
    )

    // 先に旧セッションの 6 トークンを GPU Q8_0 ボックスへ載せる。
    let staleSnap = LayerKVSnapshot(
      seqLen: 6,
      numKVHeads: numKV,
      headDim: hd,
      storageDType: .int8,
      kRawBytes: Data(repeating: 0, count: 6 * q8TokenBytes),
      vRawBytes: Data(repeating: 0, count: 6 * q8TokenBytes)
    )
    #expect(try devBox.restoreLayerRaw(layerIndex: fullLayer, snapshot: staleSnap))
    #expect(devBox.seqLen(for: fullLayer) == 6)

    // 別精度（FP32）スナップショットを復元すると devBox はフォールバックし、
    // 旧 GPU KV（seqLen=6）が確実にクリアされて 0 になること。
    let fp32Bytes = Data(repeating: 0, count: 2 * numKV * hd * 4)
    let fp32Snap = LayerKVSnapshot(
      seqLen: 2,
      numKVHeads: numKV,
      headDim: hd,
      storageDType: .float32,
      kRawBytes: fp32Bytes,
      vRawBytes: fp32Bytes
    )
    let fullSnap = Qwen4FullPrefixSnapshot(
      tokenCount: 2,
      kvPrecision: .float32,
      kvLayers: [fullLayer: fp32Snap],
      stepState: Qwen4StepStateSnapshot()
    )
    try cache.restoreFromFullSnapshot(fullSnap)
    #expect(!devBox.hasLayer(fullLayer))
    #expect(devBox.seqLen(for: fullLayer) == nil)
    #expect(cache.kvCaches[fullLayer]?.seqLen == 2)

    // 同一 AttentionDeviceKVBox 上の別レイヤーが存在する場合、seqLen == 0 の単層復元が他層を巻き込まないこと。
    let siblingLayer = 7
    #expect(try devBox.restoreLayerRaw(layerIndex: siblingLayer, snapshot: staleSnap))
    #expect(devBox.seqLen(for: siblingLayer) == 6)
    let zeroSnap = LayerKVSnapshot(
      seqLen: 0,
      numKVHeads: numKV,
      headDim: hd,
      storageDType: .int8,
      kRawBytes: Data(),
      vRawBytes: Data()
    )
    #expect(try devBox.restoreLayerRaw(layerIndex: fullLayer, snapshot: zeroSnap))
    #expect(devBox.seqLen(for: siblingLayer) == 6)

    // Tiny Qwen4 実モデルで、stale GPU KV を持つキャッシュへホスト FP32 フルスナップショットを
    // フォールバック復元した後の次トークン model.forward が純ホストキャッシュと完全一致すること。
    let (tinyModel, _) = try loadTinyModel()
    var pureHostCache: Qwen4Cache? = tinyModel.makeCache(kvPrecision: .float32)
    _ = try tinyModel.forward(inputIds: [1, 2, 3], cache: &pureHostCache)
    let capturedFullOpt = try pureHostCache?.captureFullSnapshot(kvPrecision: .float32)
    let capturedFull = try #require(capturedFullOpt)
    let expectedNextLogits = try tinyModel.forward(inputIds: [4], cache: &pureHostCache)

    // attentionDeviceKVBox (.int8) を装着したキャッシュを作り、stale エントリを入れた上で
    // .float32 の capturedFull を復元（精度不一致によりホスト KV フォールバック経路を通る）。
    let baseCache = tinyModel.makeCache(kvPrecision: .float32)
    let mockDevBox = AttentionDeviceKVBox(backend: tinyModel.backend, storageDType: .int8)
    for layerIdx in baseCache.kvCaches.keys {
      let dummyBytes = Data(
        repeating: 0,
        count: 5 * tinyModel.config.numKeyValueHeads
          * Q8KVBlockLayout.headRowBytes(headDim: tinyModel.config.headDim)
      )
      _ = try mockDevBox.restoreLayerRaw(
        layerIndex: layerIdx,
        snapshot: LayerKVSnapshot(
          seqLen: 5,
          numKVHeads: tinyModel.config.numKeyValueHeads,
          headDim: tinyModel.config.headDim,
          storageDType: .int8,
          kRawBytes: dummyBytes,
          vRawBytes: dummyBytes
        )
      )
    }
    var fallbackCache: Qwen4Cache? = Qwen4Cache(
      kvCaches: baseCache.kvCaches,
      deltaNetStates: baseCache.deltaNetStates,
      pleStates: baseCache.pleStates,
      attentionDeviceKV: mockDevBox
    )
    try fallbackCache?.restoreFromFullSnapshot(capturedFull)
    let actualNextLogits = try tinyModel.forward(inputIds: [4], cache: &fallbackCache)
    #expect(actualNextLogits.count == expectedNextLogits.count)
    let maxDiff = zip(actualNextLogits, expectedNextLogits).map { abs($0 - $1) }.max() ?? 0
    #expect(maxDiff < 1e-5)
  }

  @Test("WeightLoader.loadTensorAsFloat32 converts BF16 and FP16 norm vectors to Float32")
  func loadTensorAsFloat32ConvertsHalfTypes() throws {
    let backend = CPUBackend()
    let expected: [Float] = [1.0, -0.5, 0.25, 2.0]
    let bf16Bytes = expected.map { BFloat16Bits($0).bitPattern }.withUnsafeBytes { Data($0) }
    let f16Bytes = expected.map { Float16Bits($0).bitPattern }.withUnsafeBytes { Data($0) }
    let shape = try TensorShape([4])
    let store = InMemoryWeightStore(entries: [
      "q_norm_bf16": .init(
        meta: TensorMetadata(
          name: "q_norm_bf16",
          shape: shape,
          quantFormat: .none(.bfloat16),
          byteOffset: 0,
          byteLength: bf16Bytes.count
        ),
        bytes: bf16Bytes
      ),
      "k_norm_f16": .init(
        meta: TensorMetadata(
          name: "k_norm_f16",
          shape: shape,
          quantFormat: .none(.float16),
          byteOffset: 0,
          byteLength: f16Bytes.count
        ),
        bytes: f16Bytes
      ),
    ])

    let qView = try WeightLoader.loadTensorAsFloat32(
      named: "q_norm_bf16", expectedShape: [4], from: store, onto: backend
    )
    defer { backend.release(qView.buffer) }
    let kView = try WeightLoader.loadTensorAsFloat32(
      named: "k_norm_f16", expectedShape: [4], from: store, onto: backend
    )
    defer { backend.release(kView.buffer) }

    #expect(qView.dtype == .float32)
    #expect(kView.dtype == .float32)
    #expect(try backend.downloadFloat32(qView) == expected)
    #expect(try backend.downloadFloat32(kView) == expected)
  }

  @Test("Qwen4Model.generateSpeculative matches generate with repetition & presence penalties")
  func generateSpeculativeAppliesPenalties() throws {
    let (model, _) = try loadTinyModel()
    let prompt = [1, 2, 3, 4]
    let penalized = SamplingParameters(
      temperature: 0.0,
      presencePenalty: 1.5,
      frequencyPenalty: 0.3,
      repetitionPenalty: 1.25
    )
    let baseline = try model.generate(
      promptTokens: prompt,
      maxNewTokens: 12,
      parameters: penalized
    )
    let specGeneric = try model.generateSpeculative(
      promptTokens: prompt,
      maxNewTokens: 12,
      parameters: penalized,
      speculativeConfig: SpeculativeConfig(draftTokens: 2)
    )
    #expect(specGeneric.tokens == baseline)
  }

  @Test("SamplingParameters validates repetitionPenalty bounds and Q8KV quantize handles NaN/Inf")
  func safetyBoundsAndQuantizeClamping() throws {
    let tiny = SamplingParameters(repetitionPenalty: 1e-38)
    let huge = SamplingParameters(repetitionPenalty: 1e38)
    let validLow = SamplingParameters(repetitionPenalty: 0.01)
    let validHigh = SamplingParameters(repetitionPenalty: 100.0)
    #expect(throws: ModelError.self) { try tiny.validate() }
    #expect(throws: ModelError.self) { try huge.validate() }
    try validLow.validate()
    try validHigh.validate()

    var badRow = [Float](repeating: 1.0, count: 32)
    badRow[0] = .nan
    badRow[1] = .infinity
    badRow[2] = -.infinity
    badRow[3] = 1e30
    let quantized = Q8KVBlockLayout.quantizeHeadRows(badRow, headDim: 32)
    #expect(quantized.count == 9)
  }
}
