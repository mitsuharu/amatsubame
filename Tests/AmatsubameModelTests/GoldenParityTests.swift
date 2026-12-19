import AmatsubameBackend
import AmatsubameCPU
import AmatsubameCore
import AmatsubameWeights
import Foundation
import Testing

#if canImport(Darwin)
  import Darwin
#elseif canImport(Glibc)
  import Glibc
#elseif canImport(ucrt)
  import ucrt
#endif

// PR #7〜#17 でも共通利用する Tier 2 Golden Parity 比較ユーティリティ。
enum GoldenParity {
  struct Metrics: Sendable {
    let maxAbsError: Float
    let meanAbsError: Float
    let cosineSimilarity: Double
  }

  static func compare(_ actual: [Float], _ expected: [Float]) -> Metrics {
    precondition(actual.count == expected.count, "Tensor element counts must match.")
    var maxAbs: Float = 0
    var sumAbs: Double = 0
    var dot: Double = 0
    var normA: Double = 0
    var normB: Double = 0

    for i in 0..<actual.count {
      let a = actual[i]
      let b = expected[i]
      let diff = abs(a - b)
      if diff > maxAbs {
        maxAbs = diff
      }
      sumAbs += Double(diff)
      let da = Double(a)
      let db = Double(b)
      dot += da * db
      normA += da * da
      normB += db * db
    }

    let meanAbs = actual.isEmpty ? 0 : Float(sumAbs / Double(actual.count))
    let denom = sqrt(normA) * sqrt(normB)
    let cosine = denom > 0 ? (dot / denom) : 1.0
    return Metrics(maxAbsError: maxAbs, meanAbsError: meanAbs, cosineSimilarity: cosine)
  }

  static func loadInt64Tensor(
    from store: any WeightStore,
    name: String
  ) throws -> [Int] {
    guard let meta = store.metadata(for: name) else {
      throw WeightsError.tensorNotFound(name)
    }
    return try store.withTensorBytes(for: name) { raw in
      let count = meta.shape.elementCount
      var result = [Int](repeating: 0, count: count)
      for i in 0..<count {
        let off = i * 8
        var bits: UInt64 = 0
        for b in 0..<8 {
          bits |= UInt64(raw[off + b]) << (b * 8)
        }
        result[i] = Int(Int64(bitPattern: bits))
      }
      return result
    }
  }
}

@Suite("Tier 2: Tiny Qwen4 PyTorch Golden Parity 基盤")
struct GoldenParityTests {
  private func tinyFixtureDirectory() throws -> URL {
    let base = try #require(Bundle.module.resourceURL)
    return base.appendingPathComponent("Fixtures").appendingPathComponent("tiny-qwen4")
  }

  @Test("Tiny Qwen4 フィクスチャの config.json が Qwen4Config.tinyReference() と一致する")
  func tinyFixtureConfigMatchesReference() throws {
    let dir = try tinyFixtureDirectory()
    let configData = try Data(contentsOf: dir.appendingPathComponent("config.json"))
    let decoded = try Qwen4Config.decode(from: configData)
    #expect(decoded == Qwen4Config.tinyReference())
  }

  @Test("PyTorch Golden テンソルに対して Embedding・Grouped RMSNorm・LM Head が数値一致する")
  func basePrimitivesMatchPyTorchGolden() throws {
    let dir = try tinyFixtureDirectory()
    let weights = try SafetensorsWeightStore(
      url: dir.appendingPathComponent("model.safetensors")
    )
    let golden = try SafetensorsWeightStore(
      url: dir.appendingPathComponent("golden.safetensors")
    )
    let config = Qwen4Config.tinyReference()
    let backend = CPUBackend()

    // 1. Embedding Lookup Parity
    let inputIds = try GoldenParity.loadInt64Tensor(from: golden, name: "input_ids")
    let embedTableValues = try weights.loadFloat32(
      for: "model.language_model.embed_tokens.weight"
    )
    let embedTable = try backend.uploadFloat32(
      embedTableValues,
      shape: try TensorShape([config.vocabSize, config.hiddenSize]),
      usage: .weights
    )
    let embedOut = try backend.allocateTensor(
      shape: try TensorShape([inputIds.count, config.hiddenSize])
    )
    try backend.embeddingLookup(table: embedTable, tokenIds: inputIds, output: embedOut)

    let embedParity = GoldenParity.compare(
      try backend.downloadFloat32(embedOut),
      try golden.loadFloat32(for: "embed_tokens_out")
    )
    #expect(embedParity.maxAbsError < 1e-6)
    #expect(embedParity.cosineSimilarity > 0.999999)

    // 2. Layer 0 Hyper-Connection Grouped RMSNorm (1.0 + weight, group_size = hidden_size) Parity
    let hcInitialValues = try golden.loadFloat32(for: "hc_initial")
    let hcInitial = try backend.uploadFloat32(
      hcInitialValues,
      shape: try TensorShape([inputIds.count, config.hyperConnectionWidth])
    )
    let hcNormKey = "model.language_model.layers.0.attn_hyper_connection.hc_norm.weight"
    let hcNormWeight = try backend.uploadFloat32(
      try weights.loadFloat32(for: hcNormKey),
      shape: try TensorShape([config.hyperConnectionWidth]),
      usage: .weights
    )
    let hcNormOut = try backend.allocateTensor(
      shape: try TensorShape([inputIds.count, config.hyperConnectionWidth])
    )
    try backend.rmsNorm(
      input: hcInitial,
      weight: hcNormWeight,
      eps: Float(config.rmsNormEps),
      weightOffset: 1.0,
      groupSize: config.hiddenSize,
      output: hcNormOut
    )

    let hcNormParity = GoldenParity.compare(
      try backend.downloadFloat32(hcNormOut),
      try golden.loadFloat32(for: "layer.0.attn_hc.normed")
    )
    #expect(hcNormParity.maxAbsError < 1e-5)
    #expect(hcNormParity.cosineSimilarity > 0.999999)

    // 3. Final LM Head Linear Parity & Argmax Next Token Agreement
    let finalHidden = try backend.uploadFloat32(
      try golden.loadFloat32(for: "final_hidden"),
      shape: try TensorShape([inputIds.count, config.hiddenSize])
    )
    let lmHeadView = try backend.uploadFloat32(
      try weights.loadFloat32(for: "lm_head.weight"),
      shape: try TensorShape([config.vocabSize, config.hiddenSize]),
      usage: .weights
    )
    let lmHeadMatrix = try MatrixWeightView(
      buffer: lmHeadView.buffer,
      outFeatures: config.vocabSize,
      inFeatures: config.hiddenSize,
      quantFormat: .none(.float32)
    )
    let logitsOut = try backend.allocateTensor(
      shape: try TensorShape([inputIds.count, config.vocabSize])
    )
    try backend.linear(input: finalHidden, weight: lmHeadMatrix, output: logitsOut)

    let actualLogits = try backend.downloadFloat32(logitsOut)
    let expectedLogits = try golden.loadFloat32(for: "logits")
    let logitsParity = GoldenParity.compare(actualLogits, expectedLogits)
    #expect(logitsParity.maxAbsError < 1e-4)
    #expect(logitsParity.cosineSimilarity > 0.99999)

    // 最終トークン位置の argmax が PyTorch の next_token_id と完全一致すること
    let expectedNextToken = try GoldenParity.loadInt64Tensor(from: golden, name: "next_token_id")[0]
    let lastOffset = (inputIds.count - 1) * config.vocabSize
    let lastSlice = Array(actualLogits[lastOffset..<(lastOffset + config.vocabSize)])
    let actualNextToken = try #require(
      lastSlice.enumerated().max(by: { $0.element < $1.element })?.offset
    )
    #expect(actualNextToken == expectedNextToken)
  }
}
