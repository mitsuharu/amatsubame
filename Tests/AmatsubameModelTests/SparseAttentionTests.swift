import AmatsubameBackend
import AmatsubameCPU
import AmatsubameCore
import AmatsubameModel
import AmatsubameWeights
import Foundation
import Testing

@Suite("Tier 2: Qwen Sparse Attention と KV キャッシュ")
struct SparseAttentionTests {
  private func tinyFixtureDirectory() throws -> URL {
    let base = try #require(Bundle.module.resourceURL)
    return base.appendingPathComponent("Fixtures").appendingPathComponent("tiny-qwen4")
  }

  @Test("Layer 3 の full_attention 出力が PyTorch Golden と数値一致し、逐次 Decode とも一致する")
  func layer3AttentionMatchesPyTorchAndCachedDecode() throws {
    let dir = try tinyFixtureDirectory()
    let weights = try SafetensorsWeightStore(
      url: dir.appendingPathComponent("model.safetensors")
    )
    let golden = try SafetensorsWeightStore(
      url: dir.appendingPathComponent("golden.safetensors")
    )
    let config = Qwen4Config.tinyReference()
    let backend = CPUBackend()
    let seqLen = try GoldenParity.loadInt64Tensor(from: golden, name: "input_ids").count

    let layer2Out = try backend.uploadFloat32(
      try golden.loadFloat32(for: "layer.2.out"),
      shape: try TensorShape([seqLen, config.hyperConnectionWidth])
    )
    let attnHC = try HyperConnection(
      config: config,
      prefix: "model.language_model.layers.3.attn_hyper_connection",
      useCombine: true,
      from: weights,
      onto: backend
    )
    let mixed = try attnHC.mix(hyperInput: layer2Out, backend: backend).mixedInput

    let attention = try Qwen4SparseAttention(
      config: config,
      layerIndex: 3,
      from: weights,
      onto: backend
    )

    // 1. 一括 Prefill の PyTorch Golden Parity 検証
    var noCache: LayerKVCache? = nil
    let prefillOut = try attention.forward(
      hiddenStates: mixed,
      cache: &noCache,
      backend: backend
    )
    let prefillValues = try backend.downloadFloat32(prefillOut)
    let expectedValues = try golden.loadFloat32(for: "layer.3.self_attn_out")
    let parity = GoldenParity.compare(prefillValues, expectedValues)
    #expect(parity.maxAbsError < 1e-4)
    #expect(parity.cosineSimilarity > 0.99999)

    // 2. 1 トークンずつの KV キャッシュ付き Decode が一括 Prefill と一致すること
    let mixedValues = try backend.downloadFloat32(mixed)
    var kvCache: LayerKVCache? = LayerKVCache(
      numKVHeads: config.numKeyValueHeads,
      headDim: config.headDim
    )
    var streamedOut: [Float] = []
    streamedOut.reserveCapacity(prefillValues.count)

    for t in 0..<seqLen {
      let rowStart = t * config.hiddenSize
      let rowSlice = Array(mixedValues[rowStart..<(rowStart + config.hiddenSize)])
      let stepInput = try backend.uploadFloat32(
        rowSlice,
        shape: try TensorShape([1, config.hiddenSize])
      )
      let stepOut = try attention.forward(
        hiddenStates: stepInput,
        cache: &kvCache,
        backend: backend
      )
      streamedOut.append(contentsOf: try backend.downloadFloat32(stepOut))
    }

    #expect(kvCache?.seqLen == seqLen)
    let cacheParity = GoldenParity.compare(streamedOut, prefillValues)
    #expect(cacheParity.maxAbsError < 1e-5)
    #expect(cacheParity.cosineSimilarity > 0.999999)
  }

  @Test("LightningIndexerSelector が因果制約と未完末尾グループを守って上位グループを選択する")
  func lightningIndexerCausalSelection() {
    // totalKVLen = 10, queryPosition = 8（validTokens = 9）, compressRatio = 2
    // -> 完了済み 4 グループ [0..1], [2..3], [4..5], [6..7] + 未完末尾 [8]
    // budget = 4 -> 上位 2 グループ（group 3: 0.9, group 1: 0.7）+ 末尾 [8]
    let scores: [Float] = [0.1, 0.7, 0.2, 0.9, 5.0]
    let selected = LightningIndexerSelector.selectCausalTokenIndices(
      groupScores: scores,
      queryPosition: 8,
      totalKVLen: 10,
      budget: 4,
      compressRatio: 2
    )
    // 未来グループ 4（score 5.0）は選ばれず、group 1 ([2,3]) + group 3 ([6,7]) + tail [8] になる
    #expect(selected == [2, 3, 6, 7, 8])

    // 短文（validTokens <= budget）では全因果トークンをそのまま返す
    let shortSelected = LightningIndexerSelector.selectCausalTokenIndices(
      groupScores: scores,
      queryPosition: 3,
      totalKVLen: 10,
      budget: 4,
      compressRatio: 2
    )
    #expect(shortSelected == [0, 1, 2, 3])
  }
}
