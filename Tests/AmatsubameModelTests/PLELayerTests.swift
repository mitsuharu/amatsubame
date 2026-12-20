import AmatsubameBackend
import AmatsubameCPU
import AmatsubameCore
import AmatsubameModel
import AmatsubameWeights
import Foundation
import Testing

@Suite("Tier 2: Engram / PLE（Layer 1 N-gram ハッシュ埋め込み）")
struct PLELayerTests {
  private func tinyFixtureDirectory() throws -> URL {
    let base = try #require(Bundle.module.resourceURL)
    return base.appendingPathComponent("Fixtures").appendingPathComponent("tiny-qwen4")
  }

  @Test("Layer 1 の PLE 埋め込みと出力が PyTorch Golden・逐次 Decode と一致する")
  func layer1PLEMatchesPyTorchAndStreamedDecode() throws {
    let dir = try tinyFixtureDirectory()
    let weights = try SafetensorsWeightStore(
      url: dir.appendingPathComponent("model.safetensors")
    )
    let golden = try SafetensorsWeightStore(
      url: dir.appendingPathComponent("golden.safetensors")
    )
    let config = Qwen4Config.tinyReference()
    let backend = CPUBackend()

    let inputIds = try GoldenParity.loadInt64Tensor(from: golden, name: "input_ids")
    let seqLen = inputIds.count
    let layer0OutValues = try golden.loadFloat32(for: "layer.0.out")
    let layer0Out = try backend.uploadFloat32(
      layer0OutValues,
      shape: try TensorShape([seqLen, config.hyperConnectionWidth])
    )

    let ple = try Qwen4PLELayer(
      config: config,
      layerIndex: 1,
      from: weights,
      onto: backend
    )

    // 1. N-gram ハッシュ参照（EOS 境界リセット含む）の完全一致検証
    var lookupState: PLEState? = nil
    let actualEmbed = try ple.lookupNGramEmbeddings(inputIds: inputIds, state: &lookupState)
    let expectedEmbed = try golden.loadFloat32(for: "layer.1.ple_embed")
    let embedParity = GoldenParity.compare(actualEmbed, expectedEmbed)
    #expect(embedParity.maxAbsError < 1e-6)
    #expect(embedParity.cosineSimilarity > 0.999999)

    // 2. Layer 1 PLE 全体出力（key/value ゲーティング + dilated causal Conv1D）の Golden Parity
    var noState: PLEState? = nil
    let prefillOut = try ple.forward(
      hiddenStates: layer0Out,
      inputIds: inputIds,
      state: &noState,
      backend: backend
    )
    let prefillValues = try backend.downloadFloat32(prefillOut)
    let expectedOut = try golden.loadFloat32(for: "layer.1.ple_out")
    let outParity = GoldenParity.compare(prefillValues, expectedOut)
    #expect(outParity.maxAbsError < 1e-4)
    #expect(outParity.cosineSimilarity > 0.99999)

    // 3. 1 トークンずつの PLEState 更新 Decode が一括 Prefill と一致すること
    var pleState: PLEState? = ple.makeInitialState()
    var streamedOut: [Float] = []
    streamedOut.reserveCapacity(prefillValues.count)

    for t in 0..<seqLen {
      let start = t * config.hyperConnectionWidth
      let row = Array(layer0OutValues[start..<(start + config.hyperConnectionWidth)])
      let stepHidden = try backend.uploadFloat32(
        row,
        shape: try TensorShape([1, config.hyperConnectionWidth])
      )
      let stepOut = try ple.forward(
        hiddenStates: stepHidden,
        inputIds: [inputIds[t]],
        state: &pleState,
        backend: backend
      )
      streamedOut.append(contentsOf: try backend.downloadFloat32(stepOut))
    }

    let streamParity = GoldenParity.compare(streamedOut, prefillValues)
    #expect(streamParity.maxAbsError < 1e-5)
    #expect(streamParity.cosineSimilarity > 0.999999)
  }
}
