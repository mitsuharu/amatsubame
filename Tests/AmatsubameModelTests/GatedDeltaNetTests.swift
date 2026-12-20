import AmatsubameBackend
import AmatsubameCPU
import AmatsubameCore
import AmatsubameModel
import AmatsubameWeights
import Foundation
import Testing

@Suite("Tier 2: GatedDeltaNet 線形アテンションと SSM 状態")
struct GatedDeltaNetTests {
  private func tinyFixtureDirectory() throws -> URL {
    let base = try #require(Bundle.module.resourceURL)
    return base.appendingPathComponent("Fixtures").appendingPathComponent("tiny-qwen4")
  }

  @Test("Layer 0 の linear_attn 出力が PyTorch Golden と数値一致し、逐次 Decode とも一致する")
  func layer0GatedDeltaNetMatchesPyTorchAndStreamedDecode() throws {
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

    let mixedValues = try golden.loadFloat32(for: "layer.0.attn_hc.mixed_input")
    let mixed = try backend.uploadFloat32(
      mixedValues,
      shape: try TensorShape([seqLen, config.hiddenSize])
    )

    let deltaNet = try Qwen4GatedDeltaNet(
      config: config,
      layerIndex: 0,
      from: weights,
      onto: backend
    )

    // 1. 一括 Prefill の PyTorch Golden Parity 検証
    var noState: GatedDeltaNetState? = nil
    let prefillOut = try deltaNet.forward(
      hiddenStates: mixed,
      state: &noState,
      backend: backend
    )
    let prefillValues = try backend.downloadFloat32(prefillOut)
    let expectedValues = try golden.loadFloat32(for: "layer.0.linear_attn_out")

    let parity = GoldenParity.compare(prefillValues, expectedValues)
    #expect(parity.maxAbsError < 1e-4)
    #expect(parity.cosineSimilarity > 0.99999)

    // 2. 1 トークンずつの SSM + Conv1D 状態更新 Decode が一括 Prefill と一致すること
    var recurrentState: GatedDeltaNetState? = deltaNet.makeInitialState()
    var streamedOut: [Float] = []
    streamedOut.reserveCapacity(prefillValues.count)

    for t in 0..<seqLen {
      let start = t * config.hiddenSize
      let row = Array(mixedValues[start..<(start + config.hiddenSize)])
      let stepInput = try backend.uploadFloat32(
        row,
        shape: try TensorShape([1, config.hiddenSize])
      )
      let stepOut = try deltaNet.forward(
        hiddenStates: stepInput,
        state: &recurrentState,
        backend: backend
      )
      streamedOut.append(contentsOf: try backend.downloadFloat32(stepOut))
    }

    let streamParity = GoldenParity.compare(streamedOut, prefillValues)
    #expect(streamParity.maxAbsError < 1e-5)
    #expect(streamParity.cosineSimilarity > 0.999999)
  }
}
