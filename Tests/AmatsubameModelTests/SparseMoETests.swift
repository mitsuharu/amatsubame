import AmatsubameBackend
import AmatsubameCPU
import AmatsubameCore
import AmatsubameModel
import AmatsubameWeights
import Foundation
import Testing

@Suite("Tier 2: MoE ルーター・Routed Experts・Shared Expert")
struct SparseMoETests {
  private func tinyFixtureDirectory() throws -> URL {
    let base = try #require(Bundle.module.resourceURL)
    return base.appendingPathComponent("Fixtures").appendingPathComponent("tiny-qwen4")
  }

  @Test("Layer 0 の Sparse MoE 出力と MLP Hyper-Connection 合成が PyTorch Golden と一致する")
  func layer0MoEMatchesPyTorchGolden() throws {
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

    let afterAttn = try backend.uploadFloat32(
      try golden.loadFloat32(for: "layer.0.after_attn"),
      shape: try TensorShape([seqLen, config.hyperConnectionWidth])
    )
    let mlpHC = try HyperConnection(
      config: config,
      prefix: "model.language_model.layers.0.mlp_hyper_connection",
      useCombine: true,
      from: weights,
      onto: backend
    )
    let mixResult = try mlpHC.mix(hyperInput: afterAttn, backend: backend)
    let inject = try #require(mixResult.injectionWeights)

    let moe = try Qwen4SparseMoE(
      config: config,
      layerIndex: 0,
      from: weights,
      onto: backend
    )
    let mlpOut = try moe.forward(hiddenStates: mixResult.mixedInput, backend: backend)

    let mlpParity = GoldenParity.compare(
      try backend.downloadFloat32(mlpOut),
      try golden.loadFloat32(for: "layer.0.mlp_out")
    )
    #expect(mlpParity.maxAbsError < 1e-4)
    #expect(mlpParity.cosineSimilarity > 0.99999)

    let layer0Out = try mlpHC.combine(
      hyperInput: afterAttn,
      blockOutput: mlpOut,
      injectionWeights: inject,
      backend: backend
    )
    let layerOutParity = GoldenParity.compare(
      try backend.downloadFloat32(layer0Out),
      try golden.loadFloat32(for: "layer.0.out")
    )
    #expect(layerOutParity.maxAbsError < 1e-4)
    #expect(layerOutParity.cosineSimilarity > 0.99999)
  }

  @Test("MoERouter が Top-K 選択・同率時の決定論的タイブレーク・重み正規化を行う")
  func routerTopKSelectionAndNormalization() {
    let probs: [Float] = [0.1, 0.4, 0.4, 0.05, 0.05]
    let top2 = MoERouter.selectTopK(probabilities: probs, topK: 2, normalizeWeights: true)
    #expect(top2.count == 2)
    #expect(top2[0].expertIndex == 1)
    #expect(top2[1].expertIndex == 2)
    #expect(abs(top2[0].weight - 0.5) < 1e-6)
    #expect(abs(top2[1].weight - 0.5) < 1e-6)

    let unnormalized = MoERouter.selectTopK(
      probabilities: probs,
      topK: 2,
      normalizeWeights: false
    )
    #expect(abs(unnormalized[0].weight - 0.4) < 1e-6)
  }
}
