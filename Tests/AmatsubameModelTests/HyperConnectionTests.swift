import AmatsubameBackend
import AmatsubameCPU
import AmatsubameCore
import AmatsubameModel
import AmatsubameWeights
import Foundation
import Testing

@Suite("Tier 2: Hyper-Connections（4 ストリーム残差接続）Golden Parity")
struct HyperConnectionTests {
  private func tinyFixtureDirectory() throws -> URL {
    let base = try #require(Bundle.module.resourceURL)
    return base.appendingPathComponent("Fixtures").appendingPathComponent("tiny-qwen4")
  }

  @Test("ストリーム展開・Layer 0 mix/combine・最終 mixer が PyTorch Golden と数値一致する")
  func hyperConnectionsMatchPyTorchGolden() throws {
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

    // 1. expandStreams Parity
    let embeds = try backend.uploadFloat32(
      try golden.loadFloat32(for: "embed_tokens_out"),
      shape: try TensorShape([seqLen, config.hiddenSize])
    )
    let expanded = try HyperConnection.expandStreams(
      embeddings: embeds,
      hcCount: config.hcCount,
      backend: backend
    )
    let expandParity = GoldenParity.compare(
      try backend.downloadFloat32(expanded),
      try golden.loadFloat32(for: "hc_initial")
    )
    #expect(expandParity.maxAbsError < 1e-6)

    // 2. Layer 0 attn_hyper_connection.mix Parity
    let layer0AttnHC = try HyperConnection(
      config: config,
      prefix: "model.language_model.layers.0.attn_hyper_connection",
      useCombine: true,
      from: weights,
      onto: backend
    )
    let mixResult = try layer0AttnHC.mix(hyperInput: expanded, backend: backend)

    let mixedParity = GoldenParity.compare(
      try backend.downloadFloat32(mixResult.mixedInput),
      try golden.loadFloat32(for: "layer.0.attn_hc.mixed_input")
    )
    #expect(mixedParity.maxAbsError < 1e-5)
    #expect(mixedParity.cosineSimilarity > 0.999999)

    let injectWeights = try #require(mixResult.injectionWeights)
    let injectParity = GoldenParity.compare(
      try backend.downloadFloat32(injectWeights),
      try golden.loadFloat32(for: "layer.0.attn_hc.injection_weights")
    )
    #expect(injectParity.maxAbsError < 1e-5)
    #expect(injectParity.cosineSimilarity > 0.999999)

    // 3. Layer 0 attn_hyper_connection.combine Parity
    let linearAttnOut = try backend.uploadFloat32(
      try golden.loadFloat32(for: "layer.0.linear_attn_out"),
      shape: try TensorShape([seqLen, config.hiddenSize])
    )
    let afterAttn = try layer0AttnHC.combine(
      hyperInput: expanded,
      blockOutput: linearAttnOut,
      injectionWeights: injectWeights,
      backend: backend
    )
    let afterAttnParity = GoldenParity.compare(
      try backend.downloadFloat32(afterAttn),
      try golden.loadFloat32(for: "layer.0.after_attn")
    )
    #expect(afterAttnParity.maxAbsError < 1e-5)
    #expect(afterAttnParity.cosineSimilarity > 0.999999)

    // 4. Final hyper_connection_mixer (useCombine = false) Parity
    let finalMixer = try HyperConnection(
      config: config,
      prefix: "model.language_model.hyper_connection_mixer",
      useCombine: false,
      from: weights,
      onto: backend
    )
    let layer3Out = try backend.uploadFloat32(
      try golden.loadFloat32(for: "layer.3.out"),
      shape: try TensorShape([seqLen, config.hyperConnectionWidth])
    )
    let finalMix = try finalMixer.mix(hyperInput: layer3Out, backend: backend)
    #expect(finalMix.injectionWeights == nil)

    let finalParity = GoldenParity.compare(
      try backend.downloadFloat32(finalMix.mixedInput),
      try golden.loadFloat32(for: "final_hidden")
    )
    #expect(finalParity.maxAbsError < 1e-5)
    #expect(finalParity.cosineSimilarity > 0.999999)
  }

  @Test("不正な入力形状に対して ModelError を返す")
  func invalidInputShapeThrows() throws {
    let dir = try tinyFixtureDirectory()
    let weights = try SafetensorsWeightStore(
      url: dir.appendingPathComponent("model.safetensors")
    )
    let config = Qwen4Config.tinyReference()
    let backend = CPUBackend()

    let hc = try HyperConnection(
      config: config,
      prefix: "model.language_model.hyper_connection_mixer",
      useCombine: false,
      from: weights,
      onto: backend
    )
    let wrongWidth = try backend.allocateTensor(shape: try TensorShape([2, config.hiddenSize]))
    #expect(throws: ModelError.self) {
      _ = try hc.mix(hyperInput: wrongWidth, backend: backend)
    }
  }
}
