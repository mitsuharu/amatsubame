import AmatsubameBackend
import AmatsubameCPU
import AmatsubameCore
import AmatsubameModel
import AmatsubameVulkan
import AmatsubameWeights
import Foundation
import Testing

private func isVulkanModelParityEnabled() -> Bool {
  ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1"
    && VulkanDevice.isSupportedPlatform
}

private func tinyQwen4FixtureDirectory() -> URL {
  // Tests/AmatsubameVulkanTests/VulkanQwen4ParityTests.swift ->
  // Tests/AmatsubameModelTests/Fixtures/tiny-qwen4
  let thisFile = URL(fileURLWithPath: #filePath)
  let testsDir = thisFile.deletingLastPathComponent().deletingLastPathComponent()
  return
    testsDir
    .appendingPathComponent("AmatsubameModelTests")
    .appendingPathComponent("Fixtures")
    .appendingPathComponent("tiny-qwen4")
}

private func maxAbsError(_ lhs: [Float], _ rhs: [Float]) -> Float {
  guard lhs.count == rhs.count else { return .infinity }
  var best: Float = 0
  for i in 0..<lhs.count {
    let d = abs(lhs[i] - rhs[i])
    if d > best { best = d }
  }
  return best
}

@Suite("Vulkan Qwen4 Specific Kernels & Tiny Qwen4 End-to-End Parity Tests")
struct VulkanQwen4ParityTests {
  @Test(
    "Vulkan Qwen4-specific kernels (HC, Flash-style GQA, GatedDeltaNet) match CPUBackend",
    .enabled(if: isVulkanModelParityEnabled())
  )
  func testQwen4SpecificGPUKernelsParity() throws {
    let cpu = CPUBackend()
    let gpu = try VulkanBackend(enableValidation: true)

    // 1. Hyper-Connections Stream Mean & Inject
    let seqLen = 5
    let hcCount = 4
    let hidden = 32
    let hcWidth = hcCount * hidden
    let weightedVals: [Float] = (0..<(seqLen * hcWidth)).map { sin(Float($0) * 0.13) }
    let resVals: [Float] = (0..<(seqLen * hcWidth)).map { cos(Float($0) * 0.09) }
    let blkVals: [Float] = (0..<(seqLen * hidden)).map { sin(Float($0) * 0.21) * 0.5 }
    let injVals: [Float] = (0..<(seqLen * hcCount)).map { 0.5 + 0.3 * sin(Float($0)) }

    let hcShape = try TensorShape([seqLen, hcWidth])
    let hShape = try TensorShape([seqLen, hidden])
    let injShape = try TensorShape([seqLen, hcCount])

    let cpuWeighted = try cpu.uploadFloat32(weightedVals, shape: hcShape)
    let gpuWeighted = try gpu.uploadFloat32(weightedVals, shape: hcShape)
    let cpuMean = try cpu.allocateTensor(shape: hShape)
    let gpuMean = try gpu.allocateTensor(shape: hShape)
    defer {
      cpu.release(cpuWeighted.buffer)
      gpu.release(gpuWeighted.buffer)
      cpu.release(cpuMean.buffer)
      gpu.release(gpuMean.buffer)
    }

    try cpu.hyperConnectionStreamMean(weighted: cpuWeighted, hcCount: hcCount, output: cpuMean)
    try gpu.hyperConnectionStreamMean(weighted: gpuWeighted, hcCount: hcCount, output: gpuMean)
    #expect(maxAbsError(try cpu.downloadFloat32(cpuMean), try gpu.downloadFloat32(gpuMean)) < 1e-5)

    let cpuRes = try cpu.uploadFloat32(resVals, shape: hcShape)
    let gpuRes = try gpu.uploadFloat32(resVals, shape: hcShape)
    let cpuBlk = try cpu.uploadFloat32(blkVals, shape: hShape)
    let gpuBlk = try gpu.uploadFloat32(blkVals, shape: hShape)
    let cpuInj = try cpu.uploadFloat32(injVals, shape: injShape)
    let gpuInj = try gpu.uploadFloat32(injVals, shape: injShape)
    let cpuComb = try cpu.allocateTensor(shape: hcShape)
    let gpuComb = try gpu.allocateTensor(shape: hcShape)
    defer {
      cpu.release(cpuRes.buffer)
      gpu.release(gpuRes.buffer)
      cpu.release(cpuBlk.buffer)
      gpu.release(gpuBlk.buffer)
      cpu.release(cpuInj.buffer)
      gpu.release(gpuInj.buffer)
      cpu.release(cpuComb.buffer)
      gpu.release(gpuComb.buffer)
    }

    try cpu.hyperConnectionStreamInject(
      residual: cpuRes,
      blockOutput: cpuBlk,
      injectionWeights: cpuInj,
      output: cpuComb
    )
    try gpu.hyperConnectionStreamInject(
      residual: gpuRes,
      blockOutput: gpuBlk,
      injectionWeights: gpuInj,
      output: gpuComb
    )
    #expect(maxAbsError(try cpu.downloadFloat32(cpuComb), try gpu.downloadFloat32(gpuComb)) < 1e-5)

    // 2. Flash-style Online Softmax Causal GQA Attention（pastLen > 0 含む）
    let qLen = 4
    let pastLen = 5
    let totalKV = pastLen + qLen
    let numQHeads = 8
    let numKVHeads = 2
    let headDim = 64
    let qVals: [Float] = (0..<(qLen * numQHeads * headDim)).map { sin(Float($0) * 0.07) }
    let kVals: [Float] = (0..<(totalKV * numKVHeads * headDim)).map { cos(Float($0) * 0.11) }
    let vVals: [Float] = (0..<(totalKV * numKVHeads * headDim)).map { sin(Float($0) * 0.17) * 0.8 }

    let qShape = try TensorShape([qLen, numQHeads, headDim])
    let kvShape = try TensorShape([totalKV, numKVHeads, headDim])
    let cpuQ = try cpu.uploadFloat32(qVals, shape: qShape)
    let gpuQ = try gpu.uploadFloat32(qVals, shape: qShape)
    let cpuK = try cpu.uploadFloat32(kVals, shape: kvShape)
    let gpuK = try gpu.uploadFloat32(kVals, shape: kvShape)
    let cpuV = try cpu.uploadFloat32(vVals, shape: kvShape)
    let gpuV = try gpu.uploadFloat32(vVals, shape: kvShape)
    let cpuAttn = try cpu.allocateTensor(shape: qShape)
    let gpuAttn = try gpu.allocateTensor(shape: qShape)
    defer {
      cpu.release(cpuQ.buffer)
      gpu.release(gpuQ.buffer)
      cpu.release(cpuK.buffer)
      gpu.release(gpuK.buffer)
      cpu.release(cpuV.buffer)
      gpu.release(gpuV.buffer)
      cpu.release(cpuAttn.buffer)
      gpu.release(gpuAttn.buffer)
    }

    let attnScale: Float = 1.0 / sqrt(Float(headDim))
    try cpu.causalGQAAttention(
      q: cpuQ,
      k: cpuK,
      v: cpuV,
      pastLen: pastLen,
      scale: attnScale,
      output: cpuAttn
    )
    try gpu.causalGQAAttention(
      q: gpuQ,
      k: gpuK,
      v: gpuV,
      pastLen: pastLen,
      scale: attnScale,
      output: gpuAttn
    )
    #expect(maxAbsError(try cpu.downloadFloat32(cpuAttn), try gpu.downloadFloat32(gpuAttn)) < 1e-4)

    // 3. GatedDeltaNet FP32 再帰状態更新カーネル
    let dnSeq = 6
    let numKHeads = 2
    let numVHeads = 4
    let headKDim = 16
    let headVDim = 16
    let convDim = 2 * numKHeads * headKDim + numVHeads * headVDim
    let convVals: [Float] = (0..<(dnSeq * convDim)).map { sin(Float($0) * 0.15) * 0.6 }
    let rawAVals: [Float] = (0..<(dnSeq * numVHeads)).map { cos(Float($0) * 0.19) * 0.5 }
    let rawBVals: [Float] = (0..<(dnSeq * numVHeads)).map { sin(Float($0) * 0.23) * 0.5 }
    let aLogVals: [Float] = [-1.2, -0.8, -0.5, -1.5]
    let dtBiasVals: [Float] = [0.1, -0.2, 0.3, 0.05]
    let initState: [Float] = (0..<(numVHeads * headKDim * headVDim)).map {
      sin(Float($0) * 0.03) * 0.2
    }

    let convShape = try TensorShape([dnSeq, convDim])
    let abShape = try TensorShape([dnSeq, numVHeads])
    let hvShape = try TensorShape([numVHeads])
    let stateShape = try TensorShape([numVHeads, headKDim, headVDim])
    let dnOutShape = try TensorShape([dnSeq * numVHeads, headVDim])

    let cpuConv = try cpu.uploadFloat32(convVals, shape: convShape)
    let gpuConv = try gpu.uploadFloat32(convVals, shape: convShape)
    let cpuA = try cpu.uploadFloat32(rawAVals, shape: abShape)
    let gpuA = try gpu.uploadFloat32(rawAVals, shape: abShape)
    let cpuB = try cpu.uploadFloat32(rawBVals, shape: abShape)
    let gpuB = try gpu.uploadFloat32(rawBVals, shape: abShape)
    let cpuALog = try cpu.uploadFloat32(aLogVals, shape: hvShape)
    let gpuALog = try gpu.uploadFloat32(aLogVals, shape: hvShape)
    let cpuDt = try cpu.uploadFloat32(dtBiasVals, shape: hvShape)
    let gpuDt = try gpu.uploadFloat32(dtBiasVals, shape: hvShape)
    let cpuState = try cpu.uploadFloat32(initState, shape: stateShape)
    let gpuState = try gpu.uploadFloat32(initState, shape: stateShape)
    let cpuDnOut = try cpu.allocateTensor(shape: dnOutShape)
    let gpuDnOut = try gpu.allocateTensor(shape: dnOutShape)
    defer {
      cpu.release(cpuConv.buffer)
      gpu.release(gpuConv.buffer)
      cpu.release(cpuA.buffer)
      gpu.release(gpuA.buffer)
      cpu.release(cpuB.buffer)
      gpu.release(gpuB.buffer)
      cpu.release(cpuALog.buffer)
      gpu.release(gpuALog.buffer)
      cpu.release(cpuDt.buffer)
      gpu.release(gpuDt.buffer)
      cpu.release(cpuState.buffer)
      gpu.release(gpuState.buffer)
      cpu.release(cpuDnOut.buffer)
      gpu.release(gpuDnOut.buffer)
    }

    try cpu.gatedDeltaNetRecurrence(
      convOut: cpuConv,
      rawA: cpuA,
      rawB: cpuB,
      aLog: cpuALog,
      dtBias: cpuDt,
      numKHeads: numKHeads,
      numVHeads: numVHeads,
      headKDim: headKDim,
      headVDim: headVDim,
      state: cpuState,
      output: cpuDnOut
    )
    try gpu.gatedDeltaNetRecurrence(
      convOut: gpuConv,
      rawA: gpuA,
      rawB: gpuB,
      aLog: gpuALog,
      dtBias: gpuDt,
      numKHeads: numKHeads,
      numVHeads: numVHeads,
      headKDim: headKDim,
      headVDim: headVDim,
      state: gpuState,
      output: gpuDnOut
    )
    #expect(
      maxAbsError(try cpu.downloadFloat32(cpuDnOut), try gpu.downloadFloat32(gpuDnOut)) < 1e-4
    )
    #expect(
      maxAbsError(try cpu.downloadFloat32(cpuState), try gpu.downloadFloat32(gpuState)) < 1e-4
    )

    // GGUF タイル配置（tiledKeyHeads = true: hk = hv % numKHeads）でも CPU / Vulkan が一致すること
    let cpuTiledState = try cpu.uploadFloat32(initState, shape: stateShape)
    let gpuTiledState = try gpu.uploadFloat32(initState, shape: stateShape)
    defer {
      cpu.release(cpuTiledState.buffer)
      gpu.release(gpuTiledState.buffer)
    }
    try cpu.gatedDeltaNetRecurrence(
      convOut: cpuConv,
      rawA: cpuA,
      rawB: cpuB,
      aLog: cpuALog,
      dtBias: cpuDt,
      numKHeads: numKHeads,
      numVHeads: numVHeads,
      headKDim: headKDim,
      headVDim: headVDim,
      tiledKeyHeads: true,
      state: cpuTiledState,
      output: cpuDnOut
    )
    try gpu.gatedDeltaNetRecurrence(
      convOut: gpuConv,
      rawA: gpuA,
      rawB: gpuB,
      aLog: gpuALog,
      dtBias: gpuDt,
      numKHeads: numKHeads,
      numVHeads: numVHeads,
      headKDim: headKDim,
      headVDim: headVDim,
      tiledKeyHeads: true,
      state: gpuTiledState,
      output: gpuDnOut
    )
    #expect(
      maxAbsError(try cpu.downloadFloat32(cpuDnOut), try gpu.downloadFloat32(gpuDnOut)) < 1e-4
    )
    #expect(
      maxAbsError(try cpu.downloadFloat32(cpuTiledState), try gpu.downloadFloat32(gpuTiledState))
        < 1e-4
    )
  }

  @Test(
    "Tiny Qwen4 full model Prefill & multi-step Decode match CPUBackend and PyTorch Golden on Vulkan",
    .enabled(if: isVulkanModelParityEnabled())
  )
  func testTinyQwen4FullEndToEndVulkanParity() throws {
    let fixtureDir = tinyQwen4FixtureDirectory()
    let configData = try Data(contentsOf: fixtureDir.appendingPathComponent("config.json"))
    let config = try Qwen4Config.decode(from: configData)
    let modelStore = try SafetensorsWeightStore(
      url: fixtureDir.appendingPathComponent("model.safetensors")
    )
    let goldenStore = try SafetensorsWeightStore(
      url: fixtureDir.appendingPathComponent("golden.safetensors")
    )

    let inputIds = try WeightLoader.loadInt64Array(named: "input_ids", from: goldenStore).map {
      Int($0)
    }
    let goldenLogits = try goldenStore.loadFloat32(for: "logits")
    let goldenNextToken = Int(
      try WeightLoader.loadInt64Array(named: "next_token_id", from: goldenStore)[0]
    )

    let cpu = CPUBackend()
    let gpu = try VulkanBackend(enableValidation: true)

    let cpuModel = try Qwen4Model(config: config, from: modelStore, backend: cpu)
    let gpuModel = try Qwen4Model(config: config, from: modelStore, backend: gpu)

    // 1. 全 4 層（HC + GatedDeltaNet + Engram/PLE + SparseAttn + MoE + lm_head）Prefill 一致検証
    var cpuCache: Qwen4Cache? = cpuModel.makeCache()
    var gpuCache: Qwen4Cache? = gpuModel.makeCache()
    let cpuLogits = try cpuModel.forward(inputIds: inputIds, cache: &cpuCache)
    let gpuLogits = try gpuModel.forward(inputIds: inputIds, cache: &gpuCache)

    // CI でも別々の論理デバイスを使い、バッファの所有権を検証する。
    do {
      let pair =
        ProcessInfo.processInfo.environment["AMATSUBAME_TEST_GPU_UUIDS"]?.split(separator: ",").map(
          String.init) ?? []
      try #require(pair.isEmpty || (pair.count == 2 && pair[0] != pair[1]))
      let primary = try VulkanBackend(
        preference: pair.isEmpty ? .automatic : .deviceUUID(pair[0]),
        enableProfiling: true)
      let secondary = try VulkanBackend(
        preference: pair.isEmpty ? .automatic : .deviceUUID(pair[1]),
        enableProfiling: true)
      let split = try Qwen4Model(
        config: config, from: modelStore, backend: primary,
        layerBackends: [2: secondary, 3: secondary])
      var splitCache: Qwen4Cache? = split.makeCache()
      let splitLogits = try split.forward(inputIds: inputIds, cache: &splitCache)
      #expect(maxAbsError(splitLogits, goldenLogits) < 1e-4)
      var referenceCache: Qwen4Cache? = gpuModel.makeCache()
      _ = try gpuModel.forward(inputIds: inputIds, cache: &referenceCache)
      let reference = try gpuModel.forward(inputIds: [goldenNextToken], cache: &referenceCache)
      let pBefore = primary.readProfileCounters()
      let sBefore = secondary.readProfileCounters()
      let decoded = try split.forward(inputIds: [goldenNextToken], cache: &splitCache)
      let pAfter = primary.readProfileCounters()
      let sAfter = secondary.readProfileCounters()
      #expect(maxAbsError(decoded, reference) < 1e-4)
      // GPU 完結 expandStreams・PLE・間接 MoE により、離散 GPU の 2 デバイス Decode は
      // 境界転送 1 回 + logits 読戻し 1 回の計 2 同期で完結する。
      // Lavapipe 等の HOST_VISIBLE 専用メモリ環境では小バッファ upload（tokenIds / RoPE 位置）毎に
      // バッチフラッシュが入るため上限値で検証する。
      if primary.device.deviceInfo.deviceType == "discrete_gpu" {
        #expect(pAfter.fenceWaits - pBefore.fenceWaits == 1)
        #expect(sAfter.fenceWaits - sBefore.fenceWaits == 1)
      } else {
        #expect(pAfter.fenceWaits - pBefore.fenceWaits <= 2)
        #expect(sAfter.fenceWaits - sBefore.fenceWaits <= 3)
      }
      try splitCache?.syncDeviceStatesToHost()
      splitCache?.reset()
      let again = try split.forward(inputIds: inputIds, cache: &splitCache)
      #expect(maxAbsError(again, goldenLogits) < 1e-4)
    }

    let cpuVsGpuErr = maxAbsError(cpuLogits, gpuLogits)
    let gpuVsGoldenErr = maxAbsError(gpuLogits, goldenLogits)
    #expect(cpuVsGpuErr < 1e-4, "CPU vs Vulkan logits maxAbsError=\(cpuVsGpuErr)")
    #expect(gpuVsGoldenErr < 1e-4, "Vulkan vs PyTorch Golden logits maxAbsError=\(gpuVsGoldenErr)")

    // 最終トークンの argmax が PyTorch Golden と完全一致すること
    let vocab = config.vocabSize
    let lastStart = (inputIds.count - 1) * vocab
    let gpuLastLogits = Array(gpuLogits[lastStart..<(lastStart + vocab)])
    var rng = SeededGenerator(seed: 42)
    let gpuNextToken = try TokenSampler.sample(
      logits: gpuLastLogits,
      parameters: .greedy,
      generator: &rng
    )
    #expect(gpuNextToken == goldenNextToken)

    // 2. 複数ステップ自己回帰 Decode（Prefill -> 4 ステップ Decode）で CPU とトークン列が完全一致
    let cpuGenerated = try cpuModel.generate(
      promptTokens: inputIds,
      maxNewTokens: 4,
      parameters: .greedy
    )
    let gpuGenerated = try gpuModel.generate(
      promptTokens: inputIds,
      maxNewTokens: 4,
      parameters: .greedy
    )
    #expect(gpuGenerated == cpuGenerated)
    #expect(gpuGenerated.first == goldenNextToken)
  }

  @Test(
    "Real-model scale expandStreams and PLE GPU kernels match CPUBackend across Prefill and Decode",
    .enabled(if: isVulkanModelParityEnabled())
  )
  func testRealScaleExpandStreamsAndPLEParity() throws {
    let cpu = CPUBackend()
    let gpu = try VulkanBackend(enableValidation: true)

    let seqLen = 64
    let hcCount = 4
    let hiddenSize = 2048
    let hcWidth = hcCount * hiddenSize
    let kernelSize = 4
    let dilation = 3
    let histLen = (kernelSize - 1) * dilation

    let embedsData: [Float] = (0..<(seqLen * hiddenSize)).map { sin(Float($0) * 0.013) }
    let cpuEmb = try cpu.uploadFloat32(embedsData, shape: TensorShape([seqLen, hiddenSize]))
    let gpuEmb = try gpu.uploadFloat32(embedsData, shape: TensorShape([seqLen, hiddenSize]))
    defer {
      cpu.release(cpuEmb.buffer)
      gpu.release(gpuEmb.buffer)
    }
    let cpuExp = try HyperConnection.expandStreams(
      embeddings: cpuEmb, hcCount: hcCount, backend: cpu)
    let gpuExp = try HyperConnection.expandStreams(
      embeddings: gpuEmb, hcCount: hcCount, backend: gpu)
    defer {
      cpu.release(cpuExp.buffer)
      gpu.release(gpuExp.buffer)
    }
    #expect(maxAbsError(try gpu.downloadFloat32(gpuExp), try cpu.downloadFloat32(cpuExp)) < 1e-6)

    let kData: [Float] = (0..<(seqLen * hcWidth)).map { cos(Float($0) * 0.007) }
    let qData: [Float] = (0..<(seqLen * hcWidth)).map { sin(Float($0) * 0.011) }
    let vData: [Float] = (0..<(seqLen * hiddenSize)).map { sin(Float($0) * 0.017) * 0.5 }
    let wData: [Float] = (0..<(hcWidth * kernelSize)).map { cos(Float($0) * 0.019) * 0.25 }
    let hInit = [Float](repeating: 0, count: hcWidth * histLen)

    let cpuK = try cpu.uploadFloat32(kData, shape: TensorShape([seqLen, hcWidth]))
    let cpuQ = try cpu.uploadFloat32(qData, shape: TensorShape([seqLen, hcWidth]))
    let cpuV = try cpu.uploadFloat32(vData, shape: TensorShape([seqLen, hiddenSize]))
    let cpuGated = try cpu.allocateTensor(shape: TensorShape([seqLen, hcWidth]))
    try cpu.pleGatedValue(
      keyNormed: cpuK, queryNormed: cpuQ, value: cpuV, hcCount: hcCount, output: cpuGated)

    let gpuK = try gpu.uploadFloat32(kData, shape: TensorShape([seqLen, hcWidth]))
    let gpuQ = try gpu.uploadFloat32(qData, shape: TensorShape([seqLen, hcWidth]))
    let gpuV = try gpu.uploadFloat32(vData, shape: TensorShape([seqLen, hiddenSize]))
    let gpuGated = try gpu.allocateTensor(shape: TensorShape([seqLen, hcWidth]))
    try gpu.pleGatedValue(
      keyNormed: gpuK, queryNormed: gpuQ, value: gpuV, hcCount: hcCount, output: gpuGated)
    defer {
      cpu.release(cpuK.buffer)
      cpu.release(cpuQ.buffer)
      cpu.release(cpuV.buffer)
      cpu.release(cpuGated.buffer)
      gpu.release(gpuK.buffer)
      gpu.release(gpuQ.buffer)
      gpu.release(gpuV.buffer)
      gpu.release(gpuGated.buffer)
    }
    let gatedErr = maxAbsError(try gpu.downloadFloat32(gpuGated), try cpu.downloadFloat32(cpuGated))
    #expect(gatedErr < 1e-4, "pleGatedValue maxAbsError=\(gatedErr)")

    let cpuW = try cpu.uploadFloat32(wData, shape: TensorShape([hcWidth, kernelSize]))
    let cpuH = try cpu.uploadFloat32(hInit, shape: TensorShape([hcWidth, histLen]))
    let cpuOut = try cpu.allocateTensor(shape: TensorShape([seqLen, hcWidth]))
    try cpu.pleDilatedConv1DSiLUAdd(
      input: cpuGated, weight: cpuW, history: cpuH, residual: cpuGated,
      kernelSize: kernelSize, dilation: dilation, updateHistory: true, output: cpuOut)

    let gpuW = try gpu.uploadFloat32(wData, shape: TensorShape([hcWidth, kernelSize]))
    let gpuH = try gpu.uploadFloat32(hInit, shape: TensorShape([hcWidth, histLen]))
    let gpuOut = try gpu.allocateTensor(shape: TensorShape([seqLen, hcWidth]))
    try gpu.pleDilatedConv1DSiLUAdd(
      input: gpuGated, weight: gpuW, history: gpuH, residual: gpuGated,
      kernelSize: kernelSize, dilation: dilation, updateHistory: true, output: gpuOut)
    defer {
      cpu.release(cpuW.buffer)
      cpu.release(cpuH.buffer)
      cpu.release(cpuOut.buffer)
      gpu.release(gpuW.buffer)
      gpu.release(gpuH.buffer)
      gpu.release(gpuOut.buffer)
    }
    let convErr = maxAbsError(try gpu.downloadFloat32(gpuOut), try cpu.downloadFloat32(cpuOut))
    let histErr = maxAbsError(try gpu.downloadFloat32(gpuH), try cpu.downloadFloat32(cpuH))
    #expect(convErr < 1e-4, "pleDilatedConv1DSiLUAdd maxAbsError=\(convErr)")
    #expect(histErr < 1e-4, "pleDilatedConv1DSiLUAdd history maxAbsError=\(histErr)")
  }

  @Test(
    "Real-scale headKDim=128 GatedDeltaNet, fused HC inject, sigmoidScaleRows, and PushConstant RoPE match CPUBackend"
  )
  func testOptimizedGDN128AndFusedKernelsParity() throws {
    guard isVulkanModelParityEnabled() else { return }
    let cpu = CPUBackend()
    let gpu = try VulkanBackend(preference: .automatic)

    // 1. headKDim = 128, headVDim = 128 の 4-warp x 32-col レジスタ経路（Prefill seq=4 + Decode seq=1）
    let numKHeads = 2
    let numVHeads = 4
    let headKDim = 128
    let headVDim = 128
    let convDim = numKHeads * headKDim * 2 + numVHeads * headVDim
    let aLogVals = (0..<numVHeads).map { Float(-0.5 - 0.1 * Double($0)) }
    let dtBiasVals = (0..<numVHeads).map { Float(0.2 + 0.05 * Double($0)) }
    let initState = (0..<(numVHeads * headKDim * headVDim)).map {
      Float(sin(Double($0) * 0.013)) * 0.05
    }

    let cpuState = try cpu.uploadFloat32(
      initState, shape: try TensorShape([numVHeads, headKDim, headVDim]))
    let gpuState = try gpu.uploadFloat32(
      initState, shape: try TensorShape([numVHeads, headKDim, headVDim]))
    let cpuALog = try cpu.uploadFloat32(aLogVals, shape: try TensorShape([numVHeads]))
    let gpuALog = try gpu.uploadFloat32(aLogVals, shape: try TensorShape([numVHeads]))
    let cpuDt = try cpu.uploadFloat32(dtBiasVals, shape: try TensorShape([numVHeads]))
    let gpuDt = try gpu.uploadFloat32(dtBiasVals, shape: try TensorShape([numVHeads]))
    defer {
      cpu.release(cpuState.buffer)
      gpu.release(gpuState.buffer)
      cpu.release(cpuALog.buffer)
      gpu.release(gpuALog.buffer)
      cpu.release(cpuDt.buffer)
      gpu.release(gpuDt.buffer)
    }

    for (stepIdx, seqLen) in [4, 1].enumerated() {
      let convVals = (0..<(seqLen * convDim)).map {
        Float(cos(Double($0 + stepIdx * 997) * 0.029)) * 0.4
      }
      let rawAVals = (0..<(seqLen * numVHeads)).map { Float(sin(Double($0 + stepIdx) * 0.37)) }
      let rawBVals = (0..<(seqLen * numVHeads)).map { Float(cos(Double($0 + stepIdx) * 0.41)) }

      let cConv = try cpu.uploadFloat32(convVals, shape: try TensorShape([seqLen, convDim]))
      let gConv = try gpu.uploadFloat32(convVals, shape: try TensorShape([seqLen, convDim]))
      let cA = try cpu.uploadFloat32(rawAVals, shape: try TensorShape([seqLen, numVHeads]))
      let gA = try gpu.uploadFloat32(rawAVals, shape: try TensorShape([seqLen, numVHeads]))
      let cB = try cpu.uploadFloat32(rawBVals, shape: try TensorShape([seqLen, numVHeads]))
      let gB = try gpu.uploadFloat32(rawBVals, shape: try TensorShape([seqLen, numVHeads]))
      let cOut = try cpu.allocateTensor(shape: try TensorShape([seqLen * numVHeads, headVDim]))
      let gOut = try gpu.allocateTensor(shape: try TensorShape([seqLen * numVHeads, headVDim]))
      defer {
        cpu.release(cConv.buffer)
        gpu.release(gConv.buffer)
        cpu.release(cA.buffer)
        gpu.release(gA.buffer)
        cpu.release(cB.buffer)
        gpu.release(gB.buffer)
        cpu.release(cOut.buffer)
        gpu.release(gOut.buffer)
      }

      try cpu.gatedDeltaNetRecurrence(
        convOut: cConv, rawA: cA, rawB: cB, aLog: cpuALog, dtBias: cpuDt,
        numKHeads: numKHeads, numVHeads: numVHeads, headKDim: headKDim, headVDim: headVDim,
        tiledKeyHeads: true, state: cpuState, output: cOut)
      try gpu.gatedDeltaNetRecurrence(
        convOut: gConv, rawA: gA, rawB: gB, aLog: gpuALog, dtBias: gpuDt,
        numKHeads: numKHeads, numVHeads: numVHeads, headKDim: headKDim, headVDim: headVDim,
        tiledKeyHeads: true, state: gpuState, output: gOut)

      let outErr = maxAbsError(try gpu.downloadFloat32(gOut), try cpu.downloadFloat32(cOut))
      let stateErr = maxAbsError(
        try gpu.downloadFloat32(gpuState), try cpu.downloadFloat32(cpuState))
      #expect(outErr < 1e-4, "GDN128 seq=\(seqLen) outErr=\(outErr)")
      #expect(stateErr < 1e-4, "GDN128 seq=\(seqLen) stateErr=\(stateErr)")
    }

    // 2. 融合 hyperConnectionStreamInject（生ロジット活性化込み）
    let seqLen = 3
    let hcCount = 4
    let hidden = 64
    let resVals = (0..<(seqLen * hcCount * hidden)).map { Float(sin(Double($0) * 0.07)) }
    let blkVals = (0..<(seqLen * hidden)).map { Float(cos(Double($0) * 0.11)) }
    let rawLogits = (0..<(seqLen * hcCount)).map { Float(sin(Double($0) * 0.53)) * 2.0 }
    let cRes = try cpu.uploadFloat32(resVals, shape: try TensorShape([seqLen, hcCount * hidden]))
    let gRes = try gpu.uploadFloat32(resVals, shape: try TensorShape([seqLen, hcCount * hidden]))
    let cBlk = try cpu.uploadFloat32(blkVals, shape: try TensorShape([seqLen, hidden]))
    let gBlk = try gpu.uploadFloat32(blkVals, shape: try TensorShape([seqLen, hidden]))
    let cW = try cpu.uploadFloat32(rawLogits, shape: try TensorShape([seqLen, hcCount]))
    let gW = try gpu.uploadFloat32(rawLogits, shape: try TensorShape([seqLen, hcCount]))
    let cInj = try cpu.allocateTensor(shape: try TensorShape([seqLen, hcCount * hidden]))
    let gInj = try gpu.allocateTensor(shape: try TensorShape([seqLen, hcCount * hidden]))
    defer {
      cpu.release(cRes.buffer)
      gpu.release(gRes.buffer)
      cpu.release(cBlk.buffer)
      gpu.release(gBlk.buffer)
      cpu.release(cW.buffer)
      gpu.release(gW.buffer)
      cpu.release(cInj.buffer)
      gpu.release(gInj.buffer)
    }
    try cpu.hyperConnectionStreamInject(
      residual: cRes, blockOutput: cBlk, injectionWeights: cW,
      preScale: 0.25, postScale: 2.0, output: cInj)
    try gpu.hyperConnectionStreamInject(
      residual: gRes, blockOutput: gBlk, injectionWeights: gW,
      preScale: 0.25, postScale: 2.0, output: gInj)
    let injErr = maxAbsError(try gpu.downloadFloat32(gInj), try cpu.downloadFloat32(cInj))
    #expect(injErr < 1e-5, "fused hyperConnectionStreamInject err=\(injErr)")

    // 3. 融合 sigmoidScaleRows
    let rowLogitVals: [Float] = [-1.5, 0.25, 2.0]
    let cRL = try cpu.uploadFloat32(rowLogitVals, shape: try TensorShape([seqLen, 1]))
    let gRL = try gpu.uploadFloat32(rowLogitVals, shape: try TensorShape([seqLen, 1]))
    let cSR = try cpu.allocateTensor(shape: try TensorShape([seqLen, hidden]))
    let gSR = try gpu.allocateTensor(shape: try TensorShape([seqLen, hidden]))
    defer {
      cpu.release(cRL.buffer)
      gpu.release(gRL.buffer)
      cpu.release(cSR.buffer)
      gpu.release(gSR.buffer)
    }
    try cpu.sigmoidScaleRows(src: cBlk, rowLogits: cRL, dst: cSR)
    try gpu.sigmoidScaleRows(src: gBlk, rowLogits: gRL, dst: gSR)
    let srErr = maxAbsError(try gpu.downloadFloat32(gSR), try cpu.downloadFloat32(cSR))
    #expect(srErr < 1e-5, "sigmoidScaleRows err=\(srErr)")

    // 4. PushConstant 連番 RoPE と非連番 RoPE の両方
    let ropeInput = (0..<(seqLen * 2 * 64)).map { Float(sin(Double($0) * 0.13)) }
    let cRI = try cpu.uploadFloat32(ropeInput, shape: try TensorShape([seqLen, 2, 64]))
    let gRI = try gpu.uploadFloat32(ropeInput, shape: try TensorShape([seqLen, 2, 64]))
    let cRO = try cpu.allocateTensor(shape: try TensorShape([seqLen, 2, 64]))
    let gRO = try gpu.allocateTensor(shape: try TensorShape([seqLen, 2, 64]))
    defer {
      cpu.release(cRI.buffer)
      gpu.release(gRI.buffer)
      cpu.release(cRO.buffer)
      gpu.release(gRO.buffer)
    }
    for pos in [[7, 8, 9], [3, 11, 2]] {
      try cpu.applyPartialRoPE(
        tensor: cRI, positions: pos, rotaryDim: 32, ropeTheta: 10000.0, output: cRO)
      try gpu.applyPartialRoPE(
        tensor: gRI, positions: pos, rotaryDim: 32, ropeTheta: 10000.0, output: gRO)
      let ropeErr = maxAbsError(try gpu.downloadFloat32(gRO), try cpu.downloadFloat32(cRO))
      #expect(ropeErr < 1e-5, "applyPartialRoPE pos=\(pos) err=\(ropeErr)")
    }

    // 5. 融合 GatedDeltaNet RMSNorm + SiLU 乗算（gdn_rmsnorm_silu_mul）
    let gdnRows = 32
    let gdnDim = 128
    let xVals = (0..<(gdnRows * gdnDim)).map { Float(sin(Double($0) * 0.031)) }
    let zVals = (0..<(gdnRows * gdnDim)).map { Float(cos(Double($0) * 0.027)) * 1.5 }
    let wVals = (0..<gdnDim).map { Float(0.8 + 0.3 * sin(Double($0) * 0.19)) }
    let cX = try cpu.uploadFloat32(xVals, shape: try TensorShape([gdnRows, gdnDim]))
    let gX = try gpu.uploadFloat32(xVals, shape: try TensorShape([gdnRows, gdnDim]))
    let cZ = try cpu.uploadFloat32(zVals, shape: try TensorShape([gdnRows, gdnDim]))
    let gZ = try gpu.uploadFloat32(zVals, shape: try TensorShape([gdnRows, gdnDim]))
    let cNW = try cpu.uploadFloat32(wVals, shape: try TensorShape([gdnDim]))
    let gNW = try gpu.uploadFloat32(wVals, shape: try TensorShape([gdnDim]))
    let cGdnOut = try cpu.allocateTensor(shape: try TensorShape([gdnRows, gdnDim]))
    let gGdnOut = try gpu.allocateTensor(shape: try TensorShape([gdnRows, gdnDim]))
    defer {
      cpu.release(cX.buffer)
      gpu.release(gX.buffer)
      cpu.release(cZ.buffer)
      gpu.release(gZ.buffer)
      cpu.release(cNW.buffer)
      gpu.release(gNW.buffer)
      cpu.release(cGdnOut.buffer)
      gpu.release(gGdnOut.buffer)
    }
    try cpu.rmsNormSiLUMul(
      input: cX, weight: cNW, gate: cZ, eps: 1e-6, weightOffset: 0.0, output: cGdnOut)
    try gpu.rmsNormSiLUMul(
      input: gX, weight: gNW, gate: gZ, eps: 1e-6, weightOffset: 0.0, output: gGdnOut)
    let gdnFuseErr = maxAbsError(
      try gpu.downloadFloat32(gGdnOut), try cpu.downloadFloat32(cGdnOut))
    #expect(gdnFuseErr < 1e-5, "rmsNormSiLUMul err=\(gdnFuseErr)")
  }

  @Test(
    "GPU argmaxRows・ゼロコピー byteOffset スライス・PLE/GDN スナップショット復元が CPU と厳密一致する",
    .enabled(if: isVulkanModelParityEnabled())
  )
  func testArgmaxRowsAndSpeculativeZeroCopyParity() throws {
    let cpu = CPUBackend()
    let gpu = try VulkanBackend(enableValidation: true)

    // 1. argmaxRows: 同値最小インデックス・負値のみ・NaN 混入・大語彙（65,536）および byteOffset 検証
    let rows = 4
    let cols = 65_536
    var logits = [Float](repeating: -10.0, count: rows * cols)
    // row 0: 同値（index 1234 と 50000）→ 最小インデックス 1234 が選ばれる
    logits[0 * cols + 1234] = 3.5
    logits[0 * cols + 50000] = 3.5
    // row 1: すべて負値（最大は -0.25 @ 65535）+ NaN 混入
    logits[1 * cols + 100] = .nan
    logits[1 * cols + 65_535] = -0.25
    // row 2: 先頭 0 が最大
    logits[2 * cols + 0] = 9.0
    // row 3: すべて NaN → 0 へフォールバック
    for c in 0..<cols {
      logits[3 * cols + c] = .nan
    }

    let cLogits = try cpu.uploadFloat32(logits, shape: try TensorShape([rows, cols]))
    let gLogits = try gpu.uploadFloat32(logits, shape: try TensorShape([rows, cols]))
    defer {
      cpu.release(cLogits.buffer)
      gpu.release(gLogits.buffer)
    }
    let gpuIds = try gpu.argmaxRows(logits: gLogits)
    let cpuIds = try cpu.argmaxRows(logits: cLogits)
    #expect(gpuIds == [1234, 65_535, 0, 0])
    #expect(gpuIds == cpuIds)

    // 非ゼロ byteOffset スライス（row 1..2）の argmaxRows
    let sliced = try TensorView(
      buffer: gLogits.buffer, shape: try TensorShape([2, cols]), dtype: .float32,
      byteOffset: 1 * cols * 4)
    #expect(try gpu.argmaxRows(logits: sliced) == [65_535, 0])

    // 2. causalConv1DSiLU / pleDilatedConv1DSiLUAdd / copyTensorSlice の非ゼロ byteOffset スライス検証
    let seqLen = 4
    let hcWidth = 64
    let kernelSize = 4
    let dilation = 2
    let histLen = (kernelSize - 1) * dilation
    let xData = (0..<(seqLen * hcWidth)).map { Float(sin(Double($0) * 0.13)) }
    let rData = (0..<(seqLen * hcWidth)).map { Float(cos(Double($0) * 0.09)) * 0.5 }
    let wData = (0..<(hcWidth * kernelSize)).map { Float(sin(Double($0) * 0.21)) * 0.2 }
    let hInit = [Float](repeating: 0, count: hcWidth * histLen)

    let gX = try gpu.uploadFloat32(xData, shape: try TensorShape([seqLen, hcWidth]))
    let gR = try gpu.uploadFloat32(rData, shape: try TensorShape([seqLen, hcWidth]))
    let gW = try gpu.uploadFloat32(wData, shape: try TensorShape([hcWidth, kernelSize]))
    let gHistBatch = try gpu.uploadFloat32(hInit, shape: try TensorShape([hcWidth, histLen]))
    let gOutBatch = try gpu.allocateTensor(shape: try TensorShape([seqLen, hcWidth]))
    let gOutStepped = try gpu.allocateTensor(shape: try TensorShape([seqLen, hcWidth]))
    defer {
      gpu.release(gX.buffer)
      gpu.release(gR.buffer)
      gpu.release(gW.buffer)
      gpu.release(gHistBatch.buffer)
      gpu.release(gOutBatch.buffer)
      gpu.release(gOutStepped.buffer)
    }

    try gpu.pleDilatedConv1DSiLUAdd(
      input: gX, weight: gW, history: gHistBatch, residual: gR,
      kernelSize: kernelSize, dilation: dilation, updateHistory: true, output: gOutBatch)

    let pleBox = PLEDeviceStateBox(backend: gpu)
    let initPLE = PLEState(
      ngramSize: dilation, eosTokenId: 0, hcWidth: hcWidth, convKernelSize: kernelSize)
    let devHist = try pleBox.getOrCreate(layerIndex: 1, initial: initPLE)
    let rowShape = try TensorShape([1, hcWidth])
    for t in 0..<seqLen {
      let off = t * hcWidth * 4
      let sx = try TensorView(buffer: gX.buffer, shape: rowShape, dtype: .float32, byteOffset: off)
      let sr = try TensorView(buffer: gR.buffer, shape: rowShape, dtype: .float32, byteOffset: off)
      let sy = try TensorView(
        buffer: gOutStepped.buffer, shape: rowShape, dtype: .float32, byteOffset: off)
      try gpu.pleDilatedConv1DSiLUAdd(
        input: sx, weight: gW, history: devHist, residual: sr,
        kernelSize: kernelSize, dilation: dilation, updateHistory: true, output: sy)
      if t + 1 < seqLen {
        try pleBox.captureSnapshot(layerIndex: 1, slotIndex: t)
      }
    }
    let batchOut = try gpu.downloadFloat32(gOutBatch)
    let steppedOut = try gpu.downloadFloat32(gOutStepped)
    #expect(maxAbsError(batchOut, steppedOut) < 1e-5)
    #expect(
      maxAbsError(try gpu.downloadFloat32(gHistBatch), try gpu.downloadFloat32(devHist)) < 1e-5)

    // スナップショット slot 1（2 トークン消化時点）へ GPU->GPU ロールバックし、残りの 2 トークンを再実行して一致を確認
    #expect(try pleBox.restoreAllFromSnapshot(slotIndex: 1))
    let gOutReplayed = try gpu.allocateTensor(shape: try TensorShape([2, hcWidth]))
    defer { gpu.release(gOutReplayed.buffer) }
    for t in 2..<seqLen {
      let off = t * hcWidth * 4
      let sx = try TensorView(buffer: gX.buffer, shape: rowShape, dtype: .float32, byteOffset: off)
      let sr = try TensorView(buffer: gR.buffer, shape: rowShape, dtype: .float32, byteOffset: off)
      let sy = try TensorView(
        buffer: gOutReplayed.buffer, shape: rowShape, dtype: .float32,
        byteOffset: (t - 2) * hcWidth * 4)
      try gpu.pleDilatedConv1DSiLUAdd(
        input: sx, weight: gW, history: devHist, residual: sr,
        kernelSize: kernelSize, dilation: dilation, updateHistory: true, output: sy)
    }
    let replayed = try gpu.downloadFloat32(gOutReplayed)
    let expectedTail = Array(batchOut[(2 * hcWidth)..<(4 * hcWidth)])
    #expect(maxAbsError(replayed, expectedTail) < 1e-5)

    // copyTensorSlice の非ゼロ srcK.byteOffset 検証
    let tailSrc = try TensorView(
      buffer: gOutBatch.buffer, shape: rowShape, dtype: .float32, byteOffset: 3 * hcWidth * 4)
    let tailDst = try gpu.allocateTensor(shape: rowShape)
    defer { gpu.release(tailDst.buffer) }
    try gpu.copyTensorSlice(
      srcK: tailSrc, srcV: nil, dstK: tailDst.buffer, dstV: nil, dstElementOffset: 0)
    let copiedTail = try gpu.downloadFloat32(tailDst)
    let expectedRow3 = Array(batchOut[(3 * hcWidth)..<(4 * hcWidth)])
    #expect(maxAbsError(copiedTail, expectedRow3) == 0)
  }

  @Test(
    "Subgroup レジスタ常駐 GQA と GPU FP16 KV キャッシュ（追記・リサイズ・ホスト移行・フォールバック）が CPU と一致する",
    .enabled(if: isVulkanModelParityEnabled())
  )
  func testSubgroupGQAAndFP16DeviceKVCacheParity() throws {
    let cpu = CPUBackend()
    let gpu = try VulkanBackend(enableValidation: true)

    // 1. 実モデルスケール headDim=256（Subgroup 32-lane レジスタ常駐経路）で FP32 / FP16 KV 両方を検証
    let seqLen = 17
    let pastLen = 35
    let totalKVLen = pastLen + seqLen
    let numQHeads = 16
    let numKVHeads = 2
    let headDim = 256
    let scale = 1.0 / sqrtf(Float(headDim))

    let qShape = try TensorShape([seqLen, numQHeads, headDim])
    let kvPastShape = try TensorShape([pastLen, numKVHeads, headDim])
    let kvStepShape = try TensorShape([seqLen, numKVHeads, headDim])
    let kvFullShape = try TensorShape([totalKVLen, numKVHeads, headDim])

    let qVals = (0..<qShape.elementCount).map { sin(Float($0) * 0.017) * 0.4 }
    let kAllVals = (0..<kvFullShape.elementCount).map { cos(Float($0) * 0.013) * 0.35 }
    let vAllVals = (0..<kvFullShape.elementCount).map { sin(Float($0) * 0.023 + 0.3) * 0.35 }

    let pastCount = kvPastShape.elementCount
    let kPastVals = Array(kAllVals[0..<pastCount])
    let vPastVals = Array(vAllVals[0..<pastCount])
    let kStepVals = Array(kAllVals[pastCount...])
    let vStepVals = Array(vAllVals[pastCount...])

    let cQ = try cpu.uploadFloat32(qVals, shape: qShape)
    let cKFull = try cpu.uploadFloat32(kAllVals, shape: kvFullShape)
    let cVFull = try cpu.uploadFloat32(vAllVals, shape: kvFullShape)
    let cOutF32 = try cpu.allocateTensor(shape: qShape)
    let gQ = try gpu.uploadFloat32(qVals, shape: qShape)
    let gKPast = try gpu.uploadFloat32(kPastVals, shape: kvPastShape)
    let gVPast = try gpu.uploadFloat32(vPastVals, shape: kvPastShape)
    let gKStep = try gpu.uploadFloat32(kStepVals, shape: kvStepShape)
    let gVStep = try gpu.uploadFloat32(vStepVals, shape: kvStepShape)
    let gOutF32 = try gpu.allocateTensor(shape: qShape)
    let gOutF16 = try gpu.allocateTensor(shape: qShape)
    defer {
      for v in [cQ, cKFull, cVFull, cOutF32] { cpu.release(v.buffer) }
      for v in [gQ, gKPast, gVPast, gKStep, gVStep, gOutF32, gOutF16] { gpu.release(v.buffer) }
    }

    // FP32 CPU 参照 vs FP32 GPU Subgroup GQA
    try cpu.causalGQAAttention(
      q: cQ, k: cKFull, v: cVFull, pastLen: pastLen, scale: scale, output: cOutF32)
    let f32Box = AttentionDeviceKVBox(backend: gpu, storageDType: .float32)
    _ = try f32Box.appendKV(
      layerIndex: 3, kStep: gKPast, vStep: gVPast, numKVHeads: numKVHeads, headDim: headDim)
    let f32Appended = try f32Box.appendKV(
      layerIndex: 3, kStep: gKStep, vStep: gVStep, numKVHeads: numKVHeads, headDim: headDim)
    try gpu.causalGQAAttention(
      q: gQ, k: f32Appended.kView, v: f32Appended.vView, pastLen: pastLen, scale: scale,
      output: gOutF32)

    let cpuOut = try cpu.downloadFloat32(cOutF32)
    let gpuF32Out = try gpu.downloadFloat32(gOutF32)
    #expect(maxAbsError(cpuOut, gpuF32Out) < 1e-4)

    // FP16 GPU KV キャッシュ（VRAM ちょうど半分 + 数値一致）
    let f16Box = AttentionDeviceKVBox(backend: gpu, storageDType: .float16)
    _ = try f16Box.appendKV(
      layerIndex: 3, kStep: gKPast, vStep: gVPast, numKVHeads: numKVHeads, headDim: headDim)
    let f16Appended = try f16Box.appendKV(
      layerIndex: 3, kStep: gKStep, vStep: gVStep, numKVHeads: numKVHeads, headDim: headDim)
    #expect(f16Appended.kView.dtype == .float16)
    #expect(f16Appended.vView.dtype == .float16)
    #expect(f16Box.activeBytes * 2 == f32Box.activeBytes)

    try gpu.causalGQAAttention(
      q: gQ, k: f16Appended.kView, v: f16Appended.vView, pastLen: pastLen, scale: scale,
      output: gOutF16)
    let gpuF16Out = try gpu.downloadFloat32(gOutF16)
    #expect(maxAbsError(cpuOut, gpuF16Out) < 2e-3)

    // CPU の FP16 KV 既定実装とも厳密一致すること
    let cpuF16Box = AttentionDeviceKVBox(backend: cpu, storageDType: .float16)
    let cKPast = try cpu.uploadFloat32(kPastVals, shape: kvPastShape)
    let cVPast = try cpu.uploadFloat32(vPastVals, shape: kvPastShape)
    let cKStep = try cpu.uploadFloat32(kStepVals, shape: kvStepShape)
    let cVStep = try cpu.uploadFloat32(vStepVals, shape: kvStepShape)
    let cOutF16 = try cpu.allocateTensor(shape: qShape)
    defer {
      for v in [cKPast, cVPast, cKStep, cVStep, cOutF16] { cpu.release(v.buffer) }
    }
    _ = try cpuF16Box.appendKV(
      layerIndex: 3, kStep: cKPast, vStep: cVPast, numKVHeads: numKVHeads, headDim: headDim)
    let cpuF16Appended = try cpuF16Box.appendKV(
      layerIndex: 3, kStep: cKStep, vStep: cVStep, numKVHeads: numKVHeads, headDim: headDim)
    try cpu.causalGQAAttention(
      q: cQ, k: cpuF16Appended.kView, v: cpuF16Appended.vView, pastLen: pastLen, scale: scale,
      output: cOutF16)
    #expect(maxAbsError(try cpu.downloadFloat32(cOutF16), gpuF16Out) < 1e-4)

    // 2. FP16 KV キャッシュの容量拡張（512 超えリサイズ -> FP16->FP16 mode=2 コピー）とホスト移行検証
    let growBox = AttentionDeviceKVBox(backend: gpu, storageDType: .float16)
    let growDim = 32
    let chunkLen = 300
    let chunkShape = try TensorShape([chunkLen, 1, growDim])
    let chunk1 = (0..<chunkShape.elementCount).map { sin(Float($0) * 0.03) * 0.5 }
    let chunk2 = (0..<chunkShape.elementCount).map { cos(Float($0) * 0.05) * 0.5 }
    let gChunk1 = try gpu.uploadFloat32(chunk1, shape: chunkShape)
    let gChunk2 = try gpu.uploadFloat32(chunk2, shape: chunkShape)
    defer {
      gpu.release(gChunk1.buffer)
      gpu.release(gChunk2.buffer)
    }
    _ = try growBox.appendKV(
      layerIndex: 7, kStep: gChunk1, vStep: gChunk2, numKVHeads: 1, headDim: growDim)
    let grown = try growBox.appendKV(
      layerIndex: 7, kStep: gChunk2, vStep: gChunk1, numKVHeads: 1, headDim: growDim)
    #expect(grown.totalLen == 600)

    var hostCache = LayerKVCache(numKVHeads: 1, headDim: growDim, pageSize: 16, precision: .float16)
    try growBox.migrateLayerToHost(layerIndex: 7, into: &hostCache)
    #expect(hostCache.seqLen == 600)
    let (migratedK, migratedV) = hostCache.gather(indices: [0, 299, 300, 599])
    for i in 0..<growDim {
      #expect(abs(migratedK[i] - chunk1[i]) < 2e-3)
      #expect(abs(migratedK[2 * growDim + i] - chunk2[i]) < 2e-3)
      #expect(abs(migratedV[i] - chunk2[i]) < 2e-3)
      #expect(abs(migratedV[2 * growDim + i] - chunk1[i]) < 2e-3)
    }

    // 3. フォールバック経路（headDim=320 > 256 および奇数 headDim=65）の CPU/Vulkan パリティ検証
    for fbDim in [320, 65] {
      let fbSeq = 5
      let fbPast = 7
      let fbQShape = try TensorShape([fbSeq, 4, fbDim])
      let fbKVShape = try TensorShape([fbPast + fbSeq, 2, fbDim])
      let fbQVals = (0..<fbQShape.elementCount).map { sin(Float($0) * 0.031) * 0.3 }
      let fbKVals = (0..<fbKVShape.elementCount).map { cos(Float($0) * 0.027) * 0.3 }
      let fbVVals = (0..<fbKVShape.elementCount).map { sin(Float($0) * 0.019) * 0.3 }
      let fbCQ = try cpu.uploadFloat32(fbQVals, shape: fbQShape)
      let fbCK = try cpu.uploadFloat32(fbKVals, shape: fbKVShape)
      let fbCV = try cpu.uploadFloat32(fbVVals, shape: fbKVShape)
      let fbCOut = try cpu.allocateTensor(shape: fbQShape)
      let fbGQ = try gpu.uploadFloat32(fbQVals, shape: fbQShape)
      let fbGK = try gpu.uploadFloat32(fbKVals, shape: fbKVShape)
      let fbGV = try gpu.uploadFloat32(fbVVals, shape: fbKVShape)
      let fbGOut = try gpu.allocateTensor(shape: fbQShape)
      defer {
        for v in [fbCQ, fbCK, fbCV, fbCOut] { cpu.release(v.buffer) }
        for v in [fbGQ, fbGK, fbGV, fbGOut] { gpu.release(v.buffer) }
      }
      let fbScale = 1.0 / sqrtf(Float(fbDim))
      try cpu.causalGQAAttention(
        q: fbCQ, k: fbCK, v: fbCV, pastLen: fbPast, scale: fbScale, output: fbCOut)
      try gpu.causalGQAAttention(
        q: fbGQ, k: fbGK, v: fbGV, pastLen: fbPast, scale: fbScale, output: fbGOut)
      #expect(
        maxAbsError(try cpu.downloadFloat32(fbCOut), try gpu.downloadFloat32(fbGOut)) < 1e-4,
        "GQA fallback mismatch for headDim=\(fbDim)"
      )
    }
  }

  @Test(
    "PR #76 Chunked Prefill (multi-GPU kickPendingWork pipelining + MTP warmup) matches CPUBackend on Vulkan",
    .enabled(if: isVulkanModelParityEnabled())
  )
  func testChunkedPrefillMultiGPUVulkanParity() throws {
    let fixtureDir = tinyQwen4FixtureDirectory()
    let config = try Qwen4Config.decode(
      from: try Data(contentsOf: fixtureDir.appendingPathComponent("config.json"))
    )
    let store = try SafetensorsWeightStore(
      url: fixtureDir.appendingPathComponent("model.safetensors")
    )

    let cpu = CPUBackend()
    let primary = try VulkanBackend(enableValidation: true)
    let secondary = try VulkanBackend(enableValidation: true)
    let cpuModel = try Qwen4Model(config: config, from: store, backend: cpu)
    let splitModel = try Qwen4Model(
      config: config, from: store, backend: primary,
      layerBackends: [2: secondary, 3: secondary])

    let eosId = config.eosTokenId ?? 2
    let prompt: [Int] = (0..<17).map { i in
      i == 7 ? eosId : ((i * 13 + 5) % config.vocabSize)
    }

    var cpuCache: Qwen4Cache? = cpuModel.makeCache()
    var gpuCache: Qwen4Cache? = splitModel.makeCache()
    let cpuLogits = try cpuModel.forwardLastTokenLogits(
      inputIds: prompt, cache: &cpuCache, prefillChunkSize: .max)
    let gpuLogits = try splitModel.forwardLastTokenLogits(
      inputIds: prompt, cache: &gpuCache, prefillChunkSize: 5)
    #expect(gpuCache?.processedTokens == prompt.count)
    #expect(maxAbsError(cpuLogits, gpuLogits) < 1e-4)

    let nextTok = zip(cpuLogits.indices, cpuLogits).max(by: { $0.1 < $1.1 })?.0 ?? 0
    let cpuDec = try cpuModel.forwardLastTokenLogits(inputIds: [nextTok], cache: &cpuCache)
    let gpuDec = try splitModel.forwardLastTokenLogits(inputIds: [nextTok], cache: &gpuCache)
    #expect(maxAbsError(cpuDec, gpuDec) < 1e-4)

    let cpuGen = try cpuModel.generate(
      promptTokens: prompt, maxNewTokens: 4, parameters: .greedy, prefillChunkSize: .max)
    let gpuGen = try splitModel.generate(
      promptTokens: prompt, maxNewTokens: 4, parameters: .greedy, prefillChunkSize: 5)
    #expect(gpuGen == cpuGen)

    var specCache: Qwen4Cache? = nil
    let (specTokens, _) = try splitModel.generateSpeculative(
      promptTokens: prompt, maxNewTokens: 4, parameters: .greedy,
      speculativeConfig: SpeculativeConfig(draftTokens: 2),
      prefillChunkSize: 5, finalCache: &specCache)
    #expect(specTokens == cpuGen)
  }

  @Test(
    "Multi-GPU Vulkan Prompt Caching (live exact & checkpoint rollback in FP32/FP16 KV) matches cold CPU prefill",
    .enabled(if: isVulkanModelParityEnabled())
  )
  func testMultiGPUVulkanPromptCachingParity() throws {
    let fixtureDir = tinyQwen4FixtureDirectory()
    let config = try Qwen4Config.decode(
      from: try Data(contentsOf: fixtureDir.appendingPathComponent("config.json"))
    )
    let store = try SafetensorsWeightStore(
      url: fixtureDir.appendingPathComponent("model.safetensors")
    )

    let cpu = CPUBackend()
    let primary = try VulkanBackend(enableValidation: true)
    let secondary = try VulkanBackend(enableValidation: true)
    let cpuModel = try Qwen4Model(config: config, from: store, backend: cpu)
    let splitModel = try Qwen4Model(
      config: config, from: store, backend: primary,
      layerBackends: [2: secondary, 3: secondary])

    let eosId = config.eosTokenId ?? 2
    let systemTokens = [3, 7, 11, eosId, 17, 23]
    let user1Tokens = [29, 31, 37, 41, 43]
    let genSuffix = [47, 53]
    let turn1Prompt = systemTokens + user1Tokens + genSuffix
    let systemBoundary = systemTokens.count
    let preGenBoundary = systemTokens.count + user1Tokens.count

    for kvPrecision in [KVStoragePrecision.float32, KVStoragePrecision.float16] {
      let tol: Float = (kvPrecision == .float16) ? 5e-3 : 1e-4
      let promptCache = Qwen4PromptCache(
        config: Qwen4PromptCacheConfig(
          enabled: true,
          maxCheckpoints: 4,
          checkpointStride: 0,
          minCheckpointTokens: 2
        )
      )

      // Turn 1: コールド Prefill + 1 トークン Decode
      let (c1, lookup1, retained1) = try promptCache.prepare(
        promptTokens: turn1Prompt, model: splitModel, kvPrecision: kvPrecision, kvPageSize: 4)
      #expect(lookup1.mode == .miss)
      var cache1: Qwen4Cache? = c1
      let targets = promptCache.planCheckpointTargets(
        reusedTokens: 0,
        totalPromptTokens: turn1Prompt.count,
        pinnedBoundary: systemBoundary,
        explicitBoundaries: [preGenBoundary]
      )
      let out1 = try splitModel.forwardPrefillSuffix(
        suffixTokens: turn1Prompt,
        cache: &cache1,
        checkpointAtAbsoluteTokenCounts: targets,
        prefillChunkSize: 5
      )
      let nextTok =
        out1.lastTokenLogits.indices.max(by: {
          out1.lastTokenLogits[$0] < out1.lastTokenLogits[$1]
        }) ?? 1
      _ = try splitModel.forwardLastTokenLogits(inputIds: [nextTok], cache: &cache1)
      let turn1History = turn1Prompt + [nextTok]
      let cps1 =
        retained1
        + out1.capturedCheckpoints.map {
          PromptPrefixCheckpoint(
            tokenCount: $0.tokenCount,
            snapshot: $0.snapshot,
            isPinned: $0.tokenCount == systemBoundary
          )
        }
      promptCache.commit(
        cache: try #require(cache1),
        processedTokens: turn1History,
        checkpoints: cps1,
        kvPrecision: kvPrecision,
        kvPageSize: 4
      )

      // Turn 2a: ライブ完全一致（VRAM そのまま再利用）
      let turn2Live = turn1History + [59, 61, 67]
      let (c2, lookup2, retained2) = try promptCache.prepare(
        promptTokens: turn2Live, model: splitModel, kvPrecision: kvPrecision, kvPageSize: 4)
      #expect(lookup2.mode == .liveExact)
      #expect(lookup2.reusedTokens == turn1History.count)
      var cache2: Qwen4Cache? = c2
      let out2 = try splitModel.forwardPrefillSuffix(
        suffixTokens: Array(turn2Live[lookup2.reusedTokens...]),
        cache: &cache2,
        prefillChunkSize: 5
      )
      var cpuRef2: Qwen4Cache? = cpuModel.makeCache(kvPrecision: kvPrecision, kvPageSize: 4)
      let cpuLogits2 = try cpuModel.forwardLastTokenLogits(inputIds: turn2Live, cache: &cpuRef2)
      #expect(maxAbsError(out2.lastTokenLogits, cpuLogits2) < tol)
      promptCache.commit(
        cache: try #require(cache2),
        processedTokens: turn2Live,
        checkpoints: retained2,
        kvPrecision: kvPrecision,
        kvPageSize: 4
      )

      // Turn 2b: preGenBoundary チェックポイント復元（インプレース GPU アップロード + KV 切り詰め）
      let turn2Branch = Array(turn1Prompt.prefix(preGenBoundary)) + [71, 73, 79, 83]
      let (c3, lookup3, retained3) = try promptCache.prepare(
        promptTokens: turn2Branch, model: splitModel, kvPrecision: kvPrecision, kvPageSize: 4)
      #expect(lookup3.mode == .checkpointRollback)
      #expect(lookup3.reusedTokens == preGenBoundary)
      var cache3: Qwen4Cache? = c3
      let out3 = try splitModel.forwardPrefillSuffix(
        suffixTokens: Array(turn2Branch[lookup3.reusedTokens...]),
        cache: &cache3,
        prefillChunkSize: 5
      )
      var cpuRef3: Qwen4Cache? = cpuModel.makeCache(kvPrecision: kvPrecision, kvPageSize: 4)
      let cpuLogits3 = try cpuModel.forwardLastTokenLogits(inputIds: turn2Branch, cache: &cpuRef3)
      #expect(maxAbsError(out3.lastTokenLogits, cpuLogits3) < tol)
      promptCache.commit(
        cache: try #require(cache3),
        processedTokens: turn2Branch,
        checkpoints: retained3,
        kvPrecision: kvPrecision,
        kvPageSize: 4
      )

      // Turn 3: pinned systemBoundary チェックポイント復元
      let turn3System = systemTokens + [89, 97, 101, 103]
      let (c4, lookup4, _) = try promptCache.prepare(
        promptTokens: turn3System, model: splitModel, kvPrecision: kvPrecision, kvPageSize: 4)
      #expect(lookup4.mode == .checkpointRollback)
      #expect(lookup4.reusedTokens == systemBoundary)
      var cache4: Qwen4Cache? = c4
      let out4 = try splitModel.forwardPrefillSuffix(
        suffixTokens: Array(turn3System[lookup4.reusedTokens...]),
        cache: &cache4,
        prefillChunkSize: 5
      )
      var cpuRef4: Qwen4Cache? = cpuModel.makeCache(kvPrecision: kvPrecision, kvPageSize: 4)
      let cpuLogits4 = try cpuModel.forwardLastTokenLogits(inputIds: turn3System, cache: &cpuRef4)
      #expect(maxAbsError(out4.lastTokenLogits, cpuLogits4) < tol)

      // Turn 4 (Phase 11-3A): マルチセッション Radix Tree RAM 復元 & ディスク再起動復元（GPU f32/f16 KV 含む）
      let tempDir = FileManager.default.temporaryDirectory
        .appendingPathComponent("amatsubame-vk-cache-\(UUID().uuidString)", isDirectory: true)
      defer { try? FileManager.default.removeItem(at: tempDir) }
      let fp = PromptCacheDiskStore.makeModelFingerprint(
        modelId: "tiny-vk", config: config, kvPrecision: kvPrecision, kvPageSize: 4)
      let diskCfg = Qwen4PromptCacheConfig(
        enabled: true,
        maxCheckpoints: 4,
        checkpointStride: 0,
        minCheckpointTokens: 2,
        maxRadixRAMBytes: 32 * 1024 * 1024,
        diskCacheDirectory: tempDir,
        diskCacheMaxBytes: 32 * 1024 * 1024,
        modelFingerprint: fp
      )
      let multiCache = Qwen4PromptCache(config: diskCfg)
      let sessA = [3, 7, 11, 17, 23, 29]
      let sessB = [31, 37, 41, 43, 47, 53]

      let (va1, _, _) = try multiCache.prepare(
        promptTokens: sessA, model: splitModel, kvPrecision: kvPrecision, kvPageSize: 4)
      var vcA1: Qwen4Cache? = va1
      _ = try splitModel.forwardPrefillSuffix(suffixTokens: sessA, cache: &vcA1)
      multiCache.commit(
        cache: try #require(vcA1), processedTokens: sessA, checkpoints: [],
        kvPrecision: kvPrecision, kvPageSize: 4)

      let (vb1, _, _) = try multiCache.prepare(
        promptTokens: sessB, model: splitModel, kvPrecision: kvPrecision, kvPageSize: 4)
      var vcB1: Qwen4Cache? = vb1
      _ = try splitModel.forwardPrefillSuffix(suffixTokens: sessB, cache: &vcB1)
      multiCache.commit(
        cache: try #require(vcB1), processedTokens: sessB, checkpoints: [],
        kvPrecision: kvPrecision, kvPageSize: 4)

      // Agent A へ切替復帰 -> Radix RAM ヒット（GPU VRAM KV/GDN/PLE フル復元）
      let sessA2 = sessA + [59, 61]
      let (va2, lookVA2, _) = try multiCache.prepare(
        promptTokens: sessA2, model: splitModel, kvPrecision: kvPrecision, kvPageSize: 4)
      #expect(lookVA2.mode == .radixRAMHit)
      #expect(lookVA2.reusedTokens == sessA.count)
      var vcA2: Qwen4Cache? = va2
      let outVA2 = try splitModel.forwardPrefillSuffix(
        suffixTokens: Array(sessA2[lookVA2.reusedTokens...]), cache: &vcA2)
      var cpuRefA2: Qwen4Cache? = cpuModel.makeCache(kvPrecision: kvPrecision, kvPageSize: 4)
      let cpuLogitsA2 = try cpuModel.forwardLastTokenLogits(inputIds: sessA2, cache: &cpuRefA2)
      #expect(maxAbsError(outVA2.lastTokenLogits, cpuLogitsA2) < tol)

      // 再起動相当の新インスタンス -> Disk ヒット（GPU VRAM へ復元して CPU と一致）
      multiCache.flushDiskWrites()
      let restartedVK = Qwen4PromptCache(config: diskCfg)
      let (vaDisk, lookVADisk, _) = try restartedVK.prepare(
        promptTokens: sessA2, model: splitModel, kvPrecision: kvPrecision, kvPageSize: 4)
      #expect(lookVADisk.mode == .diskHit)
      #expect(lookVADisk.reusedTokens == sessA.count)
      var vcADisk: Qwen4Cache? = vaDisk
      let outVADisk = try splitModel.forwardPrefillSuffix(
        suffixTokens: Array(sessA2[lookVADisk.reusedTokens...]), cache: &vcADisk)
      #expect(maxAbsError(outVADisk.lastTokenLogits, cpuLogitsA2) < tol)
    }
  }

  @Test(
    "Phase 11-4: MTP 検証バッチ向け Q8_0 vec4/vec1_2col_r4・splitLastDim・kv_cache_append_vec4 が CPU と一致する",
    .enabled(if: isVulkanModelParityEnabled())
  )
  func testPhase11_4MTPVerifyBatchKernelsParity() throws {
    let cpu = CPUBackend()
    let gpu = try VulkanBackend(enableValidation: true)

    // 1. linear_q8_0_vec1_2col_vec4_r4 (out=260, 259, 512) & linear_q8_0_vec4 (out=1024)
    let shapes: [(rows: Int, outF: Int, inF: Int)] = [
      (2, 260, 256),
      (3, 259, 256),
      (4, 260, 512),
      (4, 512, 256),
      (4, 1024, 256),
    ]
    for cfg in shapes {
      let xData: [Float] = (0..<(cfg.rows * cfg.inF)).map { idx in
        let a = Float(sin(Double(idx) * 0.037)) * 0.6
        let b = Float(cos(Double(idx) * 0.013)) * 0.25
        return a + b
      }
      let wFloats: [Float] = (0..<(cfg.outF * cfg.inF)).map { idx in
        Float(cos(Double(idx) * 0.029)) * 0.5
      }
      let q8Bytes = quantizeQ80BlockBytes(wFloats)
      let cpuX = try cpu.uploadFloat32(xData, shape: TensorShape([cfg.rows, cfg.inF]))
      let gpuX = try gpu.uploadFloat32(xData, shape: TensorShape([cfg.rows, cfg.inF]))
      let cpuWBuf = try cpu.allocate(bytes: q8Bytes.count, usage: .weights)
      let gpuWBuf = try gpu.allocate(bytes: q8Bytes.count, usage: .weights)
      try q8Bytes.withUnsafeBytes { raw in
        try cpu.upload(raw, to: cpuWBuf, offset: 0)
        try gpu.upload(raw, to: gpuWBuf, offset: 0)
      }
      let cpuW = try MatrixWeightView(
        buffer: cpuWBuf, outFeatures: cfg.outF, inFeatures: cfg.inF, quantFormat: .ggmlQ80)
      let gpuW = try MatrixWeightView(
        buffer: gpuWBuf, outFeatures: cfg.outF, inFeatures: cfg.inF, quantFormat: .ggmlQ80)
      let cpuY = try cpu.allocateTensor(shape: TensorShape([cfg.rows, cfg.outF]))
      let gpuY = try gpu.allocateTensor(shape: TensorShape([cfg.rows, cfg.outF]))
      defer {
        cpu.release(cpuX.buffer)
        gpu.release(gpuX.buffer)
        cpu.release(cpuWBuf)
        gpu.release(gpuWBuf)
        cpu.release(cpuY.buffer)
        gpu.release(gpuY.buffer)
      }
      try cpu.linear(input: cpuX, weight: cpuW, output: cpuY)
      try gpu.linear(input: gpuX, weight: gpuW, output: gpuY)
      let cOut = try cpu.downloadFloat32(cpuY)
      let gOut = try gpu.downloadFloat32(gpuY)
      #expect(
        maxAbsError(cOut, gOut) < 1e-3,
        "Q8_0 linear mismatch for \(cfg): err=\(maxAbsError(cOut, gOut))"
      )
    }

    // 2. splitLastDim (split_columns): [4, 260] -> [4, 256] + [4, 4]
    let splitRows = 4
    let firstCols = 256
    let secondCols = 4
    let combinedData = (0..<(splitRows * (firstCols + secondCols))).map { Float($0) * 0.125 - 5.0 }
    let cpuComb = try cpu.uploadFloat32(
      combinedData, shape: TensorShape([splitRows, firstCols + secondCols]))
    let gpuComb = try gpu.uploadFloat32(
      combinedData, shape: TensorShape([splitRows, firstCols + secondCols]))
    let cpuA = try cpu.allocateTensor(shape: TensorShape([splitRows, firstCols]))
    let cpuB = try cpu.allocateTensor(shape: TensorShape([splitRows, secondCols]))
    let gpuA = try gpu.allocateTensor(shape: TensorShape([splitRows, firstCols]))
    let gpuB = try gpu.allocateTensor(shape: TensorShape([splitRows, secondCols]))
    defer {
      cpu.release(cpuComb.buffer)
      gpu.release(gpuComb.buffer)
      cpu.release(cpuA.buffer)
      cpu.release(cpuB.buffer)
      gpu.release(gpuA.buffer)
      gpu.release(gpuB.buffer)
    }
    try cpu.splitLastDim(input: cpuComb, firstCols: firstCols, first: cpuA, second: cpuB)
    try gpu.splitLastDim(input: gpuComb, firstCols: firstCols, first: gpuA, second: gpuB)
    #expect(maxAbsError(try cpu.downloadFloat32(cpuA), try gpu.downloadFloat32(gpuA)) == 0)
    #expect(maxAbsError(try cpu.downloadFloat32(cpuB), try gpu.downloadFloat32(gpuB)) == 0)

    // 3. kv_cache_append_vec4 (128-bit copyBoth FP32->FP32 with non-zero 16B-aligned offsets)
    let kSrcData = (0..<256).map { Float($0) * 0.5 + 1.0 }
    let vSrcData = (0..<256).map { Float($0) * -0.25 - 2.0 }
    let gKSrc = try gpu.uploadFloat32(kSrcData, shape: TensorShape([4, 64]))
    let gVSrc = try gpu.uploadFloat32(vSrcData, shape: TensorShape([4, 64]))
    let gKDst = try gpu.allocateTensor(shape: TensorShape([4, 64]))
    let gVDst = try gpu.allocateTensor(shape: TensorShape([4, 64]))
    defer {
      gpu.release(gKSrc.buffer)
      gpu.release(gVSrc.buffer)
      gpu.release(gKDst.buffer)
      gpu.release(gVDst.buffer)
    }
    let sliceK = try TensorView(
      buffer: gKSrc.buffer, shape: TensorShape([2, 64]),
      dtype: .float32, byteOffset: 64 * 4)
    let sliceV = try TensorView(
      buffer: gVSrc.buffer, shape: TensorShape([2, 64]),
      dtype: .float32, byteOffset: 128 * 4)
    try gpu.copyTensorSlice(
      srcK: sliceK, srcV: sliceV, dstK: gKDst.buffer, dstV: gVDst.buffer,
      dstElementOffset: 64, dstDType: .float32)
    let dstKVals = try gpu.downloadFloat32(gKDst)
    let dstVVals = try gpu.downloadFloat32(gVDst)
    #expect(Array(dstKVals[64..<192]) == Array(kSrcData[64..<192]))
    #expect(Array(dstVVals[64..<192]) == Array(vSrcData[128..<256]))
  }

  @Test(
    "Phase 11-4: gatedDeltaNetRecurrenceWithSnapshots と O(1) ロールバックが CPU と一致する",
    .enabled(if: isVulkanModelParityEnabled())
  )
  func testPhase11_4GDNSingleDispatchSnapshotsAndZeroCopyRollback() throws {
    let cpu = CPUBackend()
    let gpu = try VulkanBackend(enableValidation: true)

    for headDim in [128, 32] {
      let numKHeads = 2
      let numVHeads = 4
      let keyDim = numKHeads * headDim
      let valueDim = numVHeads * headDim
      let convDim = keyDim * 2 + valueDim
      let stateCount = numVHeads * headDim * headDim

      for seqLen in [2, 3, 4] {
        let convData = (0..<(seqLen * convDim)).map { idx in
          Float(sin(Double(idx) * 0.041)) * 0.5
        }
        let rawAData = (0..<(seqLen * numVHeads)).map {
          Float(cos(Double($0) * 0.3)) * 0.4
        }
        let rawBData = (0..<(seqLen * numVHeads)).map {
          Float(sin(Double($0) * 0.5)) * 0.6
        }
        let aLogData = (0..<numVHeads).map { Float($0) * 0.1 - 0.5 }
        let dtBiasData = (0..<numVHeads).map { Float($0) * 0.05 - 0.1 }
        let initState = (0..<stateCount).map { Float(sin(Double($0) * 0.017)) * 0.1 }

        let cConv = try cpu.uploadFloat32(convData, shape: TensorShape([seqLen, convDim]))
        let cA = try cpu.uploadFloat32(rawAData, shape: TensorShape([seqLen, numVHeads]))
        let cB = try cpu.uploadFloat32(rawBData, shape: TensorShape([seqLen, numVHeads]))
        let cALog = try cpu.uploadFloat32(aLogData, shape: TensorShape([numVHeads]))
        let cDt = try cpu.uploadFloat32(dtBiasData, shape: TensorShape([numVHeads]))
        let cState = try cpu.uploadFloat32(
          initState, shape: TensorShape([numVHeads, headDim, headDim]))
        let cOut = try cpu.allocateTensor(
          shape: TensorShape([seqLen * numVHeads, headDim]))
        var cSnaps: [TensorView] = []
        for _ in 0..<(seqLen - 1) {
          cSnaps.append(
            try cpu.allocateTensor(shape: TensorShape([numVHeads, headDim, headDim])))
        }

        let gConv = try gpu.uploadFloat32(convData, shape: TensorShape([seqLen, convDim]))
        let gA = try gpu.uploadFloat32(rawAData, shape: TensorShape([seqLen, numVHeads]))
        let gB = try gpu.uploadFloat32(rawBData, shape: TensorShape([seqLen, numVHeads]))
        let gALog = try gpu.uploadFloat32(aLogData, shape: TensorShape([numVHeads]))
        let gDt = try gpu.uploadFloat32(dtBiasData, shape: TensorShape([numVHeads]))
        let gState = try gpu.uploadFloat32(
          initState, shape: TensorShape([numVHeads, headDim, headDim]))
        let gOut = try gpu.allocateTensor(
          shape: TensorShape([seqLen * numVHeads, headDim]))
        var gSnaps: [TensorView] = []
        for _ in 0..<(seqLen - 1) {
          gSnaps.append(
            try gpu.allocateTensor(shape: TensorShape([numVHeads, headDim, headDim])))
        }
        defer {
          cpu.release(cConv.buffer)
          cpu.release(cA.buffer)
          cpu.release(cB.buffer)
          cpu.release(cALog.buffer)
          cpu.release(cDt.buffer)
          cpu.release(cState.buffer)
          cpu.release(cOut.buffer)
          for s in cSnaps { cpu.release(s.buffer) }
          gpu.release(gConv.buffer)
          gpu.release(gA.buffer)
          gpu.release(gB.buffer)
          gpu.release(gALog.buffer)
          gpu.release(gDt.buffer)
          gpu.release(gState.buffer)
          gpu.release(gOut.buffer)
          for s in gSnaps { gpu.release(s.buffer) }
        }

        try cpu.gatedDeltaNetRecurrenceWithSnapshots(
          convOut: cConv, rawA: cA, rawB: cB, aLog: cALog, dtBias: cDt,
          numKHeads: numKHeads, numVHeads: numVHeads, headKDim: headDim, headVDim: headDim,
          tiledKeyHeads: true, state: cState, snapshotStates: cSnaps, output: cOut)
        try gpu.gatedDeltaNetRecurrenceWithSnapshots(
          convOut: gConv, rawA: gA, rawB: gB, aLog: gALog, dtBias: gDt,
          numKHeads: numKHeads, numVHeads: numVHeads, headKDim: headDim, headVDim: headDim,
          tiledKeyHeads: true, state: gState, snapshotStates: gSnaps, output: gOut)

        let cOutVals = try cpu.downloadFloat32(cOut)
        let gOutVals = try gpu.downloadFloat32(gOut)
        #expect(maxAbsError(cOutVals, gOutVals) < 1e-4)
        let cStVals = try cpu.downloadFloat32(cState)
        let gStVals = try gpu.downloadFloat32(gState)
        #expect(maxAbsError(cStVals, gStVals) < 1e-4)
        for sIdx in 0..<(seqLen - 1) {
          let err = maxAbsError(
            try cpu.downloadFloat32(cSnaps[sIdx]),
            try gpu.downloadFloat32(gSnaps[sIdx]))
          #expect(
            err < 1e-4,
            "headDim=\(headDim) seq=\(seqLen) snap[\(sIdx)] err=\(err)")
        }
      }
    }

    // DeltaNetDeviceStateBox O(1) ポインタ交換ロールバック検証
    let box = DeltaNetDeviceStateBox(backend: gpu)
    defer { box.clear() }
    let headDim = 128
    let numKHeads = 2
    let numVHeads = 4
    let convDim = numKHeads * headDim * 2 + numVHeads * headDim
    var initGDN = GatedDeltaNetState(
      convDim: convDim, convKernelDim: 4, numVHeads: numVHeads,
      headKDim: headDim, headVDim: headDim)
    initGDN.recurrentState = (0..<(numVHeads * headDim * headDim)).map {
      Float(sin(Double($0) * 0.013)) * 0.1
    }
    let dev0 = try box.getOrCreate(layerIndex: 0, initial: initGDN)
    let snaps = try box.ensureSnapshotBuffers(layerIndex: 0, count: 3).map(\.recurrentState)
    let seqLen = 4
    let convData = (0..<(seqLen * convDim)).map { Float(cos(Double($0) * 0.031)) * 0.4 }
    let rawAData = (0..<(seqLen * numVHeads)).map { Float(sin(Double($0) * 0.2)) * 0.3 }
    let rawBData = (0..<(seqLen * numVHeads)).map { Float(cos(Double($0) * 0.4)) * 0.5 }
    let aLogData = [Float](repeating: -0.3, count: numVHeads)
    let dtBiasData = [Float](repeating: 0.05, count: numVHeads)
    let gConv = try gpu.uploadFloat32(convData, shape: TensorShape([seqLen, convDim]))
    let gA = try gpu.uploadFloat32(rawAData, shape: TensorShape([seqLen, numVHeads]))
    let gB = try gpu.uploadFloat32(rawBData, shape: TensorShape([seqLen, numVHeads]))
    let gALog = try gpu.uploadFloat32(aLogData, shape: TensorShape([numVHeads]))
    let gDt = try gpu.uploadFloat32(dtBiasData, shape: TensorShape([numVHeads]))
    let fullOut = try gpu.allocateTensor(shape: TensorShape([seqLen * numVHeads, headDim]))
    let tailOut = try gpu.allocateTensor(shape: TensorShape([2 * numVHeads, headDim]))
    defer {
      gpu.release(gConv.buffer)
      gpu.release(gA.buffer)
      gpu.release(gB.buffer)
      gpu.release(gALog.buffer)
      gpu.release(gDt.buffer)
      gpu.release(fullOut.buffer)
      gpu.release(tailOut.buffer)
    }
    try gpu.gatedDeltaNetRecurrenceWithSnapshots(
      convOut: gConv, rawA: gA, rawB: gB, aLog: gALog, dtBias: gDt,
      numKHeads: numKHeads, numVHeads: numVHeads, headKDim: headDim, headVDim: headDim,
      tiledKeyHeads: true, state: dev0.recurrentState, snapshotStates: snaps,
      output: fullOut)
    let expectedAll = try gpu.downloadFloat32(fullOut)

    // slot 1（2 トークン消化時点）へ O(1) ロールバックし、残り 2 トークンを再実行して一致を確認
    #expect(try box.restoreAllFromSnapshot(slotIndex: 1))
    let restored = try box.getOrCreate(layerIndex: 0, initial: initGDN)
    let tailConv = try TensorView(
      buffer: gConv.buffer, shape: TensorShape([2, convDim]), dtype: .float32,
      byteOffset: 2 * convDim * 4)
    let tailA = try TensorView(
      buffer: gA.buffer, shape: TensorShape([2, numVHeads]), dtype: .float32,
      byteOffset: 2 * numVHeads * 4)
    let tailB = try TensorView(
      buffer: gB.buffer, shape: TensorShape([2, numVHeads]), dtype: .float32,
      byteOffset: 2 * numVHeads * 4)
    try gpu.gatedDeltaNetRecurrence(
      convOut: tailConv, rawA: tailA, rawB: tailB, aLog: gALog, dtBias: gDt,
      numKHeads: numKHeads, numVHeads: numVHeads, headKDim: headDim, headVDim: headDim,
      tiledKeyHeads: true, state: restored.recurrentState, output: tailOut)
    let replayedTail = try gpu.downloadFloat32(tailOut)
    let startIdx = 2 * numVHeads * headDim
    let endIdx = 4 * numVHeads * headDim
    let expectedTail = Array(expectedAll[startIdx..<endIdx])
    #expect(maxAbsError(replayedTail, expectedTail) < 1e-5)
  }

  @Test(
    "Phase 12-1: GPU 2 段階並列 Top-K + Safe-Softmax が 248,320 語彙・同値・負値・NaN で CPU と一致する",
    .enabled(if: isVulkanModelParityEnabled())
  )
  func testPhase12_1GPUTopKRowsAndSamplingExactParity() throws {
    let cpu = CPUBackend()
    let gpu = try VulkanBackend(enableValidation: true)

    // 1. 実モデル規模（248,320 語彙 × 2 行）で topK=20 / 64・temperature=0.6 の厳密一致を確認
    let vocab = 248_320
    let rows = 2
    var bigLogits = [Float](repeating: -8.0, count: rows * vocab)
    for r in 0..<rows {
      let base = r * vocab
      for i in 0..<vocab {
        bigLogits[base + i] = Float(sin(Double(i + r * 31) * 0.017)) * 3.5 - 4.0
      }
      // 複数ブロックに跨る上位スパイク＋境界同値を配置して決定論的タイブレークを検証
      let spikes: [(Int, Float)] = [
        (17, 11.5), (4096 + 5, 11.5), (120_000, 12.25),
        (240_000, 10.75), (65_536, 9.8), (200_123, 9.8), (33_333, 9.8),
      ]
      for (idx, val) in spikes {
        bigLogits[base + idx] = val + Float(r) * 0.25
      }
      // NaN が混入しても無視されることを確認
      bigLogits[base + 1234] = .nan
    }

    let cLogits = try cpu.uploadFloat32(bigLogits, shape: TensorShape([rows, vocab]))
    let gLogits = try gpu.uploadFloat32(bigLogits, shape: TensorShape([rows, vocab]))
    defer {
      cpu.release(cLogits.buffer)
      gpu.release(gLogits.buffer)
    }

    for (k, temp) in [(20, Float(0.6)), (64, Float(1.0))] {
      let cTop = try cpu.topKRows(logits: cLogits, k: k, temperature: temp)
      let gTop = try gpu.topKRows(logits: gLogits, k: k, temperature: temp)
      #expect(gTop.count == rows)
      for r in 0..<rows {
        #expect(gTop[r].tokenIds == cTop[r].tokenIds, "row=\(r) k=\(k) tokenIds mismatch")
        #expect(maxAbsError(gTop[r].logits, cTop[r].logits) < 1e-5)
        #expect(abs(gTop[r].maxScaled - cTop[r].maxScaled) < 1e-4)
        let relSum = abs(gTop[r].sumExp - cTop[r].sumExp) / max(cTop[r].sumExp, 1e-6)
        // 248,320 語彙の直列 FP32 加算（CPU）と並列ツリー還元（GPU）の丸め差（~6e-4）を許容する。
        #expect(relSum < 1e-3, "row=\(r) k=\(k) sumExp relErr=\(relSum)")

        let params = SamplingParameters(
          temperature: temp, topK: k, topP: 0.95, minP: 0.02, seed: 42 + UInt64(r))
        var rngCPU = SeededGenerator(seed: params.seed)
        var rngGPU = SeededGenerator(seed: params.seed)
        let rowSlice = Array(bigLogits[(r * vocab)..<((r + 1) * vocab)])
        let tCPU = try TokenSampler.sample(
          logits: rowSlice, parameters: params, generator: &rngCPU)
        let tGPU = try TokenSampler.sample(
          topKResult: gTop[r], parameters: params, generator: &rngGPU)
        #expect(tGPU == tCPU, "row=\(r) k=\(k) sampled token mismatch")
      }
    }

    // 2. 全同値・負値・-0.0/+0.0・cols < k の境界ケース
    let tieLogits: [Float] = [-0.0, 0.0, -5.0, -5.0, 0.0]
    let cTie = try cpu.uploadFloat32(tieLogits, shape: TensorShape([1, 5]))
    let gTie = try gpu.uploadFloat32(tieLogits, shape: TensorShape([1, 5]))
    defer {
      cpu.release(cTie.buffer)
      gpu.release(gTie.buffer)
    }
    let cTieRes = try cpu.topKRows(logits: cTie, k: 16, temperature: 0.8)
    let gTieRes = try gpu.topKRows(logits: gTie, k: 16, temperature: 0.8)
    #expect(gTieRes[0].tokenIds == [0, 1, 4, 2, 3])
    #expect(gTieRes[0].tokenIds == cTieRes[0].tokenIds)

    // 3. topK == 0（topP のみ）での coversFilterBounds 判定
    let g128 = try gpu.topKRows(logits: gLogits, k: 128, temperature: 0.6)
    let topPOnly = SamplingParameters(temperature: 0.6, topK: 0, topP: 0.9, minP: 0.0, seed: 7)
    #expect(TokenSampler.coversFilterBounds(g128[0], parameters: topPOnly))
    var rA = SeededGenerator(seed: 7)
    var rB = SeededGenerator(seed: 7)
    let sFull = try TokenSampler.sample(
      logits: Array(bigLogits[0..<vocab]), parameters: topPOnly, generator: &rA)
    let sTopK = try TokenSampler.sample(
      topKResult: g128[0], parameters: topPOnly, generator: &rB)
    #expect(sTopK == sFull)
  }

  @Test("融合 attn_qkv_split_norm_rope と split_columns_vec4 が CPU 参照実装と厳密一致する")
  func testFusedAttnQKVSplitNormRoPEAndVec4SplitColumnsParity() throws {
    guard ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1" else { return }
    let cpu = CPUBackend()
    let gpu = try VulkanBackend()

    // 1. splitLastDim（128-bit vec4 経路 + 非 4 倍数フォールバック経路）
    for (rows, firstCols, secondCols) in [(1, 256, 4), (4, 32, 32), (16, 128, 64), (5, 5, 3)] {
      let totalCols = firstCols + secondCols
      let input = (0..<(rows * totalCols)).map { Float(($0 % 37) - 18) * 0.125 }
      let cIn = try cpu.uploadFloat32(input, shape: try TensorShape([rows, totalCols]))
      let cA = try cpu.allocateTensor(shape: try TensorShape([rows, firstCols]))
      let cB = try cpu.allocateTensor(shape: try TensorShape([rows, secondCols]))
      defer {
        cpu.release(cIn.buffer)
        cpu.release(cA.buffer)
        cpu.release(cB.buffer)
      }
      try cpu.splitLastDim(input: cIn, firstCols: firstCols, first: cA, second: cB)

      let gIn = try gpu.uploadFloat32(input, shape: try TensorShape([rows, totalCols]))
      let gA = try gpu.allocateTensor(shape: try TensorShape([rows, firstCols]))
      let gB = try gpu.allocateTensor(shape: try TensorShape([rows, secondCols]))
      defer {
        gpu.release(gIn.buffer)
        gpu.release(gA.buffer)
        gpu.release(gB.buffer)
      }
      try gpu.splitLastDim(input: gIn, firstCols: firstCols, first: gA, second: gB)

      #expect(try gpu.downloadFloat32(gA) == (try cpu.downloadFloat32(cA)))
      #expect(try gpu.downloadFloat32(gB) == (try cpu.downloadFloat32(cB)))
    }

    // 2. fusedAttnQKVSplitNormRoPE（実モデル形状 numHeads=16, numKVHeads=2, headDim=256, rotaryDim=64）
    let numHeads = 16
    let numKVHeads = 2
    let headDim = 256
    let rotaryDim = 64
    let rowStride = (numHeads * 2 + numKVHeads * 2) * headDim
    let qNorm = (0..<headDim).map { Float(($0 % 19) - 9) * 0.05 }
    let kNorm = (0..<headDim).map { Float((($0 * 7) % 17) - 8) * 0.05 }

    let cQN = try cpu.uploadFloat32(qNorm, shape: try TensorShape([headDim]))
    let cKN = try cpu.uploadFloat32(kNorm, shape: try TensorShape([headDim]))
    let gQN = try gpu.uploadFloat32(qNorm, shape: try TensorShape([headDim]))
    let gKN = try gpu.uploadFloat32(kNorm, shape: try TensorShape([headDim]))
    defer {
      cpu.release(cQN.buffer)
      cpu.release(cKN.buffer)
      gpu.release(gQN.buffer)
      gpu.release(gKN.buffer)
    }

    for (seqLen, posBase, wOff) in [
      (1, 0, Float(0.0)), (4, 37, Float(1.0)), (16, 128, Float(0.0)),
    ] {
      let raw = (0..<(seqLen * rowStride)).map { i in
        sinf(Float(i) * 0.0173) * 1.5 + cosf(Float(i % 257) * 0.031) * 0.4
      }
      let qShape = try TensorShape([seqLen, numHeads, headDim])
      let kShape = try TensorShape([seqLen, numKVHeads, headDim])
      let vShape = try TensorShape([seqLen, numKVHeads * headDim])
      let gShape = try TensorShape([seqLen, numHeads * headDim])

      let cIn = try cpu.uploadFloat32(raw, shape: try TensorShape([seqLen, rowStride]))
      let cQ = try cpu.allocateTensor(shape: qShape)
      let cK = try cpu.allocateTensor(shape: kShape)
      let cV = try cpu.allocateTensor(shape: vShape)
      let cG = try cpu.allocateTensor(shape: gShape)
      defer {
        cpu.release(cIn.buffer)
        cpu.release(cQ.buffer)
        cpu.release(cK.buffer)
        cpu.release(cV.buffer)
        cpu.release(cG.buffer)
      }
      try cpu.fusedAttnQKVSplitNormRoPE(
        qkvCombined: cIn,
        qNormWeight: cQN,
        kNormWeight: cKN,
        numHeads: numHeads,
        numKVHeads: numKVHeads,
        headDim: headDim,
        rotaryDim: rotaryDim,
        posBase: posBase,
        ropeTheta: 10_000_000.0,
        eps: 1e-6,
        weightOffset: wOff,
        qOut: cQ,
        kOut: cK,
        vOut: cV,
        gateOut: cG
      )

      let gIn = try gpu.uploadFloat32(raw, shape: try TensorShape([seqLen, rowStride]))
      let gQ = try gpu.allocateTensor(shape: qShape)
      let gK = try gpu.allocateTensor(shape: kShape)
      let gV = try gpu.allocateTensor(shape: vShape)
      let gG = try gpu.allocateTensor(shape: gShape)
      defer {
        gpu.release(gIn.buffer)
        gpu.release(gQ.buffer)
        gpu.release(gK.buffer)
        gpu.release(gV.buffer)
        gpu.release(gG.buffer)
      }
      try gpu.fusedAttnQKVSplitNormRoPE(
        qkvCombined: gIn,
        qNormWeight: gQN,
        kNormWeight: gKN,
        numHeads: numHeads,
        numKVHeads: numKVHeads,
        headDim: headDim,
        rotaryDim: rotaryDim,
        posBase: posBase,
        ropeTheta: 10_000_000.0,
        eps: 1e-6,
        weightOffset: wOff,
        qOut: gQ,
        kOut: gK,
        vOut: gV,
        gateOut: gG
      )

      let qErr = maxAbsError(try gpu.downloadFloat32(gQ), try cpu.downloadFloat32(cQ))
      let kErr = maxAbsError(try gpu.downloadFloat32(gK), try cpu.downloadFloat32(cK))
      let vErr = maxAbsError(try gpu.downloadFloat32(gV), try cpu.downloadFloat32(cV))
      let gErr = maxAbsError(try gpu.downloadFloat32(gG), try cpu.downloadFloat32(cG))
      #expect(qErr < 1e-4, "fusedAttn Q maxAbsError=\(qErr) (seq=\(seqLen))")
      #expect(kErr < 1e-4, "fusedAttn K maxAbsError=\(kErr) (seq=\(seqLen))")
      #expect(vErr == 0, "fusedAttn V maxAbsError=\(vErr) (seq=\(seqLen))")
      #expect(gErr == 0, "fusedAttn Gate maxAbsError=\(gErr) (seq=\(seqLen))")
    }
  }

  @Test("GPU Q8_0 KV キャッシュの追記・容量拡張・スナップショット・Dense/Split-K/Sparse Attention が CPU と数値一致する")
  func testQ8KVCacheAppendAndAttentionParity() throws {
    guard ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1" else { return }
    let gpu = try VulkanBackend(preference: .automatic)
    let cpu = CPUBackend()

    // リグレッション: q8 指定時に FP32 ではなく .int8 が選ばれ、非 32 倍数 headDim は安全に .float16 へフォールバックすること。
    #expect(KVStoragePrecision.int8Block32.deviceStorageDType(headDim: 256) == .int8)
    #expect(KVStoragePrecision.int8Block32.deviceStorageDType(headDim: 32) == .int8)
    #expect(KVStoragePrecision.int8Block32.deviceStorageDType(headDim: 16) == .float16)

    // 1. Qwen4 実形状（16 Q / 2 KV, headDim = 256）で AttentionDeviceKVBox(.int8) の追記・容量拡張(>512)・VRAM 削減・スナップショット往復を検証
    let numQHeads = 16
    let numKVHeads = 2
    let headDim = 256
    let scale = 1.0 / sqrtf(Float(headDim))

    let gpuBox = AttentionDeviceKVBox(backend: gpu, storageDType: .int8)
    let cpuBox = AttentionDeviceKVBox(backend: cpu, storageDType: .int8)

    // 初回 320 トークン + 追記 240 トークン = 560 トークン（初期容量 512 を超えて Q8->Q8 拡張コピーを発動）
    var allK: [Float] = []
    var allV: [Float] = []
    var kvViewGPU: (kView: TensorView, vView: TensorView, totalLen: Int)?
    var kvViewCPU: (kView: TensorView, vView: TensorView, totalLen: Int)?

    for (chunkIdx, chunkLen) in [320, 240].enumerated() {
      let elemCount = chunkLen * numKVHeads * headDim
      let kChunk: [Float] = (0..<elemCount).map { i in
        sinf(Float(chunkIdx * 997 + i) * 0.031) * 1.7 + cosf(Float(i) * 0.013) * 0.4
      }
      let vChunk: [Float] = (0..<elemCount).map { i in
        cosf(Float(chunkIdx * 733 + i) * 0.027) * 1.3 - sinf(Float(i) * 0.019) * 0.5
      }
      allK.append(contentsOf: kChunk)
      allV.append(contentsOf: vChunk)

      let stepShape = try TensorShape([chunkLen, numKVHeads, headDim])
      let gKStep = try gpu.uploadFloat32(kChunk, shape: stepShape)
      let gVStep = try gpu.uploadFloat32(vChunk, shape: stepShape)
      defer {
        gpu.release(gKStep.buffer)
        gpu.release(gVStep.buffer)
      }
      let cKStep = try cpu.uploadFloat32(kChunk, shape: stepShape)
      let cVStep = try cpu.uploadFloat32(vChunk, shape: stepShape)
      defer {
        cpu.release(cKStep.buffer)
        cpu.release(cVStep.buffer)
      }

      kvViewGPU = try gpuBox.appendKV(
        layerIndex: 3, kStep: gKStep, vStep: gVStep, numKVHeads: numKVHeads, headDim: headDim)
      kvViewCPU = try cpuBox.appendKV(
        layerIndex: 3, kStep: cKStep, vStep: cVStep, numKVHeads: numKVHeads, headDim: headDim)
    }

    let totalLen = 560
    #expect(kvViewGPU?.totalLen == totalLen)
    #expect(kvViewGPU?.kView.dtype == .int8)
    // Q8_0 (272 B/head) は FP16 (512 B/head) 比で厳密に 53.125%（-46.875%）のバイト数になること。
    let expectedQ8Bytes = totalLen * numKVHeads * 272 * 2
    let f16Bytes = totalLen * numKVHeads * 512 * 2
    #expect(gpuBox.activeBytes == expectedQ8Bytes)
    #expect(gpuBox.activeBytes * 2 < f16Bytes + f16Bytes / 10)

    // スナップショット採取 → ディスク形式エンコード/デコード → 別 Box への生復元（ビット完全一致）
    let snap = try #require(try gpuBox.captureLayerRaw(layerIndex: 3))
    #expect(snap.storageDType == .int8)
    #expect(snap.kRawBytes.count == totalLen * numKVHeads * 272)
    let fullSnap = Qwen4FullPrefixSnapshot(
      tokenCount: totalLen,
      kvPrecision: .int8Block32,
      kvLayers: [3: snap],
      stepState: Qwen4StepStateSnapshot(deltaNetStates: [:], pleStates: [:])
    )
    let encoded = PromptCacheDiskStore.encodeSnapshot(fullSnap)
    let decoded = try #require(PromptCacheDiskStore.decodeSnapshot(from: encoded))
    let decodedLayer = try #require(decoded.kvLayers[3])
    #expect(decodedLayer.storageDType == .int8)
    #expect(decodedLayer.kRawBytes == snap.kRawBytes)
    #expect(decodedLayer.vRawBytes == snap.vRawBytes)
    let restoredBox = AttentionDeviceKVBox(backend: gpu, storageDType: .int8)
    let restoredOK = try restoredBox.restoreLayerRaw(layerIndex: 3, snapshot: decodedLayer)
    #expect(restoredOK)
    #expect(restoredBox.activeBytes == expectedQ8Bytes)

    // 2. Dense GQA Attention: seqLen = 1 (Split-K gqa8_q8, validKeyCount = 560 >= 512) & seqLen = 8 (Prefill gqa8_q8)
    for (seqLen, pastLen) in [(1, totalLen - 1), (8, totalLen - 8), (1, 63)] {
      let qShape = try TensorShape([seqLen, numQHeads, headDim])
      let qVals: [Float] = (0..<(seqLen * numQHeads * headDim)).map { i in
        sinf(Float(seqLen * 313 + i) * 0.041) * 0.9
      }
      let gQ = try gpu.uploadFloat32(qVals, shape: qShape)
      let gOut = try gpu.allocateTensor(shape: qShape)
      defer {
        gpu.release(gQ.buffer)
        gpu.release(gOut.buffer)
      }
      let cQ = try cpu.uploadFloat32(qVals, shape: qShape)
      let cOut = try cpu.allocateTensor(shape: qShape)
      defer {
        cpu.release(cQ.buffer)
        cpu.release(cOut.buffer)
      }

      try gpu.causalGQAAttention(
        q: gQ, k: kvViewGPU!.kView, v: kvViewGPU!.vView, pastLen: pastLen, scale: scale,
        output: gOut)
      try cpu.causalGQAAttention(
        q: cQ, k: kvViewCPU!.kView, v: kvViewCPU!.vView, pastLen: pastLen, scale: scale,
        output: cOut)

      let err = maxAbsError(try gpu.downloadFloat32(gOut), try cpu.downloadFloat32(cOut))
      #expect(err < 2e-3, "Q8 Dense GQA parity failed (seq=\(seqLen), past=\(pastLen), err=\(err))")
    }

    // 3. Sparse GQA Attention（Prefill seq=4 sparse_gqa8_q8 & Decode seq=1 sparse_splitk_gqa8_stage1_q8）
    let compressRatio = 16
    let budget = 512
    let idxHeads = 2
    let idxKVHeads = 1
    let idxHeadDim = 64
    let completeGroups = totalLen / compressRatio
    let idxGroupK: [Float] = (0..<(completeGroups * idxKVHeads * idxHeadDim)).map { i in
      sinf(Float(i) * 0.053)
    }
    let gIdxGroupK = try gpu.uploadFloat32(
      idxGroupK, shape: try TensorShape([completeGroups, idxKVHeads, idxHeadDim]))
    defer { gpu.release(gIdxGroupK.buffer) }

    for (seqLen, pastLen) in [(4, totalLen - 4), (1, totalLen - 1)] {
      let qShape = try TensorShape([seqLen, numQHeads, headDim])
      let qVals: [Float] = (0..<(seqLen * numQHeads * headDim)).map { i in
        cosf(Float(seqLen * 509 + i) * 0.037) * 0.8
      }
      let idxQVals: [Float] = (0..<(seqLen * idxHeads * idxHeadDim)).map { i in
        sinf(Float(seqLen * 197 + i) * 0.071)
      }
      let gQ = try gpu.uploadFloat32(qVals, shape: qShape)
      let gIdxQ = try gpu.uploadFloat32(
        idxQVals, shape: try TensorShape([seqLen, idxHeads, idxHeadDim]))
      let gOutQ8 = try gpu.allocateTensor(shape: qShape)
      // 比較対象: 同一 Q8_0 をデクォンタイズした FP32 KV で Sparse Attention を走らせて直接比較
      let kDeq = snap.kRawBytes.withUnsafeBytes {
        Q8KVBlockLayout.dequantizeHeadRows($0, headRows: totalLen * numKVHeads, headDim: headDim)
      }
      let vDeq = snap.vRawBytes.withUnsafeBytes {
        Q8KVBlockLayout.dequantizeHeadRows($0, headRows: totalLen * numKVHeads, headDim: headDim)
      }
      let kvShape = try TensorShape([totalLen, numKVHeads, headDim])
      let gKF32 = try gpu.uploadFloat32(kDeq, shape: kvShape)
      let gVF32 = try gpu.uploadFloat32(vDeq, shape: kvShape)
      let gOutF32 = try gpu.allocateTensor(shape: qShape)
      defer {
        gpu.release(gQ.buffer)
        gpu.release(gIdxQ.buffer)
        gpu.release(gOutQ8.buffer)
        gpu.release(gKF32.buffer)
        gpu.release(gVF32.buffer)
        gpu.release(gOutF32.buffer)
      }

      let gpuAsCompute: any ComputeBackend = gpu
      let sparseGPU = try #require(gpuAsCompute as? any DeviceSparseAttentionBackend)
      try sparseGPU.sparseCausalGQAAttention(
        q: gQ, k: kvViewGPU!.kView, v: kvViewGPU!.vView,
        indexerQ: gIdxQ, indexerGroupK: gIdxGroupK,
        pastLen: pastLen, scale: scale,
        budget: budget, compressRatio: compressRatio,
        output: gOutQ8
      )
      try sparseGPU.sparseCausalGQAAttention(
        q: gQ, k: gKF32, v: gVF32,
        indexerQ: gIdxQ, indexerGroupK: gIdxGroupK,
        pastLen: pastLen, scale: scale,
        budget: budget, compressRatio: compressRatio,
        output: gOutF32
      )

      let err = maxAbsError(try gpu.downloadFloat32(gOutQ8), try gpu.downloadFloat32(gOutF32))
      #expect(err < 2e-3, "Q8 Sparse GQA parity failed (seq=\(seqLen), err=\(err))")
    }

    // 4. 非 GQA8 汎用経路（headDim = 32, 4 Q / 2 KV, seqLen = 4）のパリティ検証
    let smallShapeQ = try TensorShape([4, 4, 32])
    let smallShapeKV = try TensorShape([12, 2, 32])
    let sqVals: [Float] = (0..<(4 * 4 * 32)).map { sinf(Float($0) * 0.09) }
    let skVals: [Float] = (0..<(12 * 2 * 32)).map { cosf(Float($0) * 0.07) }
    let svVals: [Float] = (0..<(12 * 2 * 32)).map { sinf(Float($0) * 0.05) }

    let smallGPUBox = AttentionDeviceKVBox(backend: gpu, storageDType: .int8)
    let smallCPUBox = AttentionDeviceKVBox(backend: cpu, storageDType: .int8)
    let gSK = try gpu.uploadFloat32(skVals, shape: smallShapeKV)
    let gSV = try gpu.uploadFloat32(svVals, shape: smallShapeKV)
    let cSK = try cpu.uploadFloat32(skVals, shape: smallShapeKV)
    let cSV = try cpu.uploadFloat32(svVals, shape: smallShapeKV)
    let gSQ = try gpu.uploadFloat32(sqVals, shape: smallShapeQ)
    let cSQ = try cpu.uploadFloat32(sqVals, shape: smallShapeQ)
    let gSOut = try gpu.allocateTensor(shape: smallShapeQ)
    let cSOut = try cpu.allocateTensor(shape: smallShapeQ)
    defer {
      gpu.release(gSK.buffer)
      gpu.release(gSV.buffer)
      gpu.release(gSQ.buffer)
      gpu.release(gSOut.buffer)
      cpu.release(cSK.buffer)
      cpu.release(cSV.buffer)
      cpu.release(cSQ.buffer)
      cpu.release(cSOut.buffer)
    }
    let gSKV = try smallGPUBox.appendKV(
      layerIndex: 0, kStep: gSK, vStep: gSV, numKVHeads: 2, headDim: 32)
    let cSKV = try smallCPUBox.appendKV(
      layerIndex: 0, kStep: cSK, vStep: cSV, numKVHeads: 2, headDim: 32)
    try gpu.causalGQAAttention(
      q: gSQ, k: gSKV.kView, v: gSKV.vView, pastLen: 8, scale: 1.0 / sqrtf(32.0), output: gSOut)
    try cpu.causalGQAAttention(
      q: cSQ, k: cSKV.kView, v: cSKV.vView, pastLen: 8, scale: 1.0 / sqrtf(32.0), output: cSOut)
    let smallErr = maxAbsError(try gpu.downloadFloat32(gSOut), try cpu.downloadFloat32(cSOut))
    #expect(smallErr < 2e-3, "Q8 baseline GQA (headDim=32) parity failed: \(smallErr)")
  }

  @Test("GPU apply_logit_penalties（単一トークンおよび MTP 4 行バッチ）+ topKRows/argmaxRows が CPU と厳密一致する")
  func testApplyLogitPenaltiesAndTopKParity() throws {
    guard ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1" else { return }
    let gpu = try VulkanBackend(preference: .automatic)
    let cpu = CPUBackend()

    let vocabSize = 248_320
    let penaltyCfg = LogitPenaltyConfig(
      presencePenalty: 1.5,
      frequencyPenalty: 0.35,
      repetitionPenalty: 1.2
    )
    // 出現済みトークン（既存複数カウント＋MTP 追加ドラフトのみの新規トークン混在）
    let baseCounts: [Int: Int] = [
      7: 1,
      42: 3,
      1024: 2,
      123_456: 5,
      248_319: 1,
    ]
    let draftAdded = [42, 9999, 9999]  // 行 1 で 42(+1), 行 2 で 9999(+1), 行 3 で 9999(+2)
    let pairs = TokenSampler.buildPenaltyPairs(
      baseCounts: baseCounts,
      rowAddedTokens: draftAdded,
      vocabSize: vocabSize
    )

    for (numRows, rowAdded) in [(1, [UInt32]()), (4, pairs.rowAdded)] {
      let shape = try TensorShape([numRows, vocabSize])
      var rawLogits = [Float](repeating: -3.0, count: numRows * vocabSize)
      for r in 0..<numRows {
        let base = r * vocabSize
        rawLogits[base + 7] = 5.5
        rawLogits[base + 42] = 6.0
        rawLogits[base + 1024] = -1.5
        rawLogits[base + 9999] = 5.8
        rawLogits[base + 123_456] = 6.2
        rawLogits[base + 200_000] = 4.9
        rawLogits[base + 248_319] = 5.1
      }

      let gLogits = try gpu.uploadFloat32(rawLogits, shape: shape)
      let cLogits = try cpu.uploadFloat32(rawLogits, shape: shape)
      defer {
        gpu.release(gLogits.buffer)
        cpu.release(cLogits.buffer)
      }

      try gpu.applyLogitPenalties(
        logits: gLogits,
        tokenIds: pairs.tokenIds,
        tokenCounts: pairs.tokenCounts,
        rowAddedTokens: rowAdded,
        config: penaltyCfg
      )
      try cpu.applyLogitPenalties(
        logits: cLogits,
        tokenIds: pairs.tokenIds,
        tokenCounts: pairs.tokenCounts,
        rowAddedTokens: rowAdded,
        config: penaltyCfg
      )

      let gAfter = try gpu.downloadFloat32(gLogits)
      let cAfter = try cpu.downloadFloat32(cLogits)
      let err = maxAbsError(gAfter, cAfter)
      #expect(err < 1e-5, "applyLogitPenalties maxAbsError=\(err) (rows=\(numRows))")

      // 補正後の argmaxRows / topKRows も CPU と完全一致すること
      let gArgmax = try gpu.argmaxRows(logits: gLogits)
      let cArgmax = try cpu.argmaxRows(logits: cLogits)
      #expect(gArgmax == cArgmax)

      let gTopK = try gpu.topKRows(logits: gLogits, k: 8, temperature: 0.7)
      let cTopK = try cpu.topKRows(logits: cLogits, k: 8, temperature: 0.7)
      for r in 0..<numRows {
        #expect(gTopK[r].tokenIds == cTopK[r].tokenIds)
        #expect(maxAbsError(gTopK[r].logits, cTopK[r].logits) < 1e-5)
      }
    }
  }

  @Test(
    "Phase 13-4: Vision GPU 4 カーネル（LayerNorm/BiasGELU/2D RoPE/Bidirectional FlashAttn）と ViT E2E が CPU と一致する",
    .enabled(if: isVulkanModelParityEnabled())
  )
  func testVisionGPUKernelsAndEndToEndParity() throws {
    let cpu = CPUBackend()
    let gpu = try VulkanBackend()

    func makeDet(_ count: Int, seed: Int, scale: Float = 0.25) -> [Float] {
      (0..<count).map { i in
        sinf(Float(i * 13 + seed * 29) * 0.17) * scale
      }
    }

    // 1. layerNorm（非2冪行数 37 × 実スケール embd = 1152）
    do {
      let rows = 37
      let dim = 1152
      let xArr = makeDet(rows * dim, seed: 1, scale: 1.8)
      let wArr = makeDet(dim, seed: 2, scale: 0.9)
      let bArr = makeDet(dim, seed: 3, scale: 0.4)
      let cX = try cpu.uploadFloat32(xArr, shape: TensorShape([rows, dim]))
      let cW = try cpu.uploadFloat32(wArr, shape: TensorShape([dim]))
      let cB = try cpu.uploadFloat32(bArr, shape: TensorShape([dim]))
      let cY = try cpu.allocateTensor(shape: TensorShape([rows, dim]))
      let gX = try gpu.uploadFloat32(xArr, shape: TensorShape([rows, dim]))
      let gW = try gpu.uploadFloat32(wArr, shape: TensorShape([dim]))
      let gB = try gpu.uploadFloat32(bArr, shape: TensorShape([dim]))
      let gY = try gpu.allocateTensor(shape: TensorShape([rows, dim]))
      defer {
        for b in [cX.buffer, cW.buffer, cB.buffer, cY.buffer] { cpu.release(b) }
        for b in [gX.buffer, gW.buffer, gB.buffer, gY.buffer] { gpu.release(b) }
      }
      try cpu.layerNorm(input: cX, weight: cW, bias: cB, eps: 1e-6, output: cY)
      try gpu.layerNorm(input: gX, weight: gW, bias: gB, eps: 1e-6, output: gY)
      let err = maxAbsError(try gpu.downloadFloat32(gY), try cpu.downloadFloat32(cY))
      #expect(err < 1e-4, "layerNorm maxAbsError=\(err)")
    }

    // 2. addBiasPostLinear（mode 0: bias / mode 1: bias+GELU（極端値含む） / mode 2: bias+residual）
    do {
      let rows = 37
      let cols = 512
      var dArr = makeDet(rows * cols, seed: 4, scale: 2.0)
      dArr[0] = 25.0
      dArr[1] = -25.0
      let bArr = makeDet(cols, seed: 5, scale: 0.5)
      let rArr = makeDet(rows * cols, seed: 6, scale: 1.0)

      for (applyGELU, useRes) in [(false, false), (true, false), (false, true)] {
        let cD = try cpu.uploadFloat32(dArr, shape: TensorShape([rows, cols]))
        let cB = try cpu.uploadFloat32(bArr, shape: TensorShape([cols]))
        let cR = try cpu.uploadFloat32(rArr, shape: TensorShape([rows, cols]))
        let gD = try gpu.uploadFloat32(dArr, shape: TensorShape([rows, cols]))
        let gB = try gpu.uploadFloat32(bArr, shape: TensorShape([cols]))
        let gR = try gpu.uploadFloat32(rArr, shape: TensorShape([rows, cols]))
        defer {
          for b in [cD.buffer, cB.buffer, cR.buffer] { cpu.release(b) }
          for b in [gD.buffer, gB.buffer, gR.buffer] { gpu.release(b) }
        }
        try cpu.addBiasPostLinear(
          data: cD, bias: cB, residual: useRes ? cR : nil, applyGELU: applyGELU
        )
        try gpu.addBiasPostLinear(
          data: gD, bias: gB, residual: useRes ? gR : nil, applyGELU: applyGELU
        )
        let gOut = try gpu.downloadFloat32(useRes ? gR : gD)
        let cOut = try cpu.downloadFloat32(useRes ? cR : cD)
        let err = maxAbsError(gOut, cOut)
        #expect(err < 1e-5, "addBiasPostLinear(gelu=\(applyGELU), res=\(useRes)) err=\(err)")
      }
    }

    // 3. visionRoPE2D & visionBidirectionalAttention（Qwen4 実寸 headDim=72 および fallback headDim=136）
    for (nPos, heads, headDim) in [(37, 4, 72), (19, 2, 136)] {
      let embd = heads * headDim
      let halfDim = headDim / 2
      let qkvArr = makeDet(nPos * embd * 3, seed: 7 + headDim, scale: 0.6)
      var cosArr = [Float](repeating: 0, count: nPos * halfDim)
      var sinArr = [Float](repeating: 0, count: nPos * halfDim)
      for i in 0..<(nPos * halfDim) {
        let ang = Float(i) * 0.031
        cosArr[i] = cosf(ang)
        sinArr[i] = sinf(ang)
      }

      let cQKV = try cpu.uploadFloat32(qkvArr, shape: TensorShape([nPos, embd * 3]))
      let cCos = try cpu.uploadFloat32(cosArr, shape: TensorShape([nPos, halfDim]))
      let cSin = try cpu.uploadFloat32(sinArr, shape: TensorShape([nPos, halfDim]))
      let cOut = try cpu.allocateTensor(shape: TensorShape([nPos, embd]))

      let gQKV = try gpu.uploadFloat32(qkvArr, shape: TensorShape([nPos, embd * 3]))
      let gCos = try gpu.uploadFloat32(cosArr, shape: TensorShape([nPos, halfDim]))
      let gSin = try gpu.uploadFloat32(sinArr, shape: TensorShape([nPos, halfDim]))
      let gOut = try gpu.allocateTensor(shape: TensorShape([nPos, embd]))
      defer {
        for b in [cQKV.buffer, cCos.buffer, cSin.buffer, cOut.buffer] { cpu.release(b) }
        for b in [gQKV.buffer, gCos.buffer, gSin.buffer, gOut.buffer] { gpu.release(b) }
      }

      try cpu.visionRoPE2D(
        qkv: cQKV, cosTable: cCos, sinTable: cSin, numHeads: heads, headDim: headDim
      )
      try gpu.visionRoPE2D(
        qkv: gQKV, cosTable: gCos, sinTable: gSin, numHeads: heads, headDim: headDim
      )
      let ropeErr = maxAbsError(try gpu.downloadFloat32(gQKV), try cpu.downloadFloat32(cQKV))
      #expect(ropeErr < 1e-5, "visionRoPE2D(headDim=\(headDim)) err=\(ropeErr)")

      let scale = 1.0 / sqrtf(Float(headDim))
      try cpu.visionBidirectionalAttention(
        qkv: cQKV, output: cOut, numHeads: heads, headDim: headDim, scale: scale
      )
      try gpu.visionBidirectionalAttention(
        qkv: gQKV, output: gOut, numHeads: heads, headDim: headDim, scale: scale
      )
      let attnErr = maxAbsError(try gpu.downloadFloat32(gOut), try cpu.downloadFloat32(cOut))
      // FP16 Tensor Core（vision_bidirectional_attn_coopmat）は FP16 入力丸めにより ~1e-4 程度の誤差を含む。
      #expect(attnErr < 1e-3, "visionBidirectionalAttention(headDim=\(headDim)) err=\(attnErr)")
    }

    // 4. Tiny Qwen4VisionEncoder End-to-End（2 層 ViT・headDim=72）CPU vs Vulkan 完全一致 & 中間 DL ゼロ検証
    final class MemoryStore: WeightStore, @unchecked Sendable {
      let map: [String: (TensorMetadata, Data)]
      let tensorNames: [String]
      let totalWeightBytes: Int
      init(_ list: [(String, [Int], [Float])]) throws {
        var m: [String: (TensorMetadata, Data)] = [:]
        var tot = 0
        for (n, shape, vals) in list {
          var d = Data(count: vals.count * 4)
          d.withUnsafeMutableBytes { dst in vals.withUnsafeBytes { dst.copyBytes(from: $0) } }
          let meta = TensorMetadata(
            name: n, shape: try TensorShape(shape), quantFormat: .none(.float32),
            byteOffset: 0, byteLength: d.count, shardName: "mem"
          )
          m[n] = (meta, d)
          tot += d.count
        }
        self.map = m
        self.tensorNames = m.keys.sorted()
        self.totalWeightBytes = tot
      }
      func metadata(for name: String) -> TensorMetadata? { map[name]?.0 }
      func withTensorBytes<R>(
        for name: String, _ body: (UnsafeRawBufferPointer) throws -> R
      ) throws -> R {
        guard let e = map[name] else { throw WeightsError.tensorNotFound(name) }
        return try e.1.withUnsafeBytes(body)
      }
    }

    let cfg = Qwen4VisionConfig(
      imageSize: 16,
      patchSize: 4,
      spatialMergeSize: 2,
      embeddingLength: 144,  // 2 heads x 72 headDim（Qwen4 実寸の非 2 冪 headDim）
      feedForwardLength: 288,
      blockCount: 2,
      headCount: 2,
      projectionDim: 64
    )
    let embd = cfg.embeddingLength
    let ffn = cfg.feedForwardLength
    let patchFeat = cfg.patchFeatureDim
    let mergedDim = cfg.mergedEmbeddingLength
    let projDim = cfg.projectionDim
    var tensors: [(String, [Int], [Float])] = [
      ("v.patch_embd.weight", [embd, 3, 4, 4], makeDet(embd * patchFeat, seed: 1, scale: 0.08)),
      ("v.patch_embd.weight.1", [embd, 3, 4, 4], makeDet(embd * patchFeat, seed: 2, scale: 0.08)),
      ("v.patch_embd.bias", [embd], makeDet(embd, seed: 3, scale: 0.1)),
      ("v.position_embd.weight", [16, embd], makeDet(16 * embd, seed: 4, scale: 0.1)),
      ("v.post_ln.weight", [embd], [Float](repeating: 1.0, count: embd)),
      ("v.post_ln.bias", [embd], [Float](repeating: 0.0, count: embd)),
      (
        "mm.0.weight",
        [mergedDim, mergedDim],
        makeDet(mergedDim * mergedDim, seed: 5, scale: 0.04)
      ),
      ("mm.0.bias", [mergedDim], makeDet(mergedDim, seed: 6, scale: 0.05)),
      ("mm.2.weight", [projDim, mergedDim], makeDet(projDim * mergedDim, seed: 7, scale: 0.04)),
      ("mm.2.bias", [projDim], makeDet(projDim, seed: 8, scale: 0.05)),
    ]
    for b in 0..<cfg.blockCount {
      let p = "v.blk.\(b)"
      tensors.append(("\(p).ln1.weight", [embd], [Float](repeating: 1.0, count: embd)))
      tensors.append(("\(p).ln1.bias", [embd], [Float](repeating: 0.0, count: embd)))
      tensors.append(
        (
          "\(p).attn_qkv.weight",
          [embd * 3, embd],
          makeDet(embd * 3 * embd, seed: 10 + b, scale: 0.06)
        )
      )
      tensors.append(
        ("\(p).attn_qkv.bias", [embd * 3], makeDet(embd * 3, seed: 20 + b, scale: 0.05))
      )
      tensors.append(
        ("\(p).attn_out.weight", [embd, embd], makeDet(embd * embd, seed: 30 + b, scale: 0.06))
      )
      tensors.append(
        ("\(p).attn_out.bias", [embd], makeDet(embd, seed: 40 + b, scale: 0.05))
      )
      tensors.append(("\(p).ln2.weight", [embd], [Float](repeating: 1.0, count: embd)))
      tensors.append(("\(p).ln2.bias", [embd], [Float](repeating: 0.0, count: embd)))
      tensors.append(
        ("\(p).ffn_up.weight", [ffn, embd], makeDet(ffn * embd, seed: 50 + b, scale: 0.06))
      )
      tensors.append(("\(p).ffn_up.bias", [ffn], makeDet(ffn, seed: 60 + b, scale: 0.05)))
      tensors.append(
        ("\(p).ffn_down.weight", [embd, ffn], makeDet(embd * ffn, seed: 70 + b, scale: 0.06))
      )
      tensors.append(
        ("\(p).ffn_down.bias", [embd], makeDet(embd, seed: 80 + b, scale: 0.05))
      )
    }
    let store = try MemoryStore(tensors)
    let cpuEnc = try Qwen4VisionEncoder(from: store, config: cfg, backend: cpu)
    let gpuEnc = try Qwen4VisionEncoder(from: store, config: cfg, backend: gpu)

    var pixels = [UInt8](repeating: 0, count: 16 * 16 * 3)
    for i in 0..<(16 * 16) {
      pixels[i * 3] = UInt8((i * 7) % 256)
      pixels[i * 3 + 1] = UInt8((i * 13 + 40) % 256)
      pixels[i * 3 + 2] = UInt8((i * 19 + 80) % 256)
    }
    let img = try RGBImage(width: 16, height: 16, pixels: pixels)
    let cpuRes = try cpuEnc.encode(image: img, minPixels: 256, maxPixels: 256)
    let profBefore = gpu.readProfileCounters()
    let gpuRes = try gpuEnc.encode(image: img, minPixels: 256, maxPixels: 256)
    let profAfter = gpu.readProfileCounters()

    #expect(gpuRes.tokenCount == cpuRes.tokenCount)
    #expect(gpuRes.hiddenSize == cpuRes.hiddenSize)
    let e2eErr = maxAbsError(gpuRes.embeddings, cpuRes.embeddings)
    #expect(e2eErr < 1e-3, "Vision E2E CPU vs Vulkan maxAbsError=\(e2eErr)")
    // AMATSUBAME_PROFILE=1 時は最終埋め込み [tokenCount, hiddenSize] の 1 回のみダウンロードされること
    let dlDelta = profAfter.hostDownloadBytes &- profBefore.hostDownloadBytes
    if dlDelta > 0 {
      let expectedDLBytes = UInt64(gpuRes.tokenCount * gpuRes.hiddenSize * MemoryLayout<Float>.size)
      #expect(dlDelta == expectedDLBytes)
    }
  }

  @Test(
    "Optional real mmproj-F16.gguf GPU parity & benchmark when AMATSUBAME_MMPROJ_BENCH_PATH is set",
    .enabled(if: isVulkanModelParityEnabled())
  )
  func testRealMMProjGPUParityAndBenchIfConfigured() throws {
    guard let path = ProcessInfo.processInfo.environment["AMATSUBAME_MMPROJ_BENCH_PATH"],
      !path.isEmpty
    else { return }
    let url = URL(fileURLWithPath: path)
    let gpu = try VulkanBackend()
    let gpuEnc = try Qwen4VisionEncoder(contentsOf: url, backend: gpu)

    func makePatternImage(width: Int, height: Int) throws -> RGBImage {
      var pixels = [UInt8](repeating: 0, count: width * height * 3)
      for y in 0..<height {
        for x in 0..<width {
          let p = (y * width + x) * 3
          pixels[p] = UInt8((x * 255) / max(1, width - 1))
          pixels[p + 1] = UInt8((y * 255) / max(1, height - 1))
          pixels[p + 2] = UInt8(((x ^ y) & 0xFF))
        }
      }
      return try RGBImage(width: width, height: height, pixels: pixels)
    }

    // 1. 実 mmproj-F16.gguf（27 層全層）で 128x128 画像の CPU vs GPU 数値一致を検証
    if ProcessInfo.processInfo.environment["AMATSUBAME_MMPROJ_SKIP_CPU_PARITY"] != "1" {
      let cpu = CPUBackend()
      let cpuEnc = try Qwen4VisionEncoder(contentsOf: url, backend: cpu)
      let smallImg = try makePatternImage(width: 128, height: 128)
      let tCPU0 = ContinuousClock.now
      let cpuOut = try cpuEnc.encode(
        image: smallImg, minPixels: 128 * 128, maxPixels: 128 * 128
      )
      let cpuMs = durationMs(tCPU0.duration(to: .now))

      let tGPU0 = ContinuousClock.now
      let gpuOut = try gpuEnc.encode(
        image: smallImg, minPixels: 128 * 128, maxPixels: 128 * 128
      )
      let gpuSmallMs = durationMs(tGPU0.duration(to: .now))

      let maxErr = maxAbsError(gpuOut.embeddings, cpuOut.embeddings)
      let cosSim = cosineSimilarity(gpuOut.embeddings, cpuOut.embeddings)
      print(
        String(
          format:
            "[VisionBench] 128x128 parity: CPU=%.1f ms, GPU=%.1f ms, maxAbsErr=%.5f, cosSim=%.6f",
          cpuMs, gpuSmallMs, maxErr, cosSim
        )
      )
      #expect(cosSim > 0.9995, "real mmproj cosine similarity too low: \(cosSim)")
      let gpuFinite = gpuOut.embeddings.allSatisfy(\.isFinite)
      #expect(gpuFinite)
    }

    // 2. 実解像度（512 / 768 / 1024 / 1536）の GPU 常駐エンコード速度を計測（ウォームアップ後 3 回中央値）
    for side in [512, 768, 1024, 1536] {
      let img = try makePatternImage(width: side, height: side)
      let pre = Qwen4ImagePreprocessor.preprocess(
        image: img, config: gpuEnc.config, minPixels: side * side, maxPixels: side * side
      )
      _ = try gpuEnc.encodePreprocessed(pre)  // warmup
      _ = gpu.consumeGPUTimingSummary()
      var samples: [Double] = []
      var tokenCount = 0
      for _ in 0..<3 {
        let t0 = ContinuousClock.now
        let out = try gpuEnc.encodePreprocessed(pre)
        samples.append(durationMs(t0.duration(to: .now)))
        tokenCount = out.tokenCount
        let isFinite = out.embeddings.allSatisfy(\.isFinite)
        #expect(isFinite)
      }
      samples.sort()
      print(
        String(
          format: "[VisionBench] %dx%d (%d patches -> %d tok): median=%.1f ms (all=%.1f/%.1f/%.1f)",
          side, side, pre.patchCount, tokenCount, samples[1], samples[0], samples[1], samples[2]
        )
      )
      let timing = gpu.consumeGPUTimingSummary()
      if !timing.isEmpty {
        let top = timing.sorted { $0.ms > $1.ms }.prefix(8)
        for item in top {
          let avgMs = String(format: "%.1f", item.ms / 3.0)
          let totMs = String(format: "%.1f", item.ms)
          print(
            "    [GPUTiming \(side)x\(side)] \(item.name) calls=\(item.calls) total=\(totMs) ms (avg/run=\(avgMs) ms)"
          )
        }
      }
    }
  }

  private func durationMs(_ d: Duration) -> Double {
    let c = d.components
    return Double(c.seconds) * 1000.0 + Double(c.attoseconds) * 1e-15
  }

  private func cosineSimilarity(_ a: [Float], _ b: [Float]) -> Double {
    guard a.count == b.count, !a.isEmpty else { return 0 }
    var dot = 0.0
    var na = 0.0
    var nb = 0.0
    for i in 0..<a.count {
      let x = Double(a[i])
      let y = Double(b[i])
      dot += x * y
      na += x * x
      nb += y * y
    }
    return dot / max(sqrt(na * nb), 1e-12)
  }

  private func quantizeQ80BlockBytes(_ values: [Float]) -> [UInt8] {
    var out = [UInt8]()
    out.reserveCapacity((values.count / 32) * 34)
    var i = 0
    while i < values.count {
      var amax: Float = 0
      for j in 0..<32 { amax = max(amax, abs(values[i + j])) }
      let d: Float = amax / 127.0
      let id: Float = d != 0 ? (1.0 / d) : 0
      let dBits = Float16(d).bitPattern
      out.append(UInt8(dBits & 0xFF))
      out.append(UInt8((dBits >> 8) & 0xFF))
      for j in 0..<32 {
        let q = Int(roundf(values[i + j] * id))
        let clamped = Int8(max(-127, min(127, q)))
        out.append(UInt8(bitPattern: clamped))
      }
      i += 32
    }
    return out
  }
}
