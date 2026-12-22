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
}
