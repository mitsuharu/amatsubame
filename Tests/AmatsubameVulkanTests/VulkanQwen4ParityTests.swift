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
}
