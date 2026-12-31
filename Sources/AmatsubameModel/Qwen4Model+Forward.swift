// Qwen4Model の順伝播（Prefill・Decode・マルチ GPU パイプライン・Suffix Prefill）。

import AmatsubameBackend
import AmatsubameCore
import Foundation

extension Qwen4Model {
  public func forward(
    inputIds: [Int],
    cache: inout Qwen4Cache?
  ) throws -> [Float] {
    let detailed = try forwardDetailed(
      inputIds: inputIds,
      cache: &cache,
      captureFinalHyperHidden: false,
      captureStepSnapshots: false
    )
    return detailed.logits
  }

  internal struct ForwardDetailedDeviceOutput: Sendable {
    let logits: [Float]
    let greedyTokenIds: [Int]
    let topKResults: [TopKRowResult]
    let finalHyperHidden: [Float]?
    let finalHyperHiddenView: TensorView?
    let stepSnapshots: [Qwen4StepStateSnapshot]

    init(
      logits: [Float],
      greedyTokenIds: [Int],
      topKResults: [TopKRowResult] = [],
      finalHyperHidden: [Float]?,
      finalHyperHiddenView: TensorView?,
      stepSnapshots: [Qwen4StepStateSnapshot]
    ) {
      self.logits = logits
      self.greedyTokenIds = greedyTokenIds
      self.topKResults = topKResults
      self.finalHyperHidden = finalHyperHidden
      self.finalHyperHiddenView = finalHyperHiddenView
      self.stepSnapshots = stepSnapshots
    }
  }

  // 投機的デコード向けに、最終 4 ストリーム隠れ状態と各トークン位置の再帰状態スナップショットを任意採取する forward。
  public func forwardDetailed(
    inputIds: [Int],
    cache: inout Qwen4Cache?,
    captureFinalHyperHidden: Bool,
    captureStepSnapshots: Bool,
    lastTokenOnly: Bool = false
  ) throws -> Qwen4ForwardOutput {
    let devOut = try forwardDetailedInternal(
      inputIds: inputIds,
      cache: &cache,
      captureFinalHyperHidden: captureFinalHyperHidden,
      keepHiddenOnDevice: false,
      captureStepSnapshots: captureStepSnapshots,
      lastTokenOnly: lastTokenOnly,
      greedyArgmaxOnly: false
    )
    return Qwen4ForwardOutput(
      logits: devOut.logits,
      finalHyperHidden: devOut.finalHyperHidden,
      stepSnapshots: devOut.stepSnapshots
    )
  }

  /// 長文 Prefill 時の既定チャンク長。
  /// - マルチ GPU ステージ間転送（[256, 8192] FP32 = 8 MiB）を Vulkan スロット別ステージング上限（16 MiB）内に収め、
  ///   GPU 0 / GPU 1 間の非同期チャンクパイプライン重複と O(1) ピーク VRAM を両立する
  /// - 12〜16 GB 級 GPU の L2 キャッシュ・ピーク一時バッファ消費を抑える
  public static let defaultPrefillChunkSize: Int = 256

  /// 単 GPU 大容量 VRAM（全層常駐・CoopMat 対応）環境向けの拡張 Prefill チャンク長。
  /// パイプライン段数 1 の環境では 256 -> 512 へ拡大することで、256 エキスパート疎 MoE の
  /// チャンク当たり重み再読込回数を半減し、CoopMat 32x64x32 のゼロパディング率も低減する。
  public static let largeSingleGPUPrefillChunkSize: Int = 512

  /// 単 GPU 拡張チャンク（512）を自動有効化する最小 VRAM 閾値（20 GiB）。
  /// 24 GB（RTX 4090 等）や 32 GB（AMD Radeon AI PRO R9700 / RTX 5090 等）を対象とし、
  /// 12〜16 GB GPU は既定の 256 を維持する。
  public static let largeSingleGPUChunkMinVRAMBytes: UInt64 = 20 * 1024 * 1024 * 1024

  /// 実行環境（単 GPU / 全層常駐 / VRAM 容量 / CoopMat 対応）に応じた推奨 Prefill チャンクサイズを算出する。
  /// 環境変数 `AMATSUBAME_PREFILL_CHUNK_SIZE`（64〜1024）が指定されている場合は明示値を優先する。
  public static func computeRecommendedPrefillChunkSize(
    isSingleGPU: Bool,
    hasOffloadedMoE: Bool,
    vramBytes: UInt64,
    supportsCooperativeMatrix: Bool,
    envOverride: String? = ProcessInfo.processInfo.environment["AMATSUBAME_PREFILL_CHUNK_SIZE"]
  ) -> Int {
    if let raw = envOverride?.trimmingCharacters(in: .whitespacesAndNewlines),
      let explicit = Int(raw),
      (64...1024).contains(explicit)
    {
      return explicit
    }
    guard isSingleGPU,
      !hasOffloadedMoE,
      supportsCooperativeMatrix,
      vramBytes >= largeSingleGPUChunkMinVRAMBytes
    else {
      return defaultPrefillChunkSize
    }
    return largeSingleGPUPrefillChunkSize
  }

  /// このモデル配置に対する推奨 Prefill チャンクサイズ。
  /// - 2× GPU パイプラインおよび 12〜16 GB / CPU オフロード構成では 256 を維持する
  /// - 20 GiB 以上の単 GPU 全層常駐（CoopMat 対応）構成では 512 を自動選択する
  public var recommendedPrefillChunkSize: Int {
    let primaryID = ObjectIdentifier(backend as AnyObject)
    let isSingleGPU =
      ObjectIdentifier(outputBackend as AnyObject) == primaryID
      && layers.allSatisfy { layer in
        ObjectIdentifier(layer.backend as AnyObject) == primaryID && layer.secondary == nil
      }
    let hasOffloadedMoE = layers.contains { $0.mlp.isOffloaded }
    return Self.computeRecommendedPrefillChunkSize(
      isSingleGPU: isSingleGPU,
      hasOffloadedMoE: hasOffloadedMoE,
      vramBytes: backend.capabilities.vramBytes,
      supportsCooperativeMatrix: backend.capabilities.supportsCooperativeMatrix
    )
  }

  private func collectProfileDeviceSamples() -> [(any ComputeBackend, BackendProfileCounters)] {
    var samples: [(any ComputeBackend, BackendProfileCounters)] = []
    var all: [any ComputeBackend] = [backend]
    for layer in layers {
      all.append(layer.backend)
      if let sec = layer.secondary {
        all.append(sec)
      }
    }
    for gpu in all {
      let id = ObjectIdentifier(gpu as AnyObject)
      var exists = false
      for existing in samples where ObjectIdentifier(existing.0 as AnyObject) == id {
        exists = true
        break
      }
      if !exists {
        samples.append((gpu, gpu.readProfileCounters()))
      }
    }
    return samples
  }

  private func applyVisionEmbeddingInjections(
    _ embeddingInjections: [VisionEmbeddingInjection],
    seqLen: Int,
    into embeds: TensorView,
    backend: any ComputeBackend
  ) throws {
    for injection in embeddingInjections {
      let injStart = injection.startIndex
      let injEnd = injStart + injection.tokenCount
      let overlapStart = max(0, injStart)
      let overlapEnd = min(seqLen, injEnd)
      guard overlapStart < overlapEnd else { continue }
      let count = overlapEnd - overlapStart
      let srcTokenOffset = overlapStart - injStart
      let srcFloatStart = srcTokenOffset * config.hiddenSize
      let srcFloatEnd = srcFloatStart + count * config.hiddenSize
      guard srcFloatEnd <= injection.embeddings.count else {
        throw ModelError.invalidInputShape(
          component: "Qwen4Model.visionEmbeddingInjection",
          expected: "\(srcFloatEnd) floats",
          actual: "\(injection.embeddings.count) floats"
        )
      }
      let dstByteOffset =
        embeds.byteOffset + overlapStart * config.hiddenSize * MemoryLayout<Float>.size
      try injection.embeddings[srcFloatStart..<srcFloatEnd].withUnsafeBytes { raw in
        try backend.upload(raw, to: embeds.buffer, offset: dstByteOffset)
      }
    }
  }

  private func transferHiddenAcrossBackends(
    hiddenStates: inout TensorView,
    owner: inout any ComputeBackend,
    to backend: any ComputeBackend,
    allowAsyncHandoff: Bool,
    activeAsyncHandoff:
      inout (
        src: any AsyncStageHandoffBackend,
        dst: any AsyncStageHandoffBackend,
        token: any Sendable
      )?
  ) throws {
    var handedOffAsync = false
    // マルチ GPU 連続層境界では Decode・Prefill 双方で非同期ダウンロード＋遅延ステージングアップロードを使い、
    // 前段 GPU の実行中に次段 GPU のコマンド記録を先行実行しつつ、8 MiB 中間ヒープコピーを排除する。
    // （skipOutputHead && captureFinalHyperHidden && !keepHiddenOnDevice のみ末尾提出を行わないため除外する。）
    if allowAsyncHandoff,
      activeAsyncHandoff == nil,
      let srcAsync = owner as? any AsyncStageHandoffBackend,
      let dstAsync = backend as? any AsyncStageHandoffBackend,
      let token = try srcAsync.beginAsyncStageDownload(from: hiddenStates)
    {
      let next = try backend.allocateTensor(shape: hiddenStates.shape)
      let recorded: Bool
      do {
        recorded = try dstAsync.recordDeferredStageUpload(to: next) { dstPtr in
          try srcAsync.finishAsyncStageDownload(token, into: dstPtr)
        }
      } catch {
        backend.release(next.buffer)
        srcAsync.cancelAsyncStageDownload(token)
        throw error
      }
      if recorded {
        owner.release(hiddenStates.buffer)
        hiddenStates = next
        owner = backend
        activeAsyncHandoff = (srcAsync, dstAsync, token)
        handedOffAsync = true
      } else {
        backend.release(next.buffer)
        var tmp = [Float](repeating: 0, count: hiddenStates.shape.elementCount)
        try tmp.withUnsafeMutableBytes { raw in
          try srcAsync.finishAsyncStageDownload(token, into: raw)
        }
        let syncNext = try backend.uploadFloat32(tmp, shape: hiddenStates.shape)
        owner.release(hiddenStates.buffer)
        hiddenStates = syncNext
        owner = backend
        handedOffAsync = true
      }
    }
    if !handedOffAsync {
      let next = try backend.uploadFloat32(
        owner.downloadFloat32(hiddenStates), shape: hiddenStates.shape)
      owner.release(hiddenStates.buffer)
      hiddenStates = next
      owner = backend
    }
  }

  private func emitForwardProfileReport(
    phase: String,
    seqLen: Int,
    total: Double,
    tPLE: Double,
    tHC: Double,
    tGDN: Double,
    tAttn: Double,
    tMoE: Double,
    tXfer: Double,
    tLM: Double,
    deviceSamples: [(any ComputeBackend, BackendProfileCounters)]
  ) {
    let msg = String(
      format:
        "[profile seq=%d] total=%.1fms ple=%.1f hc=%.1f gdn=%.1f attn=%.1f moe=%.1f xfer=%.1f lm=%.1f\n",
      seqLen, total, tPLE, tHC, tGDN, tAttn, tMoE, tXfer, tLM
    )
    FileHandle.standardError.write(Data(msg.utf8))
    for (index, snapshot) in deviceSamples.enumerated() {
      let (gpu, old) = snapshot
      let now = gpu.readProfileCounters()
      let line = String(
        format:
          "[profile phase=%@ gpu=%d seq=%d] submits=%llu waits=%llu waitMs=%.3f xferMs=%.3f uploadKB=%.3f downloadKB=%.3f\n",
        phase,
        index,
        seqLen,
        now.queueSubmits - old.queueSubmits,
        now.fenceWaits - old.fenceWaits,
        now.fenceWaitMs - old.fenceWaitMs,
        now.transferMs - old.transferMs,
        Double(now.hostUploadBytes - old.hostUploadBytes) / 1024,
        Double(now.hostDownloadBytes - old.hostDownloadBytes) / 1024
      )
      FileHandle.standardError.write(Data(line.utf8))
      let timing = gpu.consumeGPUTimingSummary()
      if !timing.isEmpty {
        var sumMs = 0.0
        for item in timing { sumMs += item.ms }
        var topParts: [String] = []
        for item in timing.prefix(12) {
          topParts.append(String(format: "%@=%.2fms(%llu)", item.name, item.ms, item.calls))
        }
        let tLine = String(
          format: "[gpu-timing gpu=%d seq=%d sum=%.2fms] %@\n",
          index, seqLen, sumMs, topParts.joined(separator: " ")
        )
        FileHandle.standardError.write(Data(tLine.utf8))
      }
    }
  }

  private struct LayerStepProfile {
    var tPLE = 0.0
    var tHC = 0.0
    var tGDN = 0.0
    var tAttn = 0.0
    var tMoE = 0.0
  }

  // Swift 6.3+ の SIL フロー解析で 1 関数内に多数の defer/try が集中するとビルドが極端に重くなるため、
  // デコーダ 1 層分の PLE・Attention・MoE 実行を専用ヘルパーへ分離する。
  private func forwardSingleLayerStep(
    layer: Qwen4DecoderLayer,
    layerPosition idx: Int,
    inputIds: [Int],
    seqLen: Int,
    skipOutputHead: Bool,
    hasInFlightPreviousChunk: Bool,
    captureStepSnapshots: Bool,
    nextHCForFuse: HyperConnection?,
    profile: Bool,
    hiddenStates: inout TensorView,
    precomputedNormed: inout TensorView?,
    cache: inout Qwen4Cache?,
    snapshots: inout [Qwen4StepStateSnapshot],
    layerProfile: inout LayerStepProfile
  ) throws {
    let backend = layer.backend
    if let ple = layer.ple {
      if let n = precomputedNormed {
        backend.release(n.buffer)
        precomputedNormed = nil
      }
      if !hasInFlightPreviousChunk && !skipOutputHead && idx > 0 && seqLen > 4 {
        // 前チャンクが飛行中でない単一チャンク Prefill では Layer 0 の GPU コマンドを先行投入し、
        // Layer 1 のホスト PLE gather および後続層の CPU コマンド記録と重複させる。
        try backend.kickPendingWork()
      }
      let s = profile ? BackendProfileCounters.seconds : 0.0
      var pleState = cache?.pleStates[layer.layerIndex]
      var pleCheckpoints: [PLEState]? = captureStepSnapshots ? [] : nil
      let pleOut = try ple.forward(
        hiddenStates: hiddenStates,
        inputIds: inputIds,
        state: &pleState,
        stepCheckpoints: &pleCheckpoints,
        deviceStateBox: cache?.pleDeviceStatesByLayer[layer.layerIndex],
        backend: backend
      )
      defer { backend.release(pleOut.buffer) }
      if let updated = pleState {
        cache?.pleStates[layer.layerIndex] = updated
      }
      if let pleCheckpoints, pleCheckpoints.count == seqLen {
        for t in 0..<seqLen {
          snapshots[t].pleStates[layer.layerIndex] = pleCheckpoints[t]
        }
      }
      // 要素加算は同一インデックスの独立読込→書込のため、hiddenStates へ直接インプレース加算して
      // 8 MiB 一時バッファ確保と L2 ライトアロケートを省く。
      try backend.elementwiseAdd(lhs: hiddenStates, rhs: pleOut, output: hiddenStates)
      if profile { layerProfile.tPLE += (BackendProfileCounters.seconds - s) * 1000.0 }
    }

    let mlpNormed = try forwardLayerAttentionSubblock(
      layer: layer,
      seqLen: seqLen,
      captureStepSnapshots: captureStepSnapshots,
      profile: profile,
      hiddenStates: &hiddenStates,
      precomputedNormed: &precomputedNormed,
      cache: &cache,
      snapshots: &snapshots,
      layerProfile: &layerProfile
    )

    try forwardLayerMoESubblock(
      layer: layer,
      seqLen: seqLen,
      mlpNormed: mlpNormed,
      nextHCForFuse: nextHCForFuse,
      profile: profile,
      hiddenStates: &hiddenStates,
      precomputedNormed: &precomputedNormed,
      layerProfile: &layerProfile
    )
  }

  private func forwardLayerAttentionSubblock(
    layer: Qwen4DecoderLayer,
    seqLen: Int,
    captureStepSnapshots: Bool,
    profile: Bool,
    hiddenStates: inout TensorView,
    precomputedNormed: inout TensorView?,
    cache: inout Qwen4Cache?,
    snapshots: inout [Qwen4StepStateSnapshot],
    layerProfile: inout LayerStepProfile
  ) throws -> TensorView {
    let backend = layer.backend
    let sHC1 = profile ? BackendProfileCounters.seconds : 0.0
    let attnNormed = precomputedNormed
    precomputedNormed = nil
    let attnNeedsQ81: Bool
    if (1...4).contains(seqLen), case .linear(let deltaNet) = layer.attention {
      attnNeedsQ81 = deltaNet.acceptsPreQuantizedQ81Input
    } else {
      attnNeedsQ81 = false
    }
    let attnMix: HyperConnectionMixResult
    do {
      attnMix = try layer.attnHyperConnection.mix(
        hyperInput: hiddenStates,
        precomputedNormed: attnNormed,
        deferInjectActivation: true,
        emitQ81: attnNeedsQ81,
        backend: backend
      )
      if let n = attnNormed { backend.release(n.buffer) }
    } catch {
      if let n = attnNormed { backend.release(n.buffer) }
      throw error
    }
    if profile { layerProfile.tHC += (BackendProfileCounters.seconds - sHC1) * 1000.0 }
    defer {
      backend.release(attnMix.mixedInput.buffer)
      if let q = attnMix.mixedInputQ81 { backend.release(q) }
      if let w = attnMix.injectionWeights { backend.release(w.buffer) }
    }

    let attnOut: TensorView
    let sAttn = profile ? BackendProfileCounters.seconds : 0.0
    switch layer.attention {
    case .linear(let deltaNet):
      var deltaState = cache?.deltaNetStates[layer.layerIndex]
      var deltaCheckpoints: [GatedDeltaNetState]? = captureStepSnapshots ? [] : nil
      attnOut = try deltaNet.forward(
        hiddenStates: attnMix.mixedInput,
        state: &deltaState,
        stepCheckpoints: &deltaCheckpoints,
        deviceStateBox: cache?.deltaNetDeviceStatesByLayer[layer.layerIndex],
        preQuantizedQ81: attnMix.mixedInputQ81,
        backend: backend
      )
      if let updated = deltaState {
        cache?.deltaNetStates[layer.layerIndex] = updated
      }
      if let deltaCheckpoints, deltaCheckpoints.count == seqLen {
        for t in 0..<seqLen {
          snapshots[t].deltaNetStates[layer.layerIndex] = deltaCheckpoints[t]
        }
      }
      if profile { layerProfile.tGDN += (BackendProfileCounters.seconds - sAttn) * 1000.0 }
    case .full(let sparseAttn):
      var kvCache = cache?.kvCaches[layer.layerIndex]
      attnOut = try sparseAttn.forward(
        hiddenStates: attnMix.mixedInput,
        cache: &kvCache,
        deviceKVBox: cache?.attentionDeviceKVByLayer[layer.layerIndex],
        backend: backend
      )
      if let updated = kvCache {
        cache?.kvCaches[layer.layerIndex] = updated
      }
      if profile { layerProfile.tAttn += (BackendProfileCounters.seconds - sAttn) * 1000.0 }
    }
    defer { backend.release(attnOut.buffer) }

    guard let attnInject = attnMix.injectionWeights else {
      throw ModelError.invalidCacheState("Missing attn injection weights.")
    }
    let sHC2 = profile ? BackendProfileCounters.seconds : 0.0
    let (afterAttn, mlpNormed) = try layer.attnHyperConnection.combineAndNorm(
      hyperInput: hiddenStates,
      blockOutput: attnOut,
      injectionWeights: attnInject,
      isRawLogits: attnMix.injectionWeightsAreRawLogits,
      injectionWeightRowStride: attnMix.injectionWeightRowStride,
      inPlace: true,
      nextHyperConnection: layer.mlpHyperConnection,
      backend: backend
    )
    hiddenStates = afterAttn
    if profile { layerProfile.tHC += (BackendProfileCounters.seconds - sHC2) * 1000.0 }
    return mlpNormed
  }

  private func forwardLayerMoESubblock(
    layer: Qwen4DecoderLayer,
    seqLen: Int,
    mlpNormed: TensorView,
    nextHCForFuse: HyperConnection?,
    profile: Bool,
    hiddenStates: inout TensorView,
    precomputedNormed: inout TensorView?,
    layerProfile: inout LayerStepProfile
  ) throws {
    let backend = layer.backend
    let sHC2 = profile ? BackendProfileCounters.seconds : 0.0
    let mlpNeedsQ81 =
      (1...4).contains(seqLen) && !layer.mlp.isOffloaded && layer.secondary == nil
    let mlpMix: HyperConnectionMixResult
    do {
      mlpMix = try layer.mlpHyperConnection.mix(
        hyperInput: hiddenStates,
        precomputedNormed: mlpNormed,
        deferInjectActivation: true,
        emitQ81: mlpNeedsQ81,
        backend: backend
      )
      backend.release(mlpNormed.buffer)
    } catch {
      backend.release(mlpNormed.buffer)
      throw error
    }
    if profile { layerProfile.tHC += (BackendProfileCounters.seconds - sHC2) * 1000.0 }
    defer {
      backend.release(mlpMix.mixedInput.buffer)
      if let q = mlpMix.mixedInputQ81 { backend.release(q) }
      if let w = mlpMix.injectionWeights { backend.release(w.buffer) }
    }

    let sMoE = profile ? BackendProfileCounters.seconds : 0.0
    let mlpOut = try layer.forwardMoE(
      mlpMix.mixedInput, preQuantizedQ81: mlpMix.mixedInputQ81, primary: backend)
    if profile { layerProfile.tMoE += (BackendProfileCounters.seconds - sMoE) * 1000.0 }
    defer { backend.release(mlpOut.buffer) }

    guard let mlpInject = mlpMix.injectionWeights else {
      throw ModelError.invalidCacheState("Missing mlp injection weights.")
    }
    let sHC3 = profile ? BackendProfileCounters.seconds : 0.0
    if let nextHC = nextHCForFuse {
      let (afterMLP, nextNormed) = try layer.mlpHyperConnection.combineAndNorm(
        hyperInput: hiddenStates,
        blockOutput: mlpOut,
        injectionWeights: mlpInject,
        isRawLogits: mlpMix.injectionWeightsAreRawLogits,
        injectionWeightRowStride: mlpMix.injectionWeightRowStride,
        inPlace: true,
        nextHyperConnection: nextHC,
        backend: backend
      )
      hiddenStates = afterMLP
      precomputedNormed = nextNormed
    } else {
      let afterMLP = try layer.mlpHyperConnection.combine(
        hyperInput: hiddenStates,
        blockOutput: mlpOut,
        injectionWeights: mlpInject,
        isRawLogits: mlpMix.injectionWeightsAreRawLogits,
        injectionWeightRowStride: mlpMix.injectionWeightRowStride,
        inPlace: true,
        backend: backend
      )
      hiddenStates = afterMLP
    }
    if profile { layerProfile.tHC += (BackendProfileCounters.seconds - sHC3) * 1000.0 }
  }

  internal func forwardDetailedInternal(
    inputIds: [Int],
    cache: inout Qwen4Cache?,
    captureFinalHyperHidden: Bool,
    keepHiddenOnDevice: Bool,
    captureStepSnapshots: Bool,
    lastTokenOnly: Bool = false,
    greedyArgmaxOnly: Bool = false,
    topKRequest: SamplingParameters? = nil,
    penaltyConfig: LogitPenaltyConfig? = nil,
    penaltyTokenCounts: [Int: Int] = [:],
    penaltyRowAddedTokens: [Int] = [],
    logitBitmask: [UInt32]? = nil,
    skipOutputHead: Bool = false,
    hasInFlightPreviousChunk: Bool = false,
    embeddingInjections: [VisionEmbeddingInjection] = [],
    cancellationToken: InferenceCancellationToken? = nil
  ) throws -> ForwardDetailedDeviceOutput {
    try cancellationToken?.throwIfCancelled()
    guard !inputIds.isEmpty else {
      throw ModelError.invalidInputShape(
        component: "Qwen4Model.forward",
        expected: "non-empty inputIds",
        actual: "[]"
      )
    }
    mmapPrefetchHandle?.beginInference()
    defer { mmapPrefetchHandle?.endInference() }
    let seqLen = inputIds.count
    var snapshots: [Qwen4StepStateSnapshot] =
      captureStepSnapshots
      ? Array(repeating: Qwen4StepStateSnapshot(), count: seqLen)
      : []

    let profile = Self.profileEnabled
    let phase = (cache?.processedTokens ?? 0) == 0 ? "prefill" : "decode"
    var deviceSamples: [(any ComputeBackend, BackendProfileCounters)] = []
    if profile {
      deviceSamples = collectProfileDeviceSamples()
    }
    var tPLE = 0.0
    var tHC = 0.0
    var tGDN = 0.0
    var tAttn = 0.0
    var tMoE = 0.0
    var tXfer = 0.0
    let t0 = profile ? BackendProfileCounters.seconds : 0.0

    // 1. Token Embedding + Hyper-Connections 4 ストリーム展開
    let embeds = try backend.allocateTensor(
      shape: try TensorShape([seqLen, config.hiddenSize])
    )
    defer { backend.release(embeds.buffer) }
    try embedTokens.lookup(tokenIds: inputIds, into: embeds, backend: backend)

    try applyVisionEmbeddingInjections(
      embeddingInjections, seqLen: seqLen, into: embeds, backend: backend
    )

    var hiddenStates = try HyperConnection.expandStreams(
      embeddings: embeds,
      hcCount: config.hcCount,
      backend: backend
    )
    var owner = backend
    var keepHidden = false
    defer {
      if !keepHidden {
        owner.release(hiddenStates.buffer)
      }
    }

    // 2. N 層デコーダループ
    //    Decode（seqLen == 1）かつマルチ GPU 連続層構成では、前段 GPU の完了待ちの間に
    //    次段 GPU のコマンドバッファを先行記録し（AsyncStageHandoffBackend）、
    //    次段 GPU の CPU 記録時間と起動バブルを前段 GPU 実行の裏へ完全に隠蔽する。
    var activeAsyncHandoff:
      (
        src: any AsyncStageHandoffBackend,
        dst: any AsyncStageHandoffBackend,
        token: any Sendable
      )? = nil
    defer {
      if let handoff = activeAsyncHandoff {
        handoff.dst.clearPendingDeferredUpload()
        handoff.src.cancelAsyncStageDownload(handoff.token)
      }
    }

    var precomputedNormed: TensorView? = nil
    defer {
      if let n = precomputedNormed {
        owner.release(n.buffer)
      }
    }

    var layerProfile = LayerStepProfile()

    for (idx, layer) in layers.enumerated() {
      try cancellationToken?.throwIfCancelled()
      let backend = layer.backend
      if (owner as AnyObject) !== (backend as AnyObject) {
        if let n = precomputedNormed {
          owner.release(n.buffer)
          precomputedNormed = nil
        }
        let sXfer = profile ? BackendProfileCounters.seconds : 0.0
        try transferHiddenAcrossBackends(
          hiddenStates: &hiddenStates,
          owner: &owner,
          to: backend,
          allowAsyncHandoff: !skipOutputHead || !captureFinalHyperHidden || keepHiddenOnDevice,
          activeAsyncHandoff: &activeAsyncHandoff
        )
        if profile { tXfer += (BackendProfileCounters.seconds - sXfer) * 1000.0 }
      }
      let nextHCForFuse: HyperConnection?
      if idx + 1 < layers.count {
        let nextLayer = layers[idx + 1]
        if (nextLayer.backend as AnyObject) === (backend as AnyObject), nextLayer.ple == nil {
          nextHCForFuse = nextLayer.attnHyperConnection
        } else {
          nextHCForFuse = nil
        }
      } else if !skipOutputHead && (seqLen == 1 || !lastTokenOnly) {
        nextHCForFuse = finalMixer
      } else {
        nextHCForFuse = nil
      }
      try forwardSingleLayerStep(
        layer: layer,
        layerPosition: idx,
        inputIds: inputIds,
        seqLen: seqLen,
        skipOutputHead: skipOutputHead,
        hasInFlightPreviousChunk: hasInFlightPreviousChunk,
        captureStepSnapshots: captureStepSnapshots,
        nextHCForFuse: nextHCForFuse,
        profile: profile,
        hiddenStates: &hiddenStates,
        precomputedNormed: &precomputedNormed,
        cache: &cache,
        snapshots: &snapshots,
        layerProfile: &layerProfile
      )

      if seqLen <= 4, kickAfterLayer[idx] {
        try backend.kickPendingWork()
      }
    }
    tPLE = layerProfile.tPLE
    tHC = layerProfile.tHC
    tGDN = layerProfile.tGDN
    tAttn = layerProfile.tAttn
    tMoE = layerProfile.tMoE

    cache?.recordProcessed(tokens: seqLen)

    if skipOutputHead {
      let backend = owner
      if let n = precomputedNormed {
        backend.release(n.buffer)
        precomputedNormed = nil
      }
      let capturedHyperView: TensorView?
      if captureFinalHyperHidden && keepHiddenOnDevice {
        if let handoff = activeAsyncHandoff {
          try handoff.dst.submitDeferredStageNonBlocking()
          activeAsyncHandoff = nil
        }
        keepHidden = true
        capturedHyperView = hiddenStates
      } else {
        capturedHyperView = nil
        keepHidden = true
        backend.release(hiddenStates.buffer)
        // 中間チャンクを非同期投入して次スロットへ切り替えることで、
        // マルチ GPU では次チャンクの GPU 0 実行と現チャンクの GPU 1 実行を並列重複させつつ、
        // 完了スロットの中間スクラッチバッファを自動的にプールへ回収する。
        if let handoff = activeAsyncHandoff {
          try handoff.dst.submitDeferredStageNonBlocking()
          activeAsyncHandoff = nil
        } else {
          try backend.kickPendingWork()
        }
      }
      if profile {
        let total = (BackendProfileCounters.seconds - t0) * 1000.0
        let msg = String(
          format:
            "[profile chunk seq=%d] total=%.1fms ple=%.1f hc=%.1f gdn=%.1f attn=%.1f moe=%.1f xfer=%.1f\n",
          seqLen, total, tPLE, tHC, tGDN, tAttn, tMoE, tXfer
        )
        FileHandle.standardError.write(Data(msg.utf8))
      }
      return ForwardDetailedDeviceOutput(
        logits: [],
        greedyTokenIds: [],
        finalHyperHidden: nil,
        finalHyperHiddenView: capturedHyperView,
        stepSnapshots: snapshots
      )
    }

    // 3. 最終 Hyper-Connection 集約 -> LM Head（lastTokenOnly 時は最終トークン 1 行のみ計算）
    //    capturedHyper のダウンロードを lmHead 実行後に回すことで、最終層 MoE と lmHead の間の
    //    不要な GPU 途中フラッシュを防ぐ。
    let finalInput: TensorView
    let logitRows: Int
    if lastTokenOnly && seqLen > 1 {
      let hcWidth = config.hyperConnectionWidth
      finalInput = try TensorView(
        buffer: hiddenStates.buffer,
        shape: try TensorShape([1, hcWidth]),
        dtype: .float32,
        byteOffset: hiddenStates.byteOffset + (seqLen - 1) * hcWidth * 4
      )
      logitRows = 1
    } else {
      finalInput = hiddenStates
      logitRows = seqLen
    }

    let sLM = profile ? BackendProfileCounters.seconds : 0.0
    try cancellationToken?.throwIfCancelled()
    let backend = owner
    let finalNormed = precomputedNormed
    precomputedNormed = nil
    let finalMix: HyperConnectionMixResult
    do {
      finalMix = try finalMixer.mix(
        hyperInput: finalInput,
        precomputedNormed: finalNormed,
        backend: backend
      )
      if let n = finalNormed { backend.release(n.buffer) }
    } catch {
      if let n = finalNormed { backend.release(n.buffer) }
      throw error
    }
    defer { backend.release(finalMix.mixedInput.buffer) }

    let logitsView = try backend.allocateTensor(
      shape: try TensorShape([logitRows, config.vocabSize])
    )
    defer { backend.release(logitsView.buffer) }
    try backend.linear(input: finalMix.mixedInput, weight: lmHead, output: logitsView)

    if let pCfg = penaltyConfig, pCfg.isActive {
      let pairs = TokenSampler.buildPenaltyPairs(
        baseCounts: penaltyTokenCounts,
        rowAddedTokens: penaltyRowAddedTokens,
        vocabSize: config.vocabSize
      )
      if !pairs.tokenIds.isEmpty {
        try backend.applyLogitPenalties(
          logits: logitsView,
          tokenIds: pairs.tokenIds,
          tokenCounts: pairs.tokenCounts,
          rowAddedTokens: pairs.rowAdded,
          config: pCfg
        )
      }
    }

    if let mask = logitBitmask {
      try backend.applyLogitBitmask(logits: logitsView, allowedBitmask: mask)
    }

    let logits: [Float]
    let greedyTokenIds: [Int]
    let topKResults: [TopKRowResult]
    if greedyArgmaxOnly {
      logits = []
      greedyTokenIds = try backend.argmaxRows(logits: logitsView)
      topKResults = []
    } else if let req = topKRequest,
      let gpuK = Self.gpuTopKExtractCount(for: req, vocabSize: config.vocabSize)
    {
      let rows = try backend.topKRows(
        logits: logitsView, k: gpuK, temperature: req.temperature)
      var needsFullFallback = false
      if req.topK == 0 {
        for row in rows {
          if !TokenSampler.coversFilterBounds(row, parameters: req) {
            needsFullFallback = true
            break
          }
        }
      }
      if needsFullFallback {
        logits = try backend.downloadFloat32(logitsView)
        topKResults = []
      } else {
        logits = []
        topKResults = rows
      }
      greedyTokenIds = []
    } else {
      logits = try backend.downloadFloat32(logitsView)
      greedyTokenIds = []
      topKResults = []
    }
    let capturedHyper: [Float]?
    let capturedHyperView: TensorView?
    if captureFinalHyperHidden && keepHiddenOnDevice {
      keepHidden = true
      capturedHyper = nil
      capturedHyperView = hiddenStates
    } else if captureFinalHyperHidden {
      capturedHyper = try backend.downloadFloat32(hiddenStates)
      capturedHyperView = nil
    } else {
      capturedHyper = nil
      capturedHyperView = nil
    }
    if profile {
      let tLM = (BackendProfileCounters.seconds - sLM) * 1000.0
      let total = (BackendProfileCounters.seconds - t0) * 1000.0
      emitForwardProfileReport(
        phase: phase,
        seqLen: seqLen,
        total: total,
        tPLE: tPLE,
        tHC: tHC,
        tGDN: tGDN,
        tAttn: tAttn,
        tMoE: tMoE,
        tXfer: tXfer,
        tLM: tLM,
        deviceSamples: deviceSamples
      )
    }
    return ForwardDetailedDeviceOutput(
      logits: logits,
      greedyTokenIds: greedyTokenIds,
      topKResults: topKResults,
      finalHyperHidden: capturedHyper,
      finalHyperHiddenView: capturedHyperView,
      stepSnapshots: snapshots
    )
  }

  public struct PrefillSuffixOutput: Sendable {
    public let lastTokenLogits: [Float]
    public let greedyTokenId: Int?
    public let lastTokenTopK: TopKRowResult?
    public let capturedCheckpoints: [(tokenCount: Int, snapshot: Qwen4StepStateSnapshot)]

    public init(
      lastTokenLogits: [Float],
      greedyTokenId: Int?,
      lastTokenTopK: TopKRowResult? = nil,
      capturedCheckpoints: [(tokenCount: Int, snapshot: Qwen4StepStateSnapshot)]
    ) {
      self.lastTokenLogits = lastTokenLogits
      self.greedyTokenId = greedyTokenId
      self.lastTokenTopK = lastTokenTopK
      self.capturedCheckpoints = capturedCheckpoints
    }
  }

  // Prompt Caching 向けのチャンク分割 Prefill。
  // 既存キャッシュ末尾から suffixTokens を 256 トークン単位で投入しつつ、
  // 指定された絶対トークン位置で GatedDeltaNet SSM / PLE のスナップショットを採取する。
  // deferCheckpointMaterialization == true の場合は TTFT 区間での PCIe 転送・フェンス待機をゼロにし、
  // VRAM 再利用バッファへの退避のみ行って呼び出し完了後（commit 時）に一括回収する。
  public func forwardPrefillSuffix(
    suffixTokens: [Int],
    cache: inout Qwen4Cache?,
    checkpointAtAbsoluteTokenCounts: [Int] = [],
    pinnedBoundary: Int? = nil,
    deferCheckpointMaterialization: Bool = false,
    greedyArgmaxOnly: Bool = false,
    samplingParameters: SamplingParameters? = nil,
    logitBitmask: [UInt32]? = nil,
    prefillChunkSize: Int? = nil,
    embeddingInjections: [VisionEmbeddingInjection] = [],
    cancellationToken: InferenceCancellationToken? = nil
  ) throws -> PrefillSuffixOutput {
    try cancellationToken?.throwIfCancelled()
    guard !suffixTokens.isEmpty else {
      throw ModelError.invalidInputShape(
        component: "Qwen4Model.forwardPrefillSuffix",
        expected: "non-empty suffixTokens",
        actual: "[]"
      )
    }
    mmapPrefetchHandle?.beginInference()
    defer { mmapPrefetchHandle?.endInference() }

    let resolvedChunk = prefillChunkSize ?? recommendedPrefillChunkSize
    let baseProcessed = cache?.processedTokens ?? 0
    let totalEnd = baseProcessed + suffixTokens.count
    let targets = Array(
      Set(checkpointAtAbsoluteTokenCounts.filter { $0 > baseProcessed && $0 <= totalEnd })
    ).sorted()

    let chunkLimit =
      (cache != nil && resolvedChunk > 0) ? resolvedChunk : suffixTokens.count
    var offset = 0
    var targetIdx = 0
    var captured: [(tokenCount: Int, snapshot: Qwen4StepStateSnapshot)] = []
    var lastLogits: [Float] = []
    var lastGreedy: Int? = nil
    var lastTopK: TopKRowResult? = nil

    while offset < suffixTokens.count {
      try cancellationToken?.throwIfCancelled()
      var end = min(offset + chunkLimit, suffixTokens.count)
      var captureAfterChunk = false
      if targetIdx < targets.count {
        let targetLocal = targets[targetIdx] - baseProcessed
        if targetLocal <= end {
          end = targetLocal
          captureAfterChunk = true
          targetIdx += 1
        }
      }
      let isLast = (end == suffixTokens.count)
      let chunkInjections: [VisionEmbeddingInjection] = embeddingInjections.compactMap { inj in
        let injEnd = inj.startIndex + inj.tokenCount
        guard injEnd > offset && inj.startIndex < end else { return nil }
        return VisionEmbeddingInjection(
          startIndex: inj.startIndex - offset,
          tokenCount: inj.tokenCount,
          embeddings: inj.embeddings
        )
      }
      let detailed = try forwardDetailedInternal(
        inputIds: Array(suffixTokens[offset..<end]),
        cache: &cache,
        captureFinalHyperHidden: false,
        keepHiddenOnDevice: false,
        captureStepSnapshots: false,
        lastTokenOnly: true,
        greedyArgmaxOnly: isLast && greedyArgmaxOnly,
        topKRequest: isLast ? samplingParameters : nil,
        logitBitmask: isLast ? logitBitmask : nil,
        skipOutputHead: !isLast,
        hasInFlightPreviousChunk: offset > 0,
        embeddingInjections: chunkInjections,
        cancellationToken: cancellationToken
      )
      if captureAfterChunk, cache != nil {
        let absPos = baseProcessed + end
        try cache!.captureDeferredCheckpoint(
          tokenCount: absPos,
          isPinned: pinnedBoundary == absPos
        )
      }
      if isLast {
        lastLogits = detailed.logits
        lastGreedy = detailed.greedyTokenIds.first
        lastTopK = detailed.topKResults.first
      }
      offset = end
    }

    if !deferCheckpointMaterialization, cache != nil, cache!.hasDeferredCheckpoints {
      let materialized = try cache!.materializeDeferredCheckpoints()
      for item in materialized {
        captured.append((tokenCount: item.tokenCount, snapshot: item.snapshot))
      }
    }

    return PrefillSuffixOutput(
      lastTokenLogits: lastLogits,
      greedyTokenId: lastGreedy,
      lastTokenTopK: lastTopK,
      capturedCheckpoints: captured
    )
  }

}
