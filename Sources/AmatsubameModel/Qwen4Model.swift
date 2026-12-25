import AmatsubameBackend
import AmatsubameCore
import AmatsubameWeights
import Dispatch
import Foundation

public enum Qwen4AttentionBlock: Sendable {
  case linear(Qwen4GatedDeltaNet)
  case full(Qwen4SparseAttention)
}

public struct Qwen4DecoderLayer: Sendable {
  public let backend: any ComputeBackend
  fileprivate let secondary: (any ComputeBackend)?
  public let layerIndex: Int
  public let ple: Qwen4PLELayer?
  public let attnHyperConnection: HyperConnection
  public let attention: Qwen4AttentionBlock
  public let mlpHyperConnection: HyperConnection
  public let mlp: Qwen4SparseMoE

  public init(
    config: Qwen4Config,
    layerIndex: Int,
    from store: any WeightStore,
    onto backend: any ComputeBackend,
    secondary: (any ComputeBackend)? = nil,
    moeOffloadContext: MoEOffloadContext? = nil
  ) throws {
    self.backend = backend
    self.secondary = secondary
    self.layerIndex = layerIndex
    let prefix = "model.language_model.layers.\(layerIndex)"

    if config.zeroBasedPLELayerIndices.contains(layerIndex) {
      self.ple = try Qwen4PLELayer(
        config: config,
        layerIndex: layerIndex,
        from: store,
        onto: backend
      )
    } else {
      self.ple = nil
    }

    self.attnHyperConnection = try HyperConnection(
      config: config,
      prefix: "\(prefix).attn_hyper_connection",
      useCombine: true,
      from: store,
      onto: backend
    )

    switch config.layerTypes[layerIndex] {
    case .linearAttention:
      self.attention = .linear(
        try Qwen4GatedDeltaNet(
          config: config,
          layerIndex: layerIndex,
          from: store,
          onto: backend
        )
      )
    case .fullAttention:
      self.attention = .full(
        try Qwen4SparseAttention(
          config: config,
          layerIndex: layerIndex,
          from: store,
          onto: backend
        )
      )
    }

    self.mlpHyperConnection = try HyperConnection(
      config: config,
      prefix: "\(prefix).mlp_hyper_connection",
      useCombine: true,
      from: store,
      onto: backend
    )
    self.mlp = try Qwen4SparseMoE(
      config: config,
      layerIndex: layerIndex,
      from: store,
      onto: secondary ?? backend,
      offloadContext: secondary == nil ? moeOffloadContext : nil
    )
  }

  func forwardMoE(_ input: TensorView, primary: any ComputeBackend) throws -> TensorView {
    guard let secondary else { return try mlp.forward(hiddenStates: input, backend: primary) }
    // 別の Vulkan デバイスにバッファを渡せないため、重みは常駐させて活性値だけを往復する。
    let remote = try secondary.uploadFloat32(primary.downloadFloat32(input), shape: input.shape)
    defer { secondary.release(remote.buffer) }
    let result = try mlp.forward(hiddenStates: remote, backend: secondary)
    defer { secondary.release(result.buffer) }
    return try primary.uploadFloat32(secondary.downloadFloat32(result), shape: result.shape)
  }
}

public struct VisionEmbeddingInjection: Sendable, Equatable {
  public let startIndex: Int
  public let tokenCount: Int
  public let embeddings: [Float]

  public init(startIndex: Int, tokenCount: Int, embeddings: [Float]) {
    self.startIndex = startIndex
    self.tokenCount = tokenCount
    self.embeddings = embeddings
  }
}

public struct Qwen4ForwardOutput: Sendable {
  public let logits: [Float]
  public let finalHyperHidden: [Float]?
  public let stepSnapshots: [Qwen4StepStateSnapshot]

  public init(
    logits: [Float],
    finalHyperHidden: [Float]? = nil,
    stepSnapshots: [Qwen4StepStateSnapshot] = []
  ) {
    self.logits = logits
    self.finalHyperHidden = finalHyperHidden
    self.stepSnapshots = stepSnapshots
  }
}

// トークン埋め込みテーブル。
// 非量子化重み（Safetensors 等）はバックエンドへ常駐させ、
// 量子化 GGUF（Q5_K / Q8_0 等）はホスト mmap から O(1) で必要行だけデクォンタイズして VRAM を節約する。
public enum TokenEmbeddingTable: Sendable {
  case deviceTensor(TensorView)
  case hostQuantized(
    store: any WeightStore,
    tensorName: String,
    vocabSize: Int,
    hiddenSize: Int,
    format: QuantFormat,
    rowByteSize: Int
  )

  public func lookup(
    tokenIds: [Int],
    into output: TensorView,
    backend: any ComputeBackend,
    sourceBackend: (any ComputeBackend)? = nil
  ) throws {
    switch self {
    case .deviceTensor(let table):
      if let sourceBackend, (sourceBackend as AnyObject) !== (backend as AnyObject) {
        let temp = try sourceBackend.allocateTensor(shape: output.shape)
        defer { sourceBackend.release(temp.buffer) }
        try sourceBackend.embeddingLookup(table: table, tokenIds: tokenIds, output: temp)
        let host = try sourceBackend.downloadFloat32(temp)
        try host.withUnsafeBytes { raw in
          try backend.upload(raw, to: output.buffer, offset: output.byteOffset)
        }
      } else {
        try backend.embeddingLookup(table: table, tokenIds: tokenIds, output: output)
      }
    case .hostQuantized(
      let store,
      let tensorName,
      let vocabSize,
      let hiddenSize,
      let format,
      let rowByteSize
    ):
      var gathered = [Float](repeating: 0, count: tokenIds.count * hiddenSize)
      try store.withTensorBytes(for: tensorName) { raw in
        for (idx, tokenId) in tokenIds.enumerated() {
          guard tokenId >= 0 && tokenId < vocabSize else {
            throw ModelError.invalidInputShape(
              component: "TokenEmbeddingTable.lookup",
              expected: "0..<\(vocabSize)",
              actual: "tokenId=\(tokenId)"
            )
          }
          let byteStart = tokenId * rowByteSize
          let rowRaw = UnsafeRawBufferPointer(rebasing: raw[byteStart..<(byteStart + rowByteSize)])
          let rowFloats = try GGMLDequantizer.dequantizeRow(
            bytes: rowRaw,
            elementCount: hiddenSize,
            format: format
          )
          let dstBase = idx * hiddenSize
          for d in 0..<hiddenSize {
            gathered[dstBase + d] = rowFloats[d]
          }
        }
      }
      try gathered.withUnsafeBytes { raw in
        try backend.upload(raw, to: output.buffer, offset: output.byteOffset)
      }
    }
  }
}

// Qwen4 テキスト推論デコーダ全体（Embed -> N 層 -> HyperConnectionMixer -> LM Head + 任意 MTP）。
public struct Qwen4Model: Sendable {
  public let config: Qwen4Config
  public let backend: any ComputeBackend
  public let outputBackend: any ComputeBackend
  public let embedTokens: TokenEmbeddingTable
  public let layers: [Qwen4DecoderLayer]
  public let finalMixer: HyperConnection
  public let lmHead: MatrixWeightView
  public let mtp: Qwen4MTPModule?
  public var hasMTP: Bool { mtp != nil }
  private let kickAfterLayer: [Bool]
  private let mmapPrefetchHandle: MmapPrefetchHandle?

  internal func withInferenceScope<T>(_ body: () throws -> T) rethrows -> T {
    mmapPrefetchHandle?.beginInference()
    defer { mmapPrefetchHandle?.endInference() }
    return try body()
  }

  internal static func gpuTopKExtractCount(
    for parameters: SamplingParameters,
    vocabSize: Int
  ) -> Int? {
    guard parameters.temperature > 0 else { return nil }
    if parameters.topK > 0 && parameters.topK <= 128 {
      return min(parameters.topK, vocabSize)
    }
    if parameters.topK == 0 && (parameters.topP < 1.0 || parameters.minP > 0) {
      return min(128, vocabSize)
    }
    return nil
  }

  public init(
    config: Qwen4Config,
    from store: any WeightStore,
    backend: any ComputeBackend,
    secondaryMoEBackends: [Int: any ComputeBackend] = [:],
    layerBackends: [Int: any ComputeBackend] = [:],
    moeOffloadContext: MoEOffloadContext? = nil,
    offloadedMoELayers: Set<Int>? = nil,
    onProgress: (@Sendable (_ completed: Int, _ total: Int, _ detail: String) -> Void)? = nil
  ) throws {
    try config.validate()
    self.config = config
    self.backend = backend

    let embedKey = "model.language_model.embed_tokens.weight"
    guard let embedMeta = store.metadata(for: embedKey) else {
      throw ModelError.missingTensor(embedKey)
    }
    guard embedMeta.shape.dimensions == [config.vocabSize, config.hiddenSize] else {
      throw ModelError.unexpectedTensorShape(
        tensor: embedKey,
        expected: [config.vocabSize, config.hiddenSize],
        actual: embedMeta.shape.dimensions
      )
    }
    if case .none = embedMeta.quantFormat {
      self.embedTokens = .deviceTensor(
        try WeightLoader.loadTensor(
          named: embedKey,
          expectedShape: [config.vocabSize, config.hiddenSize],
          from: store,
          onto: backend
        )
      )
    } else {
      let rowByteSize = try embedMeta.quantFormat.byteCount(forElementCount: config.hiddenSize)
      self.embedTokens = .hostQuantized(
        store: store,
        tensorName: embedKey,
        vocabSize: config.vocabSize,
        hiddenSize: config.hiddenSize,
        format: embedMeta.quantFormat,
        rowByteSize: rowByteSize
      )
    }

    let progressTotal = config.numHiddenLayers + 2
    onProgress?(0, progressTotal, "Embedding & config initialized")

    // 複数 GPU へ連続層分割されている場合は、バックエンド単位で並列スレッドから重みをロードし、
    // 独立した PCIe レーンと mmap 読み出しを同時に飽和させる。
    var distinctBackendOrder: [ObjectIdentifier] = []
    var layerIndicesByBackend: [ObjectIdentifier: [Int]] = [:]
    var backendById: [ObjectIdentifier: any ComputeBackend] = [:]
    for layerIndex in 0..<config.numHiddenLayers {
      let owner = layerBackends[layerIndex] ?? backend
      let oid = ObjectIdentifier(owner as AnyObject)
      if layerIndicesByBackend[oid] == nil {
        distinctBackendOrder.append(oid)
        backendById[oid] = owner
      }
      layerIndicesByBackend[oid, default: []].append(layerIndex)
    }

    let outputBackend =
      (config.numHiddenLayers > 0
        ? (layerBackends[config.numHiddenLayers - 1] ?? backend) : backend)
    let outputBackendId = ObjectIdentifier(outputBackend as AnyObject)
    let primaryBackendId = ObjectIdentifier(backend as AnyObject)

    let loadedLayers: [Qwen4DecoderLayer]
    let loadedFinalMixer: HyperConnection
    let loadedLMHead: MatrixWeightView
    let loadedMTP: Qwen4MTPModule?

    if secondaryMoEBackends.isEmpty && distinctBackendOrder.count >= 2 {
      final class ParallelLoadState: @unchecked Sendable {
        let lock = NSLock()
        var layers: [Qwen4DecoderLayer?]
        var finalMixer: HyperConnection?
        var lmHead: MatrixWeightView?
        var mtp: Qwen4MTPModule?
        var completedLayers: Int = 0
        var firstError: Error?

        init(layerCount: Int) {
          self.layers = Array(repeating: nil, count: layerCount)
        }
      }

      let state = ParallelLoadState(layerCount: config.numHiddenLayers)
      let group = DispatchGroup()
      let queue = DispatchQueue.global(qos: .userInitiated)
      let hasMTPWeights = config.mtp != nil && Qwen4MTPModule.hasWeights(in: store)

      for oid in distinctBackendOrder {
        guard let owner = backendById[oid], let indices = layerIndicesByBackend[oid] else {
          continue
        }
        let isOutputOwner = oid == outputBackendId
        let isPrimaryOwner = oid == primaryBackendId
        let mtpOffloadCtx: MoEOffloadContext? =
          (isPrimaryOwner && (offloadedMoELayers.map { !$0.isEmpty } ?? true))
          ? moeOffloadContext : nil
        group.enter()
        queue.async {
          defer { group.leave() }
          do {
            for layerIndex in indices {
              state.lock.lock()
              let aborted = state.firstError != nil
              state.lock.unlock()
              if aborted { return }

              let layerOffloadCtx: MoEOffloadContext? =
                (isPrimaryOwner && (offloadedMoELayers?.contains(layerIndex) ?? true))
                ? moeOffloadContext : nil
              let layer = try Qwen4DecoderLayer(
                config: config,
                layerIndex: layerIndex,
                from: store,
                onto: owner,
                secondary: nil,
                moeOffloadContext: layerOffloadCtx
              )
              state.lock.lock()
              state.layers[layerIndex] = layer
              state.completedLayers += 1
              let done = state.completedLayers
              state.lock.unlock()
              onProgress?(
                done,
                progressTotal,
                "Layer \(done)/\(config.numHiddenLayers) loaded"
              )
            }
            if isOutputOwner {
              onProgress?(config.numHiddenLayers + 1, progressTotal, "Loading LM Head & MTP...")
              let mixer = try HyperConnection(
                config: config,
                prefix: "model.language_model.hyper_connection_mixer",
                useCombine: false,
                from: store,
                onto: owner
              )
              let head = try WeightLoader.loadMatrix(
                named: "lm_head.weight",
                outFeatures: config.vocabSize,
                inFeatures: config.hiddenSize,
                from: store,
                onto: owner
              )
              let mtpMod: Qwen4MTPModule?
              if let mtpConfig = config.mtp, hasMTPWeights {
                mtpMod = try Qwen4MTPModule(
                  config: config,
                  mtpConfig: mtpConfig,
                  from: store,
                  onto: owner,
                  moeOffloadContext: mtpOffloadCtx
                )
              } else {
                mtpMod = nil
              }
              state.lock.lock()
              state.finalMixer = mixer
              state.lmHead = head
              state.mtp = mtpMod
              state.lock.unlock()
            }
            try owner.kickPendingWork()
          } catch {
            state.lock.lock()
            if state.firstError == nil {
              state.firstError = error
            }
            state.lock.unlock()
          }
        }
      }
      group.wait()
      if let err = state.firstError {
        throw err
      }
      loadedLayers = state.layers.compactMap { $0 }
      guard loadedLayers.count == config.numHiddenLayers,
        let mixer = state.finalMixer,
        let head = state.lmHead
      else {
        throw ModelError.invalidInputShape(
          component: "Qwen4Model.init",
          expected: "\(config.numHiddenLayers) layers + output head",
          actual: "\(loadedLayers.count) layers"
        )
      }
      loadedFinalMixer = mixer
      loadedLMHead = head
      loadedMTP = state.mtp
    } else {
      var seqLayers: [Qwen4DecoderLayer] = []
      seqLayers.reserveCapacity(config.numHiddenLayers)
      for layerIndex in 0..<config.numHiddenLayers {
        let owner = layerBackends[layerIndex] ?? backend
        let layerOffloadCtx: MoEOffloadContext? =
          ((owner as AnyObject) === (backend as AnyObject)
            && (offloadedMoELayers?.contains(layerIndex) ?? true))
          ? moeOffloadContext : nil
        seqLayers.append(
          try Qwen4DecoderLayer(
            config: config,
            layerIndex: layerIndex,
            from: store,
            onto: owner,
            secondary: secondaryMoEBackends[layerIndex],
            moeOffloadContext: layerOffloadCtx
          )
        )
        onProgress?(
          layerIndex + 1,
          progressTotal,
          "Layer \(layerIndex + 1)/\(config.numHiddenLayers) loaded"
        )
      }
      loadedLayers = seqLayers
      onProgress?(config.numHiddenLayers + 1, progressTotal, "Loading LM Head & MTP...")
      loadedFinalMixer = try HyperConnection(
        config: config,
        prefix: "model.language_model.hyper_connection_mixer",
        useCombine: false,
        from: store,
        onto: outputBackend
      )
      loadedLMHead = try WeightLoader.loadMatrix(
        named: "lm_head.weight",
        outFeatures: config.vocabSize,
        inFeatures: config.hiddenSize,
        from: store,
        onto: outputBackend
      )
      if let mtpConfig = config.mtp, Qwen4MTPModule.hasWeights(in: store) {
        let mtpOffloadCtx: MoEOffloadContext? =
          ((outputBackend as AnyObject) === (backend as AnyObject)
            && (offloadedMoELayers.map { !$0.isEmpty } ?? true))
          ? moeOffloadContext : nil
        loadedMTP = try Qwen4MTPModule(
          config: config,
          mtpConfig: mtpConfig,
          from: store,
          onto: outputBackend,
          moeOffloadContext: mtpOffloadCtx
        )
      } else {
        loadedMTP = nil
      }
      try outputBackend.kickPendingWork()
    }
    self.layers = loadedLayers
    // 各連続 GPU ステージの早期 kick 位置を初期化時に前計算し、推論ループ内の毎層走査を省く。
    // 先頭 2 層完了時点で GPU へ非同期投入することで、残り層の CPU コマンド記録を GPU 実行と最大限重複させる。
    var kickFlags = [Bool](repeating: false, count: loadedLayers.count)
    var stageStart = 0
    while stageStart < loadedLayers.count {
      // オフロード層はルーター同期で自然に submit されるため、早期 kick は連続する GPU 常駐層のみ対象とする。
      if loadedLayers[stageStart].mlp.isOffloaded {
        stageStart += 1
        continue
      }
      let stageBackend = loadedLayers[stageStart].backend as AnyObject
      var stageEnd = stageStart + 1
      while stageEnd < loadedLayers.count,
        !loadedLayers[stageEnd].mlp.isOffloaded,
        (loadedLayers[stageEnd].backend as AnyObject) === stageBackend
      {
        stageEnd += 1
      }
      let stageLen = stageEnd - stageStart
      if stageLen >= 6 {
        // 先頭 5 層（~1.4 ms GPU 実行）を先行投入し、残りの CPU コマンド記録（~1.2 ms）が完了するまで
        // GPU が枯渇しないようインターバッチバブルを防ぐ。
        let kickOffset = min(4, stageLen / 3)
        kickFlags[stageStart + kickOffset] = true
      }
      stageStart = stageEnd
    }
    self.kickAfterLayer = kickFlags

    self.outputBackend = outputBackend
    self.finalMixer = loadedFinalMixer
    self.lmHead = loadedLMHead
    self.mtp = loadedMTP

    // 単 GPU / スピル構成でオフロード対象層がある場合のみ、ロード完了直後に
    // バックグラウンドで OS ページキャッシュ先行ウォームアップ（madvise / PrefetchVirtualMemory）を開始する。
    let actualOffloadedLayers = Set(
      loadedLayers.compactMap { $0.mlp.isOffloaded ? $0.layerIndex : nil }
    )
    if moeOffloadContext != nil && !actualOffloadedLayers.isEmpty {
      self.mmapPrefetchHandle = MmapPrefetchWarmup.startOffloadedMoEWarmup(
        store: store,
        offloadedLayers: actualOffloadedLayers,
        mtpLayerCount: loadedMTP != nil ? (config.mtp?.numHiddenLayers ?? 0) : 0
      )
    } else {
      self.mmapPrefetchHandle = nil
    }
  }

  private static let profileEnabled: Bool =
    ProcessInfo.processInfo.environment["AMATSUBAME_PROFILE"] == "1"

  public func makeCache(
    kvPrecision: KVStoragePrecision = .float32,
    kvPageSize: Int = 16
  ) -> Qwen4Cache {
    var kvCaches: [Int: LayerKVCache] = [:]
    var deltaStates: [Int: GatedDeltaNetState] = [:]
    var pleStates: [Int: PLEState] = [:]

    for layer in layers {
      switch layer.attention {
      case .full(let sparseAttn):
        kvCaches[layer.layerIndex] = LayerKVCache(
          numKVHeads: config.numKeyValueHeads,
          headDim: config.headDim,
          pageSize: kvPageSize,
          precision: kvPrecision,
          indexerKVHeads: sparseAttn.indexer?.numKVHeads,
          indexerHeadDim: sparseAttn.indexer?.headDim,
          indexerCompressRatio: sparseAttn.indexer?.compressRatio
        )
      case .linear(let deltaNet):
        deltaStates[layer.layerIndex] = deltaNet.makeInitialState()
      }
      if let ple = layer.ple {
        pleStates[layer.layerIndex] = ple.makeInitialState()
      }
    }

    var stateBoxes: [ObjectIdentifier: DeltaNetDeviceStateBox] = [:]
    var kvBoxes: [ObjectIdentifier: AttentionDeviceKVBox] = [:]
    var pleBoxes: [ObjectIdentifier: PLEDeviceStateBox] = [:]
    var states: [Int: DeltaNetDeviceStateBox] = [:]
    var kv: [Int: AttentionDeviceKVBox] = [:]
    var pleDevice: [Int: PLEDeviceStateBox] = [:]
    for layer in layers where layer.backend.capabilities.vramBytes > 0 {
      let key = ObjectIdentifier(layer.backend as AnyObject)
      switch layer.attention {
      case .linear:
        let box = stateBoxes[key] ?? DeltaNetDeviceStateBox(backend: layer.backend)
        stateBoxes[key] = box
        states[layer.layerIndex] = box
      case .full:
        let kvDType = kvPrecision.deviceStorageDType(headDim: config.headDim)
        let box =
          kvBoxes[key] ?? AttentionDeviceKVBox(backend: layer.backend, storageDType: kvDType)
        kvBoxes[key] = box
        kv[layer.layerIndex] = box
      }
      if layer.ple != nil {
        let box = pleBoxes[key] ?? PLEDeviceStateBox(backend: layer.backend)
        pleBoxes[key] = box
        pleDevice[layer.layerIndex] = box
      }
    }

    return Qwen4Cache(
      kvCaches: kvCaches,
      deltaNetStates: deltaStates,
      pleStates: pleStates,
      states: states,
      kv: kv,
      ple: pleDevice
    )
  }

  // 全トークン位置のロジット [inputIds.count * vocabSize] を返す。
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
  /// - CoopMat 32x64x32 MoE グルーピング上限（totalSlots = 256 * topK(8) = 2048）へ一致させる
  /// - マルチ GPU ステージ間転送（[256, 8192] FP32 = 8 MiB）を Vulkan スロット別ステージング上限（16 MiB）内に収め、
  ///   GPU 0 / GPU 1 間の非同期チャンクパイプライン重複と O(1) ピーク VRAM を両立する
  public static let defaultPrefillChunkSize: Int = 256

  /// 既定の Prefill チャンクサイズ（256 トークン）。
  /// 2× RTX 5060 Ti 実測で 512 チャンク比 L2 キャッシュ（32 MiB）ヒット率と
  /// 2 段パイプライン並列重複率（バブル 11% vs 20%）がともに優れるため 256 を既定とする。
  public var recommendedPrefillChunkSize: Int {
    Self.defaultPrefillChunkSize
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
    skipOutputHead: Bool = false,
    embeddingInjections: [VisionEmbeddingInjection] = []
  ) throws -> ForwardDetailedDeviceOutput {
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
      for gpu in [backend] + layers.map(\.backend) + layers.compactMap(\.secondary) {
        if !deviceSamples.contains(where: { ($0.0 as AnyObject) === (gpu as AnyObject) }) {
          deviceSamples.append((gpu, gpu.readProfileCounters()))
        }
      }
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

    // マルチモーダル視覚トークン（<|image_pad|> 位置）の埋め込みを Vision Encoder 出力で上書きする。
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

    for (idx, layer) in layers.enumerated() {
      let backend = layer.backend
      if (owner as AnyObject) !== (backend as AnyObject) {
        if let n = precomputedNormed {
          owner.release(n.buffer)
          precomputedNormed = nil
        }
        let sXfer = profile ? BackendProfileCounters.seconds : 0.0
        var handedOffAsync = false
        // マルチ GPU 連続層境界では Decode・Prefill 双方で非同期ダウンロード＋遅延ステージングアップロードを使い、
        // 前段 GPU の実行中に次段 GPU のコマンド記録を先行実行しつつ、8 MiB 中間ヒープコピーを排除する。
        // （skipOutputHead && captureFinalHyperHidden のみ末尾提出を行わないため除外する。）
        if !skipOutputHead || !captureFinalHyperHidden,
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
        if profile { tXfer += (BackendProfileCounters.seconds - sXfer) * 1000.0 }
      }
      if let ple = layer.ple {
        if let n = precomputedNormed {
          backend.release(n.buffer)
          precomputedNormed = nil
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

        let nextHidden = try backend.allocateTensor(shape: hiddenStates.shape)
        try backend.elementwiseAdd(lhs: hiddenStates, rhs: pleOut, output: nextHidden)
        backend.release(hiddenStates.buffer)
        hiddenStates = nextHidden
        if profile { tPLE += (BackendProfileCounters.seconds - s) * 1000.0 }
      }

      // Attention サブブロック
      let sHC1 = profile ? BackendProfileCounters.seconds : 0.0
      let attnNormed = precomputedNormed
      precomputedNormed = nil
      let attnMix: HyperConnectionMixResult
      do {
        attnMix = try layer.attnHyperConnection.mix(
          hyperInput: hiddenStates,
          precomputedNormed: attnNormed,
          deferInjectActivation: true,
          backend: backend
        )
        if let n = attnNormed { backend.release(n.buffer) }
      } catch {
        if let n = attnNormed { backend.release(n.buffer) }
        throw error
      }
      if profile { tHC += (BackendProfileCounters.seconds - sHC1) * 1000.0 }
      defer {
        backend.release(attnMix.mixedInput.buffer)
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
        if profile { tGDN += (BackendProfileCounters.seconds - sAttn) * 1000.0 }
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
        if profile { tAttn += (BackendProfileCounters.seconds - sAttn) * 1000.0 }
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
        nextHyperConnection: layer.mlpHyperConnection,
        backend: backend
      )
      backend.release(hiddenStates.buffer)
      hiddenStates = afterAttn

      // MoE サブブロック
      let mlpMix: HyperConnectionMixResult
      do {
        mlpMix = try layer.mlpHyperConnection.mix(
          hyperInput: hiddenStates,
          precomputedNormed: mlpNormed,
          deferInjectActivation: true,
          backend: backend
        )
        backend.release(mlpNormed.buffer)
      } catch {
        backend.release(mlpNormed.buffer)
        throw error
      }
      if profile { tHC += (BackendProfileCounters.seconds - sHC2) * 1000.0 }
      defer {
        backend.release(mlpMix.mixedInput.buffer)
        if let w = mlpMix.injectionWeights { backend.release(w.buffer) }
      }

      let sMoE = profile ? BackendProfileCounters.seconds : 0.0
      let mlpOut = try layer.forwardMoE(mlpMix.mixedInput, primary: backend)
      if profile { tMoE += (BackendProfileCounters.seconds - sMoE) * 1000.0 }
      defer { backend.release(mlpOut.buffer) }

      guard let mlpInject = mlpMix.injectionWeights else {
        throw ModelError.invalidCacheState("Missing mlp injection weights.")
      }
      let sHC3 = profile ? BackendProfileCounters.seconds : 0.0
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
      if let nextHC = nextHCForFuse {
        let (afterMLP, nextNormed) = try layer.mlpHyperConnection.combineAndNorm(
          hyperInput: hiddenStates,
          blockOutput: mlpOut,
          injectionWeights: mlpInject,
          isRawLogits: mlpMix.injectionWeightsAreRawLogits,
          nextHyperConnection: nextHC,
          backend: backend
        )
        backend.release(hiddenStates.buffer)
        hiddenStates = afterMLP
        precomputedNormed = nextNormed
      } else {
        let afterMLP = try layer.mlpHyperConnection.combine(
          hyperInput: hiddenStates,
          blockOutput: mlpOut,
          injectionWeights: mlpInject,
          isRawLogits: mlpMix.injectionWeightsAreRawLogits,
          backend: backend
        )
        backend.release(hiddenStates.buffer)
        hiddenStates = afterMLP
      }
      if profile { tHC += (BackendProfileCounters.seconds - sHC3) * 1000.0 }

      if seqLen <= 4, kickAfterLayer[idx] {
        try backend.kickPendingWork()
      }
    }

    cache?.recordProcessed(tokens: seqLen)

    if skipOutputHead {
      let backend = owner
      if let n = precomputedNormed {
        backend.release(n.buffer)
        precomputedNormed = nil
      }
      let capturedHyperView: TensorView?
      if captureFinalHyperHidden && keepHiddenOnDevice {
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
        let msg =
          "[profile chunk seq=\(seqLen)] total=\(String(format: "%.1f", total))ms "
          + "ple=\(String(format: "%.1f", tPLE)) "
          + "hc=\(String(format: "%.1f", tHC)) "
          + "gdn=\(String(format: "%.1f", tGDN)) "
          + "attn=\(String(format: "%.1f", tAttn)) "
          + "moe=\(String(format: "%.1f", tMoE)) "
          + "xfer=\(String(format: "%.1f", tXfer))\n"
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
      let needsFullFallback =
        req.topK == 0
        && rows.contains(where: { !TokenSampler.coversFilterBounds($0, parameters: req) })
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
      let msg =
        "[profile seq=\(seqLen)] total=\(String(format: "%.1f", total))ms "
        + "ple=\(String(format: "%.1f", tPLE)) "
        + "hc=\(String(format: "%.1f", tHC)) "
        + "gdn=\(String(format: "%.1f", tGDN)) "
        + "attn=\(String(format: "%.1f", tAttn)) "
        + "moe=\(String(format: "%.1f", tMoE)) "
        + "xfer=\(String(format: "%.1f", tXfer)) "
        + "lm=\(String(format: "%.1f", tLM))\n"
      FileHandle.standardError.write(Data(msg.utf8))
      for (index, snapshot) in deviceSamples.enumerated() {
        let (gpu, old) = snapshot
        let now = gpu.readProfileCounters()
        let line =
          "[profile phase=\(phase) gpu=\(index) seq=\(seqLen)] submits=\(now.queueSubmits - old.queueSubmits) waits=\(now.fenceWaits - old.fenceWaits) "
          + String(
            format: "waitMs=%.3f xferMs=%.3f uploadKB=%.3f downloadKB=%.3f\n",
            now.fenceWaitMs - old.fenceWaitMs, now.transferMs - old.transferMs,
            Double(now.hostUploadBytes - old.hostUploadBytes) / 1024,
            Double(now.hostDownloadBytes - old.hostDownloadBytes) / 1024)
        FileHandle.standardError.write(Data(line.utf8))
        let timing = gpu.consumeGPUTimingSummary()
        if !timing.isEmpty {
          let sumMs = timing.reduce(0.0) { $0 + $1.ms }
          let top = timing.prefix(12).map {
            String(format: "%@=%.2fms(%llu)", $0.name, $0.ms, $0.calls)
          }.joined(separator: " ")
          let tLine = String(
            format: "[gpu-timing gpu=%d seq=%d sum=%.2fms] %@\n", index, seqLen, sumMs, top)
          FileHandle.standardError.write(Data(tLine.utf8))
        }
      }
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
  // 指定された絶対トークン位置で GatedDeltaNet SSM / PLE のホストスナップショットを採取する。
  public func forwardPrefillSuffix(
    suffixTokens: [Int],
    cache: inout Qwen4Cache?,
    checkpointAtAbsoluteTokenCounts: [Int] = [],
    greedyArgmaxOnly: Bool = false,
    samplingParameters: SamplingParameters? = nil,
    prefillChunkSize: Int? = nil,
    embeddingInjections: [VisionEmbeddingInjection] = []
  ) throws -> PrefillSuffixOutput {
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
        skipOutputHead: !isLast,
        embeddingInjections: chunkInjections
      )
      if captureAfterChunk, cache != nil {
        let snap = try cache!.captureHostSnapshot()
        captured.append((tokenCount: baseProcessed + end, snapshot: snap))
      }
      if isLast {
        lastLogits = detailed.logits
        lastGreedy = detailed.greedyTokenIds.first
        lastTopK = detailed.topKResults.first
      }
      offset = end
    }

    return PrefillSuffixOutput(
      lastTokenLogits: lastLogits,
      greedyTokenId: lastGreedy,
      lastTokenTopK: lastTopK,
      capturedCheckpoints: captured
    )
  }

  public func forwardLastTokenLogits(
    inputIds: [Int],
    cache: inout Qwen4Cache?,
    prefillChunkSize: Int? = nil
  ) throws -> [Float] {
    let resolvedChunk = prefillChunkSize ?? recommendedPrefillChunkSize
    if cache != nil, resolvedChunk > 0, inputIds.count > resolvedChunk {
      var offset = 0
      while offset < inputIds.count {
        let end = min(offset + resolvedChunk, inputIds.count)
        let isLast = end == inputIds.count
        let detailed = try forwardDetailedInternal(
          inputIds: Array(inputIds[offset..<end]),
          cache: &cache,
          captureFinalHyperHidden: false,
          keepHiddenOnDevice: false,
          captureStepSnapshots: false,
          lastTokenOnly: true,
          greedyArgmaxOnly: false,
          skipOutputHead: !isLast
        )
        if isLast {
          return detailed.logits
        }
        offset = end
      }
    }
    let detailed = try forwardDetailed(
      inputIds: inputIds,
      cache: &cache,
      captureFinalHyperHidden: false,
      captureStepSnapshots: false,
      lastTokenOnly: true
    )
    return detailed.logits
  }

  // Greedy 推論向けに最終トークンの argmax を GPU 上で完結させ、
  // 248,320 語彙（約 970 KB）の全ロジット転送と CPU 走査を 4 バイト転送へ削減する。
  public func forwardLastTokenGreedy(
    inputIds: [Int],
    cache: inout Qwen4Cache?,
    prefillChunkSize: Int? = nil
  ) throws -> Int {
    let resolvedChunk = prefillChunkSize ?? recommendedPrefillChunkSize
    if cache != nil, resolvedChunk > 0, inputIds.count > resolvedChunk {
      var offset = 0
      while offset < inputIds.count {
        let end = min(offset + resolvedChunk, inputIds.count)
        let isLast = end == inputIds.count
        let detailed = try forwardDetailedInternal(
          inputIds: Array(inputIds[offset..<end]),
          cache: &cache,
          captureFinalHyperHidden: false,
          keepHiddenOnDevice: false,
          captureStepSnapshots: false,
          lastTokenOnly: true,
          greedyArgmaxOnly: isLast,
          skipOutputHead: !isLast
        )
        if isLast {
          guard let tokenId = detailed.greedyTokenIds.first else {
            throw ModelError.invalidSamplingParameter(
              "forwardLastTokenGreedy returned no token id.")
          }
          return tokenId
        }
        offset = end
      }
    }
    let detailed = try forwardDetailedInternal(
      inputIds: inputIds,
      cache: &cache,
      captureFinalHyperHidden: false,
      keepHiddenOnDevice: false,
      captureStepSnapshots: false,
      lastTokenOnly: true,
      greedyArgmaxOnly: true
    )
    guard let tokenId = detailed.greedyTokenIds.first else {
      throw ModelError.invalidSamplingParameter("forwardLastTokenGreedy returned no token id.")
    }
    return tokenId
  }

  // 確率的サンプリング（temperature > 0）および反復ペナルティ付きサンプリング向けに
  // GPU ロジット補正 + 2 段階 Top-K / argmax を実行し、全語彙転送と CPU ソートを排除する。
  public func forwardLastTokenSampled(
    inputIds: [Int],
    cache: inout Qwen4Cache?,
    parameters: SamplingParameters,
    generator: inout SeededGenerator,
    penaltyTokenCounts: [Int: Int] = [:],
    prefillChunkSize: Int? = nil
  ) throws -> Int {
    try parameters.validate()
    let isGreedy = parameters.temperature == 0 || parameters.topK == 1
    let penaltyCfg = parameters.logitPenaltyConfig
    if isGreedy && (!penaltyCfg.isActive || penaltyTokenCounts.isEmpty) {
      return try forwardLastTokenGreedy(
        inputIds: inputIds, cache: &cache, prefillChunkSize: prefillChunkSize)
    }
    let resolvedChunk = prefillChunkSize ?? recommendedPrefillChunkSize
    if cache != nil, resolvedChunk > 0, inputIds.count > resolvedChunk {
      var offset = 0
      while offset < inputIds.count {
        let end = min(offset + resolvedChunk, inputIds.count)
        let isLast = end == inputIds.count
        let detailed = try forwardDetailedInternal(
          inputIds: Array(inputIds[offset..<end]),
          cache: &cache,
          captureFinalHyperHidden: false,
          keepHiddenOnDevice: false,
          captureStepSnapshots: false,
          lastTokenOnly: true,
          greedyArgmaxOnly: isLast && isGreedy,
          topKRequest: (isLast && !isGreedy) ? parameters : nil,
          penaltyConfig: isLast ? penaltyCfg : nil,
          penaltyTokenCounts: isLast ? penaltyTokenCounts : [:],
          skipOutputHead: !isLast
        )
        if isLast {
          if isGreedy, let tokenId = detailed.greedyTokenIds.first {
            return tokenId
          }
          if let topK = detailed.topKResults.first {
            return try TokenSampler.sample(
              topKResult: topK, parameters: parameters, generator: &generator)
          }
          return try TokenSampler.sample(
            logits: detailed.logits, parameters: parameters, generator: &generator)
        }
        offset = end
      }
    }
    let detailed = try forwardDetailedInternal(
      inputIds: inputIds,
      cache: &cache,
      captureFinalHyperHidden: false,
      keepHiddenOnDevice: false,
      captureStepSnapshots: false,
      lastTokenOnly: true,
      greedyArgmaxOnly: isGreedy,
      topKRequest: isGreedy ? nil : parameters,
      penaltyConfig: penaltyCfg,
      penaltyTokenCounts: penaltyTokenCounts
    )
    if isGreedy, let tokenId = detailed.greedyTokenIds.first {
      return tokenId
    }
    if let topK = detailed.topKResults.first {
      return try TokenSampler.sample(
        topKResult: topK, parameters: parameters, generator: &generator)
    }
    return try TokenSampler.sample(
      logits: detailed.logits, parameters: parameters, generator: &generator)
  }

  // Prefill -> Decode の自己回帰生成ループ。生成した新規トークン ID 列を返す。
  public func generate(
    promptTokens: [Int],
    maxNewTokens: Int,
    parameters: SamplingParameters = .greedy,
    stopTokenIds: Set<Int> = [],
    kvPrecision: KVStoragePrecision = .float32,
    kvPageSize: Int = 16,
    prefillChunkSize: Int? = nil,
    onToken: ((Int) -> Void)? = nil
  ) throws -> [Int] {
    guard maxNewTokens > 0 else { return [] }
    try parameters.validate()
    mmapPrefetchHandle?.beginInference()
    defer { mmapPrefetchHandle?.endInference() }

    var cache: Qwen4Cache? = makeCache(kvPrecision: kvPrecision, kvPageSize: kvPageSize)
    var generated: [Int] = []
    generated.reserveCapacity(maxNewTokens)

    let isGreedy = parameters.temperature == 0 || parameters.topK == 1
    let hasPenalties = parameters.logitPenaltyConfig.isActive
    if isGreedy && !hasPenalties {
      var nextToken = try forwardLastTokenGreedy(
        inputIds: promptTokens, cache: &cache, prefillChunkSize: prefillChunkSize)
      for step in 0..<maxNewTokens {
        generated.append(nextToken)
        onToken?(nextToken)
        if stopTokenIds.contains(nextToken) || step + 1 == maxNewTokens {
          break
        }
        nextToken = try forwardLastTokenGreedy(inputIds: [nextToken], cache: &cache)
      }
      return generated
    }

    var generator = SeededGenerator(seed: parameters.seed)
    var generatedCounts: [Int: Int] = [:]
    var nextToken = try forwardLastTokenSampled(
      inputIds: promptTokens,
      cache: &cache,
      parameters: parameters,
      generator: &generator,
      penaltyTokenCounts: generatedCounts,
      prefillChunkSize: prefillChunkSize
    )
    for step in 0..<maxNewTokens {
      generated.append(nextToken)
      if hasPenalties {
        generatedCounts[nextToken, default: 0] += 1
      }
      onToken?(nextToken)
      if stopTokenIds.contains(nextToken) || step + 1 == maxNewTokens {
        break
      }
      nextToken = try forwardLastTokenSampled(
        inputIds: [nextToken],
        cache: &cache,
        parameters: parameters,
        generator: &generator,
        penaltyTokenCounts: generatedCounts
      )
    }

    return generated
  }

  // MTP（または任意の SpeculativeDrafter）による投機的デコード。
  // バッチ検証 + ハイブリッド状態（KV + GatedDeltaNet SSM + PLE）の正確な巻き戻しにより、
  // Greedy 時は通常 generate() と完全に同一のトークン列とキャッシュ状態を保証する。
  public func generateSpeculative(
    promptTokens: [Int],
    maxNewTokens: Int,
    parameters: SamplingParameters = .greedy,
    speculativeConfig: SpeculativeConfig = SpeculativeConfig(),
    drafter customDrafter: (any SpeculativeDrafter)? = nil,
    stopTokenIds: Set<Int> = [],
    kvPrecision: KVStoragePrecision = .float32,
    kvPageSize: Int = 16,
    prefillChunkSize: Int? = nil,
    finalCache: inout Qwen4Cache?,
    onToken: ((Int) -> Void)? = nil
  ) throws -> (tokens: [Int], metrics: SpeculativeMetrics) {
    guard maxNewTokens > 0 else {
      return (
        [],
        SpeculativeMetrics(
          totalGeneratedTokens: 0,
          verifySteps: 0,
          draftedTokens: 0,
          acceptedTokens: 0,
          drafterName: customDrafter?.name ?? (mtp != nil ? "Qwen4MTP" : "NGramPromptFallback")
        )
      )
    }
    try parameters.validate()
    try speculativeConfig.validate()
    mmapPrefetchHandle?.beginInference()
    defer { mmapPrefetchHandle?.endInference() }

    var drafter: any SpeculativeDrafter
    if let customDrafter {
      drafter = customDrafter
    } else if let mtp {
      drafter = Qwen4MTPDrafter(mtp: mtp, backend: outputBackend)
    } else {
      drafter = NGramPromptDrafter()
    }
    drafter.reset()

    var cache: Qwen4Cache? = makeCache(kvPrecision: kvPrecision, kvPageSize: kvPageSize)
    var generator = SeededGenerator(seed: parameters.seed)
    var draftGenerator = SeededGenerator(seed: parameters.seed ^ 0xA5A5_5A5A_1234_5678)
    var generated: [Int] = []
    generated.reserveCapacity(maxNewTokens)
    var historyTokens = promptTokens

    let hcWidth = config.hyperConnectionWidth
    let vocabSize = config.vocabSize
    let isGreedy = parameters.temperature == 0 || parameters.topK == 1

    // 公式 Qwen4MTP かつカスタムドラフター未指定時は、hiddenStates を outputBackend（GPU 1）に
    // 常駐させたまま MTP ウォームアップ・ドラフト・検証（Greedy 時は GPU argmax で 4B/行転送）を完結させる。
    if customDrafter == nil, let mtp {
      var mtpDrafter = Qwen4MTPDrafter(
        mtp: mtp,
        backend: outputBackend,
        kvPrecision: kvPrecision
      )
      mtpDrafter.reset()

      var currentHyperHolder: TensorView? = nil
      defer {
        if let holder = currentHyperHolder {
          outputBackend.release(holder.buffer)
        }
      }
      var currentHyperSliceOpt: TensorView? = nil
      var prefillOut: ForwardDetailedDeviceOutput? = nil

      let resolvedChunk = prefillChunkSize ?? recommendedPrefillChunkSize
      let chunkLimit = resolvedChunk > 0 ? resolvedChunk : promptTokens.count
      var offset = 0
      while offset < promptTokens.count {
        let end = min(offset + chunkLimit, promptTokens.count)
        let isLast = end == promptTokens.count
        let chunkLen = end - offset
        let chunkOut = try forwardDetailedInternal(
          inputIds: Array(promptTokens[offset..<end]),
          cache: &cache,
          captureFinalHyperHidden: true,
          keepHiddenOnDevice: true,
          captureStepSnapshots: false,
          lastTokenOnly: true,
          greedyArgmaxOnly: isLast && isGreedy,
          topKRequest: (isLast && !isGreedy) ? parameters : nil,
          skipOutputHead: !isLast
        )
        guard let chunkHiddenView = chunkOut.finalHyperHiddenView else {
          throw ModelError.invalidCacheState("Missing finalHyperHiddenView from prefill.")
        }
        if !isLast {
          do {
            defer { outputBackend.release(chunkHiddenView.buffer) }
            try mtpDrafter.warmUpChunkDevice(
              chunkHiddenView: chunkHiddenView,
              nextTokenIds: Array(promptTokens[(offset + 1)...end]),
              model: self
            )
          }
          try outputBackend.kickPendingWork()
        } else {
          do {
            defer { outputBackend.release(chunkHiddenView.buffer) }
            if chunkLen >= 2 {
              let prefixView = try TensorView(
                buffer: chunkHiddenView.buffer,
                shape: try TensorShape([chunkLen - 1, hcWidth]),
                dtype: .float32,
                byteOffset: chunkHiddenView.byteOffset
              )
              try mtpDrafter.warmUpChunkDevice(
                chunkHiddenView: prefixView,
                nextTokenIds: Array(promptTokens[(offset + 1)..<end]),
                model: self
              )
            }
            // Prefill 全体の大きな hiddenStates を即座に解放できるよう、末尾 1 行（32 KB）だけ退避する。
            let lastRowShape = try TensorShape([1, hcWidth])
            let lastRowSrc = try TensorView(
              buffer: chunkHiddenView.buffer,
              shape: lastRowShape,
              dtype: .float32,
              byteOffset: chunkHiddenView.byteOffset + (chunkLen - 1) * hcWidth * 4
            )
            let savedLast = try outputBackend.allocateTensor(shape: lastRowShape)
            try outputBackend.copyTensorSlice(
              srcK: lastRowSrc,
              srcV: nil,
              dstK: savedLast.buffer,
              dstV: nil,
              dstElementOffset: 0
            )
            currentHyperHolder = savedLast
            currentHyperSliceOpt = savedLast
          }
          prefillOut = chunkOut
        }
        offset = end
      }
      guard let prefillOut, var currentHyperSlice = currentHyperSliceOpt else {
        throw ModelError.invalidInputShape(
          component: "Qwen4Model.generateSpeculative",
          expected: "non-empty promptTokens",
          actual: "[]"
        )
      }

      var currentToken: Int
      if isGreedy {
        currentToken = prefillOut.greedyTokenIds[0]
      } else if let topK = prefillOut.topKResults.first {
        currentToken = try TokenSampler.sample(
          topKResult: topK,
          parameters: parameters,
          generator: &generator
        )
      } else {
        currentToken = try TokenSampler.sample(
          logits: prefillOut.logits,
          parameters: parameters,
          generator: &generator
        )
      }
      generated.append(currentToken)
      historyTokens.append(currentToken)
      onToken?(currentToken)

      var verifySteps = 1
      var totalDrafted = 0
      var totalAccepted = 0

      if stopTokenIds.contains(currentToken) || generated.count >= maxNewTokens {
        finalCache = cache
        return (
          generated,
          SpeculativeMetrics(
            totalGeneratedTokens: generated.count,
            verifySteps: verifySteps,
            draftedTokens: totalDrafted,
            acceptedTokens: totalAccepted,
            drafterName: mtpDrafter.name
          )
        )
      }

      while generated.count < maxNewTokens {
        let remaining = maxNewTokens - generated.count
        let draftCount = min(speculativeConfig.draftTokens, max(0, remaining - 1))

        let draftSteps: [DraftStep]
        if draftCount > 0 {
          draftSteps = try mtpDrafter.proposeDevice(
            currentToken: currentToken,
            currentHyperHiddenView: currentHyperSlice,
            count: draftCount,
            parameters: parameters,
            generator: &draftGenerator,
            model: self
          )
        } else {
          draftSteps = []
        }

        let k = draftSteps.count
        var verifyBatch: [Int] = []
        verifyBatch.reserveCapacity(k + 1)
        verifyBatch.append(currentToken)
        for step in draftSteps {
          verifyBatch.append(step.tokenId)
        }

        let baseProcessed = cache?.processedTokens ?? 0
        let verifyOut = try forwardDetailedInternal(
          inputIds: verifyBatch,
          cache: &cache,
          captureFinalHyperHidden: true,
          keepHiddenOnDevice: true,
          captureStepSnapshots: k > 0,
          lastTokenOnly: false,
          greedyArgmaxOnly: isGreedy,
          topKRequest: isGreedy ? nil : parameters
        )
        guard let batchHyperView = verifyOut.finalHyperHiddenView else {
          throw ModelError.invalidCacheState("Missing finalHyperHiddenView from verification.")
        }
        if let oldHolder = currentHyperHolder {
          outputBackend.release(oldHolder.buffer)
        }
        currentHyperHolder = batchHyperView

        let verdict: SpeculativeVerificationResult
        if isGreedy {
          verdict = SpeculativeVerifier.verifyGreedyTokenIds(
            draftSteps: draftSteps,
            targetTokenIds: verifyOut.greedyTokenIds
          )
        } else if verifyOut.topKResults.count == k + 1,
          draftSteps.allSatisfy({ $0.sparseDraftProbabilities != nil })
        {
          verdict = try SpeculativeVerifier.verifySparse(
            draftSteps: draftSteps,
            targetTopK: verifyOut.topKResults,
            parameters: parameters,
            generator: &generator
          )
        } else {
          verdict = try SpeculativeVerifier.verify(
            draftSteps: draftSteps,
            targetLogits: verifyOut.logits,
            vocabSize: vocabSize,
            parameters: parameters,
            generator: &generator
          )
        }

        verifySteps += 1
        totalDrafted += k
        totalAccepted += verdict.acceptedDraftCount

        let acceptedOffset = verdict.acceptedDraftCount
        if k > 0 && acceptedOffset < k {
          try cache?.rollback(
            to: baseProcessed + acceptedOffset + 1,
            snapshot: verifyOut.stepSnapshots[acceptedOffset],
            snapshotIndex: acceptedOffset
          )
        }

        let rowShape = try TensorShape([1, hcWidth])
        let bonusHiddenView: TensorView? =
          (acceptedOffset == k && k > 0)
          ? try TensorView(
            buffer: batchHyperView.buffer,
            shape: rowShape,
            dtype: .float32,
            byteOffset: batchHyperView.byteOffset + (k - 1) * hcWidth * 4
          )
          : nil
        let bonusToken: Int? = (acceptedOffset == k && k > 0) ? draftSteps[k - 1].tokenId : nil
        try mtpDrafter.commitAcceptedDevice(
          acceptedCount: acceptedOffset,
          draftedCount: k,
          finalAcceptedHiddenView: bonusHiddenView,
          finalAcceptedToken: bonusToken,
          model: self
        )

        var hitStop = false
        for tok in verdict.emittedTokens {
          generated.append(tok)
          historyTokens.append(tok)
          onToken?(tok)
          if stopTokenIds.contains(tok) || generated.count >= maxNewTokens {
            hitStop = true
            break
          }
        }
        if hitStop {
          break
        }

        currentToken = verdict.emittedTokens[verdict.emittedTokens.count - 1]
        currentHyperSlice = try TensorView(
          buffer: batchHyperView.buffer,
          shape: rowShape,
          dtype: .float32,
          byteOffset: batchHyperView.byteOffset + acceptedOffset * hcWidth * 4
        )
      }

      finalCache = cache
      return (
        generated,
        SpeculativeMetrics(
          totalGeneratedTokens: generated.count,
          verifySteps: verifySteps,
          draftedTokens: totalDrafted,
          acceptedTokens: totalAccepted,
          drafterName: mtpDrafter.name
        )
      )
    }

    // 1. Prefill フェーズ（最終 4 ストリーム隠れ状態も取得して MTP をウォームアップし、ロジットは末尾 1 行のみ計算する）
    let prefillOut = try forwardDetailed(
      inputIds: promptTokens,
      cache: &cache,
      captureFinalHyperHidden: true,
      captureStepSnapshots: false,
      lastTokenOnly: true
    )
    guard let promptHidden = prefillOut.finalHyperHidden else {
      throw ModelError.invalidCacheState("Missing finalHyperHidden from prefill.")
    }
    try drafter.warmUp(
      promptTokens: promptTokens,
      promptHyperHidden: promptHidden,
      model: self
    )

    let firstLogits = prefillOut.logits
    var currentToken = try TokenSampler.sample(
      logits: firstLogits,
      parameters: parameters,
      generator: &generator
    )
    generated.append(currentToken)
    historyTokens.append(currentToken)
    onToken?(currentToken)

    var verifySteps = 1
    var totalDrafted = 0
    var totalAccepted = 0

    if stopTokenIds.contains(currentToken) || generated.count >= maxNewTokens {
      finalCache = cache
      return (
        generated,
        SpeculativeMetrics(
          totalGeneratedTokens: generated.count,
          verifySteps: verifySteps,
          draftedTokens: totalDrafted,
          acceptedTokens: totalAccepted,
          drafterName: drafter.name
        )
      )
    }

    let lastHiddenStart = (promptTokens.count - 1) * hcWidth
    var currentHyperHidden = Array(promptHidden[lastHiddenStart..<(lastHiddenStart + hcWidth)])

    // 2. 投機的デコードループ（Draft K トークン -> Target 一括検証 K+1 トークン -> 状態巻き戻し）
    while generated.count < maxNewTokens {
      let remaining = maxNewTokens - generated.count
      let draftCount = min(speculativeConfig.draftTokens, max(0, remaining - 1))

      let draftSteps: [DraftStep]
      if draftCount > 0 {
        draftSteps = try drafter.propose(
          currentToken: currentToken,
          currentHyperHidden: currentHyperHidden,
          historyTokens: historyTokens,
          count: draftCount,
          parameters: parameters,
          generator: &draftGenerator,
          model: self
        )
      } else {
        draftSteps = []
      }

      let k = draftSteps.count
      var verifyBatch: [Int] = []
      verifyBatch.reserveCapacity(k + 1)
      verifyBatch.append(currentToken)
      for step in draftSteps {
        verifyBatch.append(step.tokenId)
      }

      let baseProcessed = cache?.processedTokens ?? 0
      let verifyOut = try forwardDetailed(
        inputIds: verifyBatch,
        cache: &cache,
        captureFinalHyperHidden: true,
        captureStepSnapshots: k > 0
      )
      guard let batchHyper = verifyOut.finalHyperHidden else {
        throw ModelError.invalidCacheState("Missing finalHyperHidden from verification batch.")
      }

      let verdict = try SpeculativeVerifier.verify(
        draftSteps: draftSteps,
        targetLogits: verifyOut.logits,
        vocabSize: vocabSize,
        parameters: parameters,
        generator: &generator
      )

      verifySteps += 1
      totalDrafted += k
      totalAccepted += verdict.acceptedDraftCount

      // 棄却が発生した場合は、受理済み末尾（baseProcessed + accepted + 1）へハイブリッド状態を正確に巻き戻す
      let acceptedOffset = verdict.acceptedDraftCount
      if k > 0 && acceptedOffset < k {
        try cache?.rollback(
          to: baseProcessed + acceptedOffset + 1,
          snapshot: verifyOut.stepSnapshots[acceptedOffset],
          snapshotIndex: acceptedOffset
        )
      }

      // 全ドラフト受理時は最後のドラフト位置の隠れ状態・トークンを渡して MTP キャッシュ位置を整合させる
      let bonusHidden: [Float]? =
        (acceptedOffset == k && k > 0)
        ? Array(batchHyper[((k - 1) * hcWidth)..<(k * hcWidth)])
        : nil
      let bonusToken: Int? = (acceptedOffset == k && k > 0) ? draftSteps[k - 1].tokenId : nil
      try drafter.commitAccepted(
        acceptedCount: acceptedOffset,
        draftedCount: k,
        finalAcceptedHidden: bonusHidden,
        finalAcceptedToken: bonusToken,
        model: self
      )

      var hitStop = false
      for tok in verdict.emittedTokens {
        generated.append(tok)
        historyTokens.append(tok)
        onToken?(tok)
        if stopTokenIds.contains(tok) || generated.count >= maxNewTokens {
          hitStop = true
          break
        }
      }
      if hitStop {
        break
      }

      currentToken = verdict.emittedTokens[verdict.emittedTokens.count - 1]
      let nextHiddenStart = acceptedOffset * hcWidth
      currentHyperHidden = Array(batchHyper[nextHiddenStart..<(nextHiddenStart + hcWidth)])
    }

    finalCache = cache
    return (
      generated,
      SpeculativeMetrics(
        totalGeneratedTokens: generated.count,
        verifySteps: verifySteps,
        draftedTokens: totalDrafted,
        acceptedTokens: totalAccepted,
        drafterName: drafter.name
      )
    )
  }

  public func generateSpeculative(
    promptTokens: [Int],
    maxNewTokens: Int,
    parameters: SamplingParameters = .greedy,
    speculativeConfig: SpeculativeConfig = SpeculativeConfig(),
    drafter customDrafter: (any SpeculativeDrafter)? = nil,
    stopTokenIds: Set<Int> = [],
    kvPrecision: KVStoragePrecision = .float32,
    kvPageSize: Int = 16,
    onToken: ((Int) -> Void)? = nil
  ) throws -> (tokens: [Int], metrics: SpeculativeMetrics) {
    var unusedCache: Qwen4Cache? = nil
    return try generateSpeculative(
      promptTokens: promptTokens,
      maxNewTokens: maxNewTokens,
      parameters: parameters,
      speculativeConfig: speculativeConfig,
      drafter: customDrafter,
      stopTokenIds: stopTokenIds,
      kvPrecision: kvPrecision,
      kvPageSize: kvPageSize,
      finalCache: &unusedCache,
      onToken: onToken
    )
  }
}
