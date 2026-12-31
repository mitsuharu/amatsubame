import AmatsubameBackend

import AmatsubameCore

// トークン埋め込みテーブル。
// - 非量子化重み（Safetensors 等）はバックエンドへ常駐させる。
// - 量子化 GGUF（Q5_K / Q8_0 等）は、全層 GPU 常駐構成（2× 16 GB 等で空き VRAM が十分ある場合）では
//   量子化のまま GPU へ常駐させてホストデクォンタイズと PCIe 転送をゼロにし、
//   単 GPU ハイブリッドオフロード構成ではスラブ VRAM を削らないようホスト mmap からヒープ確保ゼロで並列展開する。

// Qwen4 テキスト推論デコーダ全体（Embed -> N 層 -> HyperConnectionMixer -> LM Head + 任意 MTP）。
import AmatsubameWeights

import Dispatch

import Foundation

public enum Qwen4AttentionBlock: Sendable {
  case linear(Qwen4GatedDeltaNet)
  case full(Qwen4SparseAttention)
}
public struct Qwen4DecoderLayer: Sendable {
  public let backend: any ComputeBackend
  internal let secondary: (any ComputeBackend)?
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

  func forwardMoE(
    _ input: TensorView,
    preQuantizedQ81: DeviceBuffer? = nil,
    primary: any ComputeBackend
  ) throws -> TensorView {
    guard let secondary else {
      return try mlp.forward(
        hiddenStates: input, preQuantizedQ81: preQuantizedQ81, backend: primary)
    }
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
public enum TokenEmbeddingTable: Sendable {
  case deviceTensor(TensorView)
  case deviceQuantized(
    primaryBackendId: ObjectIdentifier,
    primary: MatrixWeightView,
    secondaryBackendId: ObjectIdentifier?,
    secondary: MatrixWeightView?
  )
  case hostQuantized(
    store: any WeightStore,
    tensorName: String,
    vocabSize: Int,
    hiddenSize: Int,
    format: QuantFormat,
    rowByteSize: Int
  )

  internal static func supportsDeviceQuantizedLookup(_ format: QuantFormat) -> Bool {
    switch format {
    case .ggmlQ80, .ggmlQ2K, .ggmlQ3K, .ggmlQ4K, .ggmlQ5K, .ggmlQ6K, .ggmlIQ4NL, .ggmlIQ4XS:
      return true
    case .ggmlIQ2XXS, .ggmlIQ2XS, .ggmlIQ2S, .ggmlIQ3XXS, .ggmlIQ3S,
      .ggmlQ8K, .ggmlIQ1S, .ggmlIQ1M, .ggmlTQ10, .ggmlTQ20, .ggmlMXFP4, .ggmlNVFP4,
      .none, .affineQ4, .fp8Block128:
      return false
    }
  }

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
    case .deviceQuantized(let primaryId, let primary, let secondaryId, let secondary):
      let targetId = ObjectIdentifier(backend as AnyObject)
      if targetId == primaryId {
        try backend.quantizedEmbeddingLookup(table: primary, tokenIds: tokenIds, output: output)
      } else if let secondaryId, let secondary, targetId == secondaryId {
        try backend.quantizedEmbeddingLookup(table: secondary, tokenIds: tokenIds, output: output)
      } else if let sourceBackend,
        ObjectIdentifier(sourceBackend as AnyObject) == primaryId
      {
        let temp = try sourceBackend.allocateTensor(shape: output.shape)
        defer { sourceBackend.release(temp.buffer) }
        try sourceBackend.quantizedEmbeddingLookup(table: primary, tokenIds: tokenIds, output: temp)
        let host = try sourceBackend.downloadFloat32(temp)
        try host.withUnsafeBytes { raw in
          try backend.upload(raw, to: output.buffer, offset: output.byteOffset)
        }
      } else {
        try backend.quantizedEmbeddingLookup(table: primary, tokenIds: tokenIds, output: output)
      }
    case .hostQuantized(
      let store,
      let tensorName,
      let vocabSize,
      let hiddenSize,
      let format,
      let rowByteSize
    ):
      for tokenId in tokenIds {
        guard tokenId >= 0 && tokenId < vocabSize else {
          throw ModelError.invalidInputShape(
            component: "TokenEmbeddingTable.lookup",
            expected: "0..<\(vocabSize)",
            actual: "tokenId=\(tokenId)"
          )
        }
      }
      let count = tokenIds.count
      if count == 0 { return }
      var gathered = [Float](repeating: 0, count: count * hiddenSize)
      try gathered.withUnsafeMutableBufferPointer { dstBuf in
        guard let dstBase = dstBuf.baseAddress else { return }
        try store.withTensorBytes(for: tensorName) { raw in
          guard let rawBase = raw.baseAddress else { return }
          let dstAddr = Int(bitPattern: dstBase)
          let srcAddr = Int(bitPattern: rawBase)
          if count >= 16 {
            CPUWorkerPool.shared.parallelForRange(count: count, minChunkPerThread: 8) {
              start, end in
              let outPtr = UnsafeMutablePointer<Float>(bitPattern: dstAddr)!
              let inPtr = UnsafeRawPointer(bitPattern: srcAddr)!
              for idx in start..<end {
                let slice = UnsafeRawBufferPointer(
                  start: inPtr + tokenIds[idx] * rowByteSize,
                  count: rowByteSize
                )
                try? GGMLDequantizer.dequantizeRow(
                  bytes: slice,
                  elementCount: hiddenSize,
                  format: format,
                  into: outPtr + idx * hiddenSize
                )
              }
            }
          } else {
            for idx in 0..<count {
              let slice = UnsafeRawBufferPointer(
                start: rawBase + tokenIds[idx] * rowByteSize,
                count: rowByteSize
              )
              try GGMLDequantizer.dequantizeRow(
                bytes: slice,
                elementCount: hiddenSize,
                format: format,
                into: dstBase + idx * hiddenSize
              )
            }
          }
        }
      }
      try gathered.withUnsafeBytes { raw in
        try backend.upload(raw, to: output.buffer, offset: output.byteOffset)
      }
    }
  }
}
public struct Qwen4Model: Sendable {
  public let config: Qwen4Config
  public let backend: any ComputeBackend
  public let outputBackend: any ComputeBackend
  public let embedTokens: TokenEmbeddingTable
  public let layers: [Qwen4DecoderLayer]
  public let finalMixer: HyperConnection
  public let lmHead: MatrixWeightView
  public let mtpDraftLMHead: MatrixWeightView?
  public let mtp: Qwen4MTPModule?
  public var hasMTP: Bool { mtp != nil }
  internal let kickAfterLayer: [Bool]
  internal let mmapPrefetchHandle: MmapPrefetchHandle?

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

    let outputBackend =
      (config.numHiddenLayers > 0
        ? (layerBackends[config.numHiddenLayers - 1] ?? backend) : backend)
    let outputBackendId = ObjectIdentifier(outputBackend as AnyObject)
    let primaryBackendId = ObjectIdentifier(backend as AnyObject)
    let hasMTPWeights = config.mtp != nil && Qwen4MTPModule.hasWeights(in: store)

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
    // 複数 GPU へ連続層分割されている場合は、バックエンド単位で並列スレッドから重み（embed_tokens 含む）を
    // 同時ロードし、独立した PCIe レーンと mmap 読み出しを同時に飽和させる。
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

    let useParallelMultiGPULoad = secondaryMoEBackends.isEmpty && distinctBackendOrder.count >= 2
    let useDeviceQuantizedEmbed =
      !(embedMeta.quantFormat == .none(.float32) || embedMeta.quantFormat == .none(.float16)
      || embedMeta.quantFormat == .none(.bfloat16))
      && moeOffloadContext == nil
      && TokenEmbeddingTable.supportsDeviceQuantizedLookup(embedMeta.quantFormat)
      && backend.capabilities.vramBytes >= 8 * 1024 * 1024 * 1024
      && embedMeta.byteLength <= 1024 * 1024 * 1024
    let shouldLoadSecondaryQuantizedEmbed =
      useDeviceQuantizedEmbed
      && hasMTPWeights
      && outputBackendId != primaryBackendId
      && outputBackend.capabilities.vramBytes >= 8 * 1024 * 1024 * 1024

    let preloadedEmbedTokens: TokenEmbeddingTable?
    if useParallelMultiGPULoad && useDeviceQuantizedEmbed {
      // 2× GPU 並列ロード時は 540 MB × 2 の量子化 embed_tokens も各 GPU ワーカースレッド内で並列転送する。
      preloadedEmbedTokens = nil
    } else if case .none = embedMeta.quantFormat {
      preloadedEmbedTokens = .deviceTensor(
        try WeightLoader.loadTensor(
          named: embedKey,
          expectedShape: [config.vocabSize, config.hiddenSize],
          from: store,
          onto: backend
        )
      )
    } else if useDeviceQuantizedEmbed,
      let primaryEmbed = try? WeightLoader.loadMatrix(
        named: embedKey,
        outFeatures: config.vocabSize,
        inFeatures: config.hiddenSize,
        from: store,
        onto: backend
      )
    {
      // 全層 GPU 常駐（2× 16 GB 等）では量子化 embed_tokens を GPU 0（＋MTP 利用時は出力 GPU）へ常駐させ、
      // Prefill・MTP 検証毎のホスト側デクォンタイズとステージング転送を完全に排除する。
      let secondaryEmbed: MatrixWeightView?
      let secondaryId: ObjectIdentifier?
      if shouldLoadSecondaryQuantizedEmbed,
        let dup = try? WeightLoader.loadMatrix(
          named: embedKey,
          outFeatures: config.vocabSize,
          inFeatures: config.hiddenSize,
          from: store,
          onto: outputBackend
        )
      {
        secondaryEmbed = dup
        secondaryId = outputBackendId
      } else {
        secondaryEmbed = nil
        secondaryId = nil
      }
      preloadedEmbedTokens = .deviceQuantized(
        primaryBackendId: primaryBackendId,
        primary: primaryEmbed,
        secondaryBackendId: secondaryId,
        secondary: secondaryEmbed
      )
    } else {
      let rowByteSize = try embedMeta.quantFormat.byteCount(forElementCount: config.hiddenSize)
      preloadedEmbedTokens = .hostQuantized(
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

    let loadedLayers: [Qwen4DecoderLayer]
    let loadedFinalMixer: HyperConnection
    let loadedLMHead: MatrixWeightView
    let loadedMTP: Qwen4MTPModule?
    var resolvedEmbedTokens: TokenEmbeddingTable? = preloadedEmbedTokens

    if useParallelMultiGPULoad {
      final class ParallelLoadState: @unchecked Sendable {
        let lock = NSLock()
        var layers: [Qwen4DecoderLayer?]
        var primaryEmbed: MatrixWeightView?
        var secondaryEmbed: MatrixWeightView?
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

      for oid in distinctBackendOrder {
        guard let owner = backendById[oid], let indices = layerIndicesByBackend[oid] else {
          continue
        }
        let isOutputOwner = oid == outputBackendId
        let isPrimaryOwner = oid == primaryBackendId
        let loadPrimaryEmbedInWorker = (preloadedEmbedTokens == nil && isPrimaryOwner)
        let loadSecondaryEmbedInWorker =
          (preloadedEmbedTokens == nil && isOutputOwner && shouldLoadSecondaryQuantizedEmbed)
        let mtpOffloadCtx: MoEOffloadContext? =
          (isPrimaryOwner && (offloadedMoELayers.map { !$0.isEmpty } ?? true))
          ? moeOffloadContext : nil
        group.enter()
        queue.async {
          defer { group.leave() }
          do {
            if loadPrimaryEmbedInWorker {
              let emb = try? WeightLoader.loadMatrix(
                named: embedKey,
                outFeatures: config.vocabSize,
                inFeatures: config.hiddenSize,
                from: store,
                onto: owner
              )
              state.lock.lock()
              state.primaryEmbed = emb
              state.lock.unlock()
            }
            if loadSecondaryEmbedInWorker {
              let emb = try? WeightLoader.loadMatrix(
                named: embedKey,
                outFeatures: config.vocabSize,
                inFeatures: config.hiddenSize,
                from: store,
                onto: owner
              )
              state.lock.lock()
              state.secondaryEmbed = emb
              state.lock.unlock()
            }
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
      if resolvedEmbedTokens == nil {
        if let primaryEmbed = state.primaryEmbed {
          resolvedEmbedTokens = .deviceQuantized(
            primaryBackendId: primaryBackendId,
            primary: primaryEmbed,
            secondaryBackendId: state.secondaryEmbed != nil ? outputBackendId : nil,
            secondary: state.secondaryEmbed
          )
        } else {
          if let sec = state.secondaryEmbed {
            outputBackend.release(sec.buffer)
          }
          let rowByteSize = try embedMeta.quantFormat.byteCount(forElementCount: config.hiddenSize)
          resolvedEmbedTokens = .hostQuantized(
            store: store,
            tensorName: embedKey,
            vocabSize: config.vocabSize,
            hiddenSize: config.hiddenSize,
            format: embedMeta.quantFormat,
            rowByteSize: rowByteSize
          )
        }
      }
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
    guard let finalEmbedTokens = resolvedEmbedTokens else {
      throw ModelError.missingTensor(embedKey)
    }
    self.embedTokens = finalEmbedTokens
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
    // MTP ドラフト推測時の lm_head 帯域（Q8_0 540 MB × draft 回）を約半減するため、
    // VRAM に十分な余裕（>= 1 GiB）がある場合のみデバイス上で軽量 Q4_K コピー（約 273 MiB）を生成する。
    // 本体の検証（verify）は引き続き厳密な lmHead を使うため、出力の数値・トークン一致性は不変。
    if loadedMTP != nil && moeOffloadContext == nil
      && ProcessInfo.processInfo.environment["AMATSUBAME_MTP_DRAFT_LMHEAD"] != "0"
    {
      self.mtpDraftLMHead = try? outputBackend.makeDraftQ4KWeight(
        from: loadedLMHead,
        minFreeVRAMMarginBytes: 1_024 * 1_024 * 1_024
      )
    } else {
      self.mtpDraftLMHead = nil
    }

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

  internal static let profileEnabled: Bool =
    ProcessInfo.processInfo.environment["AMATSUBAME_PROFILE"] == "1"

  public func makeCache(
    kvPrecision: KVStoragePrecision = .float32,
    kvPageSize: Int = 16
  ) -> Qwen4Cache {
    var kvCaches: [Int: LayerKVCache] = [:]
    var deltaStates: [Int: GatedDeltaNetState] = [:]
    var pleStates: [Int: PLEState] = [:]

    for layer in layers {
      let attention = layer.attention
      switch attention {
      case .full(let sparseAttn):
        let idxKVHeads: Int?
        let idxHeadDim: Int?
        let idxCompress: Int?
        if let indexer = sparseAttn.indexer {
          idxKVHeads = indexer.numKVHeads
          idxHeadDim = indexer.headDim
          idxCompress = indexer.compressRatio
        } else {
          idxKVHeads = nil
          idxHeadDim = nil
          idxCompress = nil
        }
        kvCaches[layer.layerIndex] = LayerKVCache(
          numKVHeads: config.numKeyValueHeads,
          headDim: config.headDim,
          pageSize: kvPageSize,
          precision: kvPrecision,
          indexerKVHeads: idxKVHeads,
          indexerHeadDim: idxHeadDim,
          indexerCompressRatio: idxCompress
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
      let layerBackend = layer.backend
      let key = ObjectIdentifier(layerBackend as AnyObject)
      switch layer.attention {
      case .linear:
        let box: DeltaNetDeviceStateBox
        if let existing = stateBoxes[key] {
          box = existing
        } else {
          let created = DeltaNetDeviceStateBox(backend: layerBackend)
          stateBoxes[key] = created
          box = created
        }
        states[layer.layerIndex] = box
      case .full:
        let box: AttentionDeviceKVBox
        if let existing = kvBoxes[key] {
          box = existing
        } else {
          let kvDType = kvPrecision.deviceStorageDType(headDim: config.headDim)
          let created = AttentionDeviceKVBox(backend: layerBackend, storageDType: kvDType)
          kvBoxes[key] = created
          box = created
        }
        kv[layer.layerIndex] = box
      }
      if layer.ple != nil {
        let box: PLEDeviceStateBox
        if let existing = pleBoxes[key] {
          box = existing
        } else {
          let created = PLEDeviceStateBox(backend: layerBackend)
          pleBoxes[key] = created
          box = created
        }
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

  // 全バックエンド（主 GPU・各層副 GPU・出力 GPU）のパイプラインキャッシュをディスクへマージ保存する。
  public func flushPipelineCachesToDisk() {
    var seen: Set<ObjectIdentifier> = []
    let candidates: [any ComputeBackend] =
      [backend, outputBackend] + layers.map(\.backend)
    for b in candidates {
      let id = ObjectIdentifier(b as AnyObject)
      if seen.insert(id).inserted {
        b.flushPipelineCacheToDisk()
      }
    }
  }
}
