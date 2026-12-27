import AmatsubameBackend

// Qwen4Model のトークン生成（Greedy / GPU Top-K サンプリング / MTP 投機的デコード）。
import AmatsubameCore

import Foundation

extension Qwen4Model {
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
          skipOutputHead: !isLast,
          hasInFlightPreviousChunk: offset > 0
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
          skipOutputHead: !isLast,
          hasInFlightPreviousChunk: offset > 0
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
    logitBitmask: [UInt32]? = nil,
    prefillChunkSize: Int? = nil
  ) throws -> Int {
    try parameters.validate()
    let isGreedy = parameters.temperature == 0 || parameters.topK == 1
    let penaltyCfg = parameters.logitPenaltyConfig
    if isGreedy && (!penaltyCfg.isActive || penaltyTokenCounts.isEmpty) && logitBitmask == nil {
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
          logitBitmask: isLast ? logitBitmask : nil,
          skipOutputHead: !isLast,
          hasInFlightPreviousChunk: offset > 0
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
      penaltyTokenCounts: penaltyTokenCounts,
      logitBitmask: logitBitmask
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
          skipOutputHead: !isLast,
          hasInFlightPreviousChunk: offset > 0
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
      var generatedCounts: [Int: Int] = [:]
      let penaltyCfg = parameters.logitPenaltyConfig
      generated.append(currentToken)
      historyTokens.append(currentToken)
      if penaltyCfg.isActive {
        generatedCounts[currentToken, default: 0] += 1
      }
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

      var adaptiveController = AdaptiveDraftController()

      while generated.count < maxNewTokens {
        let remaining = maxNewTokens - generated.count
        let maxAllowedDraft = min(speculativeConfig.draftTokens, max(0, remaining - 1))
        let draftCount =
          speculativeConfig.adaptiveDraft
          ? adaptiveController.selectDraftCount(
            maxDraftTokens: maxAllowedDraft,
            currentToken: currentToken
          )
          : maxAllowedDraft

        let draftSteps: [DraftStep]
        if draftCount > 0 {
          draftSteps = try mtpDrafter.proposeDevice(
            currentToken: currentToken,
            currentHyperHiddenView: currentHyperSlice,
            count: draftCount,
            parameters: parameters,
            generator: &draftGenerator,
            penaltyTokenCounts: generatedCounts,
            minimumContinueConfidence: speculativeConfig.adaptiveDraft
              ? speculativeConfig.minimumContinueConfidence : nil,
            model: self
          )
        } else {
          draftSteps = []
        }

        let k = draftSteps.count
        if k == 0 && remaining > 1 {
          try mtpDrafter.warmUpChunkDevice(
            chunkHiddenView: currentHyperSlice,
            nextTokenIds: [currentToken],
            model: self
          )
          if (backend as AnyObject) !== (outputBackend as AnyObject) {
            try outputBackend.kickPendingWork()
          }
        }

        var verifyBatch: [Int] = []
        verifyBatch.reserveCapacity(k + 1)
        verifyBatch.append(currentToken)
        var draftAddedIds: [Int] = []
        draftAddedIds.reserveCapacity(k)
        for step in draftSteps {
          verifyBatch.append(step.tokenId)
          draftAddedIds.append(step.tokenId)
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
          topKRequest: isGreedy ? nil : parameters,
          penaltyConfig: penaltyCfg.isActive ? penaltyCfg : nil,
          penaltyTokenCounts: generatedCounts,
          penaltyRowAddedTokens: draftAddedIds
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

        if speculativeConfig.adaptiveDraft && k > 0 {
          adaptiveController.recordOutcome(
            requestedCount: draftCount,
            draftedCount: k,
            acceptedCount: verdict.acceptedDraftCount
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
        if k > 0 {
          let bonusHiddenView: TensorView? =
            (acceptedOffset == k)
            ? try TensorView(
              buffer: batchHyperView.buffer,
              shape: rowShape,
              dtype: .float32,
              byteOffset: batchHyperView.byteOffset + (k - 1) * hcWidth * 4
            )
            : nil
          let bonusToken: Int? = (acceptedOffset == k) ? draftSteps[k - 1].tokenId : nil
          try mtpDrafter.commitAcceptedDevice(
            acceptedCount: acceptedOffset,
            draftedCount: k,
            finalAcceptedHiddenView: bonusHiddenView,
            finalAcceptedToken: bonusToken,
            model: self
          )
        }

        var hitStop = false
        for tok in verdict.emittedTokens {
          generated.append(tok)
          historyTokens.append(tok)
          if penaltyCfg.isActive {
            generatedCounts[tok, default: 0] += 1
          }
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
    var genericGeneratedCounts: [Int: Int] = [:]
    let genericPenaltyCfg = parameters.logitPenaltyConfig
    generated.append(currentToken)
    historyTokens.append(currentToken)
    if genericPenaltyCfg.isActive {
      genericGeneratedCounts[currentToken, default: 0] += 1
    }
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

      var targetVerifyLogits = verifyOut.logits
      if genericPenaltyCfg.isActive {
        var rowCounts = genericGeneratedCounts
        for row in 0..<(k + 1) {
          let rowStart = row * vocabSize
          var rowSlice = Array(targetVerifyLogits[rowStart..<(rowStart + vocabSize)])
          TokenSampler.applyPenalties(
            logits: &rowSlice,
            tokenCounts: rowCounts,
            parameters: parameters
          )
          targetVerifyLogits.replaceSubrange(rowStart..<(rowStart + vocabSize), with: rowSlice)
          if row < k {
            rowCounts[draftSteps[row].tokenId, default: 0] += 1
          }
        }
      }

      let verdict = try SpeculativeVerifier.verify(
        draftSteps: draftSteps,
        targetLogits: targetVerifyLogits,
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
        if genericPenaltyCfg.isActive {
          genericGeneratedCounts[tok, default: 0] += 1
        }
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
