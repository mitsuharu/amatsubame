import AmatsubameBackend

import AmatsubameCore

import Foundation

#if canImport(Darwin)
  import Darwin
#elseif canImport(Glibc)
  import Glibc
#elseif canImport(ucrt)
  import ucrt
#endif
#if canImport(CVulkan)
  import CVulkan

  // VulkanBackend の Causal GQA / Split-K / Lightning Indexer / Sparse Attention。
  extension VulkanBackend {
    public func causalGQAAttention(
      q: TensorView,
      k: TensorView,
      v: TensorView,
      pastLen: Int,
      scale: Float,
      output: TensorView
    ) throws {
      try requireFloat32(q, operation: "causalGQAAttention.q")
      try requireFloat32(output, operation: "causalGQAAttention.output")
      guard k.dtype == v.dtype, k.dtype == .float32 || k.dtype == .float16 || k.dtype == .int8
      else {
        throw BackendError.unsupportedDType(operation: "causalGQAAttention.kv", dtype: k.dtype)
      }
      let kvIsF16 = (k.dtype == .float16)
      let kvIsQ8 = (k.dtype == .int8)
      let kvMode: UInt32 = kvIsQ8 ? 2 : (kvIsF16 ? 1 : 0)
      let seqLen = q.shape.dimensions[0]
      let numQHeads = q.shape.dimensions[1]
      let headDim = q.shape.dimensions[2]
      let totalKVLen = k.shape.dimensions[0]
      let numKVHeads = k.shape.dimensions[1]
      if seqLen == 0 || numQHeads == 0 || totalKVLen == 0 { return }
      guard headDim <= 512 else {
        throw VulkanError.invalidDispatch(
          reason: "causalGQAAttention headDim \(headDim) exceeds shared memory limit 512."
        )
      }
      if kvIsF16 {
        guard headDim % 2 == 0, k.byteOffset % 4 == 0, v.byteOffset % 4 == 0 else {
          throw VulkanError.invalidDispatch(
            reason:
              "causalGQAAttention FP16 KV requires even headDim and 4-byte aligned offsets (headDim=\(headDim), kOff=\(k.byteOffset), vOff=\(v.byteOffset))."
          )
        }
      } else if kvIsQ8 {
        guard headDim % 32 == 0, k.byteOffset % 4 == 0, v.byteOffset % 4 == 0 else {
          throw VulkanError.invalidDispatch(
            reason:
              "causalGQAAttention Q8_0 KV requires headDim % 32 == 0 and 4-byte aligned offsets (headDim=\(headDim), kOff=\(k.byteOffset), vOff=\(v.byteOffset))."
          )
        }
      }

      // FP32 は float 単位(/4)、FP16 は f16 単位(/2)、Q8_0 は uint32 単位(/4) オフセット。
      let kvOffsetDivisor = kvIsF16 ? 2 : 4
      // 短〜長コンテキスト Decode（seqLen == 1）で Split-K FlashDecoding を使用する。
      // GQA-8 共有 SMEM 経路（FP16 / Q8_0 KV, headDim == 256, 8 Q / 1 KV）は validKeyCount >= 32 から即座に有効化し、
      // d=32..127 で汎用 gqa_attention（1 Q ヘッド=1 WG・KV 8 重読込）へ落ちて R9700 (64 CU) や RTX 5060 Ti で
      // 0.86〜1.61 ms/tok を消費していたボトルネックを解消する。
      // subgroupSize == 32（NVIDIA / AMD RDNA Wave32 / Intel Arc）限定で有効化し、非 Wave32 環境（Lavapipe 等）は
      // 共有メモリ版の汎用 gqa_attention へ安全にフォールバックする。
      let validKeyCount = min(pastLen + 1, totalKVLen)
      let canUseGQA8SplitK =
        (kvIsF16 || kvIsQ8)
        && headDim == 256
        && numKVHeads > 0
        && numQHeads == numKVHeads * 8
        && q.byteOffset.isMultiple(of: 16)
        && k.byteOffset.isMultiple(of: 16)
        && v.byteOffset.isMultiple(of: 16)
      // Decode（seqLen == 1）および MTP 検証バッチ（seqLen = 2..4, GQA-8 専用）で
      // Split-K FlashDecoding を有効化し、seq = 2..3 の汎用スカラー gqa_attention 転落と
      // 短〜長コンテキスト検証時の低 WG 占有率を解消する。
      let allowSplitK =
        (seqLen == 1 && (canUseGQA8SplitK ? validKeyCount >= 32 : validKeyCount >= 128))
        || ((2...4).contains(seqLen) && canUseGQA8SplitK && validKeyCount >= 32)
      if allowSplitK,
        device.supportsWave32,
        headDim <= 256, headDim.isMultiple(of: 2),
        k.byteOffset.isMultiple(of: 4), v.byteOffset.isMultiple(of: 4)
      {
        let useGQA8SplitK = canUseGQA8SplitK
        let maxValidKeys = min(pastLen + seqLen, totalKVLen)
        let numSplits: Int
        if useGQA8SplitK {
          if maxValidKeys >= 512 {
            numSplits = min(32, max(8, maxValidKeys / 64))
          } else if maxValidKeys >= 128 {
            numSplits = max(4, (maxValidKeys + 31) / 32)
          } else {
            // 短距離（d=32..127）は TILE_KV=16 に合わせて分割し、d=64 で 4 分割（8 WG × 8 warp）とする。
            numSplits = min(8, max(2, (maxValidKeys + 15) / 16))
          }
        } else {
          numSplits = min(32, max(4, (maxValidKeys + 63) / 64))
        }
        let partialOutBuf = try persistentScratchBuffer(
          .splitKPartialOut,
          minBytes: seqLen * numQHeads * numSplits * headDim * 4
        )
        let partialLSEBuf = try persistentScratchBuffer(
          .splitKPartialLSE,
          minBytes: seqLen * numQHeads * numSplits * 2 * 4
        )
        struct SplitKStage1PC {
          let totalKVLen: UInt32
          let validKeyCount: UInt32
          let numQHeads: UInt32
          let numKVHeads: UInt32
          let headDim: UInt32
          let qOffset: UInt32
          let kOffset: UInt32
          let vOffset: UInt32
          let scale: Float
          let kvIsF16: UInt32
          let numSplits: UInt32
        }
        struct SplitKStage2PC {
          let numQHeads: UInt32
          let headDim: UInt32
          let outOffset: UInt32
          let numSplits: UInt32
        }
        let stage1PipeName: String
        if useGQA8SplitK {
          stage1PipeName =
            kvIsQ8 ? "gqa_attention_splitk_gqa8_stage1_q8" : "gqa_attention_splitk_gqa8_stage1"
        } else {
          stage1PipeName = "gqa_attention_splitk_stage1"
        }
        let stage1Pipe = try pipelines.pipeline(
          named: stage1PipeName,
          bindingCount: 5,
          pushConstantSize: MemoryLayout<SplitKStage1PC>.size
        )
        let stage2PipeName =
          (device.supportsWave32 && headDim.isMultiple(of: 4)
            && output.byteOffset.isMultiple(of: 16))
          ? "gqa_attention_splitk_stage2_vec4"
          : "gqa_attention_splitk_stage2"
        let stage2Pipe = try pipelines.pipeline(
          named: stage2PipeName,
          bindingCount: 3,
          pushConstantSize: MemoryLayout<SplitKStage2PC>.size
        )
        let (qVk, kVk, vVk, pOutVk, pLSEVk, oVk) = try device.lookupBuffers(
          q.buffer, k.buffer, v.buffer, partialOutBuf, partialLSEBuf, output.buffer
        )
        try stage1Pipe.dispatch5(
          qVk, kVk, vVk, pOutVk, pLSEVk,
          pushConstants: SplitKStage1PC(
            totalKVLen: UInt32(totalKVLen),
            validKeyCount: UInt32(validKeyCount),
            numQHeads: UInt32(numQHeads),
            numKVHeads: UInt32(numKVHeads),
            headDim: UInt32(headDim),
            qOffset: UInt32(q.byteOffset / 4),
            kOffset: UInt32(k.byteOffset / kvOffsetDivisor),
            vOffset: UInt32(v.byteOffset / kvOffsetDivisor),
            scale: scale,
            kvIsF16: kvMode,
            numSplits: UInt32(numSplits)
          ),
          groupCountX: UInt32(useGQA8SplitK ? numKVHeads : numQHeads),
          groupCountY: UInt32(numSplits),
          groupCountZ: UInt32(seqLen),
          writeBindingMask: (1 << 3) | (1 << 4)
        )
        try stage2Pipe.dispatch3(
          pOutVk, pLSEVk, oVk,
          pushConstants: SplitKStage2PC(
            numQHeads: UInt32(numQHeads),
            headDim: UInt32(headDim),
            outOffset: UInt32(output.byteOffset / 4),
            numSplits: UInt32(numSplits)
          ),
          groupCountX: UInt32(numQHeads),
          groupCountY: UInt32(seqLen),
          writeBindingMask: (1 << 2)
        )
        return
      }

      let (qVk, kVk, vVk, oVk) = try device.lookupBuffers(
        q.buffer, k.buffer, v.buffer, output.buffer
      )

      struct GQAAttnPC {
        let seqLen: UInt32
        let totalKVLen: UInt32
        let pastLen: UInt32
        let numQHeads: UInt32
        let numKVHeads: UInt32
        let headDim: UInt32
        let qOffset: UInt32
        let kOffset: UInt32
        let vOffset: UInt32
        let outOffset: UInt32
        let scale: Float
        let kvIsF16: UInt32
      }
      // Prefill（seqLen >= 4）かつ FP16/Q8_0 KV・headDim == 256・GQA 比率 8（Qwen4: 16 Q / 2 KV）・Wave32 では、
      // 同一 kvHead を共有する 8 個の Q ヘッドを 1 Workgroup（8 ワープ）へ集約し、
      // TILE_KV=16 単位で K / V を uvec4 (128-bit) 共有メモリへ協調ロードしてグローバル読込を 1/8 へ削減する。
      let useGQA8 =
        (kvIsF16 || kvIsQ8)
        && seqLen >= 2
        && device.supportsWave32
        && headDim == 256
        && numKVHeads > 0
        && numQHeads == numKVHeads * 8
        && q.byteOffset.isMultiple(of: 16)
        && k.byteOffset.isMultiple(of: 16)
        && v.byteOffset.isMultiple(of: 16)
        && output.byteOffset.isMultiple(of: 16)

      // 中〜長文 Prefill（totalKVLen > 256, seqLen >= 16）で Tensor Core FlashAttention-2 を有効化する。
      // 短文（pp64 / pp256）は Attention 自体が 1 ms 未満のため FP32 Q 精度・高 WG 数の gqa_attention_gqa8 を維持する。
      let useGQA8CoopMat =
        useGQA8
        && seqLen >= 16
        && totalKVLen > 256
        && device.cooperativeMatrixF16F32Tile16Enabled

      let densePipeName: String
      if useGQA8CoopMat {
        densePipeName = kvIsQ8 ? "gqa_attention_gqa8_coopmat_q8" : "gqa_attention_gqa8_coopmat"
      } else if useGQA8 {
        densePipeName = kvIsQ8 ? "gqa_attention_gqa8_q8" : "gqa_attention_gqa8"
      } else {
        densePipeName = "gqa_attention"
      }
      let pipe = try pipelines.pipeline(
        named: densePipeName,
        bindingCount: 4,
        pushConstantSize: MemoryLayout<GQAAttnPC>.size
      )
      let pc = GQAAttnPC(
        seqLen: UInt32(seqLen),
        totalKVLen: UInt32(totalKVLen),
        pastLen: UInt32(pastLen),
        numQHeads: UInt32(numQHeads),
        numKVHeads: UInt32(numKVHeads),
        headDim: UInt32(headDim),
        qOffset: UInt32(q.byteOffset / 4),
        kOffset: UInt32(k.byteOffset / kvOffsetDivisor),
        vOffset: UInt32(v.byteOffset / kvOffsetDivisor),
        outOffset: UInt32(output.byteOffset / 4),
        scale: scale,
        kvIsF16: kvMode
      )
      let groupCountY: UInt32 = useGQA8CoopMat ? UInt32((seqLen + 1) / 2) : UInt32(seqLen)
      try pipe.dispatch4(
        qVk, kVk, vVk, oVk,
        pushConstants: pc,
        groupCountX: UInt32(useGQA8 ? numKVHeads : numQHeads),
        groupCountY: groupCountY,
        writeBindingMask: (1 << 3)
      )
    }

    public func poolIndexerKeyGroups(
      rawKeys: DeviceBuffer,
      groupKeys: DeviceBuffer,
      startGroup: Int,
      groupCount: Int,
      compressRatio: Int,
      rowDim: Int
    ) throws {
      if groupCount <= 0 || rowDim <= 0 { return }
      guard startGroup >= 0, compressRatio > 0 else {
        throw VulkanError.invalidDispatch(
          reason:
            "poolIndexerKeyGroups invalid params (start=\(startGroup), ratio=\(compressRatio))."
        )
      }
      struct PoolPC {
        let startGroup: UInt32
        let groupCount: UInt32
        let compressRatio: UInt32
        let rowDim: UInt32
      }
      let pipe = try pipelines.pipeline(
        named: "indexer_pool_groups",
        bindingCount: 2,
        pushConstantSize: MemoryLayout<PoolPC>.size
      )
      let (rawVk, grpVk) = try device.lookupBuffers(rawKeys, groupKeys)
      try pipe.dispatch2(
        rawVk, grpVk,
        pushConstants: PoolPC(
          startGroup: UInt32(startGroup),
          groupCount: UInt32(groupCount),
          compressRatio: UInt32(compressRatio),
          rowDim: UInt32(rowDim)
        ),
        groupCountX: UInt32((rowDim + 127) / 128),
        groupCountY: UInt32(groupCount),
        writeBindingMask: (1 << 1)
      )
    }

    public func sparseCausalGQAAttention(
      q: TensorView,
      k: TensorView,
      v: TensorView,
      indexerQ: TensorView,
      indexerGroupK: TensorView,
      pastLen: Int,
      scale: Float,
      budget: Int,
      compressRatio: Int,
      output: TensorView
    ) throws {
      try requireFloat32(q, operation: "sparseCausalGQAAttention.q")
      try requireFloat32(indexerQ, operation: "sparseCausalGQAAttention.indexerQ")
      try requireFloat32(indexerGroupK, operation: "sparseCausalGQAAttention.indexerGroupK")
      try requireFloat32(output, operation: "sparseCausalGQAAttention.output")
      guard k.dtype == v.dtype, k.dtype == .float32 || k.dtype == .float16 || k.dtype == .int8
      else {
        throw BackendError.unsupportedDType(
          operation: "sparseCausalGQAAttention.kv", dtype: k.dtype)
      }
      let kvIsF16 = (k.dtype == .float16)
      let kvIsQ8 = (k.dtype == .int8)
      let kvMode: UInt32 = kvIsQ8 ? 2 : (kvIsF16 ? 1 : 0)
      let seqLen = q.shape.dimensions[0]
      let numQHeads = q.shape.dimensions[1]
      let headDim = q.shape.dimensions[2]
      let totalKVLen = k.shape.dimensions[0]
      let numKVHeads = k.shape.dimensions[1]
      if seqLen == 0 || numQHeads == 0 || totalKVLen == 0 { return }

      let idxNumHeads = indexerQ.shape.dimensions[1]
      let idxHeadDim = indexerQ.shape.dimensions[2]
      let idxNumKVHeads = indexerGroupK.shape.dimensions[1]
      let maxCompleteGroups = min(
        totalKVLen / max(1, compressRatio), indexerGroupK.shape.dimensions[0])
      let groupBudget = max(1, budget / max(1, compressRatio))
      guard headDim <= 512, compressRatio > 0, groupBudget <= 1024,
        idxNumHeads * idxHeadDim <= 1024,
        maxCompleteGroups > 0
      else {
        throw VulkanError.invalidDispatch(
          reason:
            "sparseCausalGQAAttention exceeds shader bounds (headDim=\(headDim), groups=\(maxCompleteGroups), groupBudget=\(groupBudget))."
        )
      }
      if kvIsF16 {
        guard headDim % 2 == 0, k.byteOffset % 4 == 0, v.byteOffset % 4 == 0 else {
          throw VulkanError.invalidDispatch(
            reason: "sparseCausalGQAAttention FP16 KV requires even headDim and 4B-aligned offsets."
          )
        }
      } else if kvIsQ8 {
        guard headDim % 32 == 0, k.byteOffset % 4 == 0, v.byteOffset % 4 == 0 else {
          throw VulkanError.invalidDispatch(
            reason:
              "sparseCausalGQAAttention Q8_0 KV requires headDim % 32 == 0 and 4B-aligned offsets."
          )
        }
      }

      // 1a. GPU 上で全因果完了グループの Lightning Indexer スコアを並列算出する。
      //     永続スクラッチバッファを再利用し、毎トークン 10 層分の確保・解放チャーンをゼロにする。
      let scoresBuf = try persistentScratchBuffer(
        .sparseScores,
        minBytes: seqLen * maxCompleteGroups * 4
      )

      struct ScorePC {
        let seqLen: UInt32
        let pastLen: UInt32
        let totalKVLen: UInt32
        let maxCompleteGroups: UInt32
        let idxNumHeads: UInt32
        let idxNumKVHeads: UInt32
        let idxHeadDim: UInt32
        let compressRatio: UInt32
        let qOffset: UInt32
        let kOffset: UInt32
      }
      let useVec4Score =
        device.supportsWave32
        && idxHeadDim == 128
        && idxNumKVHeads == 1
        && idxNumHeads <= 8
        && indexerQ.byteOffset.isMultiple(of: 16)
        && indexerGroupK.byteOffset.isMultiple(of: 16)
      let scorePipe = try pipelines.pipeline(
        named: useVec4Score ? "indexer_score_groups_vec4" : "indexer_score_groups",
        bindingCount: 3,
        pushConstantSize: MemoryLayout<ScorePC>.size
      )
      let (idxQVk, idxGrpKVk, scoresVk) = try device.lookupBuffers(
        indexerQ.buffer, indexerGroupK.buffer, scoresBuf
      )
      try scorePipe.dispatch3(
        idxQVk, idxGrpKVk, scoresVk,
        pushConstants: ScorePC(
          seqLen: UInt32(seqLen),
          pastLen: UInt32(pastLen),
          totalKVLen: UInt32(totalKVLen),
          maxCompleteGroups: UInt32(maxCompleteGroups),
          idxNumHeads: UInt32(idxNumHeads),
          idxNumKVHeads: UInt32(idxNumKVHeads),
          idxHeadDim: UInt32(idxHeadDim),
          compressRatio: UInt32(compressRatio),
          qOffset: UInt32(indexerQ.byteOffset / 4),
          kOffset: UInt32(indexerGroupK.byteOffset / 4)
        ),
        groupCountX: UInt32(
          useVec4Score ? (maxCompleteGroups + 15) / 16 : (maxCompleteGroups + 127) / 128),
        groupCountY: UInt32(seqLen),
        writeBindingMask: (1 << 2)
      )

      // 1b. 4 パス IEEE-754 Radix Top-K + Bitonic Sort で上位 groupBudget グループを昇順抽出する。
      let selectedGroupsBuf = try persistentScratchBuffer(
        .sparseSelected,
        minBytes: seqLen * groupBudget * 4
      )

      struct SelectPC {
        let seqLen: UInt32
        let pastLen: UInt32
        let totalKVLen: UInt32
        let maxCompleteGroups: UInt32
        let compressRatio: UInt32
        let budget: UInt32
        let groupBudget: UInt32
      }
      let selectPipe = try pipelines.pipeline(
        named: "indexer_select_groups",
        bindingCount: 2,
        pushConstantSize: MemoryLayout<SelectPC>.size
      )
      let (_, selVk) = try device.lookupBuffers(scoresBuf, selectedGroupsBuf)
      try selectPipe.dispatch2(
        scoresVk, selVk,
        pushConstants: SelectPC(
          seqLen: UInt32(seqLen),
          pastLen: UInt32(pastLen),
          totalKVLen: UInt32(totalKVLen),
          maxCompleteGroups: UInt32(maxCompleteGroups),
          compressRatio: UInt32(compressRatio),
          budget: UInt32(budget),
          groupBudget: UInt32(groupBudget)
        ),
        groupCountX: UInt32(seqLen),
        writeBindingMask: (1 << 1)
      )

      // 2. Decode（seqLen == 1）および MTP 検証バッチ（seqLen = 2..4, GQA-8 専用）で
      //    選択トークン群を Split-K 並列化（最大 32 分割）して stage2 で厳密結合する。
      let kvOffsetDivisor = kvIsF16 ? 2 : 4
      let validTokens = min(pastLen + 1, totalKVLen)
      let completeGroups = validTokens / compressRatio
      let totalSelected =
        min(groupBudget, completeGroups) * compressRatio
        + (validTokens - completeGroups * compressRatio)
      let useGQA8SparseSplitK =
        (kvIsF16 || kvIsQ8)
        && headDim == 256
        && numKVHeads > 0
        && numQHeads == numKVHeads * 8
        && q.byteOffset.isMultiple(of: 16)
        && k.byteOffset.isMultiple(of: 16)
        && v.byteOffset.isMultiple(of: 16)
      let allowSparseSplitK =
        (seqLen == 1 || ((2...4).contains(seqLen) && useGQA8SparseSplitK))
        && totalSelected >= 512
      if allowSparseSplitK,
        device.supportsWave32,
        headDim <= 256, headDim.isMultiple(of: 2),
        k.byteOffset.isMultiple(of: 4), v.byteOffset.isMultiple(of: 4)
      {
        let numSplits =
          useGQA8SparseSplitK
          ? min(32, max(8, totalSelected / 64))
          : min(32, max(4, totalSelected / 128))
        let partialOutBuf = try persistentScratchBuffer(
          .splitKPartialOut,
          minBytes: seqLen * numQHeads * numSplits * headDim * 4
        )
        let partialLSEBuf = try persistentScratchBuffer(
          .splitKPartialLSE,
          minBytes: seqLen * numQHeads * numSplits * 2 * 4
        )
        struct SparseSplitKStage1PC {
          let totalKVLen: UInt32
          let validTokens: UInt32
          let numQHeads: UInt32
          let numKVHeads: UInt32
          let headDim: UInt32
          let qOffset: UInt32
          let kOffset: UInt32
          let vOffset: UInt32
          let scale: Float
          let kvIsF16: UInt32
          let numSplits: UInt32
          let compressRatio: UInt32
          let groupBudget: UInt32
        }
        struct SplitKStage2PC {
          let numQHeads: UInt32
          let headDim: UInt32
          let outOffset: UInt32
          let numSplits: UInt32
        }
        let sparseSplitKStage1Name: String
        if useGQA8SparseSplitK {
          sparseSplitKStage1Name =
            kvIsQ8
            ? "gqa_attention_sparse_splitk_gqa8_stage1_q8"
            : "gqa_attention_sparse_splitk_gqa8_stage1"
        } else {
          sparseSplitKStage1Name = "gqa_attention_sparse_splitk_stage1"
        }
        let stage1Pipe = try pipelines.pipeline(
          named: sparseSplitKStage1Name,
          bindingCount: 6,
          pushConstantSize: MemoryLayout<SparseSplitKStage1PC>.size
        )
        let stage2PipeName =
          (device.supportsWave32 && headDim.isMultiple(of: 4)
            && output.byteOffset.isMultiple(of: 16))
          ? "gqa_attention_splitk_stage2_vec4"
          : "gqa_attention_splitk_stage2"
        let stage2Pipe = try pipelines.pipeline(
          named: stage2PipeName,
          bindingCount: 3,
          pushConstantSize: MemoryLayout<SplitKStage2PC>.size
        )
        let (qVk, kVk, vVk, pOutVk, pLSEVk, oVk) = try device.lookupBuffers(
          q.buffer, k.buffer, v.buffer, partialOutBuf, partialLSEBuf, output.buffer
        )
        try stage1Pipe.dispatch6(
          qVk, kVk, vVk, selVk, pOutVk, pLSEVk,
          pushConstants: SparseSplitKStage1PC(
            totalKVLen: UInt32(totalKVLen),
            validTokens: UInt32(validTokens),
            numQHeads: UInt32(numQHeads),
            numKVHeads: UInt32(numKVHeads),
            headDim: UInt32(headDim),
            qOffset: UInt32(q.byteOffset / 4),
            kOffset: UInt32(k.byteOffset / kvOffsetDivisor),
            vOffset: UInt32(v.byteOffset / kvOffsetDivisor),
            scale: scale,
            kvIsF16: kvMode,
            numSplits: UInt32(numSplits),
            compressRatio: UInt32(compressRatio),
            groupBudget: UInt32(groupBudget)
          ),
          groupCountX: UInt32(useGQA8SparseSplitK ? numKVHeads : numQHeads),
          groupCountY: UInt32(numSplits),
          groupCountZ: UInt32(seqLen),
          writeBindingMask: (1 << 4) | (1 << 5)
        )
        try stage2Pipe.dispatch3(
          pOutVk, pLSEVk, oVk,
          pushConstants: SplitKStage2PC(
            numQHeads: UInt32(numQHeads),
            headDim: UInt32(headDim),
            outOffset: UInt32(output.byteOffset / 4),
            numSplits: UInt32(numSplits)
          ),
          groupCountX: UInt32(numQHeads),
          groupCountY: UInt32(seqLen),
          writeBindingMask: (1 << 2)
        )
        return
      }

      // 3. Prefill（seqLen > 1）または非 Wave32 汎用経路（Lavapipe 等）。
      //    GQA 比率 8・Wave32 の Prefill では 8 Q ヘッドを 1 WG へ集約し、
      //    selectedGroups と K / V のグローバル読込を 1/8 へ削減する。
      struct SparseGQAPC {
        let seqLen: UInt32
        let totalKVLen: UInt32
        let pastLen: UInt32
        let numQHeads: UInt32
        let numKVHeads: UInt32
        let headDim: UInt32
        let qOffset: UInt32
        let kOffset: UInt32
        let vOffset: UInt32
        let outOffset: UInt32
        let scale: Float
        let kvIsF16: UInt32
        let compressRatio: UInt32
        let groupBudget: UInt32
      }
      let useSparseGQA8 =
        (kvIsF16 || kvIsQ8)
        && seqLen >= 2
        && device.supportsWave32
        && headDim == 256
        && numKVHeads > 0
        && numQHeads == numKVHeads * 8
        && q.byteOffset.isMultiple(of: 16)
        && k.byteOffset.isMultiple(of: 16)
        && v.byteOffset.isMultiple(of: 16)
        && output.byteOffset.isMultiple(of: 16)
      let useSparseGQA8CoopMat =
        useSparseGQA8
        && seqLen >= 16
        && device.cooperativeMatrixF16F32Tile16Enabled
      let sparsePipeName: String
      if useSparseGQA8CoopMat {
        sparsePipeName =
          kvIsQ8
          ? "gqa_attention_gqa8_coopmat_sparse_q8"
          : "gqa_attention_gqa8_coopmat_sparse"
      } else if useSparseGQA8 {
        sparsePipeName = kvIsQ8 ? "gqa_attention_sparse_gqa8_q8" : "gqa_attention_sparse_gqa8"
      } else {
        sparsePipeName = "gqa_attention_sparse"
      }
      let sparsePipe = try pipelines.pipeline(
        named: sparsePipeName,
        bindingCount: 5,
        pushConstantSize: MemoryLayout<SparseGQAPC>.size
      )
      let (qVk, kVk, vVk, oVk) = try device.lookupBuffers(
        q.buffer, k.buffer, v.buffer, output.buffer
      )
      try sparsePipe.dispatch5(
        qVk, kVk, vVk, selVk, oVk,
        pushConstants: SparseGQAPC(
          seqLen: UInt32(seqLen),
          totalKVLen: UInt32(totalKVLen),
          pastLen: UInt32(pastLen),
          numQHeads: UInt32(numQHeads),
          numKVHeads: UInt32(numKVHeads),
          headDim: UInt32(headDim),
          qOffset: UInt32(q.byteOffset / 4),
          kOffset: UInt32(k.byteOffset / kvOffsetDivisor),
          vOffset: UInt32(v.byteOffset / kvOffsetDivisor),
          outOffset: UInt32(output.byteOffset / 4),
          scale: scale,
          kvIsF16: kvMode,
          compressRatio: UInt32(compressRatio),
          groupBudget: UInt32(groupBudget)
        ),
        groupCountX: UInt32(useSparseGQA8 ? numKVHeads : numQHeads),
        groupCountY: UInt32(seqLen),
        writeBindingMask: (1 << 4)
      )
    }

  }
#endif
