import AmatsubameBackend

import AmatsubameCore

#if canImport(CVulkan)
  import CVulkan

  extension VulkanBackend: IndirectMoEBackend {
    public func moeRouterTopKDevice(
      logits: TensorView, topK k: Int, normalizeWeights: Bool, outPacked outBuf: DeviceBuffer
    ) throws {
      guard let numExperts = logits.shape.dimensions.last, numExperts > 0,
        logits.dtype == .float32, (1...16).contains(k), k <= numExperts
      else {
        throw VulkanError.invalidDispatch(reason: "Top-K の形状が不正です")
      }
      let seqLen = logits.shape.elementCount / numExperts
      guard seqLen > 0, seqLen <= outBuf.byteCount / (8 * k) else {
        throw VulkanError.invalidDispatch(reason: "Top-K の出力領域が不足しています")
      }
      let (lBuf, oBuf) = try device.lookupBuffers(logits.buffer, outBuf)

      struct MoETopKPC {
        let seqLen: UInt32
        let numExperts: UInt32
        let topK: UInt32
        let normalizeWeights: UInt32
        let logitsOffset: UInt32
      }
      let shaderName = (device.supportsWave32 && numExperts <= 256) ? "moe_topk_warp" : "moe_topk"
      let pipe = try pipelines.pipeline(
        named: shaderName,
        bindingCount: 2,
        pushConstantSize: MemoryLayout<MoETopKPC>.size
      )
      let pc = MoETopKPC(
        seqLen: UInt32(seqLen),
        numExperts: UInt32(numExperts),
        topK: UInt32(k),
        normalizeWeights: normalizeWeights ? 1 : 0,
        logitsOffset: UInt32(logits.byteOffset / 4)
      )
      try pipe.dispatch2(
        lBuf,
        oBuf,
        pushConstants: pc,
        groupCountX: UInt32(seqLen),
        writeBindingMask: (1 << 1)
      )
    }

    internal func dp4aLinearKernelName(
      for kernel: SelectedLinearKernel,
      rows: Int,
      outFeatures: Int,
      inFeatures: Int,
      byteOffset: Int,
      expertStride: Int = 0,
      isIndirect: Bool = false
    ) -> String? {
      guard device.integerDotProduct4x8Enabled, inFeatures >= 256 else { return nil }
      // 非間接経路:
      // - Q8_0 は linear_q8_0_vec4 が subgroupShuffle 3 ロード＋4 行重み共有を quantize_q8_1 ゼロで
      //   実行できるため、MTP 検証バッチ（rows = 2..4）では dp4a（毎回 quantize_q8_1 + フルバリア）を
      //   使わず rows >= 8 に限定する。
      // - K-Quant（Q4_K/Q5_K/Q6_K/IQ4_XS）の非間接重み（MTP ドラフト層 [8192×256]/[2048×4096]、
      //   単 GPU スラブヒット Expert [512×2048]/[2048×512]、標準 K-Quant チェックポイント等）は
      //   スカラー展開コストが高いため、outFeatures >= 512 では rows = 1..3 でも dp4a を有効化する。
      if !isIndirect {
        if kernel == .baselineQ80 {
          guard rows >= 8 else { return nil }
        } else if rows < 4 {
          guard outFeatures >= 512 else { return nil }
        }
      }
      let minOut = isIndirect ? 512 : 64
      guard outFeatures >= minOut else { return nil }
      switch kernel {
      case .baselineQ80:
        guard inFeatures % 64 == 0, byteOffset % 4 == 0, expertStride % 4 == 0 else { return nil }
        return "linear_q8_0_dp4a"
      case .baselineQ8K:
        guard inFeatures % 256 == 0 else { return nil }
        return "linear_q8_k_dp4a"
      case .baselineIQ1S:
        guard inFeatures % 256 == 0 else { return nil }
        return "linear_iq1_s_dp4a"
      case .baselineIQ1M:
        guard inFeatures % 256 == 0 else { return nil }
        return "linear_iq1_m_dp4a"
      case .baselineTQ10:
        guard inFeatures % 256 == 0 else { return nil }
        return "linear_tq1_0_dp4a"
      case .baselineTQ20:
        guard inFeatures % 256 == 0 else { return nil }
        return "linear_tq2_0_dp4a"
      case .baselineMXFP4:
        guard inFeatures % 32 == 0 else { return nil }
        return "linear_mxfp4_dp4a"
      case .baselineNVFP4:
        guard inFeatures % 64 == 0 else { return nil }
        return "linear_nvfp4_dp4a"
      case .baselineQ2K:
        guard inFeatures % 256 == 0, byteOffset % 4 == 0, expertStride % 4 == 0 else { return nil }
        return "linear_q2_k_dp4a"
      case .baselineQ3K:
        guard inFeatures % 256 == 0 else { return nil }
        return "linear_q3_k_dp4a"
      case .baselineQ4K:
        guard inFeatures % 256 == 0, byteOffset % 4 == 0, expertStride % 4 == 0 else { return nil }
        return "linear_q4_k_dp4a"
      case .baselineQ5K:
        guard inFeatures % 256 == 0, byteOffset % 4 == 0, expertStride % 4 == 0 else { return nil }
        return "linear_q5_k_dp4a"
      case .baselineQ6K:
        guard inFeatures % 256 == 0 else { return nil }
        return "linear_q6_k_dp4a"
      case .baselineIQ4XS:
        guard inFeatures % 256 == 0, byteOffset % 4 == 0, expertStride % 4 == 0 else { return nil }
        return "linear_iq4_xs_dp4a"
      case .baselineIQ2XXS:
        guard inFeatures % 256 == 0 else { return nil }
        return "linear_iq2_xxs_dp4a"
      case .baselineIQ2XS:
        guard inFeatures % 256 == 0 else { return nil }
        return "linear_iq2_xs_dp4a"
      case .baselineIQ2S:
        guard inFeatures % 256 == 0 else { return nil }
        return "linear_iq2_s_dp4a"
      case .baselineIQ3XXS:
        guard inFeatures % 256 == 0 else { return nil }
        return "linear_iq3_xxs_dp4a"
      case .baselineIQ3S:
        guard inFeatures % 256 == 0 else { return nil }
        return "linear_iq3_s_dp4a"
      default:
        return nil
      }
    }

    internal func quantizeInputQ81(
      input: TensorView,
      rows: Int,
      inDim: Int
    ) throws -> DeviceBuffer {
      let numBlocks = inDim / 32
      let qBytes = rows * numBlocks * 40
      let qBuf = try device.allocateBuffer(bytes: qBytes, usage: .storage)
      do {
        let (xBuf, qVkBuf) = try device.lookupBuffers(input.buffer, qBuf)
        struct QuantQ81PC {
          let rows: UInt32
          let inFeatures: UInt32
          let xOffset: UInt32
        }
        let qPipe = try pipelines.pipeline(
          named: "quantize_q8_1",
          bindingCount: 2,
          pushConstantSize: MemoryLayout<QuantQ81PC>.size
        )
        try qPipe.dispatch2(
          xBuf,
          qVkBuf,
          pushConstants: QuantQ81PC(
            rows: UInt32(rows),
            inFeatures: UInt32(inDim),
            xOffset: UInt32(input.byteOffset / 4)
          ),
          groupCountX: UInt32(numBlocks),
          groupCountY: UInt32(rows),
          writeBindingMask: (1 << 1)
        )
        return qBuf
      } catch {
        device.releaseBuffer(qBuf)
        throw error
      }
    }

    public func tryLinearPreQuantized(
      q81Input: DeviceBuffer,
      rows: Int,
      weight: MatrixWeightView,
      output: TensorView
    ) throws -> Bool {
      try tryLinearPreQuantizedQ81(qBuf: q81Input, rows: rows, weight: weight, output: output)
    }

    // 既に quantizeInputQ81 済みのバッファ qBuf を再利用して非間接 dp4a 線形射影を実行する。
    // 非 Q8_0 Shared Expert（UD-IQ2_M の Q5_K 等）で同一 hiddenStates の三重 Q8_1 量子化を排除する。
    internal func tryLinearPreQuantizedQ81(
      qBuf: DeviceBuffer,
      rows: Int,
      weight: MatrixWeightView,
      output: TensorView
    ) throws -> Bool {
      let kernel = try dispatcher.selectLinearKernel(
        rows: rows,
        outFeatures: weight.outFeatures,
        inFeatures: weight.inFeatures,
        format: weight.quantFormat,
        byteOffset: weight.byteOffset
      )
      guard
        let dp4aName = dp4aLinearKernelName(
          for: kernel,
          rows: rows,
          outFeatures: weight.outFeatures,
          inFeatures: weight.inFeatures,
          byteOffset: weight.byteOffset,
          expertStride: 0,
          isIndirect: false
        )
      else {
        return false
      }
      struct LinearQuantPC {
        let rows, outFeatures, inFeatures, xOffset, wByteOffset, yOffset, outColStride: UInt32
      }
      let useKQuant2Col =
        (1...4).contains(rows)
        && weight.outFeatures >= 1024
        && device.supportsWave32
        && (((dp4aName == "linear_q4_k_dp4a" || dp4aName == "linear_q5_k_dp4a")
          && weight.byteOffset.isMultiple(of: 16))
          || dp4aName == "linear_q6_k_dp4a")
      let resolvedName: String
      if useKQuant2Col {
        resolvedName = rows == 1 ? "\(dp4aName)_2col" : "\(dp4aName)_2col_r4"
      } else {
        resolvedName = dp4aName
      }
      let colGroups =
        useKQuant2Col ? (weight.outFeatures + 7) / 8 : (weight.outFeatures + 3) / 4
      let tiledColStride = min(colGroups, 32768)
      let tiledGroupsX = UInt32(tiledColStride)
      let tiledGroupsY = UInt32((colGroups + tiledColStride - 1) / tiledColStride)
      let tiledGroupsZ = UInt32((rows + 3) / 4)
      let pc = LinearQuantPC(
        rows: UInt32(rows),
        outFeatures: UInt32(weight.outFeatures),
        inFeatures: UInt32(weight.inFeatures),
        xOffset: 0,
        wByteOffset: UInt32(weight.byteOffset),
        yOffset: UInt32(output.byteOffset / 4),
        outColStride: UInt32(tiledColStride)
      )
      let (qVk, wVk, yVk) = try device.lookupBuffers(qBuf, weight.buffer, output.buffer)
      if kernel.usesIQGridBuffer {
        let iqGridVk = try device.iqGridVkBuffer()
        let pipe = try pipelines.pipeline(
          named: resolvedName,
          bindingCount: 4,
          pushConstantSize: MemoryLayout<LinearQuantPC>.size
        )
        try pipe.dispatch4(
          qVk, wVk, yVk, iqGridVk,
          pushConstants: pc,
          groupCountX: tiledGroupsX,
          groupCountY: tiledGroupsY,
          groupCountZ: tiledGroupsZ,
          writeBindingMask: (1 << 2),
          timingLabel: device.isGPUTimingEnabled
            ? "\(resolvedName)[\(weight.outFeatures)x\(weight.inFeatures)]" : nil
        )
      } else {
        let pipe = try pipelines.pipeline(
          named: resolvedName,
          bindingCount: 3,
          pushConstantSize: MemoryLayout<LinearQuantPC>.size
        )
        try pipe.dispatch3(
          qVk, wVk, yVk,
          pushConstants: pc,
          groupCountX: tiledGroupsX,
          groupCountY: tiledGroupsY,
          groupCountZ: tiledGroupsZ,
          timingLabel: device.isGPUTimingEnabled
            ? "\(resolvedName)[\(weight.outFeatures)x\(weight.inFeatures)]" : nil
        )
      }
      dispatcher.recordDispatch(kernel)
      return true
    }

    // 事前 Q8_1 量子化済み qBuf から非 Q8_0 Shared Expert（Q4_K / Q5_K）の
    // Gate + Up + SiLU-Mul を 1 ディスパッチへ融合し、毎層の sGate/sUp 中間バッファ・
    // Up 分離ディスパッチ・siluMul バリアを完全撤廃する。
    internal func tryFusedSharedGateUpDp4a(
      qBuf: DeviceBuffer,
      rows: Int,
      gate: MatrixWeightView,
      up: MatrixWeightView,
      output: TensorView
    ) throws -> Bool {
      guard device.integerDotProduct4x8Enabled,
        gate.quantFormat == up.quantFormat,
        gate.outFeatures == up.outFeatures,
        gate.inFeatures == up.inFeatures,
        gate.inFeatures >= 256,
        gate.inFeatures.isMultiple(of: 256),
        gate.outFeatures >= 64,
        gate.byteOffset.isMultiple(of: 4),
        up.byteOffset.isMultiple(of: 4),
        output.byteOffset.isMultiple(of: 4)
      else {
        return false
      }
      let pipeName: String
      let kernel: SelectedLinearKernel
      switch gate.quantFormat {
      case .ggmlQ4K:
        pipeName = "linear_q4_k_dp4a_gate_up"
        kernel = .baselineQ4K
      case .ggmlQ5K:
        pipeName = "linear_q5_k_dp4a_gate_up"
        kernel = .baselineQ5K
      default:
        return false
      }
      struct FusedDenseDp4aPC {
        let rows, outFeatures, inFeatures, xOffset, wByteOffset, yOffset, outColStride: UInt32
        let upByteOffset: UInt32
      }
      let colGroups = (gate.outFeatures + 3) / 4
      let tiledColStride = min(colGroups, 32768)
      let tiledGroupsX = UInt32(tiledColStride)
      let tiledGroupsY = UInt32((colGroups + tiledColStride - 1) / tiledColStride)
      let tiledGroupsZ = UInt32((rows + 3) / 4)
      let pc = FusedDenseDp4aPC(
        rows: UInt32(rows),
        outFeatures: UInt32(gate.outFeatures),
        inFeatures: UInt32(gate.inFeatures),
        xOffset: 0,
        wByteOffset: UInt32(gate.byteOffset),
        yOffset: UInt32(output.byteOffset / 4),
        outColStride: UInt32(tiledColStride),
        upByteOffset: UInt32(up.byteOffset)
      )
      let (qVk, gVk, yVk, uVk) = try device.lookupBuffers(
        qBuf, gate.buffer, output.buffer, up.buffer)
      let pipe = try pipelines.pipeline(
        named: pipeName,
        bindingCount: 4,
        pushConstantSize: MemoryLayout<FusedDenseDp4aPC>.size
      )
      try pipe.dispatch4(
        qVk, gVk, yVk, uVk,
        pushConstants: pc,
        groupCountX: tiledGroupsX,
        groupCountY: tiledGroupsY,
        groupCountZ: tiledGroupsZ,
        writeBindingMask: (1 << 2),
        timingLabel: device.isGPUTimingEnabled
          ? "\(pipeName)[\(gate.outFeatures)x\(gate.inFeatures)]" : nil
      )
      dispatcher.recordDispatch(kernel)
      return true
    }

    // 非 Q8_0 Shared Expert（Q4_K / Q5_K）の Gate+Up+SiLU 結果を直接 Q8_1 量子化バッファへ出力し、
    // 次段 sharedDownProj（dp4a 対応時）前の quantize_q8_1 ディスパッチ＋バリア＋FP32 往復を全廃する。
    // 1 WG = 32 列（1 Q8_1 ブロック）のため、SM 飽和（rows * (outFeatures / 32) >= 32 WG）を
    // 満たす場合（MTP seq=2..4 または outFeatures >= 1024）に限定して適用し、
    // seq=1 & outFeatures=512 では 128 WG 飽和する linear_*_dp4a_gate_up を維持する。
    internal func tryFusedSharedGateUpQ81Dp4a(
      qBuf: DeviceBuffer,
      rows: Int,
      gate: MatrixWeightView,
      up: MatrixWeightView,
      down: MatrixWeightView
    ) throws -> DeviceBuffer? {
      guard device.supportsWave32,
        device.integerDotProduct4x8Enabled,
        gate.quantFormat == up.quantFormat,
        gate.outFeatures == up.outFeatures,
        gate.outFeatures >= 32,
        gate.outFeatures.isMultiple(of: 32),
        rows * (gate.outFeatures / 32) >= 16,
        gate.inFeatures == up.inFeatures,
        gate.inFeatures >= 256,
        gate.inFeatures.isMultiple(of: 256),
        gate.byteOffset.isMultiple(of: 4),
        up.byteOffset.isMultiple(of: 4),
        down.inFeatures == gate.outFeatures
      else {
        return nil
      }
      // 次段 sharedDownProj が事前 Q8_1 入力を直接受けられる場合のみ Q8_1 出力を使う。
      let downKernel = try dispatcher.selectLinearKernel(
        rows: rows,
        outFeatures: down.outFeatures,
        inFeatures: down.inFeatures,
        format: down.quantFormat,
        byteOffset: down.byteOffset
      )
      guard
        dp4aLinearKernelName(
          for: downKernel,
          rows: rows,
          outFeatures: down.outFeatures,
          inFeatures: down.inFeatures,
          byteOffset: down.byteOffset,
          isIndirect: false
        ) != nil
      else {
        return nil
      }
      let pipeName: String
      let kernel: SelectedLinearKernel
      switch gate.quantFormat {
      case .ggmlQ4K:
        pipeName = "linear_q4_k_shared_gate_up_q81_dp4a"
        kernel = .baselineQ4K
      case .ggmlQ5K:
        pipeName = "linear_q5_k_shared_gate_up_q81_dp4a"
        kernel = .baselineQ5K
      default:
        return nil
      }
      let qSAct = try device.allocateBuffer(
        bytes: rows * (gate.outFeatures / 32) * 40,
        usage: .storage
      )
      do {
        struct SharedGateUpQ81PC {
          let rows, outFeatures, inFeatures, gateByteOffset, upByteOffset: UInt32
        }
        let pc = SharedGateUpQ81PC(
          rows: UInt32(rows),
          outFeatures: UInt32(gate.outFeatures),
          inFeatures: UInt32(gate.inFeatures),
          gateByteOffset: UInt32(gate.byteOffset),
          upByteOffset: UInt32(up.byteOffset)
        )
        let (qVk, gVk, outVk, uVk) = try device.lookupBuffers(
          qBuf, gate.buffer, qSAct, up.buffer)
        let pipe = try pipelines.pipeline(
          named: pipeName,
          bindingCount: 4,
          pushConstantSize: MemoryLayout<SharedGateUpQ81PC>.size
        )
        try pipe.dispatch4(
          qVk, gVk, outVk, uVk,
          pushConstants: pc,
          groupCountX: UInt32(gate.outFeatures / 32),
          groupCountY: UInt32((rows + 1) / 2),
          writeBindingMask: (1 << 2),
          timingLabel: device.isGPUTimingEnabled
            ? "\(pipeName)[\(gate.outFeatures)x\(gate.inFeatures)]" : nil
        )
        dispatcher.recordDispatch(kernel)
        return qSAct
      } catch {
        device.releaseBuffer(qSAct)
        throw error
      }
    }

    private func coopMatMoEKQuantBaseName(
      for format: QuantFormat,
      outFeatures: Int,
      inFeatures: Int,
      byteOffset: Int,
      expertStride: Int,
      inputByteOffset: Int = 0,
      outputByteOffset: Int = 0
    ) -> String? {
      // エピローグで 128-bit vec4 スキャッタ書き出し（yData4[]）を行うため、
      // outFeatures が 4 の倍数かつ outputByteOffset が 16B 整列であることを全呼び出し元で統一検証する。
      guard device.cooperativeMatrixF16F32Tile16Enabled,
        device.supportsWave32,
        outFeatures.isMultiple(of: 4),
        inputByteOffset.isMultiple(of: 16),
        outputByteOffset.isMultiple(of: 16),
        inFeatures >= 256, inFeatures.isMultiple(of: 256)
      else { return nil }
      switch format {
      case .ggmlQ2K:
        guard byteOffset.isMultiple(of: 4), expertStride.isMultiple(of: 4) else { return nil }
        return "linear_q2_k_moe"
      case .ggmlQ3K:
        return "linear_q3_k_moe"
      case .ggmlQ4K:
        guard byteOffset.isMultiple(of: 16), expertStride.isMultiple(of: 16) else { return nil }
        return "linear_q4_k_moe"
      case .ggmlQ5K:
        guard byteOffset.isMultiple(of: 16), expertStride.isMultiple(of: 16) else { return nil }
        return "linear_q5_k_moe"
      case .ggmlQ6K:
        return "linear_q6_k_moe"
      case .ggmlIQ4XS:
        guard byteOffset.isMultiple(of: 8), expertStride.isMultiple(of: 8) else { return nil }
        return "linear_iq4_xs_moe"
      case .ggmlIQ2XXS:
        return "linear_iq2_xxs_moe"
      case .ggmlIQ2XS:
        return "linear_iq2_xs_moe"
      case .ggmlIQ2S:
        return "linear_iq2_s_moe"
      case .ggmlIQ3XXS:
        return "linear_iq3_xxs_moe"
      case .ggmlIQ3S:
        return "linear_iq3_s_moe"
      case .ggmlMXFP4:
        return "linear_mxfp4_moe"
      case .ggmlNVFP4:
        return "linear_nvfp4_moe"
      default:
        return nil
      }
    }

    private static func usesIQGridBuffer(_ format: QuantFormat) -> Bool {
      switch format {
      case .ggmlIQ1S, .ggmlIQ1M,
        .ggmlIQ2XXS, .ggmlIQ2XS, .ggmlIQ2S, .ggmlIQ3XXS, .ggmlIQ3S:
        return true
      default:
        return false
      }
    }

    private func groupMoETiles16(
      topkPacked: DeviceBuffer,
      seqLen: Int,
      topK: Int,
      numExperts: Int,
      gateGroupsX: UInt32,
      downGroupsX: UInt32 = 1
    ) throws -> (tilesBuf: DeviceBuffer, maxTiles: Int) {
      let totalSlots = seqLen * topK
      // 各アクティブ Expert が最大 1 回の端数タイル（+15/16）しか生まないため、
      // 総タイル数は数学的に min(totalSlots, floor((totalSlots + 15 * numExperts) / 16)) を超えない。
      let maxTiles = min(totalSlots, (totalSlots + 15 * numExperts) / 16)
      let tilesBuf = try device.allocateBuffer(bytes: (maxTiles + 1) * 80, usage: .storage)
      do {
        let (pBuf, tBuf) = try device.lookupBuffers(topkPacked, tilesBuf)
        struct GroupPC {
          let seqLen: UInt32
          let topK: UInt32
          let numExperts: UInt32
          let gateGroupsX: UInt32
          let downGroupsX: UInt32
        }
        let pipe = try pipelines.pipeline(
          named: "moe_group_tiles_16",
          bindingCount: 2,
          pushConstantSize: MemoryLayout<GroupPC>.size
        )
        try pipe.dispatch2(
          pBuf,
          tBuf,
          pushConstants: GroupPC(
            seqLen: UInt32(seqLen),
            topK: UInt32(topK),
            numExperts: UInt32(numExperts),
            gateGroupsX: gateGroupsX,
            downGroupsX: downGroupsX
          ),
          groupCountX: 1,
          writeBindingMask: (1 << 1)
        )
        return (tilesBuf, maxTiles)
      } catch {
        device.releaseBuffer(tilesBuf)
        throw error
      }
    }

    private func groupMoETiles32(
      topkPacked: DeviceBuffer,
      seqLen: Int,
      topK: Int,
      numExperts: Int,
      gateGroupsX: UInt32,
      downGroupsX: UInt32 = 1
    ) throws -> (tilesBuf: DeviceBuffer, maxTiles: Int) {
      let totalSlots = seqLen * topK
      // 各アクティブ Expert が最大 1 回の端数タイル（+31/32）しか生まないため、
      // 総タイル数は数学的に min(totalSlots, floor((totalSlots + 31 * numExperts) / 32)) を超えない。
      let maxTiles = min(totalSlots, (totalSlots + 31 * numExperts) / 32)
      let tilesBuf = try device.allocateBuffer(bytes: (maxTiles + 1) * 144, usage: .storage)
      do {
        let (pBuf, tBuf) = try device.lookupBuffers(topkPacked, tilesBuf)
        struct GroupPC {
          let seqLen: UInt32
          let topK: UInt32
          let numExperts: UInt32
          let gateGroupsX: UInt32
          let downGroupsX: UInt32
        }
        let pipe = try pipelines.pipeline(
          named: "moe_group_tiles_32",
          bindingCount: 2,
          pushConstantSize: MemoryLayout<GroupPC>.size
        )
        try pipe.dispatch2(
          pBuf,
          tBuf,
          pushConstants: GroupPC(
            seqLen: UInt32(seqLen),
            topK: UInt32(topK),
            numExperts: UInt32(numExperts),
            gateGroupsX: gateGroupsX,
            downGroupsX: downGroupsX
          ),
          groupCountX: 1,
          writeBindingMask: (1 << 1)
        )
        return (tilesBuf, maxTiles)
      } catch {
        device.releaseBuffer(tilesBuf)
        throw error
      }
    }

    private func groupMoETiles(
      topkPacked: DeviceBuffer,
      seqLen: Int,
      topK: Int,
      numExperts: Int,
      gateGroupsX: UInt32 = 1,
      downGroupsX: UInt32 = 1
    ) throws -> (tilesBuf: DeviceBuffer, maxTiles: Int) {
      let totalSlots = seqLen * topK
      // 各アクティブ Expert が最大 1 回の端数タイル（+3/4）しか生まないため、
      // 総タイル数は数学的に min(totalSlots, floor((totalSlots + 3 * numExperts) / 4)) を超えない。
      let maxTiles = min(totalSlots, (totalSlots + 3 * numExperts) / 4)
      let tilesBuf = try device.allocateBuffer(bytes: (maxTiles + 1) * 32, usage: .storage)
      do {
        let (pBuf, tBuf) = try device.lookupBuffers(topkPacked, tilesBuf)
        struct GroupPC {
          let seqLen: UInt32
          let topK: UInt32
          let numExperts: UInt32
          let gateGroupsX: UInt32
          let downGroupsX: UInt32
        }
        let pipe = try pipelines.pipeline(
          named: "moe_group_tiles",
          bindingCount: 2,
          pushConstantSize: MemoryLayout<GroupPC>.size
        )
        try pipe.dispatch2(
          pBuf,
          tBuf,
          pushConstants: GroupPC(
            seqLen: UInt32(seqLen),
            topK: UInt32(topK),
            numExperts: UInt32(numExperts),
            gateGroupsX: gateGroupsX,
            downGroupsX: downGroupsX
          ),
          groupCountX: 1,
          writeBindingMask: (1 << 1)
        )
        return (tilesBuf, maxTiles)
      } catch {
        device.releaseBuffer(tilesBuf)
        throw error
      }
    }

    private func groupMoETilesSplit(
      topkPacked: DeviceBuffer,
      seqLen: Int,
      topK: Int,
      numExperts: Int,
      smallThresh: Int,
      smallGateGroupsX: UInt32,
      coopGateGroupsX: UInt32,
      siluGroupsX: UInt32,
      downGroupsX: UInt32,
      useTile32: Bool,
      useDownTile64: Bool
    ) throws -> (
      smallTilesBuf: DeviceBuffer, coopTilesBuf: DeviceBuffer, downTilesBuf: DeviceBuffer
    ) {
      let totalSlots = seqLen * topK
      let coopM = useTile32 ? 32 : 16
      let coopStride = useTile32 ? 36 : 20
      let downM = useDownTile64 ? 64 : coopM
      let downStride = useDownTile64 ? 68 : coopStride

      let maxSmallTiles = min(totalSlots, numExperts)
      let maxCoopTiles = min(totalSlots, (totalSlots + (coopM - 1) * numExperts) / coopM)
      let maxDownTiles = min(totalSlots, (totalSlots + (downM - 1) * numExperts) / downM)

      let smallBuf = try device.allocateBuffer(bytes: (maxSmallTiles + 1) * 32, usage: .storage)
      let coopBuf: DeviceBuffer
      do {
        coopBuf = try device.allocateBuffer(
          bytes: (maxCoopTiles + 1) * coopStride * 4, usage: .storage)
      } catch {
        device.releaseBuffer(smallBuf)
        throw error
      }
      let downBuf: DeviceBuffer
      do {
        downBuf = try device.allocateBuffer(
          bytes: (maxDownTiles + 1) * downStride * 4, usage: .storage)
      } catch {
        device.releaseBuffer(coopBuf)
        device.releaseBuffer(smallBuf)
        throw error
      }

      do {
        let (pVk, sVk, cVk, dVk) = try device.lookupBuffers(
          topkPacked, smallBuf, coopBuf, downBuf)
        struct SplitGroupPC {
          let seqLen: UInt32
          let topK: UInt32
          let numExperts: UInt32
          let smallThresh: UInt32
          let smallGateGroupsX: UInt32
          let coopGateGroupsX: UInt32
          let siluGroupsX: UInt32
          let downGroupsX: UInt32
        }
        let shaderName: String
        if useDownTile64 {
          shaderName = "moe_group_tiles_split_32_d64"
        } else if useTile32 {
          shaderName = "moe_group_tiles_split_32"
        } else {
          shaderName = "moe_group_tiles_split_16"
        }
        let pipe = try pipelines.pipeline(
          named: shaderName,
          bindingCount: 4,
          pushConstantSize: MemoryLayout<SplitGroupPC>.size
        )
        try pipe.dispatch4(
          pVk,
          sVk,
          cVk,
          dVk,
          pushConstants: SplitGroupPC(
            seqLen: UInt32(seqLen),
            topK: UInt32(topK),
            numExperts: UInt32(numExperts),
            smallThresh: UInt32(smallThresh),
            smallGateGroupsX: smallGateGroupsX,
            coopGateGroupsX: coopGateGroupsX,
            siluGroupsX: siluGroupsX,
            downGroupsX: downGroupsX
          ),
          groupCountX: 1,
          writeBindingMask: (1 << 1) | (1 << 2) | (1 << 3)
        )
        return (smallBuf, coopBuf, downBuf)
      } catch {
        device.releaseBuffer(downBuf)
        device.releaseBuffer(coopBuf)
        device.releaseBuffer(smallBuf)
        throw error
      }
    }

    private func siluMulTiles(
      gate: TensorView,
      up: TensorView,
      output: TensorView,
      coopTiles: DeviceBuffer,
      useTile32: Bool
    ) throws {
      let interDim = gate.shape.dimensions[1]
      struct SiluTilesPC {
        let interDim: UInt32
        let gateOffset: UInt32
        let upOffset: UInt32
        let actOffset: UInt32
      }
      let (gVk, uVk, oVk, tVk) = try device.lookupBuffers(
        gate.buffer, up.buffer, output.buffer, coopTiles)
      let useVec4 =
        interDim.isMultiple(of: 4)
        && gate.byteOffset.isMultiple(of: 16)
        && up.byteOffset.isMultiple(of: 16)
        && output.byteOffset.isMultiple(of: 16)
      let pipeName: String
      if useTile32 {
        pipeName = useVec4 ? "silu_mul_tiles_32_vec4" : "silu_mul_tiles_32"
      } else {
        pipeName = useVec4 ? "silu_mul_tiles_16_vec4" : "silu_mul_tiles_16"
      }
      let pipe = try pipelines.pipeline(
        named: pipeName,
        bindingCount: 4,
        pushConstantSize: MemoryLayout<SiluTilesPC>.size
      )
      try pipe.dispatchIndirect(
        buffers: [gVk, uVk, oVk, tVk],
        pushConstants: SiluTilesPC(
          interDim: UInt32(interDim),
          gateOffset: UInt32(gate.byteOffset / 4),
          upOffset: UInt32(up.byteOffset / 4),
          actOffset: UInt32(output.byteOffset / 4)
        ),
        indirectBuffer: tVk,
        indirectOffset: 16,
        writeBindingMask: (1 << 2)
      )
    }

    public func linearIndirectExperts(
      input: TensorView, perSlotInput: Bool, matrix: ExpertMatrix, topkPacked: DeviceBuffer,
      topK: Int, output: TensorView
    ) throws {
      let w = matrix.first
      guard (1...16).contains(topK), topK <= matrix.count,
        input.dtype == .float32, output.dtype == .float32,
        input.shape.rank == 2, output.shape.rank == 2,
        input.shape.dimensions[1] == w.inFeatures,
        output.shape.dimensions[1] == w.outFeatures,
        output.shape.dimensions[0].isMultiple(of: topK)
      else {
        throw VulkanError.invalidDispatch(reason: "間接 GEMV の形状が不正です")
      }
      let totalSlots = output.shape.dimensions[0]
      let seqLen = totalSlots / topK
      let expectedInputRows = perSlotInput ? totalSlots : seqLen
      guard seqLen > 0, totalSlots <= 65535,
        input.shape.dimensions[0] == expectedInputRows,
        topkPacked.byteCount >= seqLen * 8 * topK
      else {
        throw VulkanError.invalidDispatch(reason: "間接 GEMV のバッチ形状または Top-K バッファが不正です")
      }
      let kernel = try dispatcher.selectLinearKernel(
        rows: 1, outFeatures: w.outFeatures, inFeatures: w.inFeatures, format: w.quantFormat,
        byteOffset: w.byteOffset)
      // Prefill（seqLen >= 16）では CoopMat K-Quant カーネルで重み展開を複数行で共有し、
      // quantize_q8_1 ディスパッチ・バリアも排除する。
      // 長文 Prefill（seqLen >= 128）では人気 Expert に 17〜32 トークンが集中するため、
      // 32x64x32 タイルで K-Quant 展開・VRAM 読み出しをさらに最大 2 倍削減する。
      if seqLen >= 16, matrix.count <= 256, totalSlots <= 8192,
        let coopBase = coopMatMoEKQuantBaseName(
          for: w.quantFormat, outFeatures: w.outFeatures, inFeatures: w.inFeatures,
          byteOffset: w.byteOffset, expertStride: matrix.stride,
          inputByteOffset: input.byteOffset, outputByteOffset: output.byteOffset)
      {
        let useTile32 = seqLen >= 128 || totalSlots > 2048
        let groupsX = UInt32((w.outFeatures + 63) / 64)
        let (tilesBuf, _) =
          useTile32
          ? try groupMoETiles32(
            topkPacked: topkPacked, seqLen: seqLen, topK: topK, numExperts: matrix.count,
            gateGroupsX: groupsX)
          : try groupMoETiles16(
            topkPacked: topkPacked, seqLen: seqLen, topK: topK, numExperts: matrix.count,
            gateGroupsX: groupsX)
        defer { device.releaseBuffer(tilesBuf) }
        struct CoopPC {
          let outFeatures, inFeatures, xOffset, wByteOffset: UInt32
          let yOffset, expertStride, inputFlags: UInt32
        }
        let flags: UInt32 = UInt32(topK) | (perSlotInput ? 0x8000_0000 : 0)
        let pc = CoopPC(
          outFeatures: UInt32(w.outFeatures), inFeatures: UInt32(w.inFeatures),
          xOffset: UInt32(input.byteOffset / 4), wByteOffset: UInt32(w.byteOffset),
          yOffset: UInt32(output.byteOffset / 4), expertStride: UInt32(matrix.stride),
          inputFlags: flags)
        let (inVk, wVk, outVk, tilesVk) = try device.lookupBuffers(
          input.buffer, w.buffer, output.buffer, tilesBuf)
        let coopName = coopBase + (useTile32 ? "_coopmat32" : "_coopmat")
        if Self.usesIQGridBuffer(w.quantFormat) {
          let iqGridVk = try device.iqGridVkBuffer()
          let pipe = try pipelines.pipeline(
            named: coopName, bindingCount: 5,
            pushConstantSize: MemoryLayout<CoopPC>.size)
          try pipe.dispatchIndirect(
            buffers: [inVk, wVk, outVk, tilesVk, iqGridVk], pushConstants: pc,
            indirectBuffer: tilesVk, indirectOffset: 4, writeBindingMask: 4)
        } else {
          let pipe = try pipelines.pipeline(
            named: coopName, bindingCount: 4,
            pushConstantSize: MemoryLayout<CoopPC>.size)
          try pipe.dispatchIndirect(
            buffers: [inVk, wVk, outVk, tilesVk], pushConstants: pc,
            indirectBuffer: tilesVk, indirectOffset: 4, writeBindingMask: 4)
        }
        dispatcher.recordDispatch(kernel)
        return
      }
      if let dp4aBase = dp4aLinearKernelName(
        for: kernel, rows: 1, outFeatures: w.outFeatures, inFeatures: w.inFeatures,
        byteOffset: w.byteOffset, expertStride: matrix.stride, isIndirect: true)
      {
        let qBuf = try quantizeInputQ81(input: input, rows: expectedInputRows, inDim: w.inFeatures)
        defer { device.releaseBuffer(qBuf) }
        let groups = (w.outFeatures + 3) / 4
        let width = min(groups, 32768)
        let qRowWords = (w.inFeatures / 32) * 10
        let packedStride: UInt32
        if seqLen == 1 {
          packedStride = perSlotInput ? UInt32(qRowWords) : 0
        } else {
          packedStride =
            UInt32(qRowWords) | (UInt32(topK) << 24) | (perSlotInput ? 0x8000_0000 : 0)
        }
        struct PC {
          let rows, outFeatures, inFeatures, x, weight, y, width, stride, inputStride: UInt32
        }
        let pc = PC(
          rows: 1, outFeatures: UInt32(w.outFeatures), inFeatures: UInt32(w.inFeatures),
          x: 0, weight: UInt32(w.byteOffset), y: UInt32(output.byteOffset / 4),
          width: UInt32(width), stride: UInt32(matrix.stride),
          inputStride: packedStride)
        let useGrouped = seqLen >= 2 && matrix.count <= 256 && totalSlots <= 2048
        if useGrouped {
          let (tilesBuf, maxTiles) = try groupMoETiles(
            topkPacked: topkPacked, seqLen: seqLen, topK: topK, numExperts: matrix.count)
          defer { device.releaseBuffer(tilesBuf) }
          let (qVk, wVk, outVk, tilesVk) = try device.lookupBuffers(
            qBuf, w.buffer, output.buffer, tilesBuf)
          if kernel.usesIQGridBuffer {
            let iqGridVk = try device.iqGridVkBuffer()
            let pipe = try pipelines.pipeline(
              named: dp4aBase + "_grouped_id", bindingCount: 5,
              pushConstantSize: MemoryLayout<PC>.size)
            try pipe.dispatch5(
              qVk, wVk, outVk, tilesVk, iqGridVk, pushConstants: pc, groupCountX: UInt32(width),
              groupCountY: UInt32((groups + width - 1) / width), groupCountZ: UInt32(maxTiles),
              writeBindingMask: 4)
          } else {
            let pipe = try pipelines.pipeline(
              named: dp4aBase + "_grouped_id", bindingCount: 4,
              pushConstantSize: MemoryLayout<PC>.size)
            try pipe.dispatch4(
              qVk, wVk, outVk, tilesVk, pushConstants: pc, groupCountX: UInt32(width),
              groupCountY: UInt32((groups + width - 1) / width), groupCountZ: UInt32(maxTiles),
              writeBindingMask: 4)
          }
        } else {
          let (qVk, wVk, outVk, pkVk) = try device.lookupBuffers(
            qBuf, w.buffer, output.buffer, topkPacked)
          if kernel.usesIQGridBuffer {
            let iqGridVk = try device.iqGridVkBuffer()
            let pipe = try pipelines.pipeline(
              named: dp4aBase + "_id", bindingCount: 5, pushConstantSize: MemoryLayout<PC>.size)
            try pipe.dispatch5(
              qVk, wVk, outVk, pkVk, iqGridVk, pushConstants: pc, groupCountX: UInt32(width),
              groupCountY: UInt32((groups + width - 1) / width), groupCountZ: UInt32(totalSlots),
              writeBindingMask: 4)
          } else {
            let pipe = try pipelines.pipeline(
              named: dp4aBase + "_id", bindingCount: 4, pushConstantSize: MemoryLayout<PC>.size)
            try pipe.dispatch4(
              qVk, wVk, outVk, pkVk, pushConstants: pc, groupCountX: UInt32(width),
              groupCountY: UInt32((groups + width - 1) / width), groupCountZ: UInt32(totalSlots),
              writeBindingMask: 4)
          }
        }
        dispatcher.recordDispatch(kernel)
        return
      }
      let unit = kernel == .baselineF32 ? 4 : 1
      let tile = kernel == .baselineF32 || kernel == .baselineIQ4NL ? 1 : 4
      let groups = (w.outFeatures + tile - 1) / tile
      let width = min(groups, 32768)
      let packedStride: UInt32
      if seqLen == 1 {
        packedStride = perSlotInput ? UInt32(w.inFeatures) : 0
      } else {
        packedStride =
          UInt32(w.inFeatures) | (UInt32(topK) << 24) | (perSlotInput ? 0x8000_0000 : 0)
      }
      struct PC {
        let rows, outFeatures, inFeatures, x, weight, y, width, stride, inputStride: UInt32
      }
      let pc = PC(
        rows: 1, outFeatures: UInt32(w.outFeatures), inFeatures: UInt32(w.inFeatures),
        x: UInt32(input.byteOffset / 4), weight: UInt32(w.byteOffset / unit),
        y: UInt32(output.byteOffset / 4),
        width: UInt32(width), stride: UInt32(matrix.stride / unit),
        inputStride: packedStride)
      let (inVk, wVk, outVk, pkVk) = try device.lookupBuffers(
        input.buffer, w.buffer, output.buffer, topkPacked)
      if kernel.usesIQGridBuffer {
        let iqGridVk = try device.iqGridVkBuffer()
        let pipe = try pipelines.pipeline(
          named: kernel.rawValue + "_id", bindingCount: 5, pushConstantSize: MemoryLayout<PC>.size)
        try pipe.dispatch5(
          inVk, wVk, outVk, pkVk, iqGridVk, pushConstants: pc, groupCountX: UInt32(width),
          groupCountY: UInt32((groups + width - 1) / width), groupCountZ: UInt32(totalSlots),
          writeBindingMask: 4)
      } else {
        let pipe = try pipelines.pipeline(
          named: kernel.rawValue + "_id", bindingCount: 4, pushConstantSize: MemoryLayout<PC>.size)
        try pipe.dispatch4(
          inVk, wVk, outVk, pkVk, pushConstants: pc, groupCountX: UInt32(width),
          groupCountY: UInt32((groups + width - 1) / width), groupCountZ: UInt32(totalSlots),
          writeBindingMask: 4)
      }
      dispatcher.recordDispatch(kernel)
    }

    public func linearIndirectGateUpSiLU(
      input: TensorView, gate: ExpertMatrix, up: ExpertMatrix, topkPacked: DeviceBuffer,
      topK: Int, output: TensorView
    ) throws {
      let gw = gate.first
      let uw = up.first
      guard (1...16).contains(topK), topK <= gate.count, topK <= up.count,
        input.dtype == .float32, output.dtype == .float32,
        input.shape.rank == 2, output.shape.rank == 2,
        gw.inFeatures == uw.inFeatures, gw.outFeatures == uw.outFeatures,
        input.shape.dimensions[1] == gw.inFeatures,
        output.shape.dimensions[1] == gw.outFeatures
      else {
        throw VulkanError.invalidDispatch(reason: "融合間接 Gate/Up の形状が不正です")
      }
      let seqLen = input.shape.dimensions[0]
      let totalSlots = seqLen * topK
      guard seqLen > 0, totalSlots <= 65535,
        output.shape.dimensions[0] == totalSlots,
        topkPacked.byteCount >= seqLen * 8 * topK
      else {
        throw VulkanError.invalidDispatch(reason: "融合間接 Gate/Up のバッチ形状が不正です")
      }
      let gKernel = try dispatcher.selectLinearKernel(
        rows: 1, outFeatures: gw.outFeatures, inFeatures: gw.inFeatures, format: gw.quantFormat,
        byteOffset: gw.byteOffset)
      if seqLen >= 16, gate.count <= 256, totalSlots <= 8192,
        gw.quantFormat == uw.quantFormat,
        let coopBase = coopMatMoEKQuantBaseName(
          for: gw.quantFormat, outFeatures: gw.outFeatures, inFeatures: gw.inFeatures,
          byteOffset: gw.byteOffset, expertStride: gate.stride,
          inputByteOffset: input.byteOffset, outputByteOffset: output.byteOffset),
        coopMatMoEKQuantBaseName(
          for: uw.quantFormat, outFeatures: uw.outFeatures, inFeatures: uw.inFeatures,
          byteOffset: uw.byteOffset, expertStride: up.stride,
          inputByteOffset: input.byteOffset, outputByteOffset: output.byteOffset) != nil
      {
        let useTile32 = seqLen >= 128 || totalSlots > 2048
        let gateGroupsX = UInt32((gw.outFeatures + 63) / 64)
        let (tilesBuf, _) =
          useTile32
          ? try groupMoETiles32(
            topkPacked: topkPacked, seqLen: seqLen, topK: topK, numExperts: gate.count,
            gateGroupsX: gateGroupsX)
          : try groupMoETiles16(
            topkPacked: topkPacked, seqLen: seqLen, topK: topK, numExperts: gate.count,
            gateGroupsX: gateGroupsX)
        defer { device.releaseBuffer(tilesBuf) }
        struct CoopFusedPC {
          let outFeatures, inFeatures, xOffset, wByteOffset: UInt32
          let yOffset, expertStride, inputFlags: UInt32
          let upByteOffset, upExpertStride: UInt32
        }
        let pc = CoopFusedPC(
          outFeatures: UInt32(gw.outFeatures), inFeatures: UInt32(gw.inFeatures),
          xOffset: UInt32(input.byteOffset / 4), wByteOffset: UInt32(gw.byteOffset),
          yOffset: UInt32(output.byteOffset / 4), expertStride: UInt32(gate.stride),
          inputFlags: UInt32(topK),
          upByteOffset: UInt32(uw.byteOffset), upExpertStride: UInt32(up.stride))
        let (inVk, gwVk, outVk, tilesVk, uwVk) = try device.lookupBuffers(
          input.buffer, gw.buffer, output.buffer, tilesBuf, uw.buffer)
        let coopName = coopBase + (useTile32 ? "_gate_up_coopmat32" : "_gate_up_coopmat")
        if Self.usesIQGridBuffer(gw.quantFormat) {
          let iqGridVk = try device.iqGridVkBuffer()
          let pipe = try pipelines.pipeline(
            named: coopName, bindingCount: 6,
            pushConstantSize: MemoryLayout<CoopFusedPC>.size)
          try pipe.dispatchIndirect(
            buffers: [inVk, gwVk, outVk, tilesVk, uwVk, iqGridVk], pushConstants: pc,
            indirectBuffer: tilesVk, indirectOffset: 4, writeBindingMask: 4)
        } else {
          let pipe = try pipelines.pipeline(
            named: coopName, bindingCount: 5,
            pushConstantSize: MemoryLayout<CoopFusedPC>.size)
          try pipe.dispatchIndirect(
            buffers: [inVk, gwVk, outVk, tilesVk, uwVk], pushConstants: pc,
            indirectBuffer: tilesVk, indirectOffset: 4, writeBindingMask: 4)
        }
        dispatcher.recordDispatch(gKernel)
        return
      }
      if gw.quantFormat == uw.quantFormat,
        let dp4aBase = dp4aLinearKernelName(
          for: gKernel, rows: 1, outFeatures: gw.outFeatures, inFeatures: gw.inFeatures,
          byteOffset: gw.byteOffset, expertStride: gate.stride, isIndirect: true),
        dp4aLinearKernelName(
          for: gKernel, rows: 1, outFeatures: uw.outFeatures, inFeatures: uw.inFeatures,
          byteOffset: uw.byteOffset, expertStride: up.stride, isIndirect: true) != nil
      {
        let qBuf = try quantizeInputQ81(input: input, rows: seqLen, inDim: gw.inFeatures)
        defer { device.releaseBuffer(qBuf) }
        let groups = (gw.outFeatures + 3) / 4
        let width = min(groups, 32768)
        let qRowWords = (gw.inFeatures / 32) * 10
        let packedStride: UInt32 = seqLen == 1 ? 0 : (UInt32(qRowWords) | (UInt32(topK) << 24))
        struct FusedPC {
          let rows, outFeatures, inFeatures, x, weight, y, width, stride, inputStride: UInt32
          let upWeight, upStride: UInt32
        }
        let pc = FusedPC(
          rows: 1, outFeatures: UInt32(gw.outFeatures), inFeatures: UInt32(gw.inFeatures),
          x: 0, weight: UInt32(gw.byteOffset), y: UInt32(output.byteOffset / 4),
          width: UInt32(width), stride: UInt32(gate.stride), inputStride: packedStride,
          upWeight: UInt32(uw.byteOffset), upStride: UInt32(up.stride))
        let useGrouped = seqLen >= 2 && gate.count <= 256 && totalSlots <= 2048
        if useGrouped {
          let (tilesBuf, maxTiles) = try groupMoETiles(
            topkPacked: topkPacked, seqLen: seqLen, topK: topK, numExperts: gate.count)
          defer { device.releaseBuffer(tilesBuf) }
          let (qVk, gwVk, outVk, tilesVk, uwVk) = try device.lookupBuffers(
            qBuf, gw.buffer, output.buffer, tilesBuf, uw.buffer)
          if gKernel.usesIQGridBuffer {
            let iqGridVk = try device.iqGridVkBuffer()
            let pipe = try pipelines.pipeline(
              named: dp4aBase + "_gate_up_grouped_id", bindingCount: 6,
              pushConstantSize: MemoryLayout<FusedPC>.size)
            try pipe.dispatch6(
              qVk, gwVk, outVk, tilesVk, uwVk, iqGridVk, pushConstants: pc,
              groupCountX: UInt32(width),
              groupCountY: UInt32((groups + width - 1) / width), groupCountZ: UInt32(maxTiles),
              writeBindingMask: 4)
          } else {
            let pipe = try pipelines.pipeline(
              named: dp4aBase + "_gate_up_grouped_id", bindingCount: 5,
              pushConstantSize: MemoryLayout<FusedPC>.size)
            try pipe.dispatch5(
              qVk, gwVk, outVk, tilesVk, uwVk, pushConstants: pc, groupCountX: UInt32(width),
              groupCountY: UInt32((groups + width - 1) / width), groupCountZ: UInt32(maxTiles),
              writeBindingMask: 4)
          }
        } else {
          let (qVk, gwVk, outVk, pkVk, uwVk) = try device.lookupBuffers(
            qBuf, gw.buffer, output.buffer, topkPacked, uw.buffer)
          if gKernel.usesIQGridBuffer {
            let iqGridVk = try device.iqGridVkBuffer()
            let pipe = try pipelines.pipeline(
              named: dp4aBase + "_gate_up_id", bindingCount: 6,
              pushConstantSize: MemoryLayout<FusedPC>.size)
            try pipe.dispatch6(
              qVk, gwVk, outVk, pkVk, uwVk, iqGridVk, pushConstants: pc,
              groupCountX: UInt32(width),
              groupCountY: UInt32((groups + width - 1) / width), groupCountZ: UInt32(totalSlots),
              writeBindingMask: 4)
          } else {
            let pipe = try pipelines.pipeline(
              named: dp4aBase + "_gate_up_id", bindingCount: 5,
              pushConstantSize: MemoryLayout<FusedPC>.size)
            try pipe.dispatch5(
              qVk, gwVk, outVk, pkVk, uwVk, pushConstants: pc, groupCountX: UInt32(width),
              groupCountY: UInt32((groups + width - 1) / width), groupCountZ: UInt32(totalSlots),
              writeBindingMask: 4)
          }
        }
        dispatcher.recordDispatch(gKernel)
        return
      }
      let gBuf = try allocateTensor(shape: output.shape)
      defer { release(gBuf.buffer) }
      let uBuf = try allocateTensor(shape: output.shape)
      defer { release(uBuf.buffer) }
      try linearIndirectExperts(
        input: input, perSlotInput: false, matrix: gate, topkPacked: topkPacked,
        topK: topK, output: gBuf)
      try linearIndirectExperts(
        input: input, perSlotInput: false, matrix: up, topkPacked: topkPacked,
        topK: topK, output: uBuf)
      try siluMul(gate: gBuf, up: uBuf, output: output)
    }

    public func moeReduceWeightedDevice(
      accum: TensorView, expertOutputs: TensorView, topkPacked: DeviceBuffer, topK: Int
    ) throws {
      guard (1...16).contains(topK), accum.dtype == .float32,
        expertOutputs.dtype == .float32, expertOutputs.byteOffset == 0,
        expertOutputs.shape.rank == 2,
        expertOutputs.shape.dimensions[0].isMultiple(of: topK)
      else {
        throw VulkanError.invalidDispatch(reason: "Expert 合算の形状が不正です")
      }
      let width = expertOutputs.shape.dimensions[1]
      let seqLen = expertOutputs.shape.dimensions[0] / topK
      guard seqLen > 0, width > 0,
        accum.shape.elementCount == seqLen * width,
        topkPacked.byteCount >= seqLen * 8 * topK
      else {
        throw VulkanError.invalidDispatch(reason: "Expert 合算のバッチ形状が不正です")
      }
      struct PC { let k, width, offset: UInt32 }
      let (accVk, outVk, pkVk) = try device.lookupBuffers(
        accum.buffer, expertOutputs.buffer, topkPacked)
      if width.isMultiple(of: 4), accum.byteOffset.isMultiple(of: 16) {
        let width4 = width / 4
        let pipe = try pipelines.pipeline(
          named: "moe_reduce_weighted_id_vec4", bindingCount: 3,
          pushConstantSize: MemoryLayout<PC>.size)
        try pipe.dispatch3(
          accVk,
          outVk,
          pkVk,
          pushConstants: PC(
            k: UInt32(topK), width: UInt32(width4), offset: UInt32(accum.byteOffset / 16)),
          groupCountX: UInt32((width4 + 255) / 256),
          groupCountY: UInt32(seqLen),
          writeBindingMask: 1)
      } else {
        let pipe = try pipelines.pipeline(
          named: "moe_reduce_weighted_id", bindingCount: 3,
          pushConstantSize: MemoryLayout<PC>.size)
        try pipe.dispatch3(
          accVk,
          outVk,
          pkVk,
          pushConstants: PC(
            k: UInt32(topK), width: UInt32(width), offset: UInt32(accum.byteOffset / 4)),
          groupCountX: UInt32((width + 255) / 256),
          groupCountY: UInt32(seqLen),
          writeBindingMask: 1)
      }
    }

    public func forwardIndirectMoERoutedPrefill(
      input: TensorView,
      gate: ExpertMatrix,
      up: ExpertMatrix,
      down: ExpertMatrix,
      topkPacked: DeviceBuffer,
      topK: Int,
      accum: TensorView
    ) throws {
      let seqLen = input.shape.dimensions[0]
      let totalSlots = seqLen * topK
      let gw = gate.first
      let uw = up.first
      let dw = down.first
      let act = try allocateTensor(shape: try TensorShape([totalSlots, gw.outFeatures]))
      defer { release(act.buffer) }

      // Gate と Up をそれぞれ非融合 CoopMat（sB 単独・アキュムレータ 2 個）で並列ディスパッチし、
      // tilesBuf を Gate / Up / Down の 3 射影で 1 回だけ生成して共有する。
      // FUSED_GATE_UP は TILE_M32 時に SMEM > 16 KiB かつ 4 アキュムレータによるレジスタ圧迫で
      // 実効帯域が 55%（IQ4_XS は 41%）まで落ちる一方、非融合経路は 88〜90% の GDDR7 帯域を引き出し、
      // Gate/Up 間のデータ依存も無いためバリアなしでウェーブ末尾を重ねて実行できる。
      if seqLen >= 16, gate.count <= 256, totalSlots <= 8192,
        let gateCoopBase = coopMatMoEKQuantBaseName(
          for: gw.quantFormat, outFeatures: gw.outFeatures, inFeatures: gw.inFeatures,
          byteOffset: gw.byteOffset, expertStride: gate.stride,
          inputByteOffset: input.byteOffset),
        let upCoopBase = coopMatMoEKQuantBaseName(
          for: uw.quantFormat, outFeatures: uw.outFeatures, inFeatures: uw.inFeatures,
          byteOffset: uw.byteOffset, expertStride: up.stride,
          inputByteOffset: input.byteOffset),
        let downCoopBase = coopMatMoEKQuantBaseName(
          for: dw.quantFormat, outFeatures: dw.outFeatures, inFeatures: dw.inFeatures,
          byteOffset: dw.byteOffset, expertStride: down.stride)
      {
        let useTile32 = seqLen >= 128 || totalSlots > 2048
        let tileSuffix = useTile32 ? "_coopmat32" : "_coopmat"
        let useDownTile64 = useTile32 && dw.quantFormat == .ggmlQ6K
        let downTileSuffix = useDownTile64 ? "_coopmat64" : tileSuffix
        let gateGroupsX = UInt32((gw.outFeatures + 63) / 64)
        let downGroupsX = UInt32((dw.outFeatures + 63) / 64)

        let gKernel = try dispatcher.selectLinearKernel(
          rows: 1, outFeatures: gw.outFeatures, inFeatures: gw.inFeatures, format: gw.quantFormat,
          byteOffset: gw.byteOffset)
        let smallGrouped2ColAlign: Int
        switch gw.quantFormat {
        case .ggmlQ4K, .ggmlQ5K: smallGrouped2ColAlign = 16
        case .ggmlIQ4XS: smallGrouped2ColAlign = 8
        case .ggmlIQ2XXS, .ggmlIQ2XS, .ggmlIQ2S, .ggmlIQ3XXS, .ggmlIQ3S:
          // iqDecode8Shfl の完全分岐レス 1-SHFL U16 / 固定 16-bit 連結 U32 は
          // 2B 整列（bOff = 0 または 2、GGML IQ 構造体は全形式 2B 整列）を前提とする。
          smallGrouped2ColAlign = 2
        default: smallGrouped2ColAlign = 0
        }
        let useSmallGrouped2Col =
          smallGrouped2ColAlign > 0
          && gw.quantFormat == uw.quantFormat
          && device.supportsWave32
          && gw.byteOffset.isMultiple(of: smallGrouped2ColAlign)
          && uw.byteOffset.isMultiple(of: smallGrouped2ColAlign)
          && gate.stride.isMultiple(of: smallGrouped2ColAlign)
          && up.stride.isMultiple(of: smallGrouped2ColAlign)
        let guSmallGroups =
          useSmallGrouped2Col ? (gw.outFeatures + 7) / 8 : (gw.outFeatures + 3) / 4
        let smallGateDp4a: String?
        if gw.quantFormat == uw.quantFormat,
          guSmallGroups <= 32768,
          let gateDp4a = dp4aLinearKernelName(
            for: gKernel, rows: 1, outFeatures: gw.outFeatures, inFeatures: gw.inFeatures,
            byteOffset: gw.byteOffset, expertStride: gate.stride, isIndirect: true),
          dp4aLinearKernelName(
            for: gKernel, rows: 1, outFeatures: uw.outFeatures, inFeatures: uw.inFeatures,
            byteOffset: uw.byteOffset, expertStride: up.stride, isIndirect: true) != nil
        {
          smallGateDp4a = gateDp4a
        } else {
          smallGateDp4a = nil
        }

        // 小トークン Expert は融合 dp4a タイルへ逃がして CoopMat16/32 のゼロパディング無駄を排除しつつ、
        // count > smallThresh は非融合 CoopMat（Tensor Core）＋ silu_mul_tiles で処理する。
        // - Q4_K / Q5_K / IQ4_XS の Wave32 2-col 融合カーネル（帯域律速）は smallTiles（8 u32）の
        //   既存 6 行スロットをすべて活用する smallThresh = 6 が最速（2× Q4 pp256 GPU sum -2.12 ms）。
        // - IQ2 / IQ3 系（LUT 参照律速）および非 2-col フォールバックは実機 A/B より smallThresh = 4 が最適。
        let allowSmallSplit = smallGateDp4a != nil
        let smallThresh: Int
        if !allowSmallSplit {
          smallThresh = 0
        } else if useSmallGrouped2Col && !Self.usesIQGridBuffer(gw.quantFormat) {
          smallThresh = 6
        } else {
          smallThresh = 4
        }
        let useSplitGrouping = (smallThresh > 0) || useDownTile64

        struct CoopPC {
          let outFeatures, inFeatures, xOffset, wByteOffset: UInt32
          let yOffset, expertStride, inputFlags: UInt32
        }

        if useSplitGrouping {
          let siluGroupsX = UInt32((gw.outFeatures + 511) / 512)
          let (smallTilesBuf, coopTilesBuf, downTilesBuf) = try groupMoETilesSplit(
            topkPacked: topkPacked,
            seqLen: seqLen,
            topK: topK,
            numExperts: gate.count,
            smallThresh: smallThresh,
            smallGateGroupsX: UInt32(guSmallGroups),
            coopGateGroupsX: gateGroupsX,
            siluGroupsX: siluGroupsX,
            downGroupsX: downGroupsX,
            useTile32: useTile32,
            useDownTile64: useDownTile64
          )
          defer { device.releaseBuffer(downTilesBuf) }

          do {
            defer {
              device.releaseBuffer(coopTilesBuf)
              device.releaseBuffer(smallTilesBuf)
            }
            let qInBuf: DeviceBuffer? =
              (smallThresh > 0)
              ? try quantizeInputQ81(input: input, rows: seqLen, inDim: gw.inFeatures)
              : nil
            defer {
              if let q = qInBuf { device.releaseBuffer(q) }
            }
            let gateOut = try allocateTensor(shape: act.shape)
            defer { release(gateOut.buffer) }
            let upOut = try allocateTensor(shape: act.shape)
            defer { release(upOut.buffer) }

            let (inVk, gwVk, gateOutVk, coopTilesVk, uwVk) = try device.lookupBuffers(
              input.buffer, gw.buffer, gateOut.buffer, coopTilesBuf, uw.buffer)
            let upOutVk = try device.lookupAllocation(for: upOut.buffer).buffer

            let gatePC = CoopPC(
              outFeatures: UInt32(gw.outFeatures), inFeatures: UInt32(gw.inFeatures),
              xOffset: UInt32(input.byteOffset / 4), wByteOffset: UInt32(gw.byteOffset),
              yOffset: UInt32(gateOut.byteOffset / 4), expertStride: UInt32(gate.stride),
              inputFlags: UInt32(topK))
            let gateName = gateCoopBase + tileSuffix
            if Self.usesIQGridBuffer(gw.quantFormat) {
              let iqGridVk = try device.iqGridVkBuffer()
              let gatePipe = try pipelines.pipeline(
                named: gateName, bindingCount: 5,
                pushConstantSize: MemoryLayout<CoopPC>.size)
              try gatePipe.dispatchIndirect(
                buffers: [inVk, gwVk, gateOutVk, coopTilesVk, iqGridVk], pushConstants: gatePC,
                indirectBuffer: coopTilesVk, indirectOffset: 4, writeBindingMask: 4)
            } else {
              let gatePipe = try pipelines.pipeline(
                named: gateName, bindingCount: 4,
                pushConstantSize: MemoryLayout<CoopPC>.size)
              try gatePipe.dispatchIndirect(
                buffers: [inVk, gwVk, gateOutVk, coopTilesVk], pushConstants: gatePC,
                indirectBuffer: coopTilesVk, indirectOffset: 4, writeBindingMask: 4)
            }

            let upPC = CoopPC(
              outFeatures: UInt32(uw.outFeatures), inFeatures: UInt32(uw.inFeatures),
              xOffset: UInt32(input.byteOffset / 4), wByteOffset: UInt32(uw.byteOffset),
              yOffset: UInt32(upOut.byteOffset / 4), expertStride: UInt32(up.stride),
              inputFlags: UInt32(topK))
            let upName = upCoopBase + tileSuffix
            if Self.usesIQGridBuffer(uw.quantFormat) {
              let iqGridVk = try device.iqGridVkBuffer()
              let upPipe = try pipelines.pipeline(
                named: upName, bindingCount: 5,
                pushConstantSize: MemoryLayout<CoopPC>.size)
              try upPipe.dispatchIndirect(
                buffers: [inVk, uwVk, upOutVk, coopTilesVk, iqGridVk], pushConstants: upPC,
                indirectBuffer: coopTilesVk, indirectOffset: 4, writeBindingMask: 4)
            } else {
              let upPipe = try pipelines.pipeline(
                named: upName, bindingCount: 4,
                pushConstantSize: MemoryLayout<CoopPC>.size)
              try upPipe.dispatchIndirect(
                buffers: [inVk, uwVk, upOutVk, coopTilesVk], pushConstants: upPC,
                indirectBuffer: coopTilesVk, indirectOffset: 4, writeBindingMask: 4)
            }

            try siluMulTiles(
              gate: gateOut, up: upOut, output: act, coopTiles: coopTilesBuf, useTile32: useTile32)

            // 小トークン dp4a（ゼロ SMEM・高占有）を CoopMat（15.4 KiB SMEM）と同時実行させると
            // Blackwell の SMEM 割当・L2 キャッシュ競合で大幅な遅延（pp256 +48ms / pp2048 +200ms）が生じるため、
            // siluMulTiles の後ろへ配置し act の WAW ハザードバリアで両フェーズを自動分離する。
            if let gateDp4a = smallGateDp4a, let qBuf = qInBuf {
              let guQRowWords = (gw.inFeatures / 32) * 10
              let guPackedStride: UInt32 = UInt32(guQRowWords) | (UInt32(topK) << 24)
              struct FusedSmallPC {
                let rows, outFeatures, inFeatures, x, weight, y: UInt32
                let width, stride, inputStride, upWeight, upStride: UInt32
              }
              let smallPC = FusedSmallPC(
                rows: 1,
                outFeatures: UInt32(gw.outFeatures),
                inFeatures: UInt32(gw.inFeatures),
                x: 0,
                weight: UInt32(gw.byteOffset),
                y: UInt32(act.byteOffset / 4),
                width: UInt32(guSmallGroups),
                stride: UInt32(gate.stride),
                inputStride: guPackedStride,
                upWeight: UInt32(uw.byteOffset),
                upStride: UInt32(up.stride)
              )
              let (qInVk, actVk, smallTilesVk) = try device.lookupBuffers(
                qBuf, act.buffer, smallTilesBuf)
              if gKernel.usesIQGridBuffer {
                let iqGridVk = try device.iqGridVkBuffer()
                let smallPipeName =
                  useSmallGrouped2Col
                  ? (gateDp4a + "_gate_up_grouped_2col_id")
                  : (gateDp4a + "_gate_up_grouped_id")
                let smallPipe = try pipelines.pipeline(
                  named: smallPipeName, bindingCount: 6,
                  pushConstantSize: MemoryLayout<FusedSmallPC>.size)
                try smallPipe.dispatchIndirect(
                  buffers: [qInVk, gwVk, actVk, smallTilesVk, uwVk, iqGridVk],
                  pushConstants: smallPC,
                  indirectBuffer: smallTilesVk, indirectOffset: 4, writeBindingMask: 4)
              } else {
                let smallPipeName =
                  useSmallGrouped2Col
                  ? (gateDp4a + "_gate_up_grouped_2col_id")
                  : (gateDp4a + "_gate_up_grouped_id")
                let smallPipe = try pipelines.pipeline(
                  named: smallPipeName, bindingCount: 5,
                  pushConstantSize: MemoryLayout<FusedSmallPC>.size)
                try smallPipe.dispatchIndirect(
                  buffers: [qInVk, gwVk, actVk, smallTilesVk, uwVk],
                  pushConstants: smallPC,
                  indirectBuffer: smallTilesVk, indirectOffset: 4, writeBindingMask: 4)
              }
            }
          }

          let out = try allocateTensor(shape: try TensorShape([totalSlots, dw.outFeatures]))
          defer { release(out.buffer) }

          let downPC = CoopPC(
            outFeatures: UInt32(dw.outFeatures), inFeatures: UInt32(dw.inFeatures),
            xOffset: UInt32(act.byteOffset / 4), wByteOffset: UInt32(dw.byteOffset),
            yOffset: UInt32(out.byteOffset / 4), expertStride: UInt32(down.stride),
            inputFlags: UInt32(topK) | 0x8000_0000)
          let (actVk, dwVk, outVk, downTilesVk) = try device.lookupBuffers(
            act.buffer, dw.buffer, out.buffer, downTilesBuf)
          let downName = downCoopBase + downTileSuffix
          if Self.usesIQGridBuffer(dw.quantFormat) {
            let iqGridVk = try device.iqGridVkBuffer()
            let downPipe = try pipelines.pipeline(
              named: downName, bindingCount: 5,
              pushConstantSize: MemoryLayout<CoopPC>.size)
            try downPipe.dispatchIndirect(
              buffers: [actVk, dwVk, outVk, downTilesVk, iqGridVk], pushConstants: downPC,
              indirectBuffer: downTilesVk, indirectOffset: 4, writeBindingMask: 4)
          } else {
            let downPipe = try pipelines.pipeline(
              named: downName, bindingCount: 4,
              pushConstantSize: MemoryLayout<CoopPC>.size)
            try downPipe.dispatchIndirect(
              buffers: [actVk, dwVk, outVk, downTilesVk], pushConstants: downPC,
              indirectBuffer: downTilesVk, indirectOffset: 4, writeBindingMask: 4)
          }

          try moeReduceWeightedDevice(
            accum: accum, expertOutputs: out, topkPacked: topkPacked, topK: topK)
          return
        }

        let (tilesBuf, _) =
          useTile32
          ? try groupMoETiles32(
            topkPacked: topkPacked, seqLen: seqLen, topK: topK, numExperts: gate.count,
            gateGroupsX: gateGroupsX, downGroupsX: downGroupsX)
          : try groupMoETiles16(
            topkPacked: topkPacked, seqLen: seqLen, topK: topK, numExperts: gate.count,
            gateGroupsX: gateGroupsX, downGroupsX: downGroupsX)
        defer { device.releaseBuffer(tilesBuf) }

        // gateOut / upOut は siluMul 完了直後に解放してから out を確保するため、
        // ピーク VRAM 消費量は従来（act + out）より増えない。
        // TILE_M16・TILE_M32 双方で非融合（sB 単独・SMEM 最小・Gate/Up 末尾重複）が融合経路を上回る。
        do {
          let gateOut = try allocateTensor(shape: act.shape)
          defer { release(gateOut.buffer) }
          let upOut = try allocateTensor(shape: act.shape)
          defer { release(upOut.buffer) }

          let (inVk, gwVk, gateOutVk, tilesVk, uwVk) = try device.lookupBuffers(
            input.buffer, gw.buffer, gateOut.buffer, tilesBuf, uw.buffer)
          let upOutVk = try device.lookupAllocation(for: upOut.buffer).buffer

          let gatePC = CoopPC(
            outFeatures: UInt32(gw.outFeatures), inFeatures: UInt32(gw.inFeatures),
            xOffset: UInt32(input.byteOffset / 4), wByteOffset: UInt32(gw.byteOffset),
            yOffset: UInt32(gateOut.byteOffset / 4), expertStride: UInt32(gate.stride),
            inputFlags: UInt32(topK))
          let gateName = gateCoopBase + tileSuffix
          if Self.usesIQGridBuffer(gw.quantFormat) {
            let iqGridVk = try device.iqGridVkBuffer()
            let gatePipe = try pipelines.pipeline(
              named: gateName, bindingCount: 5,
              pushConstantSize: MemoryLayout<CoopPC>.size)
            try gatePipe.dispatchIndirect(
              buffers: [inVk, gwVk, gateOutVk, tilesVk, iqGridVk], pushConstants: gatePC,
              indirectBuffer: tilesVk, indirectOffset: 4, writeBindingMask: 4)
          } else {
            let gatePipe = try pipelines.pipeline(
              named: gateName, bindingCount: 4,
              pushConstantSize: MemoryLayout<CoopPC>.size)
            try gatePipe.dispatchIndirect(
              buffers: [inVk, gwVk, gateOutVk, tilesVk], pushConstants: gatePC,
              indirectBuffer: tilesVk, indirectOffset: 4, writeBindingMask: 4)
          }

          let upPC = CoopPC(
            outFeatures: UInt32(uw.outFeatures), inFeatures: UInt32(uw.inFeatures),
            xOffset: UInt32(input.byteOffset / 4), wByteOffset: UInt32(uw.byteOffset),
            yOffset: UInt32(upOut.byteOffset / 4), expertStride: UInt32(up.stride),
            inputFlags: UInt32(topK))
          let upName = upCoopBase + tileSuffix
          if Self.usesIQGridBuffer(uw.quantFormat) {
            let iqGridVk = try device.iqGridVkBuffer()
            let upPipe = try pipelines.pipeline(
              named: upName, bindingCount: 5,
              pushConstantSize: MemoryLayout<CoopPC>.size)
            try upPipe.dispatchIndirect(
              buffers: [inVk, uwVk, upOutVk, tilesVk, iqGridVk], pushConstants: upPC,
              indirectBuffer: tilesVk, indirectOffset: 4, writeBindingMask: 4)
          } else {
            let upPipe = try pipelines.pipeline(
              named: upName, bindingCount: 4,
              pushConstantSize: MemoryLayout<CoopPC>.size)
            try upPipe.dispatchIndirect(
              buffers: [inVk, uwVk, upOutVk, tilesVk], pushConstants: upPC,
              indirectBuffer: tilesVk, indirectOffset: 4, writeBindingMask: 4)
          }

          try siluMul(gate: gateOut, up: upOut, output: act)
        }

        let out = try allocateTensor(shape: try TensorShape([totalSlots, dw.outFeatures]))
        defer { release(out.buffer) }

        let downPC = CoopPC(
          outFeatures: UInt32(dw.outFeatures), inFeatures: UInt32(dw.inFeatures),
          xOffset: UInt32(act.byteOffset / 4), wByteOffset: UInt32(dw.byteOffset),
          yOffset: UInt32(out.byteOffset / 4), expertStride: UInt32(down.stride),
          inputFlags: UInt32(topK) | 0x8000_0000)
        let (actVk, dwVk, outVk, tilesVk) = try device.lookupBuffers(
          act.buffer, dw.buffer, out.buffer, tilesBuf)
        let downName = downCoopBase + tileSuffix
        if Self.usesIQGridBuffer(dw.quantFormat) {
          let iqGridVk = try device.iqGridVkBuffer()
          let downPipe = try pipelines.pipeline(
            named: downName, bindingCount: 5,
            pushConstantSize: MemoryLayout<CoopPC>.size)
          try downPipe.dispatchIndirect(
            buffers: [actVk, dwVk, outVk, tilesVk, iqGridVk], pushConstants: downPC,
            indirectBuffer: tilesVk, indirectOffset: 16, writeBindingMask: 4)
        } else {
          let downPipe = try pipelines.pipeline(
            named: downName, bindingCount: 4,
            pushConstantSize: MemoryLayout<CoopPC>.size)
          try downPipe.dispatchIndirect(
            buffers: [actVk, dwVk, outVk, tilesVk], pushConstants: downPC,
            indirectBuffer: tilesVk, indirectOffset: 16, writeBindingMask: 4)
        }

        try moeReduceWeightedDevice(
          accum: accum, expertOutputs: out, topkPacked: topkPacked, topK: topK)
        return
      }

      let out = try allocateTensor(shape: try TensorShape([totalSlots, dw.outFeatures]))
      defer { release(out.buffer) }

      // MTP 検証バッチ（seqLen = 2..15）では dp4a 4 行グルーピング経路でも
      // moe_group_tiles を 1 回だけ生成して Gate+Up と Down で tilesBuf を共有し、
      // 40 層分の余剰グルーピングディスパッチ・バッファ確保・フルバリアを半減する。
      let gKernel = try dispatcher.selectLinearKernel(
        rows: 1, outFeatures: gw.outFeatures, inFeatures: gw.inFeatures, format: gw.quantFormat,
        byteOffset: gw.byteOffset)
      let dKernel = try dispatcher.selectLinearKernel(
        rows: 1, outFeatures: dw.outFeatures, inFeatures: dw.inFeatures, format: dw.quantFormat,
        byteOffset: dw.byteOffset)
      if seqLen >= 2, gate.count <= 256, totalSlots <= 2048,
        gw.quantFormat == uw.quantFormat,
        let gateDp4a = dp4aLinearKernelName(
          for: gKernel, rows: 1, outFeatures: gw.outFeatures, inFeatures: gw.inFeatures,
          byteOffset: gw.byteOffset, expertStride: gate.stride, isIndirect: true),
        dp4aLinearKernelName(
          for: gKernel, rows: 1, outFeatures: uw.outFeatures, inFeatures: uw.inFeatures,
          byteOffset: uw.byteOffset, expertStride: up.stride, isIndirect: true) != nil,
        let downDp4a = dp4aLinearKernelName(
          for: dKernel, rows: 1, outFeatures: dw.outFeatures, inFeatures: dw.inFeatures,
          byteOffset: dw.byteOffset, expertStride: down.stride, isIndirect: true)
      {
        let guGroups = (gw.outFeatures + 3) / 4
        let guWidth = min(guGroups, 32768)
        let dGroups = (dw.outFeatures + 3) / 4
        let dWidth = min(dGroups, 32768)
        let useIndirect = (guGroups <= 32768 && dGroups <= 32768)
        let (tilesBuf, maxTiles) = try groupMoETiles(
          topkPacked: topkPacked, seqLen: seqLen, topK: topK, numExperts: gate.count,
          gateGroupsX: UInt32(guWidth), downGroupsX: UInt32(dWidth))
        defer { device.releaseBuffer(tilesBuf) }

        let qInBuf = try quantizeInputQ81(input: input, rows: seqLen, inDim: gw.inFeatures)
        defer { device.releaseBuffer(qInBuf) }
        let guQRowWords = (gw.inFeatures / 32) * 10
        let guPackedStride: UInt32 = UInt32(guQRowWords) | (UInt32(topK) << 24)
        struct FusedPC {
          let rows, outFeatures, inFeatures, x, weight, y: UInt32
          let width, stride, inputStride, upWeight, upStride: UInt32
        }
        let guPC = FusedPC(
          rows: 1, outFeatures: UInt32(gw.outFeatures),
          inFeatures: UInt32(gw.inFeatures),
          x: 0, weight: UInt32(gw.byteOffset), y: UInt32(act.byteOffset / 4),
          width: UInt32(guWidth), stride: UInt32(gate.stride),
          inputStride: guPackedStride,
          upWeight: UInt32(uw.byteOffset), upStride: UInt32(up.stride))
        let (qInVk, gwVk, actVk, tilesVk, uwVk) = try device.lookupBuffers(
          qInBuf, gw.buffer, act.buffer, tilesBuf, uw.buffer)
        if gKernel.usesIQGridBuffer {
          let iqGridVk = try device.iqGridVkBuffer()
          let guPipe = try pipelines.pipeline(
            named: gateDp4a + "_gate_up_grouped_id", bindingCount: 6,
            pushConstantSize: MemoryLayout<FusedPC>.size)
          if useIndirect {
            try guPipe.dispatchIndirect(
              buffers: [qInVk, gwVk, actVk, tilesVk, uwVk, iqGridVk], pushConstants: guPC,
              indirectBuffer: tilesVk, indirectOffset: 4, writeBindingMask: 4)
          } else {
            try guPipe.dispatch6(
              qInVk, gwVk, actVk, tilesVk, uwVk, iqGridVk, pushConstants: guPC,
              groupCountX: UInt32(guWidth),
              groupCountY: UInt32((guGroups + guWidth - 1) / guWidth),
              groupCountZ: UInt32(maxTiles),
              writeBindingMask: 4)
          }
        } else {
          let guPipe = try pipelines.pipeline(
            named: gateDp4a + "_gate_up_grouped_id", bindingCount: 5,
            pushConstantSize: MemoryLayout<FusedPC>.size)
          if useIndirect {
            try guPipe.dispatchIndirect(
              buffers: [qInVk, gwVk, actVk, tilesVk, uwVk], pushConstants: guPC,
              indirectBuffer: tilesVk, indirectOffset: 4, writeBindingMask: 4)
          } else {
            try guPipe.dispatch5(
              qInVk, gwVk, actVk, tilesVk, uwVk, pushConstants: guPC,
              groupCountX: UInt32(guWidth),
              groupCountY: UInt32((guGroups + guWidth - 1) / guWidth),
              groupCountZ: UInt32(maxTiles),
              writeBindingMask: 4)
          }
        }
        dispatcher.recordDispatch(gKernel)

        let qActBuf = try quantizeInputQ81(input: act, rows: totalSlots, inDim: dw.inFeatures)
        defer { device.releaseBuffer(qActBuf) }
        let dQRowWords = (dw.inFeatures / 32) * 10
        let dPackedStride: UInt32 = UInt32(dQRowWords) | (UInt32(topK) << 24) | 0x8000_0000
        struct DownPC {
          let rows, outFeatures, inFeatures, x, weight, y: UInt32
          let width, stride, inputStride: UInt32
        }
        let dPC = DownPC(
          rows: 1, outFeatures: UInt32(dw.outFeatures),
          inFeatures: UInt32(dw.inFeatures),
          x: 0, weight: UInt32(dw.byteOffset), y: UInt32(out.byteOffset / 4),
          width: UInt32(dWidth), stride: UInt32(down.stride),
          inputStride: dPackedStride)
        let (qActVk, dwVk, outVk) = try device.lookupBuffers(
          qActBuf, dw.buffer, out.buffer)
        if dKernel.usesIQGridBuffer {
          let iqGridVk = try device.iqGridVkBuffer()
          let dPipe = try pipelines.pipeline(
            named: downDp4a + "_grouped_id", bindingCount: 5,
            pushConstantSize: MemoryLayout<DownPC>.size)
          if useIndirect {
            try dPipe.dispatchIndirect(
              buffers: [qActVk, dwVk, outVk, tilesVk, iqGridVk], pushConstants: dPC,
              indirectBuffer: tilesVk, indirectOffset: 16, writeBindingMask: 4)
          } else {
            try dPipe.dispatch5(
              qActVk, dwVk, outVk, tilesVk, iqGridVk, pushConstants: dPC,
              groupCountX: UInt32(dWidth),
              groupCountY: UInt32((dGroups + dWidth - 1) / dWidth),
              groupCountZ: UInt32(maxTiles),
              writeBindingMask: 4)
          }
        } else {
          let dPipe = try pipelines.pipeline(
            named: downDp4a + "_grouped_id", bindingCount: 4,
            pushConstantSize: MemoryLayout<DownPC>.size)
          if useIndirect {
            try dPipe.dispatchIndirect(
              buffers: [qActVk, dwVk, outVk, tilesVk], pushConstants: dPC,
              indirectBuffer: tilesVk, indirectOffset: 16, writeBindingMask: 4)
          } else {
            try dPipe.dispatch4(
              qActVk, dwVk, outVk, tilesVk, pushConstants: dPC,
              groupCountX: UInt32(dWidth),
              groupCountY: UInt32((dGroups + dWidth - 1) / dWidth),
              groupCountZ: UInt32(maxTiles),
              writeBindingMask: 4)
          }
        }
        dispatcher.recordDispatch(dKernel)

        try moeReduceWeightedDevice(
          accum: accum, expertOutputs: out, topkPacked: topkPacked, topK: topK)
        return
      }

      try linearIndirectGateUpSiLU(
        input: input, gate: gate, up: up, topkPacked: topkPacked, topK: topK, output: act)
      try linearIndirectExperts(
        input: act, perSlotInput: true, matrix: down, topkPacked: topkPacked, topK: topK,
        output: out)
      try moeReduceWeightedDevice(
        accum: accum, expertOutputs: out, topkPacked: topkPacked, topK: topK)
    }

    public var supportsFastMoEStreaming: Bool {
      device.cooperativeMatrixF16F32Tile16Enabled && device.supportsWave32
    }

    public var supportsOffloadedMoEDecodeBatch: Bool {
      device.integerDotProduct4x8Enabled && device.supportsWave32
    }

    public func uploadContiguousSegments(
      _ segments: [UnsafeRawBufferPointer],
      to buffer: DeviceBuffer,
      offset: Int
    ) throws {
      try device.uploadContiguousSegments(segments, to: buffer, offset: offset)
    }

    public func forwardStreamedMoEMiniBatch(
      input: TensorView,
      gate: ExpertMatrix,
      up: ExpertMatrix,
      down: ExpertMatrix,
      assignmentsByLocalExpert: [[(token: Int, weight: Float)]],
      accum: TensorView
    ) throws -> Bool {
      let localExperts = assignmentsByLocalExpert.count
      guard localExperts > 0, localExperts <= 4096,
        gate.count == localExperts, up.count == localExperts, down.count == localExperts,
        input.dtype == .float32, accum.dtype == .float32,
        input.shape.rank == 2, accum.shape.rank == 2
      else {
        return false
      }
      let seqLen = input.shape.dimensions[0]
      let gw = gate.first
      let uw = up.first
      let dw = down.first
      guard seqLen >= 16,
        input.shape.dimensions[1] == gw.inFeatures,
        gw.inFeatures == uw.inFeatures,
        gw.outFeatures == uw.outFeatures,
        dw.inFeatures == gw.outFeatures,
        accum.shape.dimensions[0] == seqLen,
        accum.shape.dimensions[1] == dw.outFeatures,
        gw.quantFormat == uw.quantFormat,
        let gateCoopBase = coopMatMoEKQuantBaseName(
          for: gw.quantFormat, outFeatures: gw.outFeatures, inFeatures: gw.inFeatures,
          byteOffset: gw.byteOffset, expertStride: gate.stride,
          inputByteOffset: input.byteOffset),
        coopMatMoEKQuantBaseName(
          for: uw.quantFormat, outFeatures: uw.outFeatures, inFeatures: uw.inFeatures,
          byteOffset: uw.byteOffset, expertStride: up.stride,
          inputByteOffset: input.byteOffset) != nil,
        let downCoopBase = coopMatMoEKQuantBaseName(
          for: dw.quantFormat, outFeatures: dw.outFeatures, inFeatures: dw.inFeatures,
          byteOffset: dw.byteOffset, expertStride: down.stride)
      else {
        return false
      }

      // ミニバッチ内で 1 トークンが参照する最大 Expert 数 maxK を算出し、
      // 最小限の [seqLen * maxK, ...] 出力バッファ幅に詰める（未使用スロットは重み 0 でスキップ）。
      var perTokenCount = [Int](repeating: 0, count: seqLen)
      var maxExpertCount = 0
      for assignments in assignmentsByLocalExpert {
        if assignments.count > maxExpertCount {
          maxExpertCount = assignments.count
        }
        for a in assignments {
          guard a.token >= 0, a.token < seqLen else { return false }
          perTokenCount[a.token] += 1
        }
      }
      let maxK = perTokenCount.max() ?? 0
      if maxK == 0 { return true }
      let totalSlots = seqLen * maxK
      guard maxK <= 16, totalSlots <= 8192 else {
        return false
      }

      let useTile32 = maxExpertCount > 16
      let tileM = useTile32 ? 32 : 16
      let tileDescStride = useTile32 ? 36 : 20

      var totalTiles = 0
      for assignments in assignmentsByLocalExpert where !assignments.isEmpty {
        totalTiles += (assignments.count + tileM - 1) / tileM
      }
      if totalTiles == 0 { return true }

      var tileWords = [UInt32](repeating: 0, count: (totalTiles + 1) * tileDescStride)
      tileWords[0] = UInt32(totalTiles)
      // packedRouting の重み領域は 0.0 で初期化しておき、未使用スロットを moe_reduce_weighted_id でスキップする。
      var packedRouting = [UInt32](repeating: 0, count: seqLen * maxK * 2)
      var tokenCursor = [Int](repeating: 0, count: seqLen)

      var tileIdx = 0
      for (localE, assignments) in assignmentsByLocalExpert.enumerated() where !assignments.isEmpty
      {
        var cursor = 0
        while cursor < assignments.count {
          let rCount = min(tileM, assignments.count - cursor)
          let off = (tileIdx + 1) * tileDescStride
          tileWords[off + 0] = UInt32(localE)
          tileWords[off + 1] = UInt32(rCount)
          for r in 0..<rCount {
            let a = assignments[cursor + r]
            let tok = a.token
            let kSlot = tokenCursor[tok]
            tokenCursor[tok] = kSlot + 1
            let flatSlot = tok * maxK + kSlot
            tileWords[off + 2 + r] = UInt32(flatSlot)
            let rBase = tok * (2 * maxK)
            packedRouting[rBase + kSlot] = UInt32(localE)
            packedRouting[rBase + maxK + kSlot] = a.weight.bitPattern
          }
          cursor += rCount
          tileIdx += 1
        }
      }

      let tilesBuf = try device.allocateBuffer(bytes: tileWords.count * 4, usage: .storage)
      defer { device.releaseBuffer(tilesBuf) }
      try tileWords.withUnsafeBytes { try device.upload($0, to: tilesBuf, offset: 0) }

      let packedBuf = try device.allocateBuffer(bytes: packedRouting.count * 4, usage: .storage)
      defer { device.releaseBuffer(packedBuf) }
      try packedRouting.withUnsafeBytes { try device.upload($0, to: packedBuf, offset: 0) }

      let act = try allocateTensor(shape: try TensorShape([totalSlots, gw.outFeatures]))
      defer { release(act.buffer) }
      let out = try allocateTensor(shape: try TensorShape([totalSlots, dw.outFeatures]))
      defer { release(out.buffer) }

      struct CoopFusedPC {
        let outFeatures, inFeatures, xOffset, wByteOffset: UInt32
        let yOffset, expertStride, inputFlags: UInt32
        let upByteOffset, upExpertStride: UInt32
      }
      let fusedPC = CoopFusedPC(
        outFeatures: UInt32(gw.outFeatures), inFeatures: UInt32(gw.inFeatures),
        xOffset: UInt32(input.byteOffset / 4), wByteOffset: UInt32(gw.byteOffset),
        yOffset: UInt32(act.byteOffset / 4), expertStride: UInt32(gate.stride),
        inputFlags: UInt32(maxK),
        upByteOffset: UInt32(uw.byteOffset), upExpertStride: UInt32(up.stride))
      let (inVk, gwVk, actVk, tilesVk, uwVk) = try device.lookupBuffers(
        input.buffer, gw.buffer, act.buffer, tilesBuf, uw.buffer)
      let fusedName = gateCoopBase + (useTile32 ? "_gate_up_coopmat32" : "_gate_up_coopmat")
      if Self.usesIQGridBuffer(gw.quantFormat) {
        let iqGridVk = try device.iqGridVkBuffer()
        let fusedPipe = try pipelines.pipeline(
          named: fusedName, bindingCount: 6,
          pushConstantSize: MemoryLayout<CoopFusedPC>.size)
        try fusedPipe.dispatch6(
          inVk, gwVk, actVk, tilesVk, uwVk, iqGridVk, pushConstants: fusedPC,
          groupCountX: UInt32((gw.outFeatures + 63) / 64),
          groupCountY: 1,
          groupCountZ: UInt32(totalTiles),
          writeBindingMask: 4)
      } else {
        let fusedPipe = try pipelines.pipeline(
          named: fusedName, bindingCount: 5,
          pushConstantSize: MemoryLayout<CoopFusedPC>.size)
        try fusedPipe.dispatch5(
          inVk, gwVk, actVk, tilesVk, uwVk, pushConstants: fusedPC,
          groupCountX: UInt32((gw.outFeatures + 63) / 64),
          groupCountY: 1,
          groupCountZ: UInt32(totalTiles),
          writeBindingMask: 4)
      }

      struct CoopPC {
        let outFeatures, inFeatures, xOffset, wByteOffset: UInt32
        let yOffset, expertStride, inputFlags: UInt32
      }
      let downPC = CoopPC(
        outFeatures: UInt32(dw.outFeatures), inFeatures: UInt32(dw.inFeatures),
        xOffset: UInt32(act.byteOffset / 4), wByteOffset: UInt32(dw.byteOffset),
        yOffset: UInt32(out.byteOffset / 4), expertStride: UInt32(down.stride),
        inputFlags: UInt32(maxK) | 0x8000_0000)
      let (dwVk, outVk) = try device.lookupBuffers(dw.buffer, out.buffer)
      let downName = downCoopBase + (useTile32 ? "_coopmat32" : "_coopmat")
      if Self.usesIQGridBuffer(dw.quantFormat) {
        let iqGridVk = try device.iqGridVkBuffer()
        let downPipe = try pipelines.pipeline(
          named: downName, bindingCount: 5,
          pushConstantSize: MemoryLayout<CoopPC>.size)
        try downPipe.dispatch5(
          actVk, dwVk, outVk, tilesVk, iqGridVk, pushConstants: downPC,
          groupCountX: UInt32((dw.outFeatures + 63) / 64),
          groupCountY: 1,
          groupCountZ: UInt32(totalTiles),
          writeBindingMask: 4)
      } else {
        let downPipe = try pipelines.pipeline(
          named: downName, bindingCount: 4,
          pushConstantSize: MemoryLayout<CoopPC>.size)
        try downPipe.dispatch4(
          actVk, dwVk, outVk, tilesVk, pushConstants: downPC,
          groupCountX: UInt32((dw.outFeatures + 63) / 64),
          groupCountY: 1,
          groupCountZ: UInt32(totalTiles),
          writeBindingMask: 4)
      }

      try moeReduceWeightedDevice(
        accum: accum, expertOutputs: out, topkPacked: packedBuf, topK: maxK)
      return true
    }

    private func moeDecodeQ81FormatPrefix(
      for format: QuantFormat,
      inFeatures: Int,
      byteOffset: Int,
      expertStride: Int
    ) -> String? {
      guard device.integerDotProduct4x8Enabled,
        device.supportsWave32,
        inFeatures >= 256, inFeatures.isMultiple(of: 256)
      else { return nil }
      switch format {
      case .ggmlQ2K:
        guard byteOffset.isMultiple(of: 4), expertStride.isMultiple(of: 4) else { return nil }
        return "q2_k"
      case .ggmlQ3K:
        return "q3_k"
      case .ggmlQ4K:
        guard byteOffset.isMultiple(of: 16), expertStride.isMultiple(of: 16) else { return nil }
        return "q4_k"
      case .ggmlQ5K:
        guard byteOffset.isMultiple(of: 16), expertStride.isMultiple(of: 16) else { return nil }
        return "q5_k"
      case .ggmlQ6K:
        return "q6_k"
      case .ggmlIQ4XS:
        guard byteOffset.isMultiple(of: 4), expertStride.isMultiple(of: 4) else { return nil }
        return "iq4_xs"
      case .ggmlIQ2XXS:
        guard byteOffset.isMultiple(of: 2), expertStride.isMultiple(of: 2) else { return nil }
        return "iq2_xxs"
      case .ggmlIQ2XS:
        guard byteOffset.isMultiple(of: 2), expertStride.isMultiple(of: 2) else { return nil }
        return "iq2_xs"
      case .ggmlIQ2S:
        guard byteOffset.isMultiple(of: 2), expertStride.isMultiple(of: 2) else { return nil }
        return "iq2_s"
      case .ggmlIQ3XXS:
        guard byteOffset.isMultiple(of: 2), expertStride.isMultiple(of: 2) else { return nil }
        return "iq3_xxs"
      case .ggmlIQ3S:
        guard byteOffset.isMultiple(of: 2), expertStride.isMultiple(of: 2) else { return nil }
        return "iq3_s"
      case .ggmlMXFP4:
        return "mxfp4"
      case .ggmlNVFP4:
        return "nvfp4"
      default:
        return nil
      }
    }

    // Decode（seqLen == 1）向け直接 Q8_1 中間接続（gate_up_q81_dp4a -> dp4a_id）。
    // 中間 FP32 act バッファと quantize_q8_1 ディスパッチ・バリアを完全に省く。
    public func linearIndirectGateUpDownQ81Decode(
      input: TensorView,
      gate: ExpertMatrix,
      up: ExpertMatrix,
      down: ExpertMatrix,
      topkPacked: DeviceBuffer,
      topK: Int,
      output: TensorView
    ) throws -> Bool {
      let gw = gate.first
      let uw = up.first
      let dw = down.first
      guard input.dtype == .float32,
        input.shape.dimensions == [1, gw.inFeatures],
        (1...16).contains(topK),
        gw.quantFormat == uw.quantFormat,
        gw.outFeatures == uw.outFeatures,
        gw.outFeatures.isMultiple(of: 32),
        dw.inFeatures == gw.outFeatures,
        output.shape.dimensions == [topK, dw.outFeatures],
        output.byteOffset.isMultiple(of: 4),
        let guFmt = moeDecodeQ81FormatPrefix(
          for: gw.quantFormat, inFeatures: gw.inFeatures,
          byteOffset: gw.byteOffset, expertStride: gate.stride),
        moeDecodeQ81FormatPrefix(
          for: uw.quantFormat, inFeatures: uw.inFeatures,
          byteOffset: uw.byteOffset, expertStride: up.stride) != nil,
        let downFmt = moeDecodeQ81FormatPrefix(
          for: dw.quantFormat, inFeatures: dw.inFeatures,
          byteOffset: dw.byteOffset, expertStride: down.stride)
      else {
        return false
      }
      let qHidden = try quantizeInputQ81(input: input, rows: 1, inDim: gw.inFeatures)
      defer { device.releaseBuffer(qHidden) }
      let qActBytes = topK * (gw.outFeatures / 32) * 40
      let qActBuf = try device.allocateBuffer(bytes: qActBytes, usage: .storage)
      defer { device.releaseBuffer(qActBuf) }

      struct GateUpQ81PC {
        let outFeatures, inFeatures: UInt32
        let gateByteOffset, gateExpertStride: UInt32
        let upByteOffset, upExpertStride: UInt32
      }
      let (qhVk, gwVk, qaVk, pkVk, uwVk) = try device.lookupBuffers(
        qHidden, gw.buffer, qActBuf, topkPacked, uw.buffer)
      let guPC = GateUpQ81PC(
        outFeatures: UInt32(gw.outFeatures),
        inFeatures: UInt32(gw.inFeatures),
        gateByteOffset: UInt32(gw.byteOffset),
        gateExpertStride: UInt32(gate.stride),
        upByteOffset: UInt32(uw.byteOffset),
        upExpertStride: UInt32(up.stride)
      )
      if Self.usesIQGridBuffer(gw.quantFormat) {
        let iqGridVk = try device.iqGridVkBuffer()
        let guPipe = try pipelines.pipeline(
          named: "linear_\(guFmt)_moe_gate_up_q81_dp4a",
          bindingCount: 6,
          pushConstantSize: MemoryLayout<GateUpQ81PC>.size
        )
        try guPipe.dispatch6(
          qhVk, gwVk, qaVk, pkVk, uwVk, iqGridVk,
          pushConstants: guPC,
          groupCountX: UInt32(gw.outFeatures / 32),
          groupCountY: 1,
          groupCountZ: UInt32(topK),
          writeBindingMask: (1 << 2)
        )
      } else {
        let guPipe = try pipelines.pipeline(
          named: "linear_\(guFmt)_moe_gate_up_q81_dp4a",
          bindingCount: 5,
          pushConstantSize: MemoryLayout<GateUpQ81PC>.size
        )
        try guPipe.dispatch5(
          qhVk, gwVk, qaVk, pkVk, uwVk,
          pushConstants: guPC,
          groupCountX: UInt32(gw.outFeatures / 32),
          groupCountY: 1,
          groupCountZ: UInt32(topK),
          writeBindingMask: (1 << 2)
        )
      }

      // Wave 4 相当: 既存の 1 列/ワープ・高並列 linear_<fmt>_dp4a_id へ Q8_1 バッファを直接供給する。
      struct DownIDPC {
        let rows, outFeatures, inFeatures, x, weight, y, width, stride, inputStride: UInt32
      }
      let downGroups = (dw.outFeatures + 3) / 4
      let downWidth = min(downGroups, 32768)
      let downQRowWords = (dw.inFeatures / 32) * 10
      let (qaVk2, dwVk, outVk, pkVk2) = try device.lookupBuffers(
        qActBuf, dw.buffer, output.buffer, topkPacked)
      let dPC = DownIDPC(
        rows: 1,
        outFeatures: UInt32(dw.outFeatures),
        inFeatures: UInt32(dw.inFeatures),
        x: 0,
        weight: UInt32(dw.byteOffset),
        y: UInt32(output.byteOffset / 4),
        width: UInt32(downWidth),
        stride: UInt32(down.stride),
        inputStride: UInt32(downQRowWords)
      )
      if Self.usesIQGridBuffer(dw.quantFormat) {
        let iqGridVk = try device.iqGridVkBuffer()
        let downPipe = try pipelines.pipeline(
          named: "linear_\(downFmt)_dp4a_id",
          bindingCount: 5,
          pushConstantSize: MemoryLayout<DownIDPC>.size
        )
        try downPipe.dispatch5(
          qaVk2, dwVk, outVk, pkVk2, iqGridVk,
          pushConstants: dPC,
          groupCountX: UInt32(downWidth),
          groupCountY: UInt32((downGroups + downWidth - 1) / downWidth),
          groupCountZ: UInt32(topK),
          writeBindingMask: (1 << 2)
        )
      } else {
        let downPipe = try pipelines.pipeline(
          named: "linear_\(downFmt)_dp4a_id",
          bindingCount: 4,
          pushConstantSize: MemoryLayout<DownIDPC>.size
        )
        try downPipe.dispatch4(
          qaVk2, dwVk, outVk, pkVk2,
          pushConstants: dPC,
          groupCountX: UInt32(downWidth),
          groupCountY: UInt32((downGroups + downWidth - 1) / downWidth),
          groupCountZ: UInt32(topK),
          writeBindingMask: (1 << 2)
        )
      }
      return true
    }

    public func forwardIndirectMoEDecode(
      hiddenStates: TensorView,
      routerGate: MatrixWeightView,
      sharedGateProj: MatrixWeightView,
      sharedUpProj: MatrixWeightView,
      sharedDownProj: MatrixWeightView,
      sharedExpertGate: MatrixWeightView,
      routedGate: ExpertMatrix,
      routedUp: ExpertMatrix,
      routedDown: ExpertMatrix,
      topK: Int,
      normalizeWeights: Bool,
      preQuantizedInputQ81: DeviceBuffer? = nil
    ) throws -> TensorView? {
      let gw = routedGate.first
      let uw = routedUp.first
      let dw = routedDown.first
      guard hiddenStates.shape.rank == 2,
        hiddenStates.shape.dimensions[0] == 1,
        (1...16).contains(topK),
        gw.quantFormat == uw.quantFormat,
        gw.outFeatures == uw.outFeatures,
        gw.outFeatures.isMultiple(of: 32),
        dw.inFeatures == gw.outFeatures,
        let guFmt = moeDecodeQ81FormatPrefix(
          for: gw.quantFormat, inFeatures: gw.inFeatures,
          byteOffset: gw.byteOffset, expertStride: routedGate.stride),
        moeDecodeQ81FormatPrefix(
          for: uw.quantFormat, inFeatures: uw.inFeatures,
          byteOffset: uw.byteOffset, expertStride: routedUp.stride) != nil,
        let downFmt = moeDecodeQ81FormatPrefix(
          for: dw.quantFormat, inFeatures: dw.inFeatures,
          byteOffset: dw.byteOffset, expertStride: routedDown.stride)
      else {
        return nil
      }

      let hiddenSize = hiddenStates.shape.dimensions[1]
      let numExperts = routerGate.outFeatures
      let sharedInter = sharedGateProj.outFeatures
      let routedInter = gw.outFeatures

      // Wave 1（全ディスパッチが hiddenStates のみを読む完全独立並列ウェーブ・バリア 0）:
      //   routerGate / sharedGate+Up+SiLU (Q8_0 融合時は sAct を直接出力) / sharedExpertGate / quantize_q8_1(hiddenStates)
      let routerLogits = try allocateTensor(shape: try TensorShape([1, numExperts]))
      defer { release(routerLogits.buffer) }
      let sGateRaw = try allocateTensor(shape: try TensorShape([1, 1]))
      defer { release(sGateRaw.buffer) }
      let sAct = try allocateTensor(shape: try TensorShape([1, sharedInter]))
      defer { release(sAct.buffer) }

      let useFusedSharedGateUp =
        device.supportsWave32
        && sharedGateProj.quantFormat == .ggmlQ80
        && sharedUpProj.quantFormat == .ggmlQ80
        && sharedGateProj.inFeatures == hiddenSize
        && sharedUpProj.inFeatures == hiddenSize
        && sharedUpProj.outFeatures == sharedInter
        && hiddenSize.isMultiple(of: 64)
        && hiddenStates.byteOffset.isMultiple(of: 16)
        && sharedGateProj.byteOffset.isMultiple(of: 4)
        && sharedUpProj.byteOffset.isMultiple(of: 4)
        && sAct.byteOffset.isMultiple(of: 4)

      let useDualRouterSharedGate =
        device.supportsWave32
        && routerGate.quantFormat == .none(.float32)
        && sharedExpertGate.quantFormat == .none(.float32)
        && sharedExpertGate.outFeatures == 1
        && routerGate.inFeatures == hiddenSize
        && sharedExpertGate.inFeatures == hiddenSize
        && hiddenSize >= 16
        && hiddenSize.isMultiple(of: 4)
        && hiddenStates.byteOffset.isMultiple(of: 16)
        && routerGate.byteOffset.isMultiple(of: 16)
        && sharedExpertGate.byteOffset.isMultiple(of: 16)
        && routerLogits.byteOffset.isMultiple(of: 4)
        && sGateRaw.byteOffset.isMultiple(of: 4)
        && numExperts < 32768

      if useDualRouterSharedGate {
        struct DualRouterPC {
          let rows, outFeatures, inFeatures4, xOffset4, wOffset4, yOffset, outColStride: UInt32
          let wSharedOffset4, ySharedOffset: UInt32
        }
        let dualPipe = try pipelines.pipeline(
          named: "linear_f32_vec4_dual",
          bindingCount: 5,
          pushConstantSize: MemoryLayout<DualRouterPC>.size
        )
        let (xVk, rVk, rLogitsVk, sgVk, sRawVk) = try device.lookupBuffers(
          hiddenStates.buffer, routerGate.buffer, routerLogits.buffer,
          sharedExpertGate.buffer, sGateRaw.buffer
        )
        try dualPipe.dispatch5(
          xVk, rVk, rLogitsVk, sgVk, sRawVk,
          pushConstants: DualRouterPC(
            rows: 1,
            outFeatures: UInt32(numExperts),
            inFeatures4: UInt32(hiddenSize / 4),
            xOffset4: UInt32(hiddenStates.byteOffset / 16),
            wOffset4: UInt32(routerGate.byteOffset / 16),
            yOffset: UInt32(routerLogits.byteOffset / 4),
            outColStride: UInt32(numExperts + 1),
            wSharedOffset4: UInt32(sharedExpertGate.byteOffset / 16),
            ySharedOffset: UInt32(sGateRaw.byteOffset / 4)
          ),
          groupCountX: UInt32(numExperts + 1),
          groupCountY: 1,
          groupCountZ: 1,
          writeBindingMask: (1 << 2) | (1 << 4)
        )
      } else {
        try linear(input: hiddenStates, weight: routerGate, output: routerLogits)
      }
      if !useDualRouterSharedGate {
        try linear(input: hiddenStates, weight: sharedExpertGate, output: sGateRaw)
      }
      let qHidden: DeviceBuffer
      let ownsQHidden: Bool
      if let preQ = preQuantizedInputQ81 {
        qHidden = preQ
        ownsQHidden = false
      } else {
        qHidden = try quantizeInputQ81(input: hiddenStates, rows: 1, inDim: hiddenSize)
        ownsQHidden = true
      }
      defer { if ownsQHidden { device.releaseBuffer(qHidden) } }
      var sGateFallback: TensorView? = nil
      var sUpFallback: TensorView? = nil
      var sharedQ81Act: DeviceBuffer? = nil
      defer {
        if let g = sGateFallback { release(g.buffer) }
        if let u = sUpFallback { release(u.buffer) }
        if let q = sharedQ81Act { device.releaseBuffer(q) }
      }
      var sharedActReady = useFusedSharedGateUp
      if useFusedSharedGateUp {
        struct SharedGateUpPC {
          let rows, outFeatures, inFeatures, xOffset, gateByteOffset, upByteOffset, yOffset: UInt32
        }
        let sguPipe = try pipelines.pipeline(
          named: "linear_q8_0_gate_up_silu_1warp",
          bindingCount: 4,
          pushConstantSize: MemoryLayout<SharedGateUpPC>.size
        )
        let (xVk, sgVk, suVk, sActVk) = try device.lookupBuffers(
          hiddenStates.buffer, sharedGateProj.buffer, sharedUpProj.buffer, sAct.buffer
        )
        try sguPipe.dispatch4(
          xVk, sgVk, suVk, sActVk,
          pushConstants: SharedGateUpPC(
            rows: 1,
            outFeatures: UInt32(sharedInter),
            inFeatures: UInt32(hiddenSize),
            xOffset: UInt32(hiddenStates.byteOffset / 4),
            gateByteOffset: UInt32(sharedGateProj.byteOffset),
            upByteOffset: UInt32(sharedUpProj.byteOffset),
            yOffset: UInt32(sAct.byteOffset / 4)
          ),
          groupCountX: UInt32((sharedInter + 3) / 4),
          writeBindingMask: (1 << 3),
          timingLabel: device.isGPUTimingEnabled
            ? "linear_q8_0_gate_up_silu_1warp[\(sharedInter)x\(hiddenSize)]" : nil
        )
      } else if let qSAct = try tryFusedSharedGateUpQ81Dp4a(
        qBuf: qHidden, rows: 1, gate: sharedGateProj, up: sharedUpProj, down: sharedDownProj)
      {
        sharedQ81Act = qSAct
        sharedActReady = true
      } else if try tryFusedSharedGateUpDp4a(
        qBuf: qHidden, rows: 1, gate: sharedGateProj, up: sharedUpProj, output: sAct)
      {
        sharedActReady = true
      } else {
        let sGate = try allocateTensor(shape: try TensorShape([1, sharedInter]))
        sGateFallback = sGate
        let sUp = try allocateTensor(shape: try TensorShape([1, sharedInter]))
        sUpFallback = sUp
        if !(try tryLinearPreQuantizedQ81(
          qBuf: qHidden, rows: 1, weight: sharedGateProj, output: sGate))
        {
          try linear(input: hiddenStates, weight: sharedGateProj, output: sGate)
        }
        if !(try tryLinearPreQuantizedQ81(
          qBuf: qHidden, rows: 1, weight: sharedUpProj, output: sUp))
        {
          try linear(input: hiddenStates, weight: sharedUpProj, output: sUp)
        }
      }

      // Wave 2（バリア 1）:
      //   融合 Shared Gate+Up+SiLU 時は sAct / qSAct が完了済みのため sharedDownProj と moe_topk を並列実行。
      let packed = try allocate(bytes: 8 * topK, usage: .storage)
      defer { release(packed) }
      let sOut = try allocateTensor(shape: hiddenStates.shape)
      defer { release(sOut.buffer) }
      if let qSAct = sharedQ81Act {
        let ran = try tryLinearPreQuantizedQ81(
          qBuf: qSAct, rows: 1, weight: sharedDownProj, output: sOut)
        if !ran {
          try linear(input: sAct, weight: sharedDownProj, output: sOut)
        }
      } else if sharedActReady {
        try linear(input: sAct, weight: sharedDownProj, output: sOut)
      } else if let sGate = sGateFallback, let sUp = sUpFallback {
        try siluMul(gate: sGate, up: sUp, output: sAct)
      }
      try moeRouterTopKDevice(
        logits: routerLogits, topK: topK, normalizeWeights: normalizeWeights, outPacked: packed)

      // Wave 3（バリア 2）: Routed Gate+Up 直接 Q8_1 出力（非融合時のみ sharedDownProj を並列実行）
      let qActBuf = try device.allocateBuffer(
        bytes: topK * (routedInter / 32) * 40, usage: .storage)
      defer { device.releaseBuffer(qActBuf) }

      if !sharedActReady {
        try linear(input: sAct, weight: sharedDownProj, output: sOut)
      }
      struct GateUpQ81PC {
        let outFeatures, inFeatures: UInt32
        let gateByteOffset, gateExpertStride: UInt32
        let upByteOffset, upExpertStride: UInt32
      }
      let (qhVk, gwVk, qaVk, pkVk, uwVk) = try device.lookupBuffers(
        qHidden, gw.buffer, qActBuf, packed, uw.buffer)
      let guPC = GateUpQ81PC(
        outFeatures: UInt32(routedInter),
        inFeatures: UInt32(gw.inFeatures),
        gateByteOffset: UInt32(gw.byteOffset),
        gateExpertStride: UInt32(routedGate.stride),
        upByteOffset: UInt32(uw.byteOffset),
        upExpertStride: UInt32(routedUp.stride)
      )
      if Self.usesIQGridBuffer(gw.quantFormat) {
        let iqGridVk = try device.iqGridVkBuffer()
        let guPipe = try pipelines.pipeline(
          named: "linear_\(guFmt)_moe_gate_up_q81_dp4a",
          bindingCount: 6,
          pushConstantSize: MemoryLayout<GateUpQ81PC>.size
        )
        try guPipe.dispatch6(
          qhVk, gwVk, qaVk, pkVk, uwVk, iqGridVk,
          pushConstants: guPC,
          groupCountX: UInt32(routedInter / 32),
          groupCountY: 1,
          groupCountZ: UInt32(topK),
          writeBindingMask: (1 << 2)
        )
      } else {
        let guPipe = try pipelines.pipeline(
          named: "linear_\(guFmt)_moe_gate_up_q81_dp4a",
          bindingCount: 5,
          pushConstantSize: MemoryLayout<GateUpQ81PC>.size
        )
        try guPipe.dispatch5(
          qhVk, gwVk, qaVk, pkVk, uwVk,
          pushConstants: guPC,
          groupCountX: UInt32(routedInter / 32),
          groupCountY: 1,
          groupCountZ: UInt32(topK),
          writeBindingMask: (1 << 2)
        )
      }

      // Wave 4（Wave32 時: 融合 Down + Shared Sigmoid Scale + Top-K Weighted Reduce を 1 ディスパッチ完結）
      // 40 層分の sigmoidScaleRows・中間 out[topK, hidden]（64 KiB 書込/読込）・Wave4->Wave5 バリア・
      // moe_reduce_weighted_id を完全撤廃し、2 列並列先発行でメモリ遅延を隠蔽する。
      let accumView = try allocateTensor(shape: hiddenStates.shape)
      do {
        if device.supportsWave32,
          sOut.byteOffset.isMultiple(of: 4),
          sGateRaw.byteOffset.isMultiple(of: 4),
          accumView.byteOffset.isMultiple(of: 4)
        {
          struct DownReducePC {
            let outFeatures, inFeatures, topK: UInt32
            let wByteOffset, expertStride, inputStride: UInt32
            let sharedOutOffset, sharedGateOffset, yOffset: UInt32
          }
          let downQRowWords = (dw.inFeatures / 32) * 10
          let (qaVk2, dwVk, pkVk2, sOutVk, sGateVk, yVk) = try device.lookupBuffers(
            qActBuf, dw.buffer, packed, sOut.buffer, sGateRaw.buffer, accumView.buffer
          )
          let drPC = DownReducePC(
            outFeatures: UInt32(dw.outFeatures),
            inFeatures: UInt32(dw.inFeatures),
            topK: UInt32(topK),
            wByteOffset: UInt32(dw.byteOffset),
            expertStride: UInt32(routedDown.stride),
            inputStride: UInt32(downQRowWords),
            sharedOutOffset: UInt32(sOut.byteOffset / 4),
            sharedGateOffset: UInt32(sGateRaw.byteOffset / 4),
            yOffset: UInt32(accumView.byteOffset / 4)
          )
          if Self.usesIQGridBuffer(dw.quantFormat) {
            let iqGridVk = try device.iqGridVkBuffer()
            let downPipe = try pipelines.pipeline(
              named: "linear_\(downFmt)_moe_down_reduce_dp4a",
              bindingCount: 7,
              pushConstantSize: MemoryLayout<DownReducePC>.size
            )
            try downPipe.dispatch7(
              qaVk2, dwVk, pkVk2, sOutVk, sGateVk, yVk, iqGridVk,
              pushConstants: drPC,
              groupCountX: UInt32((dw.outFeatures + 1) / 2),
              writeBindingMask: (1 << 5)
            )
          } else {
            let downPipe = try pipelines.pipeline(
              named: "linear_\(downFmt)_moe_down_reduce_dp4a",
              bindingCount: 6,
              pushConstantSize: MemoryLayout<DownReducePC>.size
            )
            try downPipe.dispatch6(
              qaVk2, dwVk, pkVk2, sOutVk, sGateVk, yVk,
              pushConstants: drPC,
              groupCountX: UInt32((dw.outFeatures + 1) / 2),
              writeBindingMask: (1 << 5)
            )
          }
          return accumView
        }

        // 非 Wave32 環境（Lavapipe 等）向けフォールバック経路（Wave 4 + Wave 5）。
        let out = try allocateTensor(shape: try TensorShape([topK, hiddenSize]))
        defer { release(out.buffer) }
        try sigmoidScaleRows(src: sOut, rowLogits: sGateRaw, dst: accumView)

        struct DownIDPC {
          let rows, outFeatures, inFeatures, x, weight, y, width, stride, inputStride: UInt32
        }
        let downGroups = (dw.outFeatures + 3) / 4
        let downWidth = min(downGroups, 32768)
        let downQRowWords = (dw.inFeatures / 32) * 10
        let (qaVk2, dwVk, outVk, pkVk2) = try device.lookupBuffers(
          qActBuf, dw.buffer, out.buffer, packed)
        let dPC = DownIDPC(
          rows: 1,
          outFeatures: UInt32(dw.outFeatures),
          inFeatures: UInt32(dw.inFeatures),
          x: 0,
          weight: UInt32(dw.byteOffset),
          y: UInt32(out.byteOffset / 4),
          width: UInt32(downWidth),
          stride: UInt32(routedDown.stride),
          inputStride: UInt32(downQRowWords)
        )
        if Self.usesIQGridBuffer(dw.quantFormat) {
          let iqGridVk = try device.iqGridVkBuffer()
          let downPipe = try pipelines.pipeline(
            named: "linear_\(downFmt)_dp4a_id",
            bindingCount: 5,
            pushConstantSize: MemoryLayout<DownIDPC>.size
          )
          try downPipe.dispatch5(
            qaVk2, dwVk, outVk, pkVk2, iqGridVk,
            pushConstants: dPC,
            groupCountX: UInt32(downWidth),
            groupCountY: UInt32((downGroups + downWidth - 1) / downWidth),
            groupCountZ: UInt32(topK),
            writeBindingMask: (1 << 2)
          )
        } else {
          let downPipe = try pipelines.pipeline(
            named: "linear_\(downFmt)_dp4a_id",
            bindingCount: 4,
            pushConstantSize: MemoryLayout<DownIDPC>.size
          )
          try downPipe.dispatch4(
            qaVk2, dwVk, outVk, pkVk2,
            pushConstants: dPC,
            groupCountX: UInt32(downWidth),
            groupCountY: UInt32((downGroups + downWidth - 1) / downWidth),
            groupCountZ: UInt32(topK),
            writeBindingMask: (1 << 2)
          )
        }

        // Wave 5（バリア 4: accumView へ Top-K 重み付き加算）
        try moeReduceWeightedDevice(
          accum: accumView, expertOutputs: out, topkPacked: packed, topK: topK)
        return accumView
      } catch {
        release(accumView.buffer)
        throw error
      }
    }

    public func forwardIndirectMoEBatch4(
      hiddenStates: TensorView,
      routerGate: MatrixWeightView,
      sharedGateProj: MatrixWeightView,
      sharedUpProj: MatrixWeightView,
      sharedDownProj: MatrixWeightView,
      sharedExpertGate: MatrixWeightView,
      routedGate: ExpertMatrix,
      routedUp: ExpertMatrix,
      routedDown: ExpertMatrix,
      topK: Int,
      normalizeWeights: Bool,
      preQuantizedInputQ81: DeviceBuffer? = nil
    ) throws -> TensorView? {
      let seqLen = hiddenStates.shape.dimensions[0]
      let hiddenSize = hiddenStates.shape.dimensions[1]
      let numExperts = routedGate.count
      let sharedInter = sharedGateProj.outFeatures
      let totalSlots = seqLen * topK
      guard hiddenStates.shape.rank == 2,
        (2...4).contains(seqLen),
        (1...16).contains(topK),
        numExperts <= 256,
        totalSlots <= 2048,
        device.supportsWave32
      else {
        return nil
      }

      let gw = routedGate.first
      let uw = routedUp.first
      let dw = routedDown.first
      let gKernel = try dispatcher.selectLinearKernel(
        rows: 1, outFeatures: gw.outFeatures, inFeatures: gw.inFeatures, format: gw.quantFormat,
        byteOffset: gw.byteOffset)
      let dKernel = try dispatcher.selectLinearKernel(
        rows: 1, outFeatures: dw.outFeatures, inFeatures: dw.inFeatures, format: dw.quantFormat,
        byteOffset: dw.byteOffset)
      guard gw.quantFormat == uw.quantFormat,
        let gateDp4a = dp4aLinearKernelName(
          for: gKernel, rows: 1, outFeatures: gw.outFeatures, inFeatures: gw.inFeatures,
          byteOffset: gw.byteOffset, expertStride: routedGate.stride, isIndirect: true),
        dp4aLinearKernelName(
          for: gKernel, rows: 1, outFeatures: uw.outFeatures, inFeatures: uw.inFeatures,
          byteOffset: uw.byteOffset, expertStride: routedUp.stride, isIndirect: true) != nil,
        let downDp4a = dp4aLinearKernelName(
          for: dKernel, rows: 1, outFeatures: dw.outFeatures, inFeatures: dw.inFeatures,
          byteOffset: dw.byteOffset, expertStride: routedDown.stride, isIndirect: true)
      else {
        return nil
      }

      let routerLogits = try allocateTensor(shape: try TensorShape([seqLen, numExperts]))
      defer { release(routerLogits.buffer) }
      let sGateRaw = try allocateTensor(shape: try TensorShape([seqLen, 1]))
      defer { release(sGateRaw.buffer) }
      let sAct = try allocateTensor(shape: try TensorShape([seqLen, sharedInter]))
      defer { release(sAct.buffer) }

      let useDualRouterSharedGate =
        routerGate.quantFormat == .none(.float32)
        && sharedExpertGate.quantFormat == .none(.float32)
        && sharedExpertGate.outFeatures == 1
        && routerGate.inFeatures == hiddenSize
        && sharedExpertGate.inFeatures == hiddenSize
        && hiddenSize >= 16
        && hiddenSize.isMultiple(of: 4)
        && hiddenStates.byteOffset.isMultiple(of: 16)
        && routerGate.byteOffset.isMultiple(of: 16)
        && sharedExpertGate.byteOffset.isMultiple(of: 16)
        && routerLogits.byteOffset.isMultiple(of: 4)
        && sGateRaw.byteOffset.isMultiple(of: 4)
        && numExperts < 32768

      let useFusedSharedGateUp =
        sharedGateProj.quantFormat == .ggmlQ80
        && sharedUpProj.quantFormat == .ggmlQ80
        && sharedGateProj.inFeatures == hiddenSize
        && sharedUpProj.inFeatures == hiddenSize
        && sharedUpProj.outFeatures == sharedInter
        && hiddenSize.isMultiple(of: 64)
        && hiddenStates.byteOffset.isMultiple(of: 16)
        && sharedGateProj.byteOffset.isMultiple(of: 4)
        && sharedUpProj.byteOffset.isMultiple(of: 4)
        && sAct.byteOffset.isMultiple(of: 4)

      guard useDualRouterSharedGate || useFusedSharedGateUp else {
        return nil
      }

      // Wave 1: Dual Router + 融合 Shared Gate+Up+SiLU + quantize_q8_1(hiddenStates) を完全並列実行。
      if useDualRouterSharedGate {
        struct DualRouterPC {
          let rows, outFeatures, inFeatures4, xOffset4, wOffset4, yOffset, outColStride: UInt32
          let wSharedOffset4, ySharedOffset: UInt32
        }
        let dualPipe = try pipelines.pipeline(
          named: "linear_f32_vec4_dual",
          bindingCount: 5,
          pushConstantSize: MemoryLayout<DualRouterPC>.size
        )
        let (xVk, rVk, rLogitsVk, sgVk, sRawVk) = try device.lookupBuffers(
          hiddenStates.buffer, routerGate.buffer, routerLogits.buffer,
          sharedExpertGate.buffer, sGateRaw.buffer
        )
        try dualPipe.dispatch5(
          xVk, rVk, rLogitsVk, sgVk, sRawVk,
          pushConstants: DualRouterPC(
            rows: UInt32(seqLen),
            outFeatures: UInt32(numExperts),
            inFeatures4: UInt32(hiddenSize / 4),
            xOffset4: UInt32(hiddenStates.byteOffset / 16),
            wOffset4: UInt32(routerGate.byteOffset / 16),
            yOffset: UInt32(routerLogits.byteOffset / 4),
            outColStride: UInt32(numExperts + 1),
            wSharedOffset4: UInt32(sharedExpertGate.byteOffset / 16),
            ySharedOffset: UInt32(sGateRaw.byteOffset / 4)
          ),
          groupCountX: UInt32(numExperts + 1),
          groupCountY: 1,
          groupCountZ: 1,
          writeBindingMask: (1 << 2) | (1 << 4)
        )
      } else {
        try linear(input: hiddenStates, weight: routerGate, output: routerLogits)
        try linear(input: hiddenStates, weight: sharedExpertGate, output: sGateRaw)
      }

      let qInBuf: DeviceBuffer
      let ownsQInBuf: Bool
      if let preQ = preQuantizedInputQ81 {
        qInBuf = preQ
        ownsQInBuf = false
      } else {
        qInBuf = try quantizeInputQ81(input: hiddenStates, rows: seqLen, inDim: gw.inFeatures)
        ownsQInBuf = true
      }
      defer { if ownsQInBuf { device.releaseBuffer(qInBuf) } }
      var sGateFallback: TensorView? = nil
      var sUpFallback: TensorView? = nil
      var sharedQ81Act: DeviceBuffer? = nil
      defer {
        if let g = sGateFallback { release(g.buffer) }
        if let u = sUpFallback { release(u.buffer) }
        if let q = sharedQ81Act { device.releaseBuffer(q) }
      }
      var sharedActReady = useFusedSharedGateUp
      if useFusedSharedGateUp {
        struct SharedGateUpPC {
          let rows, outFeatures, inFeatures, xOffset, gateByteOffset, upByteOffset, yOffset: UInt32
        }
        let sguPipe = try pipelines.pipeline(
          named: "linear_q8_0_gate_up_silu_1warp",
          bindingCount: 4,
          pushConstantSize: MemoryLayout<SharedGateUpPC>.size
        )
        let (xVk, sgVk, suVk, sActVk) = try device.lookupBuffers(
          hiddenStates.buffer, sharedGateProj.buffer, sharedUpProj.buffer, sAct.buffer
        )
        try sguPipe.dispatch4(
          xVk, sgVk, suVk, sActVk,
          pushConstants: SharedGateUpPC(
            rows: UInt32(seqLen),
            outFeatures: UInt32(sharedInter),
            inFeatures: UInt32(hiddenSize),
            xOffset: UInt32(hiddenStates.byteOffset / 4),
            gateByteOffset: UInt32(sharedGateProj.byteOffset),
            upByteOffset: UInt32(sharedUpProj.byteOffset),
            yOffset: UInt32(sAct.byteOffset / 4)
          ),
          groupCountX: UInt32((sharedInter + 3) / 4),
          groupCountZ: UInt32((seqLen + 3) / 4),
          writeBindingMask: (1 << 3),
          timingLabel: device.isGPUTimingEnabled
            ? "linear_q8_0_gate_up_silu_1warp[\(sharedInter)x\(hiddenSize)]" : nil
        )
      } else if let qSAct = try tryFusedSharedGateUpQ81Dp4a(
        qBuf: qInBuf, rows: seqLen, gate: sharedGateProj, up: sharedUpProj, down: sharedDownProj)
      {
        sharedQ81Act = qSAct
        sharedActReady = true
      } else if try tryFusedSharedGateUpDp4a(
        qBuf: qInBuf, rows: seqLen, gate: sharedGateProj, up: sharedUpProj, output: sAct)
      {
        sharedActReady = true
      } else {
        let sGate = try allocateTensor(shape: try TensorShape([seqLen, sharedInter]))
        sGateFallback = sGate
        let sUp = try allocateTensor(shape: try TensorShape([seqLen, sharedInter]))
        sUpFallback = sUp
        if !(try tryLinearPreQuantizedQ81(
          qBuf: qInBuf, rows: seqLen, weight: sharedGateProj, output: sGate))
        {
          try linear(input: hiddenStates, weight: sharedGateProj, output: sGate)
        }
        if !(try tryLinearPreQuantizedQ81(
          qBuf: qInBuf, rows: seqLen, weight: sharedUpProj, output: sUp))
        {
          try linear(input: hiddenStates, weight: sharedUpProj, output: sUp)
        }
      }

      // Wave 2: sharedDownProj と moeRouterTopK を並列実行。
      let packed = try allocate(bytes: seqLen * 8 * topK, usage: .storage)
      defer { release(packed) }
      let directGuFmt: String? =
        (gw.outFeatures == uw.outFeatures
          && gw.outFeatures.isMultiple(of: 32)
          && dw.inFeatures == gw.outFeatures
          && moeDecodeQ81FormatPrefix(
            for: uw.quantFormat, inFeatures: uw.inFeatures,
            byteOffset: uw.byteOffset, expertStride: routedUp.stride) != nil)
        ? moeDecodeQ81FormatPrefix(
          for: gw.quantFormat, inFeatures: gw.inFeatures,
          byteOffset: gw.byteOffset, expertStride: routedGate.stride)
        : nil
      let directDownFmt: String? =
        directGuFmt != nil
        ? moeDecodeQ81FormatPrefix(
          for: dw.quantFormat, inFeatures: dw.inFeatures,
          byteOffset: dw.byteOffset, expertStride: routedDown.stride)
        : nil

      let accumView = try allocateTensor(shape: hiddenStates.shape)
      do {
        if let guFmt = directGuFmt,
          let downFmt = directDownFmt,
          sGateRaw.byteOffset.isMultiple(of: 4),
          accumView.byteOffset.isMultiple(of: 4)
        {
          // Phase 24-1: Wave32 MTP 検証バッチ（seq = 2..4）でも seq=1 Decode と完全同一の
          // 4-Wave 直接 Q8_1 Gate+Up + Down+SharedSigmoid+Reduce 経路を使用する。
          // 毎層 4 回（計 160 回/verify）の moe_group_tiles / quantize_q8_1(act) /
          // sigmoidScaleRows / moe_reduce_weighted_id と中間 FP32 バッファ（act / out）を
          // 撤廃し、さらに seq=1 Decode と数値完全一致（ビット一致）も保証する。
          let sOut = try allocateTensor(shape: hiddenStates.shape)
          defer { release(sOut.buffer) }
          if let qSAct = sharedQ81Act {
            let ran = try tryLinearPreQuantizedQ81(
              qBuf: qSAct, rows: seqLen, weight: sharedDownProj, output: sOut)
            if !ran {
              try linear(input: sAct, weight: sharedDownProj, output: sOut)
            }
          } else if sharedActReady {
            try linear(input: sAct, weight: sharedDownProj, output: sOut)
          } else if let sGate = sGateFallback, let sUp = sUpFallback {
            try siluMul(gate: sGate, up: sUp, output: sAct)
          }
          let useBatch4Dedup =
            totalSlots <= 32
            && routerLogits.byteOffset.isMultiple(of: 4)
            && (guFmt == "q4_k" || guFmt == "q5_k" || guFmt == "q6_k" || guFmt == "iq4_xs"
              || guFmt == "iq2_xxs" || guFmt == "iq2_xs" || guFmt == "iq2_s"
              || guFmt == "iq3_xxs" || guFmt == "iq3_s")
            && (downFmt == "q4_k" || downFmt == "q5_k" || downFmt == "q6_k" || downFmt == "iq4_xs"
              || downFmt == "iq2_xxs" || downFmt == "iq2_xs" || downFmt == "iq2_s"
              || downFmt == "iq3_xxs" || downFmt == "iq3_s")

          let dedupBuf: DeviceBuffer?
          if useBatch4Dedup {
            // 16 B ヘッダ + 最大 32 ユニーク Expert × 32 B = 1,040 B
            let dBuf = try device.allocateBuffer(bytes: 1040, usage: .storage)
            dedupBuf = dBuf
            struct TopKDedupPC {
              let seqLen, numExperts, topK, normalizeWeights, logitsOffset: UInt32
            }
            let (lVk, pVk, dVk) = try device.lookupBuffers(routerLogits.buffer, packed, dBuf)
            let topkPipe = try pipelines.pipeline(
              named: "moe_topk_dedup_batch4",
              bindingCount: 3,
              pushConstantSize: MemoryLayout<TopKDedupPC>.size
            )
            try topkPipe.dispatch3(
              lVk, pVk, dVk,
              pushConstants: TopKDedupPC(
                seqLen: UInt32(seqLen),
                numExperts: UInt32(numExperts),
                topK: UInt32(topK),
                normalizeWeights: normalizeWeights ? 1 : 0,
                logitsOffset: UInt32(routerLogits.byteOffset / 4)
              ),
              groupCountX: 1,
              writeBindingMask: (1 << 1) | (1 << 2),
              timingLabel: device.isGPUTimingEnabled ? "moe_topk_dedup_batch4" : nil
            )
          } else {
            dedupBuf = nil
            try moeRouterTopKDevice(
              logits: routerLogits, topK: topK, normalizeWeights: normalizeWeights,
              outPacked: packed
            )
          }
          defer { if let dBuf = dedupBuf { device.releaseBuffer(dBuf) } }

          // Wave 3: Routed Gate+Up+SiLU 直接 Q8_1 出力
          let qActBuf = try device.allocateBuffer(
            bytes: totalSlots * (gw.outFeatures / 32) * 40, usage: .storage)
          defer { device.releaseBuffer(qActBuf) }
          if !sharedActReady {
            try linear(input: sAct, weight: sharedDownProj, output: sOut)
          }
          struct GateUpQ81PC {
            let outFeatures, inFeatures: UInt32
            let gateByteOffset, gateExpertStride: UInt32
            let upByteOffset, upExpertStride: UInt32
          }
          let guPC = GateUpQ81PC(
            outFeatures: UInt32(gw.outFeatures),
            inFeatures: UInt32(gw.inFeatures),
            gateByteOffset: UInt32(gw.byteOffset),
            gateExpertStride: UInt32(routedGate.stride),
            upByteOffset: UInt32(uw.byteOffset),
            upExpertStride: UInt32(routedUp.stride)
          )
          if let dBuf = dedupBuf {
            let (qhVk, gwVk, qaVk, dVk, uwVk) = try device.lookupBuffers(
              qInBuf, gw.buffer, qActBuf, dBuf, uw.buffer)
            let pipeName = "linear_\(guFmt)_moe_gate_up_q81_dp4a_b4"
            if Self.usesIQGridBuffer(gw.quantFormat) {
              let iqGridVk = try device.iqGridVkBuffer()
              let guPipe = try pipelines.pipeline(
                named: pipeName,
                bindingCount: 6,
                pushConstantSize: MemoryLayout<GateUpQ81PC>.size
              )
              try guPipe.dispatch6(
                qhVk, gwVk, qaVk, dVk, uwVk, iqGridVk,
                pushConstants: guPC,
                groupCountX: UInt32(gw.outFeatures / 32),
                groupCountY: UInt32(totalSlots),
                groupCountZ: 1,
                writeBindingMask: (1 << 2),
                timingLabel: device.isGPUTimingEnabled ? pipeName : nil
              )
            } else {
              let guPipe = try pipelines.pipeline(
                named: pipeName,
                bindingCount: 5,
                pushConstantSize: MemoryLayout<GateUpQ81PC>.size
              )
              try guPipe.dispatch5(
                qhVk, gwVk, qaVk, dVk, uwVk,
                pushConstants: guPC,
                groupCountX: UInt32(gw.outFeatures / 32),
                groupCountY: UInt32(totalSlots),
                groupCountZ: 1,
                writeBindingMask: (1 << 2),
                timingLabel: device.isGPUTimingEnabled ? pipeName : nil
              )
            }
          } else {
            let (qhVk, gwVk, qaVk, pkVk, uwVk) = try device.lookupBuffers(
              qInBuf, gw.buffer, qActBuf, packed, uw.buffer)
            if Self.usesIQGridBuffer(gw.quantFormat) {
              let iqGridVk = try device.iqGridVkBuffer()
              let guPipe = try pipelines.pipeline(
                named: "linear_\(guFmt)_moe_gate_up_q81_dp4a",
                bindingCount: 6,
                pushConstantSize: MemoryLayout<GateUpQ81PC>.size
              )
              try guPipe.dispatch6(
                qhVk, gwVk, qaVk, pkVk, uwVk, iqGridVk,
                pushConstants: guPC,
                groupCountX: UInt32(gw.outFeatures / 32),
                groupCountY: UInt32(seqLen),
                groupCountZ: UInt32(topK),
                writeBindingMask: (1 << 2)
              )
            } else {
              let guPipe = try pipelines.pipeline(
                named: "linear_\(guFmt)_moe_gate_up_q81_dp4a",
                bindingCount: 5,
                pushConstantSize: MemoryLayout<GateUpQ81PC>.size
              )
              try guPipe.dispatch5(
                qhVk, gwVk, qaVk, pkVk, uwVk,
                pushConstants: guPC,
                groupCountX: UInt32(gw.outFeatures / 32),
                groupCountY: UInt32(seqLen),
                groupCountZ: UInt32(topK),
                writeBindingMask: (1 << 2)
              )
            }
          }
          dispatcher.recordDispatch(gKernel)

          // Wave 4: 融合 Down + Shared Sigmoid Scale + Top-K Weighted Reduce
          struct DownReducePC {
            let outFeatures, inFeatures, topK: UInt32
            let wByteOffset, expertStride, inputStride: UInt32
            let sharedOutOffset, sharedGateOffset, yOffset: UInt32
          }
          let downQRowWords = (dw.inFeatures / 32) * 10
          if let dBuf = dedupBuf {
            let (qaVk2, dwVk, dVk2, sOutVk, sGateVk, yVk) = try device.lookupBuffers(
              qActBuf, dw.buffer, dBuf, sOut.buffer, sGateRaw.buffer, accumView.buffer
            )
            let drPC = DownReducePC(
              outFeatures: UInt32(dw.outFeatures),
              inFeatures: UInt32(dw.inFeatures),
              topK: UInt32(seqLen),
              wByteOffset: UInt32(dw.byteOffset),
              expertStride: UInt32(routedDown.stride),
              inputStride: UInt32(downQRowWords),
              sharedOutOffset: UInt32(sOut.byteOffset / 4),
              sharedGateOffset: UInt32(sGateRaw.byteOffset / 4),
              yOffset: UInt32(accumView.byteOffset / 4)
            )
            let pipeName = "linear_\(downFmt)_moe_down_reduce_dp4a_b4"
            if Self.usesIQGridBuffer(dw.quantFormat) {
              let iqGridVk = try device.iqGridVkBuffer()
              let downPipe = try pipelines.pipeline(
                named: pipeName,
                bindingCount: 7,
                pushConstantSize: MemoryLayout<DownReducePC>.size
              )
              try downPipe.dispatch7(
                qaVk2, dwVk, dVk2, sOutVk, sGateVk, yVk, iqGridVk,
                pushConstants: drPC,
                groupCountX: UInt32((dw.outFeatures + 1) / 2),
                groupCountY: 1,
                writeBindingMask: (1 << 5),
                timingLabel: device.isGPUTimingEnabled ? pipeName : nil
              )
            } else {
              let downPipe = try pipelines.pipeline(
                named: pipeName,
                bindingCount: 6,
                pushConstantSize: MemoryLayout<DownReducePC>.size
              )
              try downPipe.dispatch6(
                qaVk2, dwVk, dVk2, sOutVk, sGateVk, yVk,
                pushConstants: drPC,
                groupCountX: UInt32((dw.outFeatures + 1) / 2),
                groupCountY: 1,
                writeBindingMask: (1 << 5),
                timingLabel: device.isGPUTimingEnabled ? pipeName : nil
              )
            }
          } else {
            let (qaVk2, dwVk, pkVk2, sOutVk, sGateVk, yVk) = try device.lookupBuffers(
              qActBuf, dw.buffer, packed, sOut.buffer, sGateRaw.buffer, accumView.buffer
            )
            let drPC = DownReducePC(
              outFeatures: UInt32(dw.outFeatures),
              inFeatures: UInt32(dw.inFeatures),
              topK: UInt32(topK),
              wByteOffset: UInt32(dw.byteOffset),
              expertStride: UInt32(routedDown.stride),
              inputStride: UInt32(downQRowWords),
              sharedOutOffset: UInt32(sOut.byteOffset / 4),
              sharedGateOffset: UInt32(sGateRaw.byteOffset / 4),
              yOffset: UInt32(accumView.byteOffset / 4)
            )
            if Self.usesIQGridBuffer(dw.quantFormat) {
              let iqGridVk = try device.iqGridVkBuffer()
              let downPipe = try pipelines.pipeline(
                named: "linear_\(downFmt)_moe_down_reduce_dp4a",
                bindingCount: 7,
                pushConstantSize: MemoryLayout<DownReducePC>.size
              )
              try downPipe.dispatch7(
                qaVk2, dwVk, pkVk2, sOutVk, sGateVk, yVk, iqGridVk,
                pushConstants: drPC,
                groupCountX: UInt32((dw.outFeatures + 1) / 2),
                groupCountY: UInt32(seqLen),
                writeBindingMask: (1 << 5)
              )
            } else {
              let downPipe = try pipelines.pipeline(
                named: "linear_\(downFmt)_moe_down_reduce_dp4a",
                bindingCount: 6,
                pushConstantSize: MemoryLayout<DownReducePC>.size
              )
              try downPipe.dispatch6(
                qaVk2, dwVk, pkVk2, sOutVk, sGateVk, yVk,
                pushConstants: drPC,
                groupCountX: UInt32((dw.outFeatures + 1) / 2),
                groupCountY: UInt32(seqLen),
                writeBindingMask: (1 << 5)
              )
            }
          }
          dispatcher.recordDispatch(dKernel)
          return accumView
        }

        if let qSAct = sharedQ81Act {
          let ran = try tryLinearPreQuantizedQ81(
            qBuf: qSAct, rows: seqLen, weight: sharedDownProj, output: accumView)
          if !ran {
            try linear(input: sAct, weight: sharedDownProj, output: accumView)
          }
        } else if sharedActReady {
          try linear(input: sAct, weight: sharedDownProj, output: accumView)
        } else if let sGate = sGateFallback, let sUp = sUpFallback {
          try siluMul(gate: sGate, up: sUp, output: sAct)
          try linear(input: sAct, weight: sharedDownProj, output: accumView)
        }
        try moeRouterTopKDevice(
          logits: routerLogits, topK: topK, normalizeWeights: normalizeWeights, outPacked: packed)

        // Wave 3: Shared Expert sigmoidScaleRows と moe_group_tiles を並列実行。
        try sigmoidScaleRows(src: accumView, rowLogits: sGateRaw, dst: accumView)
        let guGroups = (gw.outFeatures + 3) / 4
        let guWidth = min(guGroups, 32768)
        let dGroups = (dw.outFeatures + 3) / 4
        let dWidth = min(dGroups, 32768)
        let useIndirect = (guGroups <= 32768 && dGroups <= 32768)
        let (tilesBuf, maxTiles) = try groupMoETiles(
          topkPacked: packed, seqLen: seqLen, topK: topK, numExperts: numExperts,
          gateGroupsX: UInt32(guWidth), downGroupsX: UInt32(dWidth))
        defer { device.releaseBuffer(tilesBuf) }

        // Wave 4: Routed Gate+Up+SiLU (Indirect) -> quantize_q8_1(act) -> Down (Indirect) -> Reduce。
        let act = try allocateTensor(shape: try TensorShape([totalSlots, gw.outFeatures]))
        defer { release(act.buffer) }
        let out = try allocateTensor(shape: try TensorShape([totalSlots, dw.outFeatures]))
        defer { release(out.buffer) }

        let guQRowWords = (gw.inFeatures / 32) * 10
        let guPackedStride: UInt32 = UInt32(guQRowWords) | (UInt32(topK) << 24)
        struct FusedPC {
          let rows, outFeatures, inFeatures, x, weight, y: UInt32
          let width, stride, inputStride, upWeight, upStride: UInt32
        }
        let guPC = FusedPC(
          rows: 1, outFeatures: UInt32(gw.outFeatures),
          inFeatures: UInt32(gw.inFeatures),
          x: 0, weight: UInt32(gw.byteOffset), y: UInt32(act.byteOffset / 4),
          width: UInt32(guWidth), stride: UInt32(routedGate.stride),
          inputStride: guPackedStride,
          upWeight: UInt32(uw.byteOffset), upStride: UInt32(routedUp.stride))
        let (qInVk, gwVk, actVk, tilesVk, uwVk) = try device.lookupBuffers(
          qInBuf, gw.buffer, act.buffer, tilesBuf, uw.buffer)
        if gKernel.usesIQGridBuffer {
          let iqGridVk = try device.iqGridVkBuffer()
          let guPipe = try pipelines.pipeline(
            named: gateDp4a + "_gate_up_grouped_id", bindingCount: 6,
            pushConstantSize: MemoryLayout<FusedPC>.size)
          if useIndirect {
            try guPipe.dispatchIndirect(
              buffers: [qInVk, gwVk, actVk, tilesVk, uwVk, iqGridVk], pushConstants: guPC,
              indirectBuffer: tilesVk, indirectOffset: 4, writeBindingMask: 4)
          } else {
            try guPipe.dispatch6(
              qInVk, gwVk, actVk, tilesVk, uwVk, iqGridVk, pushConstants: guPC,
              groupCountX: UInt32(guWidth),
              groupCountY: UInt32((guGroups + guWidth - 1) / guWidth),
              groupCountZ: UInt32(maxTiles),
              writeBindingMask: 4)
          }
        } else {
          let guPipe = try pipelines.pipeline(
            named: gateDp4a + "_gate_up_grouped_id", bindingCount: 5,
            pushConstantSize: MemoryLayout<FusedPC>.size)
          if useIndirect {
            try guPipe.dispatchIndirect(
              buffers: [qInVk, gwVk, actVk, tilesVk, uwVk], pushConstants: guPC,
              indirectBuffer: tilesVk, indirectOffset: 4, writeBindingMask: 4)
          } else {
            try guPipe.dispatch5(
              qInVk, gwVk, actVk, tilesVk, uwVk, pushConstants: guPC,
              groupCountX: UInt32(guWidth),
              groupCountY: UInt32((guGroups + guWidth - 1) / guWidth),
              groupCountZ: UInt32(maxTiles),
              writeBindingMask: 4)
          }
        }
        dispatcher.recordDispatch(gKernel)

        let qActBuf = try quantizeInputQ81(input: act, rows: totalSlots, inDim: dw.inFeatures)
        defer { device.releaseBuffer(qActBuf) }
        let dQRowWords = (dw.inFeatures / 32) * 10
        let dPackedStride: UInt32 = UInt32(dQRowWords) | (UInt32(topK) << 24) | 0x8000_0000
        struct DownPC {
          let rows, outFeatures, inFeatures, x, weight, y: UInt32
          let width, stride, inputStride: UInt32
        }
        let dPC = DownPC(
          rows: 1, outFeatures: UInt32(dw.outFeatures),
          inFeatures: UInt32(dw.inFeatures),
          x: 0, weight: UInt32(dw.byteOffset), y: UInt32(out.byteOffset / 4),
          width: UInt32(dWidth), stride: UInt32(routedDown.stride),
          inputStride: dPackedStride)
        let (qActVk, dwVk, outVk) = try device.lookupBuffers(
          qActBuf, dw.buffer, out.buffer)
        if dKernel.usesIQGridBuffer {
          let iqGridVk = try device.iqGridVkBuffer()
          let dPipe = try pipelines.pipeline(
            named: downDp4a + "_grouped_id", bindingCount: 5,
            pushConstantSize: MemoryLayout<DownPC>.size)
          if useIndirect {
            try dPipe.dispatchIndirect(
              buffers: [qActVk, dwVk, outVk, tilesVk, iqGridVk], pushConstants: dPC,
              indirectBuffer: tilesVk, indirectOffset: 16, writeBindingMask: 4)
          } else {
            try dPipe.dispatch5(
              qActVk, dwVk, outVk, tilesVk, iqGridVk, pushConstants: dPC,
              groupCountX: UInt32(dWidth),
              groupCountY: UInt32((dGroups + dWidth - 1) / dWidth),
              groupCountZ: UInt32(maxTiles),
              writeBindingMask: 4)
          }
        } else {
          let dPipe = try pipelines.pipeline(
            named: downDp4a + "_grouped_id", bindingCount: 4,
            pushConstantSize: MemoryLayout<DownPC>.size)
          if useIndirect {
            try dPipe.dispatchIndirect(
              buffers: [qActVk, dwVk, outVk, tilesVk], pushConstants: dPC,
              indirectBuffer: tilesVk, indirectOffset: 16, writeBindingMask: 4)
          } else {
            try dPipe.dispatch4(
              qActVk, dwVk, outVk, tilesVk, pushConstants: dPC,
              groupCountX: UInt32(dWidth),
              groupCountY: UInt32((dGroups + dWidth - 1) / dWidth),
              groupCountZ: UInt32(maxTiles),
              writeBindingMask: 4)
          }
        }
        dispatcher.recordDispatch(dKernel)

        try moeReduceWeightedDevice(
          accum: accumView, expertOutputs: out, topkPacked: packed, topK: topK)
        return accumView
      } catch {
        release(accumView.buffer)
        throw error
      }
    }

    public func forwardOffloadedMoEDecode(
      hiddenStates: TensorView,
      sharedGateProj: MatrixWeightView,
      sharedUpProj: MatrixWeightView,
      sharedDownProj: MatrixWeightView,
      sharedExpertGate: MatrixWeightView,
      arenaGroups: [OffloadedArenaMoEGroup]
    ) throws -> TensorView? {
      guard hiddenStates.dtype == .float32,
        hiddenStates.shape.rank == 2,
        hiddenStates.shape.dimensions[0] == 1,
        device.supportsWave32
      else {
        return nil
      }
      let hiddenSize = hiddenStates.shape.dimensions[1]
      let sharedInter = sharedGateProj.outFeatures

      struct ValidatedGroup {
        let group: OffloadedArenaMoEGroup
        let guFmt: String
        let downFmt: String
        let count: Int
        let interSize: Int
      }

      var validated: [ValidatedGroup] = []
      validated.reserveCapacity(arenaGroups.count)
      for group in arenaGroups {
        let m = group.localExpertIndices.count
        let gw = group.gate.first
        let uw = group.up.first
        let dw = group.down.first
        guard (1...16).contains(m),
          group.weights.count == m,
          gw.inFeatures == hiddenSize,
          uw.inFeatures == hiddenSize,
          gw.quantFormat == uw.quantFormat,
          gw.outFeatures == uw.outFeatures,
          gw.outFeatures.isMultiple(of: 32),
          dw.inFeatures == gw.outFeatures,
          dw.outFeatures == hiddenSize,
          group.localExpertIndices.allSatisfy({ $0 >= 0 && $0 < group.gate.count }),
          let guFmt = moeDecodeQ81FormatPrefix(
            for: gw.quantFormat, inFeatures: gw.inFeatures,
            byteOffset: gw.byteOffset, expertStride: group.gate.stride),
          moeDecodeQ81FormatPrefix(
            for: uw.quantFormat, inFeatures: uw.inFeatures,
            byteOffset: uw.byteOffset, expertStride: group.up.stride) != nil,
          let downFmt = moeDecodeQ81FormatPrefix(
            for: dw.quantFormat, inFeatures: dw.inFeatures,
            byteOffset: dw.byteOffset, expertStride: group.down.stride)
        else {
          return nil
        }
        validated.append(
          ValidatedGroup(
            group: group,
            guFmt: guFmt,
            downFmt: downFmt,
            count: m,
            interSize: gw.outFeatures
          )
        )
      }

      // Wave 1: 融合 Shared Gate+Up+SiLU + sharedExpertGate + 単一 quantize_q8_1(hiddenStates)
      let sGateRaw = try allocateTensor(shape: try TensorShape([1, 1]))
      defer { release(sGateRaw.buffer) }
      let sAct = try allocateTensor(shape: try TensorShape([1, sharedInter]))
      defer { release(sAct.buffer) }

      let useFusedSharedGateUp =
        sharedGateProj.quantFormat == .ggmlQ80
        && sharedUpProj.quantFormat == .ggmlQ80
        && sharedGateProj.inFeatures == hiddenSize
        && sharedUpProj.inFeatures == hiddenSize
        && sharedUpProj.outFeatures == sharedInter
        && hiddenSize.isMultiple(of: 64)
        && hiddenStates.byteOffset.isMultiple(of: 16)
        && sharedGateProj.byteOffset.isMultiple(of: 4)
        && sharedUpProj.byteOffset.isMultiple(of: 4)
        && sAct.byteOffset.isMultiple(of: 4)

      var sGateFallback: TensorView? = nil
      var sUpFallback: TensorView? = nil
      defer {
        if let g = sGateFallback { release(g.buffer) }
        if let u = sUpFallback { release(u.buffer) }
      }

      if useFusedSharedGateUp {
        struct SharedGateUpPC {
          let rows, outFeatures, inFeatures, xOffset, gateByteOffset, upByteOffset, yOffset: UInt32
        }
        let sguPipe = try pipelines.pipeline(
          named: "linear_q8_0_gate_up_silu_1warp",
          bindingCount: 4,
          pushConstantSize: MemoryLayout<SharedGateUpPC>.size
        )
        let (xVk, sgVk, suVk, sActVk) = try device.lookupBuffers(
          hiddenStates.buffer, sharedGateProj.buffer, sharedUpProj.buffer, sAct.buffer
        )
        try sguPipe.dispatch4(
          xVk, sgVk, suVk, sActVk,
          pushConstants: SharedGateUpPC(
            rows: 1,
            outFeatures: UInt32(sharedInter),
            inFeatures: UInt32(hiddenSize),
            xOffset: UInt32(hiddenStates.byteOffset / 4),
            gateByteOffset: UInt32(sharedGateProj.byteOffset),
            upByteOffset: UInt32(sharedUpProj.byteOffset),
            yOffset: UInt32(sAct.byteOffset / 4)
          ),
          groupCountX: UInt32((sharedInter + 3) / 4),
          writeBindingMask: (1 << 3),
          timingLabel: device.isGPUTimingEnabled
            ? "linear_q8_0_gate_up_silu_1warp[\(sharedInter)x\(hiddenSize)]" : nil
        )
      } else {
        let sGate = try allocateTensor(shape: try TensorShape([1, sharedInter]))
        sGateFallback = sGate
        let sUp = try allocateTensor(shape: try TensorShape([1, sharedInter]))
        sUpFallback = sUp
        try linear(input: hiddenStates, weight: sharedGateProj, output: sGate)
        try linear(input: hiddenStates, weight: sharedUpProj, output: sUp)
      }
      try linear(input: hiddenStates, weight: sharedExpertGate, output: sGateRaw)

      var qHiddenOpt: DeviceBuffer? = nil
      var packedBufs: [DeviceBuffer] = []
      var qActBufs: [DeviceBuffer] = []
      defer {
        if let qh = qHiddenOpt { device.releaseBuffer(qh) }
        for b in packedBufs { device.releaseBuffer(b) }
        for b in qActBufs { device.releaseBuffer(b) }
      }

      if !validated.isEmpty {
        qHiddenOpt = try quantizeInputQ81(input: hiddenStates, rows: 1, inDim: hiddenSize)
        packedBufs.reserveCapacity(validated.count)
        qActBufs.reserveCapacity(validated.count)
        for v in validated {
          var words = [UInt32](repeating: 0, count: v.count * 2)
          for j in 0..<v.count {
            words[j] = UInt32(v.group.localExpertIndices[j])
            words[v.count + j] = v.group.weights[j].bitPattern
          }
          let pBuf = try device.allocateBuffer(bytes: words.count * 4, usage: .storage)
          packedBufs.append(pBuf)
          try words.withUnsafeBytes { try device.upload($0, to: pBuf, offset: 0) }
          let qaBuf = try device.allocateBuffer(
            bytes: v.count * (v.interSize / 32) * 40,
            usage: .storage
          )
          qActBufs.append(qaBuf)
        }
      }

      // Wave 2: sharedDownProj と全アリーナの Routed Gate+Up 直接 Q8_1 出力を並列実行
      let sOut = try allocateTensor(shape: hiddenStates.shape)
      defer { release(sOut.buffer) }
      if !useFusedSharedGateUp, let sGate = sGateFallback, let sUp = sUpFallback {
        try siluMul(gate: sGate, up: sUp, output: sAct)
      }
      try linear(input: sAct, weight: sharedDownProj, output: sOut)

      if let qHidden = qHiddenOpt {
        struct GateUpQ81PC {
          let outFeatures, inFeatures: UInt32
          let gateByteOffset, gateExpertStride: UInt32
          let upByteOffset, upExpertStride: UInt32
        }
        for (idx, v) in validated.enumerated() {
          let gw = v.group.gate.first
          let uw = v.group.up.first
          let (qhVk, gwVk, qaVk, pkVk, uwVk) = try device.lookupBuffers(
            qHidden, gw.buffer, qActBufs[idx], packedBufs[idx], uw.buffer
          )
          let guPC = GateUpQ81PC(
            outFeatures: UInt32(v.interSize),
            inFeatures: UInt32(hiddenSize),
            gateByteOffset: UInt32(gw.byteOffset),
            gateExpertStride: UInt32(v.group.gate.stride),
            upByteOffset: UInt32(uw.byteOffset),
            upExpertStride: UInt32(v.group.up.stride)
          )
          if Self.usesIQGridBuffer(gw.quantFormat) {
            let iqGridVk = try device.iqGridVkBuffer()
            let guPipe = try pipelines.pipeline(
              named: "linear_\(v.guFmt)_moe_gate_up_q81_dp4a",
              bindingCount: 6,
              pushConstantSize: MemoryLayout<GateUpQ81PC>.size
            )
            try guPipe.dispatch6(
              qhVk, gwVk, qaVk, pkVk, uwVk, iqGridVk,
              pushConstants: guPC,
              groupCountX: UInt32(v.interSize / 32),
              groupCountY: 1,
              groupCountZ: UInt32(v.count),
              writeBindingMask: (1 << 2)
            )
          } else {
            let guPipe = try pipelines.pipeline(
              named: "linear_\(v.guFmt)_moe_gate_up_q81_dp4a",
              bindingCount: 5,
              pushConstantSize: MemoryLayout<GateUpQ81PC>.size
            )
            try guPipe.dispatch5(
              qhVk, gwVk, qaVk, pkVk, uwVk,
              pushConstants: guPC,
              groupCountX: UInt32(v.interSize / 32),
              groupCountY: 1,
              groupCountZ: UInt32(v.count),
              writeBindingMask: (1 << 2)
            )
          }
        }
      }

      // Wave 3: 先頭アリーナグループで Shared Sigmoid Scale + Routed Down + Reduce を 1 ディスパッチ統合
      let accumView = try allocateTensor(shape: hiddenStates.shape)
      do {
        guard !validated.isEmpty,
          sOut.byteOffset.isMultiple(of: 4),
          sGateRaw.byteOffset.isMultiple(of: 4),
          accumView.byteOffset.isMultiple(of: 4)
        else {
          try sigmoidScaleRows(src: sOut, rowLogits: sGateRaw, dst: accumView)
          return accumView
        }

        let v0 = validated[0]
        let dw0 = v0.group.down.first
        struct DownReducePC {
          let outFeatures, inFeatures, topK: UInt32
          let wByteOffset, expertStride, inputStride: UInt32
          let sharedOutOffset, sharedGateOffset, yOffset: UInt32
        }
        let downQRowWords0 = (dw0.inFeatures / 32) * 10
        let (qaVk0, dwVk0, pkVk0, sOutVk, sGateVk, yVk) = try device.lookupBuffers(
          qActBufs[0], dw0.buffer, packedBufs[0], sOut.buffer, sGateRaw.buffer, accumView.buffer
        )
        let drPC0 = DownReducePC(
          outFeatures: UInt32(dw0.outFeatures),
          inFeatures: UInt32(dw0.inFeatures),
          topK: UInt32(v0.count),
          wByteOffset: UInt32(dw0.byteOffset),
          expertStride: UInt32(v0.group.down.stride),
          inputStride: UInt32(downQRowWords0),
          sharedOutOffset: UInt32(sOut.byteOffset / 4),
          sharedGateOffset: UInt32(sGateRaw.byteOffset / 4),
          yOffset: UInt32(accumView.byteOffset / 4)
        )
        if Self.usesIQGridBuffer(dw0.quantFormat) {
          let iqGridVk = try device.iqGridVkBuffer()
          let downPipe0 = try pipelines.pipeline(
            named: "linear_\(v0.downFmt)_moe_down_reduce_dp4a",
            bindingCount: 7,
            pushConstantSize: MemoryLayout<DownReducePC>.size
          )
          try downPipe0.dispatch7(
            qaVk0, dwVk0, pkVk0, sOutVk, sGateVk, yVk, iqGridVk,
            pushConstants: drPC0,
            groupCountX: UInt32((dw0.outFeatures + 1) / 2),
            writeBindingMask: (1 << 5)
          )
        } else {
          let downPipe0 = try pipelines.pipeline(
            named: "linear_\(v0.downFmt)_moe_down_reduce_dp4a",
            bindingCount: 6,
            pushConstantSize: MemoryLayout<DownReducePC>.size
          )
          try downPipe0.dispatch6(
            qaVk0, dwVk0, pkVk0, sOutVk, sGateVk, yVk,
            pushConstants: drPC0,
            groupCountX: UInt32((dw0.outFeatures + 1) / 2),
            writeBindingMask: (1 << 5)
          )
        }

        // スラブヒットが複数 256 MiB アリーナに跨った場合の追加グループは dp4a_id + moe_reduce_weighted_id でインプレース加算
        if validated.count > 1 {
          struct DownIDPC {
            let rows, outFeatures, inFeatures, x, weight, y, width, stride, inputStride: UInt32
          }
          for idx in 1..<validated.count {
            let v = validated[idx]
            let dw = v.group.down.first
            let extraOut = try allocateTensor(shape: try TensorShape([v.count, hiddenSize]))
            defer { release(extraOut.buffer) }
            let downGroups = (dw.outFeatures + 3) / 4
            let downWidth = min(downGroups, 32768)
            let downQRowWords = (dw.inFeatures / 32) * 10
            let (qaVk, dwVk, outVk, pkVk) = try device.lookupBuffers(
              qActBufs[idx], dw.buffer, extraOut.buffer, packedBufs[idx]
            )
            let dPC = DownIDPC(
              rows: 1,
              outFeatures: UInt32(dw.outFeatures),
              inFeatures: UInt32(dw.inFeatures),
              x: 0,
              weight: UInt32(dw.byteOffset),
              y: UInt32(extraOut.byteOffset / 4),
              width: UInt32(downWidth),
              stride: UInt32(v.group.down.stride),
              inputStride: UInt32(downQRowWords)
            )
            if Self.usesIQGridBuffer(dw.quantFormat) {
              let iqGridVk = try device.iqGridVkBuffer()
              let downPipe = try pipelines.pipeline(
                named: "linear_\(v.downFmt)_dp4a_id",
                bindingCount: 5,
                pushConstantSize: MemoryLayout<DownIDPC>.size
              )
              try downPipe.dispatch5(
                qaVk, dwVk, outVk, pkVk, iqGridVk,
                pushConstants: dPC,
                groupCountX: UInt32(downWidth),
                groupCountY: UInt32((downGroups + downWidth - 1) / downWidth),
                groupCountZ: UInt32(v.count),
                writeBindingMask: (1 << 2)
              )
            } else {
              let downPipe = try pipelines.pipeline(
                named: "linear_\(v.downFmt)_dp4a_id",
                bindingCount: 4,
                pushConstantSize: MemoryLayout<DownIDPC>.size
              )
              try downPipe.dispatch4(
                qaVk, dwVk, outVk, pkVk,
                pushConstants: dPC,
                groupCountX: UInt32(downWidth),
                groupCountY: UInt32((downGroups + downWidth - 1) / downWidth),
                groupCountZ: UInt32(v.count),
                writeBindingMask: (1 << 2)
              )
            }
            try moeReduceWeightedDevice(
              accum: accumView,
              expertOutputs: extraOut,
              topkPacked: packedBufs[idx],
              topK: v.count
            )
          }
        }
        return accumView
      } catch {
        release(accumView.buffer)
        throw error
      }
    }
  }
#endif
