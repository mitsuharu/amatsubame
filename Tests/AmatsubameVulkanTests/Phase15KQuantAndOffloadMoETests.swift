import AmatsubameBackend
import AmatsubameCPU
import AmatsubameCore
import AmatsubameModel
import AmatsubameWeights
import Foundation
import Testing

@testable import AmatsubameVulkan

private func isPhase15VulkanTestEnabled() -> Bool {
  ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1"
    && VulkanDevice.isSupportedPlatform
}

private func maxAbsDiff(_ lhs: [Float], _ rhs: [Float]) -> Float {
  guard lhs.count == rhs.count else { return .infinity }
  var best: Float = 0
  for i in 0..<lhs.count {
    let d = abs(lhs[i] - rhs[i])
    if d > best { best = d }
  }
  return best
}

private final class QuantInMemoryWeightStore: WeightStore, @unchecked Sendable {
  private let entries: [String: (meta: TensorMetadata, data: Data)]
  let tensorNames: [String]
  let totalWeightBytes: Int

  init(tensors: [(name: String, shape: [Int], format: QuantFormat, bytes: [UInt8])]) throws {
    var map: [String: (TensorMetadata, Data)] = [:]
    var total = 0
    for item in tensors {
      let data = Data(item.bytes)
      let meta = TensorMetadata(
        name: item.name,
        shape: try TensorShape(item.shape),
        quantFormat: item.format,
        byteOffset: 0,
        byteLength: data.count,
        shardName: "in-memory"
      )
      map[item.name] = (meta, data)
      total += data.count
    }
    self.entries = map
    self.tensorNames = map.keys.sorted()
    self.totalWeightBytes = total
  }

  func metadata(for name: String) -> TensorMetadata? {
    entries[name]?.meta
  }

  func withTensorBytes<R>(for name: String, _ body: (UnsafeRawBufferPointer) throws -> R) throws
    -> R
  {
    guard let entry = entries[name] else {
      throw WeightsError.tensorNotFound(name)
    }
    return try entry.data.withUnsafeBytes(body)
  }
}

private func makeSafeQuantBytes(byteCount: Int, seed: Int) -> [UInt8] {
  (0..<byteCount).map { idx in
    let v = (idx &* 37 &+ seed &* 17) & 0xFF
    return UInt8((v & 0x0F) | 0x30)
  }
}

// 実際の LLM 重みと同スケール（|w| ~ 0.05、FP16 指数部 0x18..0x1C ≈ 2^-9..2^-7）の決定論的量子化ブロックを生成する。
private func makeRealisticModelQuantBytes(format: QuantFormat, byteCount: Int, seed: Int) -> [UInt8]
{
  var bytes = makeSafeQuantBytes(byteCount: byteCount, seed: seed)
  let blockSize: Int
  let fp16HeaderOffsets: [Int]
  switch format {
  case .ggmlQ80:
    blockSize = 34
    fp16HeaderOffsets = [0]
  case .ggmlQ4K:
    blockSize = 144
    fp16HeaderOffsets = [0, 2]
  case .ggmlQ5K:
    blockSize = 176
    fp16HeaderOffsets = [0, 2]
  default:
    return bytes
  }
  var base = 0
  while base + blockSize <= bytes.count {
    for off in fp16HeaderOffsets {
      bytes[base + off + 1] = UInt8(0x0C + ((base / blockSize + seed) % 4))
    }
    base += blockSize
  }
  return bytes
}

@Suite("Phase 15-4: K-Quant rows=1..3 dp4a & Single-GPU Arena-Batched Offload MoE Tests")
struct Phase15KQuantAndOffloadMoETests {
  #if canImport(CVulkan)
    @Test(
      "Non-indirect K-Quant unlocks dp4a at rows=1..3 for outFeatures>=512 and matches CPUBackend",
      .enabled(if: isPhase15VulkanTestEnabled())
    )
    func nonIndirectKQuantRows1To3Dp4aParity() throws {
      let gpu = try VulkanBackend(enableValidation: true)
      let cpu = CPUBackend()
      let outFeatures = 512
      let inFeatures = 256

      if gpu.capabilities.supportsIntDotProduct {
        // Q8_0 は rows < 8 で vec4 経路を維持するため dp4a にならないこと
        #expect(
          gpu.dp4aLinearKernelName(
            for: .baselineQ80,
            rows: 2,
            outFeatures: outFeatures,
            inFeatures: inFeatures,
            byteOffset: 0,
            isIndirect: false
          ) == nil
        )
        // 小出力 (outFeatures < 512) の rows = 1..3 は従来経路を維持すること
        #expect(
          gpu.dp4aLinearKernelName(
            for: .baselineQ5K,
            rows: 1,
            outFeatures: 256,
            inFeatures: inFeatures,
            byteOffset: 0,
            isIndirect: false
          ) == nil
        )
        // outFeatures >= 512 の K-Quant 4 形式は rows = 1..3 で dp4a が有効化されること
        for (kSel, expectedName): (SelectedLinearKernel, String) in [
          (.baselineQ4K, "linear_q4_k_dp4a"),
          (.baselineQ5K, "linear_q5_k_dp4a"),
          (.baselineQ6K, "linear_q6_k_dp4a"),
          (.baselineIQ4XS, "linear_iq4_xs_dp4a"),
        ] {
          for rows in 1...3 {
            #expect(
              gpu.dp4aLinearKernelName(
                for: kSel,
                rows: rows,
                outFeatures: outFeatures,
                inFeatures: inFeatures,
                byteOffset: 0,
                isIndirect: false
              ) == expectedName
            )
          }
        }
      }

      for format: QuantFormat in [.ggmlQ4K, .ggmlQ5K, .ggmlQ6K, .ggmlIQ4XS] {
        let wBytes = try TensorShape([outFeatures, inFeatures]).byteCount(quantFormat: format)
        let rawW = makeSafeQuantBytes(byteCount: wBytes, seed: 19)
        let gpuWBuf = try gpu.allocate(bytes: wBytes, usage: .weights)
        let cpuWBuf = try cpu.allocate(bytes: wBytes, usage: .weights)
        defer {
          gpu.release(gpuWBuf)
          cpu.release(cpuWBuf)
        }
        try rawW.withUnsafeBytes {
          try gpu.upload($0, to: gpuWBuf, offset: 0)
          try cpu.upload($0, to: cpuWBuf, offset: 0)
        }
        let gpuW = try MatrixWeightView(
          buffer: gpuWBuf,
          outFeatures: outFeatures,
          inFeatures: inFeatures,
          quantFormat: format
        )
        let cpuW = try MatrixWeightView(
          buffer: cpuWBuf,
          outFeatures: outFeatures,
          inFeatures: inFeatures,
          quantFormat: format
        )

        let step: Float = 1.0 / 65536.0
        for rows in 1...3 {
          let xData: [Float] = (0..<(rows * inFeatures)).map { idx in
            let lane = idx & 31
            let q = lane == 0 ? 127 : ((idx * 17 + rows * 13) % 255) - 127
            return Float(q) * step
          }
          let shapeX = try TensorShape([rows, inFeatures])
          let shapeY = try TensorShape([rows, outFeatures])
          let gpuX = try gpu.uploadFloat32(xData, shape: shapeX)
          let cpuX = try cpu.uploadFloat32(xData, shape: shapeX)
          let gpuY = try gpu.allocateTensor(shape: shapeY)
          let cpuY = try cpu.allocateTensor(shape: shapeY)
          defer {
            gpu.release(gpuX.buffer)
            gpu.release(gpuY.buffer)
            cpu.release(cpuX.buffer)
            cpu.release(cpuY.buffer)
          }
          try gpu.linear(input: gpuX, weight: gpuW, output: gpuY)
          try cpu.linear(input: cpuX, weight: cpuW, output: cpuY)
          let diff = maxAbsDiff(try gpu.downloadFloat32(gpuY), try cpu.downloadFloat32(cpuY))
          #expect(diff < 1e-3)
        }
      }
    }

    @Test(
      "Offloaded Qwen4SparseMoE arena-batched Decode (seq=1), Verify (seq=3), and Prefill CoopMat (seq=32) match resident GPU & CPU",
      .enabled(if: isPhase15VulkanTestEnabled())
    )
    func offloadedArenaBatchedMoEDecodeAndPrefillParity() throws {
      let gpu = try VulkanBackend(enableValidation: true)
      let cpu = CPUBackend()

      let hidden = 256
      let inter = 256
      let numExperts = 8
      let topK = 4

      let cfgJSON = Data(
        """
        {
          "bos_token_id": 1,
          "eos_token_id": 2,
          "full_attention_interval": 1,
          "hc_count": 4,
          "hc_lowrank": 16,
          "head_dim": 64,
          "heads_per_ngram": 4,
          "hidden_size": \(hidden),
          "indexer_budget": 32,
          "indexer_compress_ratio": 2,
          "indexer_head_dim": 32,
          "indexer_kv_heads": 1,
          "indexer_n_heads": 2,
          "layer_types": ["full_attention"],
          "linear_conv_kernel_dim": 4,
          "linear_key_head_dim": 32,
          "linear_num_key_heads": 2,
          "linear_num_value_heads": 4,
          "linear_value_head_dim": 32,
          "make_ngram_vocab_size_divisible_by": 16,
          "mamba_ssm_dtype": "float32",
          "max_position_embeddings": 1024,
          "model_type": "qwen4_moe_text",
          "moe_intermediate_size": \(inter),
          "ngram_size": 3,
          "ngram_vocab_size_base": 1024,
          "num_attention_heads": 4,
          "num_experts": \(numExperts),
          "num_experts_per_tok": \(topK),
          "num_hidden_layers": 1,
          "num_key_value_heads": 2,
          "output_gate_type": "sigmoid",
          "pad_token_id": 0,
          "partial_rotary_factor": 0.5,
          "ple_conv_kernel_size": 4,
          "ple_embed_dim": \(hidden),
          "ple_layer_ids": [],
          "rms_norm_eps": 1e-6,
          "rope_parameters": {
            "mrope_interleaved": true,
            "mrope_section": [8, 4, 4],
            "partial_rotary_factor": 0.5,
            "rope_theta": 10000.0,
            "rope_type": "default"
          },
          "shared_expert_intermediate_size": \(inter),
          "split_ngram_parts": 2,
          "tie_word_embeddings": false,
          "vocab_size": 256
        }
        """.utf8
      )
      let config = try Qwen4Config.decode(from: cfgJSON)

      let routerFloats: [Float] = (0..<(numExperts * hidden)).map { idx in
        sinf(Float(idx) * 0.13) * 0.05
      }
      let routerBytes = routerFloats.withUnsafeBytes { Array($0) }
      let sharedGateScalarFloats: [Float] = (0..<hidden).map { idx in
        cosf(Float(idx) * 0.09) * 0.04
      }
      let sharedGateScalarBytes = sharedGateScalarFloats.withUnsafeBytes { Array($0) }

      let q8Bytes = try TensorShape([inter, hidden]).byteCount(quantFormat: .ggmlQ80)
      let expGateBytes = try TensorShape([numExperts, inter, hidden]).byteCount(
        quantFormat: .ggmlQ4K
      )
      let expDownBytes = try TensorShape([numExperts, hidden, inter]).byteCount(
        quantFormat: .ggmlQ5K
      )

      let prefix = "model.language_model.layers.0.mlp"
      let store = try QuantInMemoryWeightStore(tensors: [
        ("\(prefix).gate.weight", [numExperts, hidden], .none(.float32), routerBytes),
        (
          "\(prefix).shared_expert.gate_proj.weight",
          [inter, hidden], .ggmlQ80,
          makeRealisticModelQuantBytes(format: .ggmlQ80, byteCount: q8Bytes, seed: 1)
        ),
        (
          "\(prefix).shared_expert.up_proj.weight",
          [inter, hidden], .ggmlQ80,
          makeRealisticModelQuantBytes(format: .ggmlQ80, byteCount: q8Bytes, seed: 2)
        ),
        (
          "\(prefix).shared_expert.down_proj.weight",
          [hidden, inter], .ggmlQ80,
          makeRealisticModelQuantBytes(format: .ggmlQ80, byteCount: q8Bytes, seed: 3)
        ),
        (
          "\(prefix).shared_expert_gate.weight", [1, hidden], .none(.float32), sharedGateScalarBytes
        ),
        (
          "\(prefix).experts.gate_proj",
          [numExperts, inter, hidden], .ggmlQ4K,
          makeRealisticModelQuantBytes(format: .ggmlQ4K, byteCount: expGateBytes, seed: 10)
        ),
        (
          "\(prefix).experts.up_proj",
          [numExperts, inter, hidden], .ggmlQ4K,
          makeRealisticModelQuantBytes(format: .ggmlQ4K, byteCount: expGateBytes, seed: 20)
        ),
        (
          "\(prefix).experts.down_proj",
          [numExperts, hidden, inter], .ggmlQ5K,
          makeRealisticModelQuantBytes(format: .ggmlQ5K, byteCount: expDownBytes, seed: 30)
        ),
      ])

      let residentMoE = try Qwen4SparseMoE(
        config: config,
        layerIndex: 0,
        from: store,
        onto: gpu,
        offloadContext: nil
      )
      let cpuRefMoE = try Qwen4SparseMoE(
        config: config,
        layerIndex: 0,
        from: store,
        onto: cpu,
        offloadContext: nil
      )

      // 8 Experts のうち 5 スラブのみ VRAM 常駐、残り 3 Experts は CPU AVX2 フォールバックと並列実行させる。
      let slabBytes = (expGateBytes / numExperts) * 2 + (expDownBytes / numExperts)
      let policy = try OffloadPolicy(
        totalVRAMBudgetBytes: UInt64(slabBytes * 16),
        residentReserveBytes: UInt64(slabBytes * 2),
        expertSlabBytes: slabBytes,
        expertSlabCount: 5,
        missStrategy: .hybridCPUFallback,
        engramStorageTier: .ram
      )
      let manager = try OffloadManager(policy: policy, backend: gpu)
      let offloadedMoE = try Qwen4SparseMoE(
        config: config,
        layerIndex: 0,
        from: store,
        onto: gpu,
        offloadContext: MoEOffloadContext(offloadManager: manager, cpuFallbackBackend: cpu)
      )
      for e in [0, 2, 4, 5, 7] {
        #expect(try offloadedMoE.preloadExpert(expertIndex: e))
      }

      for seqLen in [1, 3, 32] {
        let xVals: [Float] = (0..<(seqLen * hidden)).map { idx in
          sinf(Float(idx + seqLen * 17) * 0.21) * 0.5
        }
        let xShape = try TensorShape([seqLen, hidden])
        let gpuX = try gpu.uploadFloat32(xVals, shape: xShape)
        let cpuX = try cpu.uploadFloat32(xVals, shape: xShape)
        defer {
          gpu.release(gpuX.buffer)
          cpu.release(cpuX.buffer)
        }

        let resOut = try residentMoE.forward(hiddenStates: gpuX, backend: gpu)
        let offOut = try offloadedMoE.forward(hiddenStates: gpuX, backend: gpu)
        let cpuOut = try cpuRefMoE.forward(hiddenStates: cpuX, backend: cpu)
        defer {
          gpu.release(resOut.buffer)
          gpu.release(offOut.buffer)
          cpu.release(cpuOut.buffer)
        }

        let resFloats = try gpu.downloadFloat32(resOut)
        let offFloats = try gpu.downloadFloat32(offOut)
        let cpuFloats = try cpu.downloadFloat32(cpuOut)
        let scale = max(1.0, resFloats.map { abs($0) }.max() ?? 1.0)

        // CPU AVX2 フォールバックは 256 要素単位の Q8_K 活性量子化（~1/127 ≈ 0.8% ステップ）を使うため、
        // 相対誤差 < 1.2% かつコサイン類似度 > 0.99995 で一致すること。
        #expect(maxAbsDiff(offFloats, resFloats) / scale < 1.2e-2)
        #expect(maxAbsDiff(offFloats, cpuFloats) / scale < 1.2e-2)
        var dot: Double = 0
        var normA: Double = 0
        var normB: Double = 0
        for i in 0..<offFloats.count {
          let a = Double(offFloats[i])
          let b = Double(resFloats[i])
          dot += a * b
          normA += a * a
          normB += b * b
        }
        let cosSim = dot / max(1e-12, sqrt(normA) * sqrt(normB))
        #expect(cosSim > 0.99995)
      }

      let stats = manager.stats()
      #expect(stats.evictions == 0)
      #expect(stats.cacheHits > 0)
      #expect(stats.cpuFallbacks > 0)

      // 全 8 Experts が VRAM スラブにヒットする場合は常駐 GPU Indirect MoE と演算経路が完全一致（< 1e-5）すること。
      let fullSlabPolicy = try OffloadPolicy(
        totalVRAMBudgetBytes: UInt64(slabBytes * 16),
        residentReserveBytes: UInt64(slabBytes * 2),
        expertSlabBytes: slabBytes,
        expertSlabCount: 8,
        missStrategy: .hybridCPUFallback,
        engramStorageTier: .ram
      )
      let fullManager = try OffloadManager(policy: fullSlabPolicy, backend: gpu)
      let fullSlabMoE = try Qwen4SparseMoE(
        config: config,
        layerIndex: 0,
        from: store,
        onto: gpu,
        offloadContext: MoEOffloadContext(offloadManager: fullManager, cpuFallbackBackend: cpu)
      )
      for e in [7, 5, 3, 1, 6, 4, 2, 0] {
        #expect(try fullSlabMoE.preloadExpert(expertIndex: e))
      }
      for seqLen in [1, 32] {
        let xVals: [Float] = (0..<(seqLen * hidden)).map { idx in
          sinf(Float(idx + seqLen * 17) * 0.21) * 0.5
        }
        let gpuX = try gpu.uploadFloat32(xVals, shape: TensorShape([seqLen, hidden]))
        defer { gpu.release(gpuX.buffer) }
        let resOut = try residentMoE.forward(hiddenStates: gpuX, backend: gpu)
        let fullOffOut = try fullSlabMoE.forward(hiddenStates: gpuX, backend: gpu)
        defer {
          gpu.release(resOut.buffer)
          gpu.release(fullOffOut.buffer)
        }
        let resFloats = try gpu.downloadFloat32(resOut)
        let fullOffFloats = try gpu.downloadFloat32(fullOffOut)
        let scale = max(1.0, resFloats.map { abs($0) }.max() ?? 1.0)
        #expect(maxAbsDiff(fullOffFloats, resFloats) / scale < 1e-5)
      }
      #expect(fullManager.stats().cpuFallbacks == 0)
    }
  #endif
}
