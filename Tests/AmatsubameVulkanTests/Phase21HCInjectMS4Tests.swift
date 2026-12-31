import AmatsubameBackend
import AmatsubameCPU
import AmatsubameCore
import Foundation
import Testing

@testable import AmatsubameVulkan

private func isPhase21MS4VulkanEnabled() -> Bool {
  ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1"
    && VulkanDevice.isSupportedPlatform
}

@Suite("Phase 21-4 hc_stream_inject_rmsnorm_vec4_ms4 Multi-Stream Fusion Tests")
struct Phase21HCInjectMS4Tests {
  #if canImport(CVulkan)
    @Test("hc_stream_inject_rmsnorm_vec4_ms4 が Wave32 要求対象に含まれる")
    func requiresWave32() {
      #expect(
        VulkanPipelineCache.requiresSubgroupSize32(named: "hc_stream_inject_rmsnorm_vec4_ms4"))
    }

    @Test(
      "hc_stream_inject_rmsnorm_vec4_ms4（seqLen>=16, hiddenSize<=2048, F32/F16/BF16, sigmoid 有無）が CPU と一致する",
      .enabled(if: isPhase21MS4VulkanEnabled())
    )
    func multiStream4Parity() throws {
      let gpu = try VulkanBackend(enableValidation: true)
      let cpu = CPUBackend()

      let cases: [(seqLen: Int, hidden: Int, dtype: DType, preScale: Float, postScale: Float)] = [
        (16, 2048, .float32, 1.0, 2.0),  // 境界 seqLen=16 + Qwen4 hidden=2048 + sigmoid
        (32, 2048, .bfloat16, 1.0, 2.0),  // BF16 normW（実モデル互換）
        (24, 1024, .float16, 0.5, 0.0),  // F16 normW + postScale==0（線形スケール）
        (17, 512, .float32, 1.0, 2.0),  // 奇数 seqLen + hiddenSize < 1024 (has1 == false 経路)
        (8, 2048, .float32, 1.0, 2.0),  // seqLen < 16（既存 hc_stream_inject_rmsnorm_vec4 フォールバック確認）
      ]

      let hcCount = 4
      for c in cases {
        let resVals: [Float] = (0..<(c.seqLen * hcCount * c.hidden)).map {
          sin(Float($0) * 0.017) * 0.6 + cos(Float($0) * 0.011) * 0.3
        }
        let blkVals: [Float] = (0..<(c.seqLen * c.hidden)).map {
          cos(Float($0) * 0.023) * 0.4 - sin(Float($0) * 0.013) * 0.2
        }
        let iwVals: [Float] = (0..<(c.seqLen * hcCount)).map {
          sin(Float($0) * 0.37) * 1.2
        }
        let nwF32: [Float] = (0..<(hcCount * c.hidden)).map {
          0.8 + 0.4 * sin(Float($0) * 0.029)
        }

        let gRes = try gpu.uploadFloat32(
          resVals, shape: try TensorShape([c.seqLen, hcCount * c.hidden]))
        let cRes = try cpu.uploadFloat32(
          resVals, shape: try TensorShape([c.seqLen, hcCount * c.hidden]))
        let gBlk = try gpu.uploadFloat32(blkVals, shape: try TensorShape([c.seqLen, c.hidden]))
        let cBlk = try cpu.uploadFloat32(blkVals, shape: try TensorShape([c.seqLen, c.hidden]))
        let gIW = try gpu.uploadFloat32(iwVals, shape: try TensorShape([c.seqLen, hcCount]))
        let cIW = try cpu.uploadFloat32(iwVals, shape: try TensorShape([c.seqLen, hcCount]))

        let nwBytes: [UInt8]
        switch c.dtype {
        case .float32:
          nwBytes = nwF32.withUnsafeBytes { Array($0) }
        case .bfloat16:
          var b: [UInt8] = []
          b.reserveCapacity(nwF32.count * 2)
          for v in nwF32 {
            let u16 = UInt16(v.bitPattern >> 16)
            b.append(UInt8(u16 & 0xFF))
            b.append(UInt8(u16 >> 8))
          }
          nwBytes = b
        case .float16:
          var b: [UInt8] = []
          b.reserveCapacity(nwF32.count * 2)
          for v in nwF32 {
            let f16 = Float16(v).bitPattern
            b.append(UInt8(f16 & 0xFF))
            b.append(UInt8(f16 >> 8))
          }
          nwBytes = b
        default:
          nwBytes = []
        }

        let gNWBuf = try gpu.allocate(bytes: nwBytes.count, usage: .weights)
        let cNWBuf = try cpu.allocate(bytes: nwBytes.count, usage: .weights)
        try nwBytes.withUnsafeBytes {
          try gpu.upload($0, to: gNWBuf, offset: 0)
          try cpu.upload($0, to: cNWBuf, offset: 0)
        }
        let gNW = try TensorView(
          buffer: gNWBuf, shape: try TensorShape([hcCount * c.hidden]), dtype: c.dtype)
        let cNW = try TensorView(
          buffer: cNWBuf, shape: try TensorShape([hcCount * c.hidden]), dtype: c.dtype)

        let gOutRes = try gpu.allocateTensor(
          shape: try TensorShape([c.seqLen, hcCount * c.hidden]))
        let cOutRes = try cpu.allocateTensor(
          shape: try TensorShape([c.seqLen, hcCount * c.hidden]))
        let gOutNorm = try gpu.allocateTensor(
          shape: try TensorShape([c.seqLen, hcCount * c.hidden]))
        let cOutNorm = try cpu.allocateTensor(
          shape: try TensorShape([c.seqLen, hcCount * c.hidden]))

        defer {
          gpu.release(gRes.buffer)
          cpu.release(cRes.buffer)
          gpu.release(gBlk.buffer)
          cpu.release(cBlk.buffer)
          gpu.release(gIW.buffer)
          cpu.release(cIW.buffer)
          gpu.release(gNWBuf)
          cpu.release(cNWBuf)
          gpu.release(gOutRes.buffer)
          cpu.release(cOutRes.buffer)
          gpu.release(gOutNorm.buffer)
          cpu.release(cOutNorm.buffer)
        }

        try gpu.hyperConnectionStreamInjectAndRMSNorm(
          residual: gRes,
          blockOutput: gBlk,
          injectionWeights: gIW,
          preScale: c.preScale,
          postScale: c.postScale,
          normWeight: gNW,
          eps: 1e-6,
          weightOffset: 1.0,
          outResidual: gOutRes,
          outNormed: gOutNorm
        )
        try cpu.hyperConnectionStreamInjectAndRMSNorm(
          residual: cRes,
          blockOutput: cBlk,
          injectionWeights: cIW,
          preScale: c.preScale,
          postScale: c.postScale,
          normWeight: cNW,
          eps: 1e-6,
          weightOffset: 1.0,
          outResidual: cOutRes,
          outNormed: cOutNorm
        )

        let gotRes = try gpu.downloadFloat32(gOutRes)
        let refRes = try cpu.downloadFloat32(cOutRes)
        let gotNorm = try gpu.downloadFloat32(gOutNorm)
        let refNorm = try cpu.downloadFloat32(cOutNorm)

        var maxResErr: Float = 0
        var maxNormErr: Float = 0
        for i in 0..<gotRes.count {
          maxResErr = max(maxResErr, abs(gotRes[i] - refRes[i]))
          maxNormErr = max(maxNormErr, abs(gotNorm[i] - refNorm[i]))
        }
        #expect(
          maxResErr < 1e-5,
          "outResidual mismatch seq=\(c.seqLen) H=\(c.hidden) dtype=\(c.dtype): \(maxResErr)"
        )
        #expect(
          maxNormErr < 5e-4,
          "outNormed mismatch seq=\(c.seqLen) H=\(c.hidden) dtype=\(c.dtype): \(maxNormErr)"
        )
      }
    }

    @Test(
      "hyperConnectionStreamInjectAndRMSNorm / hyperConnectionStreamInject のインプレース残差更新（ms4 / vec4 / hidden>2048 / スカラ）が CPU・非インプレースと一致する",
      .enabled(if: isPhase21MS4VulkanEnabled())
    )
    func inPlaceResidualParity() throws {
      let gpu = try VulkanBackend(enableValidation: true)
      let cpu = CPUBackend()

      let cases: [(seqLen: Int, hidden: Int, preScale: Float, postScale: Float)] = [
        (16, 2048, 0.25, 2.0),  // MULTI_STREAM_4 (ms4) インプレース
        (4, 2048, 0.25, 2.0),  // VEC4_IO (hidden <= 2048) インプレース
        (4, 2560, 0.25, 2.0),  // VEC4_IO (hidden > 2048 2-pass outResidualData4 再読込) インプレース
        (2, 2050, 0.25, 2.0),  // スカラ (hidden > 2048 2-pass outResidualData 再読込) インプレース
      ]

      let hcCount = 4
      for c in cases {
        let resVals: [Float] = (0..<(c.seqLen * hcCount * c.hidden)).map {
          sin(Float($0) * 0.019) * 0.5 + cos(Float($0) * 0.013) * 0.25
        }
        let blkVals: [Float] = (0..<(c.seqLen * c.hidden)).map {
          cos(Float($0) * 0.021) * 0.35 - sin(Float($0) * 0.017) * 0.15
        }
        let iwVals: [Float] = (0..<(c.seqLen * hcCount)).map {
          sin(Float($0) * 0.41) * 1.1
        }
        let nwF32: [Float] = (0..<(hcCount * c.hidden)).map {
          0.9 + 0.25 * cos(Float($0) * 0.031)
        }

        let gRes = try gpu.uploadFloat32(
          resVals, shape: try TensorShape([c.seqLen, hcCount * c.hidden]))
        let gResInject = try gpu.uploadFloat32(
          resVals, shape: try TensorShape([c.seqLen, hcCount * c.hidden]))
        let cRes = try cpu.uploadFloat32(
          resVals, shape: try TensorShape([c.seqLen, hcCount * c.hidden]))
        let gBlk = try gpu.uploadFloat32(blkVals, shape: try TensorShape([c.seqLen, c.hidden]))
        let cBlk = try cpu.uploadFloat32(blkVals, shape: try TensorShape([c.seqLen, c.hidden]))
        let gIW = try gpu.uploadFloat32(iwVals, shape: try TensorShape([c.seqLen, hcCount]))
        let cIW = try cpu.uploadFloat32(iwVals, shape: try TensorShape([c.seqLen, hcCount]))
        let gNW = try gpu.uploadFloat32(nwF32, shape: try TensorShape([hcCount * c.hidden]))
        let cNW = try cpu.uploadFloat32(nwF32, shape: try TensorShape([hcCount * c.hidden]))
        let gOutNorm = try gpu.allocateTensor(
          shape: try TensorShape([c.seqLen, hcCount * c.hidden]))
        let cOutNorm = try cpu.allocateTensor(
          shape: try TensorShape([c.seqLen, hcCount * c.hidden]))

        defer {
          gpu.release(gRes.buffer)
          gpu.release(gResInject.buffer)
          cpu.release(cRes.buffer)
          gpu.release(gBlk.buffer)
          cpu.release(cBlk.buffer)
          gpu.release(gIW.buffer)
          cpu.release(cIW.buffer)
          gpu.release(gNW.buffer)
          cpu.release(cNW.buffer)
          gpu.release(gOutNorm.buffer)
          cpu.release(cOutNorm.buffer)
        }

        // residual === outResidual インプレース実行
        try gpu.hyperConnectionStreamInjectAndRMSNorm(
          residual: gRes,
          blockOutput: gBlk,
          injectionWeights: gIW,
          preScale: c.preScale,
          postScale: c.postScale,
          normWeight: gNW,
          eps: 1e-6,
          weightOffset: 1.0,
          outResidual: gRes,
          outNormed: gOutNorm
        )
        try cpu.hyperConnectionStreamInjectAndRMSNorm(
          residual: cRes,
          blockOutput: cBlk,
          injectionWeights: cIW,
          preScale: c.preScale,
          postScale: c.postScale,
          normWeight: cNW,
          eps: 1e-6,
          weightOffset: 1.0,
          outResidual: cRes,
          outNormed: cOutNorm
        )
        try gpu.hyperConnectionStreamInject(
          residual: gResInject,
          blockOutput: gBlk,
          injectionWeights: gIW,
          preScale: c.preScale,
          postScale: c.postScale,
          output: gResInject
        )

        let gotRes = try gpu.downloadFloat32(gRes)
        let gotResInject = try gpu.downloadFloat32(gResInject)
        let refRes = try cpu.downloadFloat32(cRes)
        let gotNorm = try gpu.downloadFloat32(gOutNorm)
        let refNorm = try cpu.downloadFloat32(cOutNorm)

        var maxResErr: Float = 0
        var maxInjectErr: Float = 0
        var maxNormErr: Float = 0
        for i in 0..<gotRes.count {
          maxResErr = max(maxResErr, abs(gotRes[i] - refRes[i]))
          maxInjectErr = max(maxInjectErr, abs(gotResInject[i] - refRes[i]))
          maxNormErr = max(maxNormErr, abs(gotNorm[i] - refNorm[i]))
        }
        #expect(
          maxResErr < 1e-5,
          "in-place outResidual mismatch seq=\(c.seqLen) H=\(c.hidden): \(maxResErr)"
        )
        #expect(
          maxInjectErr < 1e-5,
          "in-place inject mismatch seq=\(c.seqLen) H=\(c.hidden): \(maxInjectErr)"
        )
        #expect(
          maxNormErr < 5e-4,
          "in-place outNormed mismatch seq=\(c.seqLen) H=\(c.hidden): \(maxNormErr)"
        )
      }
    }
  #endif
}
