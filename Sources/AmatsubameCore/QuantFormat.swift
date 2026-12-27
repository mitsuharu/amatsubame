public enum QuantFormat: Sendable, Hashable, Codable {
  case none(DType)
  // unsloth/Qwen4-35B-A3B-GGUF 等の実ヘッダで確認された GGML 量子化型
  case ggmlQ80
  case ggmlQ2K
  case ggmlQ3K
  case ggmlQ4K
  case ggmlQ5K
  case ggmlQ6K
  case ggmlIQ4NL
  case ggmlIQ4XS
  case ggmlIQ2XXS
  case ggmlIQ2XS
  case ggmlIQ2S
  case ggmlIQ3XXS
  case ggmlIQ3S
  case ggmlQ8K
  case ggmlIQ1S
  case ggmlIQ1M
  case ggmlTQ10
  case ggmlTQ20
  case ggmlMXFP4
  case ggmlNVFP4
  // 公式 Qwen/Qwen4-35B-A3B-FP8（128x128 ブロック E4M3）および独自統一 Q4 パック向け
  case fp8Block128
  case affineQ4(groupSize: Int)

  public var displayName: String {
    switch self {
    case .none(let dtype): return dtype.safetensorsCode
    case .ggmlQ80: return "Q8_0"
    case .ggmlQ2K: return "Q2_K"
    case .ggmlQ3K: return "Q3_K"
    case .ggmlQ4K: return "Q4_K"
    case .ggmlQ5K: return "Q5_K"
    case .ggmlQ6K: return "Q6_K"
    case .ggmlIQ4NL: return "IQ4_NL"
    case .ggmlIQ4XS: return "IQ4_XS"
    case .ggmlIQ2XXS: return "IQ2_XXS"
    case .ggmlIQ2XS: return "IQ2_XS"
    case .ggmlIQ2S: return "IQ2_S"
    case .ggmlIQ3XXS: return "IQ3_XXS"
    case .ggmlIQ3S: return "IQ3_S"
    case .ggmlQ8K: return "Q8_K"
    case .ggmlIQ1S: return "IQ1_S"
    case .ggmlIQ1M: return "IQ1_M"
    case .ggmlTQ10: return "TQ1_0"
    case .ggmlTQ20: return "TQ2_0"
    case .ggmlMXFP4: return "MXFP4"
    case .ggmlNVFP4: return "NVFP4"
    case .fp8Block128: return "FP8_BLOCK128"
    case .affineQ4(let groupSize): return "AFFINE_Q4_G\(groupSize)"
    }
  }

  public var elementsPerBlock: Int {
    switch self {
    case .none:
      return 1
    case .ggmlQ80, .ggmlIQ4NL, .ggmlMXFP4:
      return 32
    case .ggmlNVFP4:
      return 64
    case .ggmlQ2K, .ggmlQ3K, .ggmlQ4K, .ggmlQ5K, .ggmlQ6K, .ggmlQ8K, .ggmlIQ4XS,
      .ggmlIQ2XXS, .ggmlIQ2XS, .ggmlIQ2S, .ggmlIQ3XXS, .ggmlIQ3S,
      .ggmlIQ1S, .ggmlIQ1M, .ggmlTQ10, .ggmlTQ20:
      return 256
    case .fp8Block128:
      return 128
    case .affineQ4(let groupSize):
      return groupSize
    }
  }

  public var bytesPerBlock: Int {
    switch self {
    case .none(let dtype):
      return dtype.byteSize
    case .ggmlQ80:
      // fp16 scale (2B) + 32 x int8 (32B)
      return 34
    case .ggmlQ2K:
      // scales (16B) + qs (64B) + d (2B) + dmin (2B)
      return 84
    case .ggmlQ3K:
      // hmask (32B) + qs (64B) + scales (12B) + d (2B)
      return 110
    case .ggmlQ4K:
      // d (2B) + dmin (2B) + scales (12B) + 256 x 4bit (128B)
      return 144
    case .ggmlQ5K:
      // d (2B) + dmin (2B) + scales (12B) + qh (32B) + qs (128B)
      return 176
    case .ggmlQ6K:
      // ql (128B) + qh (64B) + scales (16B) + d (2B)
      return 210
    case .ggmlIQ4NL:
      // fp16 scale (2B) + 32 x 4bit LUT index (16B)
      return 18
    case .ggmlIQ4XS:
      // d (2B) + scales_h (2B) + scales_l (4B) + 256 x 4bit (128B)
      return 136
    case .ggmlIQ2XXS:
      // d (2B) + qs (32 x uint16 = 64B)
      return 66
    case .ggmlIQ2XS:
      // d (2B) + qs (32 x uint16 = 64B) + scales (8B)
      return 74
    case .ggmlIQ2S:
      // d (2B) + qs (64B) + qh (8B) + scales (8B)
      return 82
    case .ggmlIQ3XXS:
      // d (2B) + qs (64B) + scales_and_signs (32B)
      return 98
    case .ggmlIQ3S:
      // d (2B) + qs (64B) + qh (8B) + signs (32B) + scales (4B)
      return 110
    case .ggmlQ8K:
      // d (4B f32) + qs (256B int8) + bsums (32B int16[16])
      return 292
    case .ggmlIQ1S:
      // d (2B) + qs (32B) + qh (16B = u16[8])
      return 50
    case .ggmlIQ1M:
      // qs (32B) + qh (16B) + scales (8B)
      return 56
    case .ggmlTQ10:
      // qs (48B: 5 trits/B) + qh (4B: 4 trits/B) + d (2B)
      return 54
    case .ggmlTQ20:
      // qs (64B: 4 trits/B) + d (2B)
      return 66
    case .ggmlMXFP4:
      // e (1B E8M0) + qs (16B: 32 x 4-bit E2M1)
      return 17
    case .ggmlNVFP4:
      // d (4B UE4M3: 4 x 16-elem sub-blocks) + qs (32B: 64 x 4-bit E2M1)
      return 36
    case .fp8Block128:
      // データ本体は 1 byte/element（ブロック単位の FP32 スケールは別テンソル格納）
      return 128
    case .affineQ4(let groupSize):
      // groupSize x 4bit + fp16 scale (2B) + fp16 bias (2B)
      return (groupSize / 2) + 4
    }
  }

  public var bitsPerWeight: Double {
    guard elementsPerBlock > 0 else { return 0 }
    return (Double(bytesPerBlock) * 8.0) / Double(elementsPerBlock)
  }

  public func byteCount(forElementCount elementCount: Int) throws -> Int {
    let blockSize = elementsPerBlock
    guard blockSize > 0 else {
      throw AmatsubameError.invalidQuantizedSize(
        format: displayName,
        elementCount: elementCount,
        blockSize: blockSize
      )
    }
    if case .affineQ4(let groupSize) = self, groupSize % 2 != 0 {
      throw AmatsubameError.invalidQuantizedSize(
        format: displayName,
        elementCount: elementCount,
        blockSize: blockSize
      )
    }
    guard elementCount >= 0, elementCount % blockSize == 0 else {
      throw AmatsubameError.invalidQuantizedSize(
        format: displayName,
        elementCount: elementCount,
        blockSize: blockSize
      )
    }
    let blocks = elementCount / blockSize
    let (totalBytes, overflow) = blocks.multipliedReportingOverflow(by: bytesPerBlock)
    if overflow {
      throw AmatsubameError.byteCountOverflow(
        elementCount: blocks,
        elementBytes: bytesPerBlock
      )
    }
    return totalBytes
  }
}
