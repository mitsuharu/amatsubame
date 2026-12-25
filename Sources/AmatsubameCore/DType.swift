public enum DType: String, Sendable, Hashable, Codable, CaseIterable {
  case float32
  case float16
  case bfloat16
  case float8E4M3
  case int8
  case int32
  case int64
  case uint8

  public var byteSize: Int {
    switch self {
    case .float32, .int32:
      return 4
    case .float16, .bfloat16:
      return 2
    case .int64:
      return 8
    case .float8E4M3, .int8, .uint8:
      return 1
    }
  }

  public var isFloatingPoint: Bool {
    switch self {
    case .float32, .float16, .bfloat16, .float8E4M3:
      return true
    case .int8, .int32, .int64, .uint8:
      return false
    }
  }

  public var safetensorsCode: String {
    switch self {
    case .float32: return "F32"
    case .float16: return "F16"
    case .bfloat16: return "BF16"
    case .float8E4M3: return "F8_E4M3"
    case .int8: return "I8"
    case .int32: return "I32"
    case .int64: return "I64"
    case .uint8: return "U8"
    }
  }

  public init(safetensorsCode: String) throws {
    switch safetensorsCode {
    case "F32": self = .float32
    case "F16": self = .float16
    case "BF16": self = .bfloat16
    case "F8_E4M3": self = .float8E4M3
    case "I8": self = .int8
    case "I32": self = .int32
    case "I64": self = .int64
    case "U8": self = .uint8
    default:
      throw AmatsubameError.unsupportedDType(safetensorsCode)
    }
  }
}

// 標準の Float16 は一部プラットフォームで条件分岐が必要になるため、
// ビット列ベースの変換型を自前実装して Linux / Windows / macOS で同一の丸め結果を保証する。
public struct BFloat16Bits: Sendable, Hashable, Equatable {
  public let bitPattern: UInt16

  public init(bitPattern: UInt16) {
    self.bitPattern = bitPattern
  }

  public init(_ value: Float) {
    let bits = value.bitPattern
    if value.isNaN {
      // シグナリング NaN が無限大へ化けるのを防ぎ、quiet NaN ビットを立てて保持する。
      self.bitPattern = UInt16((bits >> 16) | 0x0040)
      return
    }
    let roundingBias: UInt32 = 0x7FFF + ((bits >> 16) & 1)
    self.bitPattern = UInt16((bits &+ roundingBias) >> 16)
  }

  public var floatValue: Float {
    Float(bitPattern: UInt32(bitPattern) << 16)
  }
}

public struct Float16Bits: Sendable, Hashable, Equatable {
  public let bitPattern: UInt16

  public init(bitPattern: UInt16) {
    self.bitPattern = bitPattern
  }

  public init(_ value: Float) {
    let bits = value.bitPattern
    let sign = UInt16((bits >> 16) & 0x8000)
    let exp = Int((bits >> 23) & 0xFF)
    let mant = bits & 0x007F_FFFF

    if exp == 255 {
      if mant == 0 {
        self.bitPattern = sign | 0x7C00
      } else {
        self.bitPattern = sign | 0x7E00 | UInt16(mant >> 13)
      }
      return
    }

    let unbiasedExp = exp - 127
    if unbiasedExp > 15 {
      self.bitPattern = sign | 0x7C00
      return
    }

    if unbiasedExp >= -14 {
      var halfExp = UInt16(unbiasedExp + 15)
      let lsb = (mant >> 13) & 1
      let rounded = mant + 0x0FFF + lsb
      if rounded >= 0x0080_0000 {
        halfExp += 1
        if halfExp >= 31 {
          self.bitPattern = sign | 0x7C00
          return
        }
        self.bitPattern = sign | (halfExp << 10)
      } else {
        self.bitPattern = sign | (halfExp << 10) | UInt16(rounded >> 13)
      }
      return
    }

    if unbiasedExp >= -25 {
      let fullMant: UInt32 = 0x0080_0000 | mant
      let shift = (-14 - unbiasedExp) + 13
      let quotient = fullMant >> shift
      let remainder = fullMant & ((UInt32(1) << shift) - 1)
      let halfway = UInt32(1) << (shift - 1)
      let shouldRoundUp = remainder > halfway || (remainder == halfway && (quotient & 1) == 1)
      let rounded = quotient + (shouldRoundUp ? 1 : 0)
      self.bitPattern = sign | UInt16(rounded)
      return
    }

    self.bitPattern = sign
  }

  public var floatValue: Float {
    let sign = UInt32(bitPattern & 0x8000) << 16
    let exp = Int((bitPattern >> 10) & 0x1F)
    var mant = UInt32(bitPattern & 0x03FF)

    if exp == 0 {
      if mant == 0 {
        return Float(bitPattern: sign)
      }
      var biasedExp: UInt32 = 113
      while (mant & 0x0400) == 0 {
        mant <<= 1
        biasedExp -= 1
      }
      mant &= 0x03FF
      return Float(bitPattern: sign | (biasedExp << 23) | (mant << 13))
    }

    if exp == 31 {
      if mant == 0 {
        return Float(bitPattern: sign | 0x7F80_0000)
      }
      return Float(bitPattern: sign | 0x7FC0_0000 | (mant << 13))
    }

    let biasedExp = UInt32(exp + (127 - 15))
    return Float(bitPattern: sign | (biasedExp << 23) | (mant << 13))
  }
}

// OCP FP8 E4M3FN（1 sign, 4 exp bias=7, 3 mant, 最大有限値 448.0, 0x7F/0xFF=NaN）。
// 公式 Qwen/Qwen4-35B-A3B-FP8 および NVIDIA Ada Lovelace（RTX 4070）の FP8 表現に準拠する。
public struct FP8E4M3Bits: Sendable, Hashable {
  public static let maxFiniteValue: Float = 448.0

  public let bitPattern: UInt8

  public init(bitPattern: UInt8) {
    self.bitPattern = bitPattern
  }

  public init(_ value: Float) {
    if value.isNaN {
      self.bitPattern = 0x7F
      return
    }
    let signBit: UInt8 = value.sign == .minus ? 0x80 : 0x00
    let mag = abs(value)
    if mag == 0 {
      self.bitPattern = signBit
      return
    }
    if mag >= Self.maxFiniteValue {
      self.bitPattern = signBit | 0x7E
      return
    }

    var bestCode: UInt8 = 0
    var bestErr = mag
    for code: UInt8 in 1...0x7E {
      let candidate = Self.decodeMagnitude(code)
      let err = abs(mag - candidate)
      if err < bestErr {
        bestErr = err
        bestCode = code
      }
    }
    self.bitPattern = signBit | bestCode
  }

  public var floatValue: Float {
    let sign: Float = (bitPattern & 0x80) != 0 ? -1.0 : 1.0
    let unsigned = bitPattern & 0x7F
    if unsigned == 0x7F {
      return Float.nan
    }
    return sign * Self.decodeMagnitude(unsigned)
  }

  private static func decodeMagnitude(_ unsignedBits: UInt8) -> Float {
    let expBits = Int((unsignedBits >> 3) & 0x0F)
    let mantBits = Int(unsignedBits & 0x07)
    if expBits == 0 {
      return Float(mantBits) / 512.0
    }
    let expShift = expBits - 7
    let scale: Float
    if expShift >= 0 {
      scale = Float(1 << expShift)
    } else {
      scale = 1.0 / Float(1 << (-expShift))
    }
    return scale * (1.0 + Float(mantBits) * 0.125)
  }
}

// GPU 常駐 Q8_0 KV キャッシュ（32 要素対称 Int8 ブロック）の統一バイナリレイアウト。
// 1 ヘッド行（headDim % 32 == 0）= [ int8[headDim] | float16[ceil(numBlocks/2)*2] ]。
// headDim == 256（Qwen4）では 256 + 16 = 272 B = 17 uvec4（16B 完全アライン、FP16 512 B 比 -46.875%）。
public enum Q8KVBlockLayout {
  public static func headRowU32Count(headDim: Int) -> Int {
    precondition(headDim > 0 && headDim.isMultiple(of: 32), "Q8_0 KV requires headDim % 32 == 0")
    let numBlocks = headDim >> 5
    let scaleWords = (numBlocks + 1) >> 1
    return (headDim >> 2) + scaleWords
  }

  public static func headRowBytes(headDim: Int) -> Int {
    headRowU32Count(headDim: headDim) * 4
  }

  public static func quantizeHeadRows(_ floats: [Float], headDim: Int) -> [UInt32] {
    precondition(headDim > 0 && headDim.isMultiple(of: 32))
    let headRows = floats.count / headDim
    let qWords = headDim >> 2
    let numBlocks = headDim >> 5
    let scaleWords = (numBlocks + 1) >> 1
    let rowU32 = qWords + scaleWords
    var out = [UInt32](repeating: 0, count: headRows * rowU32)

    for r in 0..<headRows {
      let srcBase = r * headDim
      let dstBase = r * rowU32
      var scales = [UInt16](repeating: 0, count: scaleWords * 2)
      for b in 0..<numBlocks {
        let blkBase = srcBase + b * 32
        var maxAbs: Float = 0
        for i in 0..<32 {
          let a = abs(floats[blkBase + i])
          if a > maxAbs { maxAbs = a }
        }
        let rawScale = min(max(maxAbs / 127.0, 0.0), 65504.0)
        let f16Bits = Float16Bits(rawScale)
        scales[b] = f16Bits.bitPattern
        let qScale = f16Bits.floatValue
        let invScale: Float = qScale > 0 ? (1.0 / qScale) : 0
        let dstQWordBase = dstBase + (b << 3)
        for w in 0..<8 {
          var packed: UInt32 = 0
          for lane in 0..<4 {
            let x = floats[blkBase + (w << 2) + lane]
            let scaled = x * invScale
            let clampedFloat: Float =
              scaled.isNaN ? 0.0 : min(127.0, max(-127.0, scaled.rounded(.toNearestOrEven)))
            let clamped = Int(clampedFloat)
            let byte = UInt32(UInt8(bitPattern: Int8(clamped)))
            packed |= byte << UInt32(lane * 8)
          }
          out[dstQWordBase + w] = packed
        }
      }
      for p in 0..<scaleWords {
        let lo = UInt32(scales[p * 2])
        let hi = UInt32(scales[p * 2 + 1])
        out[dstBase + qWords + p] = lo | (hi << 16)
      }
    }
    return out
  }

  public static func dequantizeHeadRows(
    _ raw: UnsafeRawBufferPointer,
    headRows: Int,
    headDim: Int
  ) -> [Float] {
    precondition(headDim > 0 && headDim.isMultiple(of: 32))
    let qWords = headDim >> 2
    let numBlocks = headDim >> 5
    let scaleWords = (numBlocks + 1) >> 1
    let rowU32 = qWords + scaleWords
    let u32Ptr = raw.bindMemory(to: UInt32.self)
    var out = [Float](repeating: 0, count: headRows * headDim)
    for r in 0..<headRows {
      let srcBase = r * rowU32
      let dstBase = r * headDim
      for b in 0..<numBlocks {
        let sw = u32Ptr[srcBase + qWords + (b >> 1)]
        let sBits = UInt16(((b & 1) == 0) ? (sw & 0xFFFF) : (sw >> 16))
        let scale = Float16Bits(bitPattern: sBits).floatValue
        let blkSrc = srcBase + (b << 3)
        let blkDst = dstBase + (b << 5)
        for w in 0..<8 {
          let word = u32Ptr[blkSrc + w]
          for lane in 0..<4 {
            let byte = UInt8((word >> UInt32(lane * 8)) & 0xFF)
            let qi = Int8(bitPattern: byte)
            out[blkDst + (w << 2) + lane] = Float(qi) * scale
          }
        }
      }
    }
    return out
  }
}
