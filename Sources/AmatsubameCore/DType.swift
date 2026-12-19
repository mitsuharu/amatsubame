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
