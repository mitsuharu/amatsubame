// GGML 各量子化ブロック（Q8_0 / Q2_K..Q6_K / IQ2_* / IQ3_* / IQ4_NL / IQ4_XS）および Affine Q4 の
// 純 Swift デクォンタイズ・エンコード実装（ggml/src/ggml-quants.c の仕様に厳密準拠）。

import CAmatsubameSIMD

public enum GGMLDequantizer {
  // 公式 ggml-common.h の kvalues_iq4nl（非線形 4-bit 量子化ルックアップテーブル）
  public static let iq4nlValues: [Int8] = [
    -127, -104, -83, -65, -49, -35, -22, -10,
    1, 13, 25, 38, 53, 69, 89, 113,
  ]

  // 公式 OCP Microscaling FP4 (E2M1) の 2 倍整数テーブル（MXFP4 / NVFP4 共通）
  public static let fp4Values: [Int8] = [
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12,
  ]

  // 公式 ggml_e8m0_to_fp32_half: E8M0 スケール × 0.5（kvalues_fp4 の 2 倍表現に対応）。
  @inline(__always)
  public static func e8m0ToFP32Half(_ x: UInt8) -> Float {
    if x < 2 {
      return Float(bitPattern: UInt32(0x0020_0000) << UInt32(x))
    }
    return Float(bitPattern: UInt32(x - 1) << 23)
  }

  // 公式 ggml_ue4m3_to_fp32: 符号なし E4M3（bias=7）× 0.5（kvalues_fp4 の 2 倍表現に対応）。
  @inline(__always)
  public static func ue4m3ToFP32Half(_ x: UInt8) -> Float {
    if x == 0 || x == 0x7F {
      return 0.0
    }
    let exp = Int((x >> 3) & 0x0F)
    let man = Int(x & 0x07)
    let raw: Float
    if exp == 0 {
      raw = Float(man) * Float(1.0 / 512.0)  // ldexp(man, -9)
    } else {
      // (1 + man/8) * 2^(exp - 7) を IEEE-754 FP32 ビット構成で厳密表現
      let fp32Exp = UInt32(exp - 7 + 127)
      let fp32Bits = (fp32Exp << 23) | (UInt32(man) << 20)
      raw = Float(bitPattern: fp32Bits)
    }
    return raw * 0.5
  }

  // Vulkan GPU 共通 LUT バッファ（17,408 B = 4,352 u32）向けの単一情報源スライス。
  public static var iqGridPackedU32: UnsafeBufferPointer<UInt32> {
    UnsafeBufferPointer(
      start: amatsubame_iq_grid_packed_u32_ptr(),
      count: amatsubame_iq_grid_packed_u32_count()
    )
  }

  public static func dequantizeRow(
    bytes: UnsafeRawBufferPointer,
    elementCount: Int,
    format: QuantFormat
  ) throws -> [Float] {
    var output = [Float](repeating: 0, count: elementCount)
    if elementCount == 0 { return output }
    try output.withUnsafeMutableBufferPointer { buf in
      guard let ptr = buf.baseAddress else { return }
      try dequantizeRow(bytes: bytes, elementCount: elementCount, format: format, into: ptr)
    }
    return output
  }

  // 呼び出し側確保済みバッファへヒープ確保ゼロで直接デクォンタイズする高速経路（並列 PLE / Token Embedding gather 用）。
  public static func dequantizeRow(
    bytes: UnsafeRawBufferPointer,
    elementCount: Int,
    format: QuantFormat,
    into out: UnsafeMutablePointer<Float>
  ) throws {
    let expectedBytes = try format.byteCount(forElementCount: elementCount)
    guard bytes.count >= expectedBytes else {
      throw AmatsubameError.invalidQuantizedSize(
        format: format.displayName,
        elementCount: elementCount,
        blockSize: format.elementsPerBlock
      )
    }

    switch format {
    case .none(let dtype):
      try dequantizeUnquantized(bytes: bytes, dtype: dtype, count: elementCount, into: out)
    case .ggmlQ80:
      dequantizeQ80(bytes: bytes, count: elementCount, into: out)
    case .ggmlQ2K:
      dequantizeQ2K(bytes: bytes, count: elementCount, into: out)
    case .ggmlQ3K:
      dequantizeQ3K(bytes: bytes, count: elementCount, into: out)
    case .ggmlQ4K:
      dequantizeQ4K(bytes: bytes, count: elementCount, into: out)
    case .ggmlQ5K:
      dequantizeQ5K(bytes: bytes, count: elementCount, into: out)
    case .ggmlQ6K:
      dequantizeQ6K(bytes: bytes, count: elementCount, into: out)
    case .ggmlIQ4NL:
      dequantizeIQ4NL(bytes: bytes, count: elementCount, into: out)
    case .affineQ4(let groupSize):
      dequantizeAffineQ4(bytes: bytes, count: elementCount, groupSize: groupSize, into: out)
    case .fp8Block128:
      dequantizeFP8E4M3(bytes: bytes, count: elementCount, into: out)
    case .ggmlIQ4XS:
      dequantizeIQ4XS(bytes: bytes, count: elementCount, into: out)
    case .ggmlIQ2XXS:
      dequantizeIQ2XXS(bytes: bytes, count: elementCount, into: out)
    case .ggmlIQ2XS:
      dequantizeIQ2XS(bytes: bytes, count: elementCount, into: out)
    case .ggmlIQ2S:
      dequantizeIQ2S(bytes: bytes, count: elementCount, into: out)
    case .ggmlIQ3XXS:
      dequantizeIQ3XXS(bytes: bytes, count: elementCount, into: out)
    case .ggmlIQ3S:
      dequantizeIQ3S(bytes: bytes, count: elementCount, into: out)
    case .ggmlQ8K:
      dequantizeQ8K(bytes: bytes, count: elementCount, into: out)
    case .ggmlIQ1S:
      dequantizeIQ1S(bytes: bytes, count: elementCount, into: out)
    case .ggmlIQ1M:
      dequantizeIQ1M(bytes: bytes, count: elementCount, into: out)
    case .ggmlTQ10:
      dequantizeTQ10(bytes: bytes, count: elementCount, into: out)
    case .ggmlTQ20:
      dequantizeTQ20(bytes: bytes, count: elementCount, into: out)
    case .ggmlMXFP4:
      dequantizeMXFP4(bytes: bytes, count: elementCount, into: out)
    case .ggmlNVFP4:
      dequantizeNVFP4(bytes: bytes, count: elementCount, into: out)
    }
  }

  // MARK: - テスト・パッキング用エンコーダ（Q8_0 / IQ4_NL）

  public static func quantizeQ80(_ values: [Float]) throws -> [UInt8] {
    let count = values.count
    let totalBytes = try QuantFormat.ggmlQ80.byteCount(forElementCount: count)
    var out = [UInt8](repeating: 0, count: totalBytes)
    let blockCount = count / 32

    for b in 0..<blockCount {
      let srcBase = b * 32
      let dstBase = b * 34
      var maxAbs: Float = 0
      for i in 0..<32 {
        let a = abs(values[srcBase + i])
        if a > maxAbs { maxAbs = a }
      }
      let scale = maxAbs / 127.0
      let invScale: Float = scale > 0 ? (1.0 / scale) : 0
      let dBits = Float16Bits(scale).bitPattern
      out[dstBase] = UInt8(dBits & 0xFF)
      out[dstBase + 1] = UInt8(dBits >> 8)

      for i in 0..<32 {
        let scaled = (values[srcBase + i] * invScale).rounded()
        let clamped = max(-127.0, min(127.0, scaled))
        out[dstBase + 2 + i] = UInt8(bitPattern: Int8(clamped))
      }
    }
    return out
  }

  public static func quantizeIQ4NL(_ values: [Float]) throws -> [UInt8] {
    let count = values.count
    let totalBytes = try QuantFormat.ggmlIQ4NL.byteCount(forElementCount: count)
    var out = [UInt8](repeating: 0, count: totalBytes)
    let blockCount = count / 32

    for b in 0..<blockCount {
      let srcBase = b * 32
      let dstBase = b * 18
      var maxAbs: Float = 0
      for i in 0..<32 {
        let a = abs(values[srcBase + i])
        if a > maxAbs { maxAbs = a }
      }
      let scale = maxAbs / 127.0
      let dBits = Float16Bits(scale).bitPattern
      let effectiveScale = Float16Bits(bitPattern: dBits).floatValue
      out[dstBase] = UInt8(dBits & 0xFF)
      out[dstBase + 1] = UInt8(dBits >> 8)

      for j in 0..<16 {
        let lo = nearestIQ4NLIndex(values[srcBase + j], scale: effectiveScale)
        let hi = nearestIQ4NLIndex(values[srcBase + j + 16], scale: effectiveScale)
        out[dstBase + 2 + j] = lo | (hi << 4)
      }
    }
    return out
  }

  private static func nearestIQ4NLIndex(_ value: Float, scale: Float) -> UInt8 {
    guard scale > 0 else { return 8 }
    let normalized = value / scale
    var bestIdx: UInt8 = 0
    var bestDist = Float.infinity
    for idx in 0..<16 {
      let dist = abs(normalized - Float(iq4nlValues[idx]))
      if dist < bestDist {
        bestDist = dist
        bestIdx = UInt8(idx)
      }
    }
    return bestIdx
  }

  // 行列 [rows, cols] を 128x128 ブロック単位の FP32 スケール + FP8 E4M3FN へ量子化する。
  public static func quantizeFP8E4M3Block128(
    _ values: [Float],
    rows: Int,
    cols: Int,
    blockRows: Int = 128,
    blockCols: Int = 128
  ) throws -> (weights: [UInt8], scales: [Float]) {
    guard values.count == rows * cols, rows > 0, cols > 0, blockRows > 0, blockCols > 0 else {
      throw AmatsubameError.invalidQuantizedSize(
        format: QuantFormat.fp8Block128.displayName,
        elementCount: values.count,
        blockSize: blockCols
      )
    }
    let scaleRowCount = (rows + blockRows - 1) / blockRows
    let scaleColCount = (cols + blockCols - 1) / blockCols
    var scales = [Float](repeating: 1.0, count: scaleRowCount * scaleColCount)
    var weights = [UInt8](repeating: 0, count: rows * cols)

    for br in 0..<scaleRowCount {
      let rStart = br * blockRows
      let rEnd = min(rStart + blockRows, rows)
      for bc in 0..<scaleColCount {
        let cStart = bc * blockCols
        let cEnd = min(cStart + blockCols, cols)
        var maxAbs: Float = 0
        for r in rStart..<rEnd {
          let rowBase = r * cols
          for c in cStart..<cEnd {
            let a = abs(values[rowBase + c])
            if a > maxAbs { maxAbs = a }
          }
        }
        let scale = maxAbs > 0 ? (maxAbs / FP8E4M3Bits.maxFiniteValue) : 1.0
        let invScale: Float = maxAbs > 0 ? (1.0 / scale) : 0
        scales[br * scaleColCount + bc] = scale

        for r in rStart..<rEnd {
          let rowBase = r * cols
          for c in cStart..<cEnd {
            weights[rowBase + c] = FP8E4M3Bits(values[rowBase + c] * invScale).bitPattern
          }
        }
      }
    }
    return (weights, scales)
  }

  // MARK: - フォーマット別デクォンタイズ

  private static func dequantizeUnquantized(
    bytes: UnsafeRawBufferPointer,
    dtype: DType,
    count: Int,
    into out: UnsafeMutablePointer<Float>
  ) throws {
    switch dtype {
    case .float32:
      for i in 0..<count {
        out[i] = Float(bitPattern: readUInt32LE(bytes, at: i * 4))
      }
    case .bfloat16:
      for i in 0..<count {
        out[i] = BFloat16Bits(bitPattern: readUInt16LE(bytes, at: i * 2)).floatValue
      }
    case .float16:
      for i in 0..<count {
        out[i] = Float16Bits(bitPattern: readUInt16LE(bytes, at: i * 2)).floatValue
      }
    default:
      throw AmatsubameError.unsupportedDType(dtype.safetensorsCode)
    }
  }

  private static func dequantizeQ80(
    bytes: UnsafeRawBufferPointer,
    count: Int,
    into out: UnsafeMutablePointer<Float>
  ) {
    let blockCount = count / 32
    for b in 0..<blockCount {
      let base = b * 34
      let d = Float16Bits(bitPattern: readUInt16LE(bytes, at: base)).floatValue
      let outBase = b * 32
      for i in 0..<32 {
        let q = Int8(bitPattern: bytes[base + 2 + i])
        out[outBase + i] = d * Float(q)
      }
    }
  }

  private static func dequantizeQ2K(
    bytes: UnsafeRawBufferPointer,
    count: Int,
    into out: UnsafeMutablePointer<Float>
  ) {
    // GGML block_q2_K: 256 要素 = 84 バイト
    // [scales: u8[16] (16B), qs: u8[64] (64B), d: f16 (2B), dmin: f16 (2B)]
    let blockCount = count / 256
    for b in 0..<blockCount {
      let base = b * 84
      let scalesBase = base
      var qBase = base + 16
      let d = Float16Bits(bitPattern: readUInt16LE(bytes, at: base + 80)).floatValue
      let dmin = Float16Bits(bitPattern: readUInt16LE(bytes, at: base + 82)).floatValue
      var yBase = b * 256
      var isIdx = 0

      for _ in 0..<2 {
        var shift = 0
        for _ in 0..<4 {
          let sc0 = bytes[scalesBase + isIdx]
          isIdx += 1
          let dl0 = d * Float(sc0 & 0x0F)
          let ml0 = dmin * Float(sc0 >> 4)
          for l in 0..<16 {
            let q = Int((bytes[qBase + l] >> shift) & 3)
            out[yBase + l] = dl0 * Float(q) - ml0
          }
          yBase += 16

          let sc1 = bytes[scalesBase + isIdx]
          isIdx += 1
          let dl1 = d * Float(sc1 & 0x0F)
          let ml1 = dmin * Float(sc1 >> 4)
          for l in 0..<16 {
            let q = Int((bytes[qBase + l + 16] >> shift) & 3)
            out[yBase + l] = dl1 * Float(q) - ml1
          }
          yBase += 16
          shift += 2
        }
        qBase += 32
      }
    }
  }

  private static func dequantizeQ3K(
    bytes: UnsafeRawBufferPointer,
    count: Int,
    into out: UnsafeMutablePointer<Float>
  ) {
    // GGML block_q3_K: 256 要素 = 110 バイト
    // [hmask: u8[32] (32B), qs: u8[64] (64B), scales: u8[12] (12B), d: f16 (2B)]
    let blockCount = count / 256
    let kmask1: UInt32 = 0x0303_0303
    let kmask2: UInt32 = 0x0F0F_0F0F

    for b in 0..<blockCount {
      let base = b * 110
      let hmBase = base
      var qBase = base + 32
      let scBase = base + 96
      let dAll = Float16Bits(bitPattern: readUInt16LE(bytes, at: base + 108)).floatValue

      let raw0 = readUInt32LE(bytes, at: scBase)
      let raw1 = readUInt32LE(bytes, at: scBase + 4)
      let tmp = readUInt32LE(bytes, at: scBase + 8)
      let aux0 = (raw0 & kmask2) | (((tmp >> 0) & kmask1) << 4)
      let aux1 = (raw1 & kmask2) | (((tmp >> 2) & kmask1) << 4)
      let aux2 = ((raw0 >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4)
      let aux3 = ((raw1 >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4)

      @inline(__always)
      func scaleAt(_ idx: Int) -> Float {
        let word: UInt32
        switch idx >> 2 {
        case 0: word = aux0
        case 1: word = aux1
        case 2: word = aux2
        default: word = aux3
        }
        let byte = UInt8(truncatingIfNeeded: word >> ((idx & 3) * 8))
        return Float(Int(Int8(bitPattern: byte)) - 32)
      }

      var yBase = b * 256
      var isIdx = 0
      var m: UInt8 = 1

      for _ in 0..<2 {
        var shift = 0
        for _ in 0..<4 {
          let dl0 = dAll * scaleAt(isIdx)
          isIdx += 1
          for l in 0..<16 {
            let low = Int((bytes[qBase + l] >> shift) & 3)
            let highSub = (bytes[hmBase + l] & m) != 0 ? 0 : 4
            out[yBase + l] = dl0 * Float(low - highSub)
          }
          yBase += 16

          let dl1 = dAll * scaleAt(isIdx)
          isIdx += 1
          for l in 0..<16 {
            let low = Int((bytes[qBase + l + 16] >> shift) & 3)
            let highSub = (bytes[hmBase + l + 16] & m) != 0 ? 0 : 4
            out[yBase + l] = dl1 * Float(low - highSub)
          }
          yBase += 16

          shift += 2
          m <<= 1
        }
        qBase += 32
      }
    }
  }

  private static func dequantizeQ4K(
    bytes: UnsafeRawBufferPointer,
    count: Int,
    into out: UnsafeMutablePointer<Float>
  ) {
    let blockCount = count / 256
    for b in 0..<blockCount {
      let base = b * 144
      let d = Float16Bits(bitPattern: readUInt16LE(bytes, at: base)).floatValue
      let dmin = Float16Bits(bitPattern: readUInt16LE(bytes, at: base + 2)).floatValue
      let scalesBase = base + 4
      var qBase = base + 16
      var yBase = b * 256

      for subPair in 0..<4 {
        let isIdx = subPair * 2
        let (sc1, m1Raw) = getScaleMinK4(index: isIdx, bytes: bytes, scalesBase: scalesBase)
        let (sc2, m2Raw) = getScaleMinK4(index: isIdx + 1, bytes: bytes, scalesBase: scalesBase)
        let d1 = d * Float(sc1)
        let m1 = dmin * Float(m1Raw)
        let d2 = d * Float(sc2)
        let m2 = dmin * Float(m2Raw)

        for l in 0..<32 {
          out[yBase + l] = d1 * Float(bytes[qBase + l] & 0x0F) - m1
        }
        for l in 0..<32 {
          out[yBase + 32 + l] = d2 * Float(bytes[qBase + l] >> 4) - m2
        }
        qBase += 32
        yBase += 64
      }
    }
  }

  private static func dequantizeQ5K(
    bytes: UnsafeRawBufferPointer,
    count: Int,
    into out: UnsafeMutablePointer<Float>
  ) {
    let blockCount = count / 256
    for b in 0..<blockCount {
      let base = b * 176
      let d = Float16Bits(bitPattern: readUInt16LE(bytes, at: base)).floatValue
      let dmin = Float16Bits(bitPattern: readUInt16LE(bytes, at: base + 2)).floatValue
      let scalesBase = base + 4
      let qhBase = base + 16
      var qlBase = base + 48
      var yBase = b * 256
      var u1: UInt8 = 1
      var u2: UInt8 = 2

      for subPair in 0..<4 {
        let isIdx = subPair * 2
        let (sc1, m1Raw) = getScaleMinK4(index: isIdx, bytes: bytes, scalesBase: scalesBase)
        let (sc2, m2Raw) = getScaleMinK4(index: isIdx + 1, bytes: bytes, scalesBase: scalesBase)
        let d1 = d * Float(sc1)
        let m1 = dmin * Float(m1Raw)
        let d2 = d * Float(sc2)
        let m2 = dmin * Float(m2Raw)

        for l in 0..<32 {
          let low = Int(bytes[qlBase + l] & 0x0F)
          let high = (bytes[qhBase + l] & u1) != 0 ? 16 : 0
          out[yBase + l] = d1 * Float(low + high) - m1
        }
        for l in 0..<32 {
          let low = Int(bytes[qlBase + l] >> 4)
          let high = (bytes[qhBase + l] & u2) != 0 ? 16 : 0
          out[yBase + 32 + l] = d2 * Float(low + high) - m2
        }
        qlBase += 32
        yBase += 64
        u1 <<= 2
        u2 <<= 2
      }
    }
  }

  private static func dequantizeQ6K(
    bytes: UnsafeRawBufferPointer,
    count: Int,
    into out: UnsafeMutablePointer<Float>
  ) {
    let blockCount = count / 256
    for b in 0..<blockCount {
      let base = b * 210
      var qlBase = base
      var qhBase = base + 128
      var scBase = base + 192
      let d = Float16Bits(bitPattern: readUInt16LE(bytes, at: base + 208)).floatValue
      var yBase = b * 256

      for _ in 0..<2 {
        for l in 0..<32 {
          let isIdx = l / 16
          let ql0 = bytes[qlBase + l]
          let ql32 = bytes[qlBase + l + 32]
          let qh = bytes[qhBase + l]

          let q1 = Int((ql0 & 0x0F) | (((qh >> 0) & 3) << 4)) - 32
          let q2 = Int((ql32 & 0x0F) | (((qh >> 2) & 3) << 4)) - 32
          let q3 = Int((ql0 >> 4) | (((qh >> 4) & 3) << 4)) - 32
          let q4 = Int((ql32 >> 4) | (((qh >> 6) & 3) << 4)) - 32

          let sc0 = Float(Int8(bitPattern: bytes[scBase + isIdx]))
          let sc2 = Float(Int8(bitPattern: bytes[scBase + isIdx + 2]))
          let sc4 = Float(Int8(bitPattern: bytes[scBase + isIdx + 4]))
          let sc6 = Float(Int8(bitPattern: bytes[scBase + isIdx + 6]))

          out[yBase + l] = d * sc0 * Float(q1)
          out[yBase + l + 32] = d * sc2 * Float(q2)
          out[yBase + l + 64] = d * sc4 * Float(q3)
          out[yBase + l + 96] = d * sc6 * Float(q4)
        }
        yBase += 128
        qlBase += 64
        qhBase += 32
        scBase += 8
      }
    }
  }

  private static func dequantizeIQ4NL(
    bytes: UnsafeRawBufferPointer,
    count: Int,
    into out: UnsafeMutablePointer<Float>
  ) {
    let blockCount = count / 32
    for b in 0..<blockCount {
      let base = b * 18
      let d = Float16Bits(bitPattern: readUInt16LE(bytes, at: base)).floatValue
      let outBase = b * 32
      for j in 0..<16 {
        let packed = bytes[base + 2 + j]
        out[outBase + j] = d * Float(iq4nlValues[Int(packed & 0x0F)])
        out[outBase + j + 16] = d * Float(iq4nlValues[Int(packed >> 4)])
      }
    }
  }

  private static func dequantizeAffineQ4(
    bytes: UnsafeRawBufferPointer,
    count: Int,
    groupSize: Int,
    into out: UnsafeMutablePointer<Float>
  ) {
    let blockBytes = (groupSize / 2) + 4
    let blockCount = count / groupSize
    let packedBytes = groupSize / 2
    for b in 0..<blockCount {
      let base = b * blockBytes
      let scale = Float16Bits(bitPattern: readUInt16LE(bytes, at: base)).floatValue
      let bias = Float16Bits(bitPattern: readUInt16LE(bytes, at: base + 2)).floatValue
      let outBase = b * groupSize
      for j in 0..<packedBytes {
        let packed = bytes[base + 4 + j]
        out[outBase + j * 2] = scale * Float(packed & 0x0F) + bias
        out[outBase + j * 2 + 1] = scale * Float(packed >> 4) + bias
      }
    }
  }

  private static func dequantizeIQ4XS(
    bytes: UnsafeRawBufferPointer,
    count: Int,
    into out: UnsafeMutablePointer<Float>
  ) {
    // GGML block_iq4_xs: 256 要素 = 136 バイト
    // [d: f16 (2B), scales_h: u16 (2B), scales_l: u8[4] (4B), qs: u8[128] (128B)]
    let blockCount = count / 256
    for b in 0..<blockCount {
      let base = b * 136
      let d = Float16Bits(bitPattern: readUInt16LE(bytes, at: base)).floatValue
      let scalesH = Int(readUInt16LE(bytes, at: base + 2))
      let scalesLBase = base + 4
      let qsBase = base + 8
      let outBase = b * 256

      for ib in 0..<8 {
        let lowNibble = Int((bytes[scalesLBase + (ib >> 1)] >> (4 * (ib & 1))) & 0x0F)
        let highBits = ((scalesH >> (2 * ib)) & 0x03) << 4
        let ls = lowNibble | highBits
        let dl = d * Float(ls - 32)
        let qOff = qsBase + ib * 16
        let yOff = outBase + ib * 32
        for j in 0..<16 {
          let packed = bytes[qOff + j]
          out[yOff + j] = dl * Float(iq4nlValues[Int(packed & 0x0F)])
          out[yOff + j + 16] = dl * Float(iq4nlValues[Int(packed >> 4)])
        }
      }
    }
  }

  private static func dequantizeIQ2XXS(
    bytes: UnsafeRawBufferPointer,
    count: Int,
    into out: UnsafeMutablePointer<Float>
  ) {
    // GGML block_iq2_xxs: 256 要素 = 66B [d: f16(2B), qs: u16[32](64B)]
    let gridPtr = amatsubame_iq2xxs_grid_ptr()!
    let ksigns = amatsubame_ksigns_iq2xs_ptr()!
    let blockCount = count / 256
    for b in 0..<blockCount {
      let base = b * 66
      let d = Float16Bits(bitPattern: readUInt16LE(bytes, at: base)).floatValue
      var yIdx = b * 256
      for ib32 in 0..<8 {
        let qOff = base + 2 + ib32 * 8
        let aux0 = readUInt32LE(bytes, at: qOff)
        let aux1 = readUInt32LE(bytes, at: qOff + 4)
        let db = d * (0.5 + Float(aux1 >> 28)) * 0.25
        for l in 0..<4 {
          let gIdx = Int((aux0 >> (l * 8)) & 0xFF)
          let gVal = gridPtr[gIdx]
          let signs = ksigns[Int((aux1 >> (7 * l)) & 127)]
          for j in 0..<8 {
            let mag = Float((gVal >> (j * 8)) & 0xFF)
            let sgn: Float = (signs & UInt8(1 << j)) != 0 ? -1.0 : 1.0
            out[yIdx + j] = db * mag * sgn
          }
          yIdx += 8
        }
      }
    }
  }

  private static func dequantizeIQ2XS(
    bytes: UnsafeRawBufferPointer,
    count: Int,
    into out: UnsafeMutablePointer<Float>
  ) {
    // GGML block_iq2_xs: 256 要素 = 74B [d: f16(2B), qs: u16[32](64B), scales: u8[8](8B)]
    let gridPtr = amatsubame_iq2xs_grid_ptr()!
    let ksigns = amatsubame_ksigns_iq2xs_ptr()!
    let blockCount = count / 256
    for b in 0..<blockCount {
      let base = b * 74
      let d = Float16Bits(bitPattern: readUInt16LE(bytes, at: base)).floatValue
      var yIdx = b * 256
      for ib32 in 0..<8 {
        let scByte = bytes[base + 66 + ib32]
        let db0 = d * (0.5 + Float(scByte & 0x0F)) * 0.25
        let db1 = d * (0.5 + Float(scByte >> 4)) * 0.25
        for l in 0..<4 {
          let q16 = readUInt16LE(bytes, at: base + 2 + (4 * ib32 + l) * 2)
          let gVal = gridPtr[Int(q16 & 511)]
          let signs = ksigns[Int(q16 >> 9)]
          let db = (l < 2) ? db0 : db1
          for j in 0..<8 {
            let mag = Float((gVal >> (j * 8)) & 0xFF)
            let sgn: Float = (signs & UInt8(1 << j)) != 0 ? -1.0 : 1.0
            out[yIdx + j] = db * mag * sgn
          }
          yIdx += 8
        }
      }
    }
  }

  private static func dequantizeIQ2S(
    bytes: UnsafeRawBufferPointer,
    count: Int,
    into out: UnsafeMutablePointer<Float>
  ) {
    // GGML block_iq2_s: 256 要素 = 82B [d: f16(2B), qs: u8[64](64B), qh: u8[8](8B), scales: u8[8](8B)]
    let gridPtr = amatsubame_iq2s_grid_ptr()!
    let blockCount = count / 256
    for b in 0..<blockCount {
      let base = b * 82
      let d = Float16Bits(bitPattern: readUInt16LE(bytes, at: base)).floatValue
      let qsBase = base + 2
      let signsBase = base + 2 + 32
      let qhBase = base + 66
      let scBase = base + 74
      var yIdx = b * 256
      for ib32 in 0..<8 {
        let scByte = bytes[scBase + ib32]
        let db0 = d * (0.5 + Float(scByte & 0x0F)) * 0.25
        let db1 = d * (0.5 + Float(scByte >> 4)) * 0.25
        let qh = UInt32(bytes[qhBase + ib32])
        for l in 0..<4 {
          let dl = (l < 2) ? db0 : db1
          let qLo = UInt32(bytes[qsBase + ib32 * 4 + l])
          let gIdx = Int(qLo | ((qh << (8 - 2 * l)) & 0x300))
          let gVal = gridPtr[gIdx]
          let signs = bytes[signsBase + ib32 * 4 + l]
          for j in 0..<8 {
            let mag = Float((gVal >> (j * 8)) & 0xFF)
            let sgn: Float = (signs & UInt8(1 << j)) != 0 ? -1.0 : 1.0
            out[yIdx + j] = dl * mag * sgn
          }
          yIdx += 8
        }
      }
    }
  }

  private static func dequantizeIQ3XXS(
    bytes: UnsafeRawBufferPointer,
    count: Int,
    into out: UnsafeMutablePointer<Float>
  ) {
    // GGML block_iq3_xxs: 256 要素 = 98B [d: f16(2B), qs: u8[64](64B), scales_and_signs: u8[32](32B)]
    let gridPtr = amatsubame_iq3xxs_grid_ptr()!
    let ksigns = amatsubame_ksigns_iq2xs_ptr()!
    let blockCount = count / 256
    for b in 0..<blockCount {
      let base = b * 98
      let d = Float16Bits(bitPattern: readUInt16LE(bytes, at: base)).floatValue
      let qsBase = base + 2
      let ssBase = base + 2 + 64
      var yIdx = b * 256
      for ib32 in 0..<8 {
        let aux32 = readUInt32LE(bytes, at: ssBase + ib32 * 4)
        let db = d * (0.5 + Float(aux32 >> 28)) * 0.5
        for l in 0..<4 {
          let signs = ksigns[Int((aux32 >> (7 * l)) & 127)]
          let g1 = gridPtr[Int(bytes[qsBase + ib32 * 8 + 2 * l + 0])]
          let g2 = gridPtr[Int(bytes[qsBase + ib32 * 8 + 2 * l + 1])]
          for j in 0..<4 {
            let m1 = Float((g1 >> (j * 8)) & 0xFF)
            let s1: Float = (signs & UInt8(1 << j)) != 0 ? -1.0 : 1.0
            out[yIdx + j] = db * m1 * s1
            let m2 = Float((g2 >> (j * 8)) & 0xFF)
            let s2: Float = (signs & UInt8(1 << (j + 4))) != 0 ? -1.0 : 1.0
            out[yIdx + j + 4] = db * m2 * s2
          }
          yIdx += 8
        }
      }
    }
  }

  private static func dequantizeIQ3S(
    bytes: UnsafeRawBufferPointer,
    count: Int,
    into out: UnsafeMutablePointer<Float>
  ) {
    // GGML block_iq3_s: 256 要素 = 110B
    // [d: f16(2B), qs: u8[64](64B), qh: u8[8](8B), signs: u8[32](32B), scales: u8[4](4B)]
    let gridPtr = amatsubame_iq3s_grid_ptr()!
    let blockCount = count / 256
    for b in 0..<blockCount {
      let base = b * 110
      let d = Float16Bits(bitPattern: readUInt16LE(bytes, at: base)).floatValue
      let qsBase = base + 2
      let qhBase = base + 66
      let signsBase = base + 74
      let scBase = base + 106
      var yIdx = b * 256
      for ibPair in 0..<4 {
        let scByte = bytes[scBase + ibPair]
        let db1 = d * Float(1 + 2 * Int(scByte & 0x0F))
        let db2 = d * Float(1 + 2 * Int(scByte >> 4))
        for half in 0..<2 {
          let ib32 = ibPair * 2 + half
          let db = (half == 0) ? db1 : db2
          let qh = UInt32(bytes[qhBase + ib32])
          for l in 0..<4 {
            let q0 = UInt32(bytes[qsBase + ib32 * 8 + 2 * l + 0])
            let q1 = UInt32(bytes[qsBase + ib32 * 8 + 2 * l + 1])
            let g1 = gridPtr[Int(q0 | ((qh << (8 - 2 * l)) & 256))]
            let g2 = gridPtr[Int(q1 | ((qh << (7 - 2 * l)) & 256))]
            let signs = bytes[signsBase + ib32 * 4 + l]
            for j in 0..<4 {
              let m1 = Float((g1 >> (j * 8)) & 0xFF)
              let s1: Float = (signs & UInt8(1 << j)) != 0 ? -1.0 : 1.0
              out[yIdx + j] = db * m1 * s1
              let m2 = Float((g2 >> (j * 8)) & 0xFF)
              let s2: Float = (signs & UInt8(1 << (j + 4))) != 0 ? -1.0 : 1.0
              out[yIdx + j + 4] = db * m2 * s2
            }
            yIdx += 8
          }
        }
      }
    }
  }

  private static func dequantizeQ8K(
    bytes: UnsafeRawBufferPointer,
    count: Int,
    into out: UnsafeMutablePointer<Float>
  ) {
    // GGML block_q8_K: 256 要素 = 292B [d: f32(4B), qs: i8[256](256B), bsums: i16[16](32B)]
    let blockCount = count / 256
    for b in 0..<blockCount {
      let base = b * 292
      let d = Float(bitPattern: readUInt32LE(bytes, at: base))
      let yBase = b * 256
      for j in 0..<256 {
        out[yBase + j] = d * Float(Int8(bitPattern: bytes[base + 4 + j]))
      }
    }
  }

  private static func dequantizeIQ1S(
    bytes: UnsafeRawBufferPointer,
    count: Int,
    into out: UnsafeMutablePointer<Float>
  ) {
    // GGML block_iq1_s: 256 要素 = 50B [d: f16(2B), qs: u8[32](32B), qh: u16[8](16B)]
    let gridPtr = amatsubame_iq1s_grid_ptr()!
    let iq1Delta: Float = 0.125
    let blockCount = count / 256
    for b in 0..<blockCount {
      let base = b * 50
      let d = Float16Bits(bitPattern: readUInt16LE(bytes, at: base)).floatValue
      let qsBase = base + 2
      let qhBase = base + 34
      var yIdx = b * 256
      for ib in 0..<8 {
        let qh = readUInt16LE(bytes, at: qhBase + ib * 2)
        let dl = d * Float(2 * Int((qh >> 12) & 7) + 1)
        let delta: Float = (qh & 0x8000) != 0 ? -iq1Delta : iq1Delta
        for l in 0..<4 {
          let gIdx = Int(bytes[qsBase + ib * 4 + l]) | (Int((qh >> (3 * l)) & 7) << 8)
          let gVal = gridPtr[gIdx]
          for j in 0..<8 {
            let v = Float(Int8(bitPattern: UInt8(truncatingIfNeeded: gVal >> (j * 8))))
            out[yIdx + j] = dl * (v + delta)
          }
          yIdx += 8
        }
      }
    }
  }

  private static func dequantizeIQ1M(
    bytes: UnsafeRawBufferPointer,
    count: Int,
    into out: UnsafeMutablePointer<Float>
  ) {
    // GGML block_iq1_m: 256 要素 = 56B [qs: u8[32](32B), qh: u8[16](16B), scales: u8[8](8B)]
    let gridPtr = amatsubame_iq1s_grid_ptr()!
    let iq1Delta: Float = 0.125
    let blockCount = count / 256
    for b in 0..<blockCount {
      let base = b * 56
      let qsBase = base
      let qhBase = base + 32
      let scBase = base + 48
      let sc0 = readUInt16LE(bytes, at: scBase + 0)
      let sc1 = readUInt16LE(bytes, at: scBase + 2)
      let sc2 = readUInt16LE(bytes, at: scBase + 4)
      let sc3 = readUInt16LE(bytes, at: scBase + 6)
      let scArr = (sc0, sc1, sc2, sc3)
      let scaleBits: UInt16 =
        (sc0 >> 12) | ((sc1 >> 8) & 0x00F0) | ((sc2 >> 4) & 0x0F00) | (sc3 & 0xF000)
      let d = Float16Bits(bitPattern: scaleBits).floatValue

      var yIdx = b * 256
      for ib in 0..<8 {
        let scWord: UInt16
        switch ib >> 1 {
        case 0: scWord = scArr.0
        case 1: scWord = scArr.1
        case 2: scWord = scArr.2
        default: scWord = scArr.3
        }
        let shift = 6 * (ib & 1)
        let dl1 = d * Float(2 * Int((scWord >> shift) & 7) + 1)
        let dl2 = d * Float(2 * Int((scWord >> (shift + 3)) & 7) + 1)

        let q0 = Int(bytes[qsBase + ib * 4 + 0])
        let q1 = Int(bytes[qsBase + ib * 4 + 1])
        let q2 = Int(bytes[qsBase + ib * 4 + 2])
        let q3 = Int(bytes[qsBase + ib * 4 + 3])
        let h0 = Int(bytes[qhBase + ib * 2 + 0])
        let h1 = Int(bytes[qhBase + ib * 2 + 1])

        let idx0 = q0 | ((h0 << 8) & 0x700)
        let idx1 = q1 | ((h0 << 4) & 0x700)
        let idx2 = q2 | ((h1 << 8) & 0x700)
        let idx3 = q3 | ((h1 << 4) & 0x700)
        let d0: Float = (h0 & 0x08) != 0 ? -iq1Delta : iq1Delta
        let d1: Float = (h0 & 0x80) != 0 ? -iq1Delta : iq1Delta
        let d2: Float = (h1 & 0x08) != 0 ? -iq1Delta : iq1Delta
        let d3: Float = (h1 & 0x80) != 0 ? -iq1Delta : iq1Delta

        let idxs = (idx0, idx1, idx2, idx3)
        let deltas = (d0, d1, d2, d3)
        for l in 0..<4 {
          let gIdx: Int
          let delta: Float
          switch l {
          case 0: (gIdx, delta) = (idxs.0, deltas.0)
          case 1: (gIdx, delta) = (idxs.1, deltas.1)
          case 2: (gIdx, delta) = (idxs.2, deltas.2)
          default: (gIdx, delta) = (idxs.3, deltas.3)
          }
          let dl = (l < 2) ? dl1 : dl2
          let gVal = gridPtr[gIdx]
          for j in 0..<8 {
            let v = Float(Int8(bitPattern: UInt8(truncatingIfNeeded: gVal >> (j * 8))))
            out[yIdx + j] = dl * (v + delta)
          }
          yIdx += 8
        }
      }
    }
  }

  private static func dequantizeTQ10(
    bytes: UnsafeRawBufferPointer,
    count: Int,
    into out: UnsafeMutablePointer<Float>
  ) {
    // GGML block_tq1_0: 256 要素 = 54B [qs: u8[48](48B), qh: u8[4](4B), d: f16(2B)]
    let pow3: (UInt8, UInt8, UInt8, UInt8, UInt8) = (1, 3, 9, 27, 81)
    let blockCount = count / 256
    for b in 0..<blockCount {
      let base = b * 54
      let d = Float16Bits(bitPattern: readUInt16LE(bytes, at: base + 52)).floatValue
      var yIdx = b * 256

      // 先頭 32 バイト × 5 trits = 160 要素
      for n in 0..<5 {
        let p: UInt8
        switch n {
        case 0: p = pow3.0
        case 1: p = pow3.1
        case 2: p = pow3.2
        case 3: p = pow3.3
        default: p = pow3.4
        }
        for m in 0..<32 {
          let q = bytes[base + m] &* p
          let xi = Int((UInt16(q) &* 3) >> 8)
          out[yIdx] = Float(xi - 1) * d
          yIdx += 1
        }
      }
      // 残り 16 バイト × 5 trits = 80 要素
      for n in 0..<5 {
        let p: UInt8
        switch n {
        case 0: p = pow3.0
        case 1: p = pow3.1
        case 2: p = pow3.2
        case 3: p = pow3.3
        default: p = pow3.4
        }
        for m in 0..<16 {
          let q = bytes[base + 32 + m] &* p
          let xi = Int((UInt16(q) &* 3) >> 8)
          out[yIdx] = Float(xi - 1) * d
          yIdx += 1
        }
      }
      // qh 4 バイト × 4 trits = 16 要素
      for n in 0..<4 {
        let p: UInt8
        switch n {
        case 0: p = pow3.0
        case 1: p = pow3.1
        case 2: p = pow3.2
        default: p = pow3.3
        }
        for j in 0..<4 {
          let q = bytes[base + 48 + j] &* p
          let xi = Int((UInt16(q) &* 3) >> 8)
          out[yIdx] = Float(xi - 1) * d
          yIdx += 1
        }
      }
    }
  }

  private static func dequantizeTQ20(
    bytes: UnsafeRawBufferPointer,
    count: Int,
    into out: UnsafeMutablePointer<Float>
  ) {
    // GGML block_tq2_0: 256 要素 = 66B [qs: u8[64](64B), d: f16(2B)]
    let blockCount = count / 256
    for b in 0..<blockCount {
      let base = b * 66
      let d = Float16Bits(bitPattern: readUInt16LE(bytes, at: base + 64)).floatValue
      var yIdx = b * 256
      for j in stride(from: 0, to: 64, by: 32) {
        for l in 0..<4 {
          let shift = l * 2
          for m in 0..<32 {
            let q = Int((bytes[base + j + m] >> shift) & 3)
            out[yIdx] = Float(q - 1) * d
            yIdx += 1
          }
        }
      }
    }
  }

  private static func dequantizeMXFP4(
    bytes: UnsafeRawBufferPointer,
    count: Int,
    into out: UnsafeMutablePointer<Float>
  ) {
    let nb = count / 32
    for b in 0..<nb {
      let base = b * 17
      let d = e8m0ToFP32Half(bytes[base])
      let yBase = b * 32
      for j in 0..<16 {
        let q = bytes[base + 1 + j]
        out[yBase + j] = Float(fp4Values[Int(q & 0x0F)]) * d
        out[yBase + j + 16] = Float(fp4Values[Int(q >> 4)]) * d
      }
    }
  }

  private static func dequantizeNVFP4(
    bytes: UnsafeRawBufferPointer,
    count: Int,
    into out: UnsafeMutablePointer<Float>
  ) {
    let nb = count / 64
    for b in 0..<nb {
      let base = b * 36
      let yBlock = b * 64
      for s in 0..<4 {
        let d = ue4m3ToFP32Half(bytes[base + s])
        let qBase = base + 4 + s * 8
        let ySub = yBlock + s * 16
        for j in 0..<8 {
          let q = bytes[qBase + j]
          out[ySub + j] = Float(fp4Values[Int(q & 0x0F)]) * d
          out[ySub + j + 8] = Float(fp4Values[Int(q >> 4)]) * d
        }
      }
    }
  }

  private static func dequantizeFP8E4M3(
    bytes: UnsafeRawBufferPointer,
    count: Int,
    into out: UnsafeMutablePointer<Float>
  ) {
    for i in 0..<count {
      let v = FP8E4M3Bits(bitPattern: bytes[i]).floatValue
      out[i] = v.isNaN ? 0 : v
    }
  }

  private static func getScaleMinK4(
    index j: Int,
    bytes: UnsafeRawBufferPointer,
    scalesBase: Int
  ) -> (UInt8, UInt8) {
    if j < 4 {
      return (bytes[scalesBase + j] & 63, bytes[scalesBase + j + 4] & 63)
    }
    let sc = (bytes[scalesBase + j + 4] & 0x0F) | ((bytes[scalesBase + j - 4] >> 6) << 4)
    let m = (bytes[scalesBase + j + 4] >> 4) | ((bytes[scalesBase + j] >> 6) << 4)
    return (sc, m)
  }

  private static func readUInt16LE(_ buffer: UnsafeRawBufferPointer, at offset: Int) -> UInt16 {
    UInt16(buffer[offset]) | (UInt16(buffer[offset + 1]) << 8)
  }

  private static func readUInt32LE(_ buffer: UnsafeRawBufferPointer, at offset: Int) -> UInt32 {
    UInt32(buffer[offset])
      | (UInt32(buffer[offset + 1]) << 8)
      | (UInt32(buffer[offset + 2]) << 16)
      | (UInt32(buffer[offset + 3]) << 24)
  }
}
