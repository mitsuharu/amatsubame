import AmatsubameCore
import Foundation
import Testing

@Suite("GGML 量子化ブロックのデクォンタイズと往復精度")
struct QuantDequantTests {
  private func appendFP16(_ value: Float, to bytes: inout [UInt8]) {
    let bits = Float16Bits(value).bitPattern
    bytes.append(UInt8(bits & 0xFF))
    bytes.append(UInt8(bits >> 8))
  }

  @Test("Q8_0 の量子化・デクォンタイズ往復が高精度に一致する")
  func q80RoundTrip() throws {
    let input: [Float] = (0..<64).map { Float($0 - 32) * 0.125 }
    let encoded = try GGMLDequantizer.quantizeQ80(input)
    #expect(encoded.count == 68)

    let decoded = try encoded.withUnsafeBytes { raw in
      try GGMLDequantizer.dequantizeRow(bytes: raw, elementCount: 64, format: .ggmlQ80)
    }
    #expect(decoded.count == 64)
    for i in 0..<64 {
      #expect(abs(decoded[i] - input[i]) < 0.05)
    }
  }

  @Test("IQ4_NL の非線形 LUT デクォンタイズと往復変換が公式テーブルと一致する")
  func iq4nlExactAndRoundTrip() throws {
    // 既知ブロック: d = 0.5, qs[0] = (15 << 4) | 0 -> y[0] = 0.5 * (-127), y[16] = 0.5 * 113
    var block: [UInt8] = []
    appendFP16(0.5, to: &block)
    block.append(contentsOf: [UInt8](repeating: 0x88, count: 16))
    block[2] = 0xF0

    let out = try block.withUnsafeBytes { raw in
      try GGMLDequantizer.dequantizeRow(bytes: raw, elementCount: 32, format: .ggmlIQ4NL)
    }
    #expect(abs(out[0] - (-63.5)) < 1e-4)
    #expect(abs(out[16] - 56.5) < 1e-4)
    // インデックス 8 の LUT 値は +1 -> 0.5 * 1 = 0.5
    #expect(abs(out[1] - 0.5) < 1e-4)

    // 往復量子化テスト
    let sample: [Float] = (0..<32).map { Float($0 - 16) * 0.25 }
    let encoded = try GGMLDequantizer.quantizeIQ4NL(sample)
    #expect(encoded.count == 18)
    let roundTrip = try encoded.withUnsafeBytes { raw in
      try GGMLDequantizer.dequantizeRow(bytes: raw, elementCount: 32, format: .ggmlIQ4NL)
    }
    #expect(roundTrip.count == 32)
    for i in 0..<32 {
      #expect(abs(roundTrip[i] - sample[i]) < 0.6)
    }
  }

  @Test("Q4_K・Q5_K・Q6_K のスーパーブロック展開が GGML ビット仕様と一致する")
  func kQuantSuperBlocksExact() throws {
    // 1. Q4_K (144B): d=1.0, dmin=0.5, subblock 0: sc=2, m=3, subblock 1: sc=4, m=1
    // q[0] = (5 << 4) | 7 -> y[0] = 1*2*7 - 0.5*3 = 12.5, y[32] = 1*4*5 - 0.5*1 = 19.5
    var q4k = [UInt8](repeating: 0, count: 144)
    let d1 = Float16Bits(1.0).bitPattern
    let dmHalf = Float16Bits(0.5).bitPattern
    q4k[0] = UInt8(d1 & 0xFF)
    q4k[1] = UInt8(d1 >> 8)
    q4k[2] = UInt8(dmHalf & 0xFF)
    q4k[3] = UInt8(dmHalf >> 8)
    q4k[4] = 2  // sc[0]
    q4k[5] = 4  // sc[1]
    q4k[8] = 3  // m[0]
    q4k[9] = 1  // m[1]
    q4k[16] = (5 << 4) | 7

    let y4k = try q4k.withUnsafeBytes { raw in
      try GGMLDequantizer.dequantizeRow(bytes: raw, elementCount: 256, format: .ggmlQ4K)
    }
    #expect(abs(y4k[0] - 12.5) < 1e-4)
    #expect(abs(y4k[32] - 19.5) < 1e-4)

    // 2. Q5_K (176B): 上記に加え qh[0] の bit0=1 (+16), bit1=1 (+16)
    // y[0] = 2 * (7 + 16) - 1.5 = 44.5, y[32] = 4 * (5 + 16) - 0.5 = 83.5
    var q5k = [UInt8](repeating: 0, count: 176)
    q5k[0] = UInt8(d1 & 0xFF)
    q5k[1] = UInt8(d1 >> 8)
    q5k[2] = UInt8(dmHalf & 0xFF)
    q5k[3] = UInt8(dmHalf >> 8)
    q5k[4] = 2
    q5k[5] = 4
    q5k[8] = 3
    q5k[9] = 1
    q5k[16] = 0b0000_0011  // qh[0]: u1=1, u2=2 の両方が 1
    q5k[48] = (5 << 4) | 7

    let y5k = try q5k.withUnsafeBytes { raw in
      try GGMLDequantizer.dequantizeRow(bytes: raw, elementCount: 256, format: .ggmlQ5K)
    }
    #expect(abs(y5k[0] - 44.5) < 1e-4)
    #expect(abs(y5k[32] - 83.5) < 1e-4)

    // 3. Q6_K (210B): d=0.5, sc[0]=2, ql[0]=3 (lo=3, hi=0), qh[0]=0b00_00_00_10 -> q1 = (3 | 32) - 32 = 3
    // y[0] = 0.5 * 2 * 3 = 3.0
    var q6k = [UInt8](repeating: 0, count: 210)
    q6k[0] = 3
    q6k[128] = 0b0000_0010
    q6k[192] = 2
    q6k[208] = UInt8(dmHalf & 0xFF)
    q6k[209] = UInt8(dmHalf >> 8)

    let y6k = try q6k.withUnsafeBytes { raw in
      try GGMLDequantizer.dequantizeRow(bytes: raw, elementCount: 256, format: .ggmlQ6K)
    }
    #expect(abs(y6k[0] - 3.0) < 1e-4)
  }

  @Test("IQ4_XS スーパーブロック展開が GGML ビット仕様（136B / 256要素）と一致する")
  func iq4xsSuperBlockExact() throws {
    // 136 バイト構成: d(2B) + scales_h(2B) + scales_l(4B) + qs(128B)
    // d = 0.5, subblock 0: lo=2, hi=1 -> ls=18 -> dl = 0.5 * (18 - 32) = -7.0
    // subblock 1: lo=5, hi=2 -> ls=37 -> dl = 0.5 * (37 - 32) = +2.5
    // qs[0] = (15 << 4) | 0 -> y[0] = dl0 * (-127) = 889.0, y[16] = dl0 * (+113) = -791.0
    // qs[16] = (8 << 4) | 8 -> y[32] = dl1 * (+1) = 2.5, y[48] = dl1 * (+1) = 2.5
    var iq4xs = [UInt8](repeating: 0, count: 136)
    let dHalf = Float16Bits(0.5).bitPattern
    iq4xs[0] = UInt8(dHalf & 0xFF)
    iq4xs[1] = UInt8(dHalf >> 8)
    // scales_h: subblock 0 hi=1 (bits 0..1 = 0b01), subblock 1 hi=2 (bits 2..3 = 0b10) -> 0b1001 = 0x09
    iq4xs[2] = 0x09
    iq4xs[3] = 0x00
    // scales_l[0]: subblock 0 lo=2 (low nibble), subblock 1 lo=5 (high nibble) -> (5 << 4) | 2 = 0x52
    iq4xs[4] = 0x52
    // qs は offset 8 から開始
    iq4xs[8 + 0] = 0xF0
    iq4xs[8 + 16] = 0x88

    let y = try iq4xs.withUnsafeBytes { raw in
      try GGMLDequantizer.dequantizeRow(bytes: raw, elementCount: 256, format: .ggmlIQ4XS)
    }
    #expect(y.count == 256)
    #expect(abs(y[0] - 889.0) < 1e-3)
    #expect(abs(y[16] - (-791.0)) < 1e-3)
    #expect(abs(y[32] - 2.5) < 1e-4)
    #expect(abs(y[48] - 2.5) < 1e-4)

    // ブロック長不足はエラーを返す
    #expect(throws: AmatsubameError.self) {
      let shortBytes = [UInt8](repeating: 0, count: 100)
      _ = try shortBytes.withUnsafeBytes { raw in
        try GGMLDequantizer.dequantizeRow(bytes: raw, elementCount: 256, format: .ggmlIQ4XS)
      }
    }
  }
}
