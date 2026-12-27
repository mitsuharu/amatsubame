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

    // 4. Q2_K (84B): scales[0]=(2<<4)|3 (sc=3, m=2), scales[1]=(1<<4)|5 (sc=5, m=1),
    //    qs[0] = 0b00_00_01_10 (j=0 -> q=2, j=1 -> q=1), qs[16] = 0b00_00_00_11 (j=0 -> q=3),
    //    scales[2] = (3<<4)|4 (sc=4, m=3), d=0.5, dmin=0.25
    //    y[0]  = 0.5 * 3 * 2 - 0.25 * 2 = 2.5
    //    y[16] = 0.5 * 5 * 3 - 0.25 * 1 = 7.25
    //    y[32] = 0.5 * 4 * 1 - 0.25 * 3 = 1.25
    var q2k = [UInt8](repeating: 0, count: 84)
    let dmQuarter = Float16Bits(0.25).bitPattern
    q2k[0] = (2 << 4) | 3
    q2k[1] = (1 << 4) | 5
    q2k[2] = (3 << 4) | 4
    q2k[16 + 0] = 0b00_00_01_10
    q2k[16 + 16] = 0b00_00_00_11
    q2k[80] = UInt8(dmHalf & 0xFF)
    q2k[81] = UInt8(dmHalf >> 8)
    q2k[82] = UInt8(dmQuarter & 0xFF)
    q2k[83] = UInt8(dmQuarter >> 8)

    let y2k = try q2k.withUnsafeBytes { raw in
      try GGMLDequantizer.dequantizeRow(bytes: raw, elementCount: 256, format: .ggmlQ2K)
    }
    #expect(abs(y2k[0] - 2.5) < 1e-4)
    #expect(abs(y2k[16] - 7.25) < 1e-4)
    #expect(abs(y2k[32] - 1.25) < 1e-4)

    // 5. Q3_K (110B): d=0.5,
    //    scales[0] lo4=3 (is=0) + scales[8] bits 0..1=2 -> sc[0] = 35 -> (35-32) = +3
    //    scales[1] lo4=1 (is=1) + scales[9] bits 0..1=1 -> sc[1] = 17 -> (17-32) = -15
    //    scales[0] hi4=4 (is=8) + scales[8] bits 4..5=2 -> sc[8] = 36 -> (36-32) = +4
    //    hmask[0]=0b0001_0001 (bit0=1 -> m=1 で正, bit4=1 -> m=16 で正), hmask[16]=0 (bit0=0 -> -4)
    //    qs[0] = 0b00_00_01_10 (j=0 -> q2=2, hmask bit0=1 -> q=+2; j=1 -> q2=1, hmask bit1=0 -> q=1-4=-3)
    //    qs[16] = 0b00_00_00_11 (j=0 -> q2=3, hmask bit0=0 -> q=3-4=-1)
    //    qs[32] = 0b00_00_00_01 (half1, j=0 -> q2=1, hmask bit4=1 -> q=+1)
    //    y[0]   = 0.5 * (+3) * (+2) = +3.0
    //    y[16]  = 0.5 * (-15) * (-1) = +7.5
    //    y[128] = 0.5 * (+4) * (+1) = +2.0
    var q3k = [UInt8](repeating: 0, count: 110)
    q3k[0] = 0b0001_0001
    q3k[32 + 0] = 0b00_00_01_10
    q3k[32 + 16] = 0b00_00_00_11
    q3k[32 + 32] = 0b00_00_00_01
    q3k[96 + 0] = (4 << 4) | 3
    q3k[96 + 1] = 1
    q3k[96 + 8] = (2 << 4) | 2
    q3k[96 + 9] = 1
    q3k[108] = UInt8(dmHalf & 0xFF)
    q3k[109] = UInt8(dmHalf >> 8)

    let y3k = try q3k.withUnsafeBytes { raw in
      try GGMLDequantizer.dequantizeRow(bytes: raw, elementCount: 256, format: .ggmlQ3K)
    }
    #expect(abs(y3k[0] - 3.0) < 1e-4)
    #expect(abs(y3k[16] - 7.5) < 1e-4)
    #expect(abs(y3k[128] - 2.0) < 1e-4)
  }

  @Test("IQ2_XXS・IQ2_XS・IQ2_S・IQ3_XXS・IQ3_S のグリッド LUT 展開が公式 GGML 仕様と一致する")
  func importanceQuantSuperBlocksExact() throws {
    let d1 = Float16Bits(1.0).bitPattern
    let dmHalf = Float16Bits(0.5).bitPattern
    // 1. IQ2_XXS (66B): d=1.0, ib32=0: aux0 byte0=0 (grid[0]=0x0808080808080808 -> all 8),
    //    aux1 = (3 << 28) | 1 (sc=3 -> db = 1.0*(0.5+3)*0.25 = 0.875, s7=1 -> ksigns[1]=129 -> bit0,bit7 負)
    //    y[0] = -7.0, y[1] = +7.0, y[7] = -7.0
    var iq2xxs = [UInt8](repeating: 0, count: 66)
    iq2xxs[0] = UInt8(d1 & 0xFF)
    iq2xxs[1] = UInt8(d1 >> 8)
    let aux1XXS: UInt32 = (3 << 28) | 1
    iq2xxs[6] = UInt8(aux1XXS & 0xFF)
    iq2xxs[7] = UInt8((aux1XXS >> 8) & 0xFF)
    iq2xxs[8] = UInt8((aux1XXS >> 16) & 0xFF)
    iq2xxs[9] = UInt8((aux1XXS >> 24) & 0xFF)
    let y2xxs = try iq2xxs.withUnsafeBytes { raw in
      try GGMLDequantizer.dequantizeRow(bytes: raw, elementCount: 256, format: .ggmlIQ2XXS)
    }
    #expect(abs(y2xxs[0] - (-7.0)) < 1e-4)
    #expect(abs(y2xxs[1] - 7.0) < 1e-4)
    #expect(abs(y2xxs[7] - (-7.0)) < 1e-4)

    // 2. IQ2_XS (74B): d=1.0, scales[0]=(1<<4)|3 (db0=0.875, db1=0.375),
    //    qs[0] = (1 << 9) | 0 (grid[0]=all 8, s7=1 -> bit0,bit7 負) -> y[0]=-7.0, y[1]=+7.0
    var iq2xs = [UInt8](repeating: 0, count: 74)
    iq2xs[0] = UInt8(d1 & 0xFF)
    iq2xs[1] = UInt8(d1 >> 8)
    let q0XS: UInt16 = (1 << 9) | 0
    iq2xs[2] = UInt8(q0XS & 0xFF)
    iq2xs[3] = UInt8(q0XS >> 8)
    iq2xs[66] = (1 << 4) | 3
    let y2xs = try iq2xs.withUnsafeBytes { raw in
      try GGMLDequantizer.dequantizeRow(bytes: raw, elementCount: 256, format: .ggmlIQ2XS)
    }
    #expect(abs(y2xs[0] - (-7.0)) < 1e-4)
    #expect(abs(y2xs[1] - 7.0) < 1e-4)
    #expect(abs(y2xs[16] - 3.0) < 1e-4)

    // 3. IQ2_S (82B): d=1.0, scales[0]=(2<<4)|3 (db0=0.875, db1=0.625), signs[0]=0b0000_0010 (bit1 負)
    //    qs[0]=0, qh[0]=0 -> grid[0]=all 8 -> y[0]=+7.0, y[1]=-7.0, y[16]=+5.0
    var iq2s = [UInt8](repeating: 0, count: 82)
    iq2s[0] = UInt8(d1 & 0xFF)
    iq2s[1] = UInt8(d1 >> 8)
    iq2s[34] = 0b0000_0010
    iq2s[74] = (2 << 4) | 3
    let y2s = try iq2s.withUnsafeBytes { raw in
      try GGMLDequantizer.dequantizeRow(bytes: raw, elementCount: 256, format: .ggmlIQ2S)
    }
    #expect(abs(y2s[0] - 7.0) < 1e-4)
    #expect(abs(y2s[1] - (-7.0)) < 1e-4)
    #expect(abs(y2s[16] - 5.0) < 1e-4)

    // 4. IQ3_XXS (98B): d=1.0, aux32=(1<<28)|1 (db = 1.0*(0.5+1)*0.5 = 0.75, ksigns[1]=129 -> bit0,bit7 負)
    //    qs[0]=0, qs[1]=0 (iq3xxs_grid[0]=0x04040404 -> all 4) -> y[0]=-3.0, y[1]=+3.0, y[7]=-3.0
    var iq3xxs = [UInt8](repeating: 0, count: 98)
    iq3xxs[0] = UInt8(d1 & 0xFF)
    iq3xxs[1] = UInt8(d1 >> 8)
    let aux3XXS: UInt32 = (1 << 28) | 1
    iq3xxs[66] = UInt8(aux3XXS & 0xFF)
    iq3xxs[67] = UInt8((aux3XXS >> 8) & 0xFF)
    iq3xxs[68] = UInt8((aux3XXS >> 16) & 0xFF)
    iq3xxs[69] = UInt8((aux3XXS >> 24) & 0xFF)
    let y3xxs = try iq3xxs.withUnsafeBytes { raw in
      try GGMLDequantizer.dequantizeRow(bytes: raw, elementCount: 256, format: .ggmlIQ3XXS)
    }
    #expect(abs(y3xxs[0] - (-3.0)) < 1e-4)
    #expect(abs(y3xxs[1] - 3.0) < 1e-4)
    #expect(abs(y3xxs[7] - (-3.0)) < 1e-4)

    // 5. IQ3_S (110B): d=0.5, scales[0]=(2<<4)|1 (db1=0.5*(1+2*1)=1.5, db2=0.5*(1+2*2)=2.5),
    //    qs[0]=1 (iq3s_grid[1]=0x01010103 -> [3,1,1,1]), signs[0]=0b0000_0001 (bit0 負)
    //    y[0] = -4.5, y[1] = +1.5, y[32] = +2.5
    var iq3s = [UInt8](repeating: 0, count: 110)
    iq3s[0] = UInt8(dmHalf & 0xFF)
    iq3s[1] = UInt8(dmHalf >> 8)
    iq3s[2] = 1
    iq3s[74] = 0b0000_0001
    iq3s[106] = (2 << 4) | 1
    let y3s = try iq3s.withUnsafeBytes { raw in
      try GGMLDequantizer.dequantizeRow(bytes: raw, elementCount: 256, format: .ggmlIQ3S)
    }
    #expect(abs(y3s[0] - (-4.5)) < 1e-4)
    #expect(abs(y3s[1] - 1.5) < 1e-4)
    #expect(abs(y3s[32] - 2.5) < 1e-4)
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

  @Test("FastCPUQuantGEMM が全量子化フォーマットと複数行タイル（1..5 行）で GGMLDequantizer 参照と一致する")
  func fastCPUQuantGEMMParityAllFormats() throws {
    let inFeatures = 256
    let outFeatures = 12
    let rows = 5
    let x: [Float] = (0..<(rows * inFeatures)).map { i in
      Float((i * 17) % 29 - 14) * 0.05
    }

    let formats: [QuantFormat] = [
      .ggmlIQ4XS, .ggmlIQ2XXS, .ggmlIQ2XS, .ggmlIQ2S, .ggmlIQ3XXS, .ggmlIQ3S,
      .ggmlQ2K, .ggmlQ3K, .ggmlQ4K, .ggmlQ5K, .ggmlQ6K, .ggmlQ80, .ggmlIQ4NL,
      .none(.float32), .none(.float16), .none(.bfloat16),
    ]

    for format in formats {
      let rowBytes = try format.byteCount(forElementCount: inFeatures)
      var weights = [UInt8](repeating: 0, count: outFeatures * rowBytes)
      // 決定的な有効ビットパターンを埋める（Float16 スケールが NaN/Inf にならない範囲に制限）
      for o in 0..<outFeatures {
        let base = o * rowBytes
        switch format {
        case .none(.float32):
          for k in 0..<inFeatures {
            var v = Float((o * 7 + k * 3) % 19 - 9) * 0.1
            withUnsafeBytes(of: &v) { raw in
              for b in 0..<4 { weights[base + k * 4 + b] = raw[b] }
            }
          }
        case .none(.float16):
          for k in 0..<inFeatures {
            let bits = Float16Bits(Float((o * 5 + k) % 15 - 7) * 0.1).bitPattern
            weights[base + k * 2] = UInt8(bits & 0xFF)
            weights[base + k * 2 + 1] = UInt8(bits >> 8)
          }
        case .none(.bfloat16):
          for k in 0..<inFeatures {
            let bits = BFloat16Bits(Float((o * 5 + k) % 15 - 7) * 0.1).bitPattern
            weights[base + k * 2] = UInt8(bits & 0xFF)
            weights[base + k * 2 + 1] = UInt8(bits >> 8)
          }
        default:
          for i in 0..<rowBytes {
            weights[base + i] = UInt8((o * 31 + i * 13 + 7) & 0xFF)
          }
          // 先頭 Float16 スケール（および Q4_K/Q5_K の dmin、Q6_K の末尾 d）を安全な有限値へ設定
          let safeD = Float16Bits(0.125 + Float(o) * 0.01).bitPattern
          let safeDMin = Float16Bits(0.0625 + Float(o) * 0.005).bitPattern
          if format == .ggmlQ2K {
            weights[base + 80] = UInt8(safeD & 0xFF)
            weights[base + 81] = UInt8(safeD >> 8)
            weights[base + 82] = UInt8(safeDMin & 0xFF)
            weights[base + 83] = UInt8(safeDMin >> 8)
          } else if format == .ggmlQ3K {
            weights[base + 108] = UInt8(safeD & 0xFF)
            weights[base + 109] = UInt8(safeD >> 8)
          } else if format == .ggmlQ6K {
            weights[base + 208] = UInt8(safeD & 0xFF)
            weights[base + 209] = UInt8(safeD >> 8)
          } else if format == .ggmlQ80 {
            for blk in 0..<(inFeatures / 32) {
              weights[base + blk * 34] = UInt8(safeD & 0xFF)
              weights[base + blk * 34 + 1] = UInt8(safeD >> 8)
            }
          } else if format == .ggmlIQ4NL {
            for blk in 0..<(inFeatures / 32) {
              weights[base + blk * 18] = UInt8(safeD & 0xFF)
              weights[base + blk * 18 + 1] = UInt8(safeD >> 8)
            }
          } else {
            weights[base] = UInt8(safeD & 0xFF)
            weights[base + 1] = UInt8(safeD >> 8)
            if format == .ggmlQ4K || format == .ggmlQ5K {
              weights[base + 2] = UInt8(safeDMin & 0xFF)
              weights[base + 3] = UInt8(safeDMin >> 8)
            }
          }
        }
      }

      // 参照値（GGMLDequantizer.dequantizeRow + スカラー積和）
      var expected = [Float](repeating: 0, count: rows * outFeatures)
      try weights.withUnsafeBytes { raw in
        for o in 0..<outFeatures {
          let slice = UnsafeRawBufferPointer(
            rebasing: raw[(o * rowBytes)..<((o + 1) * rowBytes)]
          )
          let wRow = try GGMLDequantizer.dequantizeRow(
            bytes: slice,
            elementCount: inFeatures,
            format: format
          )
          for r in 0..<rows {
            var acc: Float = 0
            for k in 0..<inFeatures {
              acc += x[r * inFeatures + k] * wRow[k]
            }
            expected[r * outFeatures + o] = acc
          }
        }
      }

      // 並列 SIMD8 融合カーネル
      var actual = [Float](repeating: 0, count: rows * outFeatures)
      let ok = x.withUnsafeBufferPointer { xBuf in
        weights.withUnsafeBufferPointer { wBuf in
          actual.withUnsafeMutableBufferPointer { yBuf in
            FastCPUQuantGEMM.matmul(
              x: xBuf.baseAddress!,
              rows: rows,
              inFeatures: inFeatures,
              weights: wBuf.baseAddress!,
              outFeatures: outFeatures,
              format: format,
              rowWeightBytes: rowBytes,
              output: yBuf.baseAddress!
            )
          }
        }
      }
      #expect(ok)

      var maxDiff: Float = 0
      var maxRef: Float = 1.0
      for i in 0..<expected.count {
        let diff = abs(expected[i] - actual[i])
        if diff > maxDiff { maxDiff = diff }
        let mag = abs(expected[i])
        if mag > maxRef { maxRef = mag }
      }
      let tol = max(Float(1e-3), maxRef * Float(1e-5))
      #expect(
        maxDiff < tol,
        "Format \(format.displayName) maxDiff=\(maxDiff) tol=\(tol) maxRef=\(maxRef)"
      )
    }
  }

  @Test(
    "FastCPUQuantGEMM.runMoEExpertsBatch matches FP32 reference across all 5 AVX2 Q8_K formats (Decode r=1 and Prefill r=5)"
  )
  func testFastCPUMoEBatchAVX2Parity() throws {
    let formats: [QuantFormat] = [
      .ggmlIQ4XS, .ggmlIQ2XXS, .ggmlIQ2XS, .ggmlIQ2S, .ggmlIQ3XXS, .ggmlIQ3S,
      .ggmlQ2K, .ggmlQ3K, .ggmlQ4K, .ggmlQ5K, .ggmlQ6K, .ggmlQ80,
    ]
    let hiddenSize = 256
    let interSize = 256
    let seqLen = 19

    var state: UInt64 = 0xCAFE_BABE_1234_5678
    func nextByte() -> UInt8 {
      state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
      return UInt8((state >> 56) & 0xFF)
    }

    let safeD = Float16Bits(0.03125).bitPattern
    let safeDMin = Float16Bits(0.015625).bitPattern

    func makeQuantMatrix(rows: Int, cols: Int, format: QuantFormat) throws -> ([UInt8], Int) {
      let rowBytes = try format.byteCount(forElementCount: cols)
      var bytes = [UInt8](repeating: 0, count: rows * rowBytes)
      for i in 0..<bytes.count { bytes[i] = nextByte() }
      for r in 0..<rows {
        let base = r * rowBytes
        if format == .ggmlQ2K {
          bytes[base + 80] = UInt8(safeD & 0xFF)
          bytes[base + 81] = UInt8(safeD >> 8)
          bytes[base + 82] = UInt8(safeDMin & 0xFF)
          bytes[base + 83] = UInt8(safeDMin >> 8)
        } else if format == .ggmlQ3K {
          bytes[base + 108] = UInt8(safeD & 0xFF)
          bytes[base + 109] = UInt8(safeD >> 8)
        } else if format == .ggmlQ6K {
          bytes[base + 208] = UInt8(safeD & 0xFF)
          bytes[base + 209] = UInt8(safeD >> 8)
        } else if format == .ggmlQ80 {
          for blk in 0..<(cols / 32) {
            bytes[base + blk * 34] = UInt8(safeD & 0xFF)
            bytes[base + blk * 34 + 1] = UInt8(safeD >> 8)
          }
        } else {
          bytes[base] = UInt8(safeD & 0xFF)
          bytes[base + 1] = UInt8(safeD >> 8)
          if format == .ggmlQ4K || format == .ggmlQ5K {
            bytes[base + 2] = UInt8(safeDMin & 0xFF)
            bytes[base + 3] = UInt8(safeDMin >> 8)
          }
        }
      }
      return (bytes, rowBytes)
    }

    func dequantAll(_ bytes: [UInt8], rows: Int, cols: Int, rowBytes: Int, format: QuantFormat)
      throws -> [Float]
    {
      var out = [Float](repeating: 0, count: rows * cols)
      try bytes.withUnsafeBytes { raw in
        for r in 0..<rows {
          let slice = UnsafeRawBufferPointer(rebasing: raw[(r * rowBytes)..<((r + 1) * rowBytes)])
          let rowF = try GGMLDequantizer.dequantizeRow(
            bytes: slice, elementCount: cols, format: format)
          for c in 0..<cols { out[r * cols + c] = rowF[c] }
        }
      }
      return out
    }

    let hidden: [Float] = (0..<(seqLen * hiddenSize)).map { i in
      sin(Float(i) * 0.041) * 0.75 + cos(Float(i) * 0.017) * 0.25
    }

    for format in formats {
      let (gateBytes, gateRowBytes) = try makeQuantMatrix(
        rows: interSize, cols: hiddenSize, format: format)
      let (upBytes, upRowBytes) = try makeQuantMatrix(
        rows: interSize, cols: hiddenSize, format: format)
      let (downBytes, downRowBytes) = try makeQuantMatrix(
        rows: hiddenSize, cols: interSize, format: format)

      let gateF = try dequantAll(
        gateBytes, rows: interSize, cols: hiddenSize, rowBytes: gateRowBytes, format: format)
      let upF = try dequantAll(
        upBytes, rows: interSize, cols: hiddenSize, rowBytes: upRowBytes, format: format)
      let downF = try dequantAll(
        downBytes, rows: hiddenSize, cols: interSize, rowBytes: downRowBytes, format: format)

      // 1) Decode（bCount == 1 -> r1 特化）、2) Prefill（bCount == 5 -> 4行+余り1）、
      // 3) 非連続トークン集合の大バッチ（bCount == 13 -> 4行×3+余り1・hiddenQ8K 直接間接参照）
      let cases: [([Int], [Float], Int)] = [
        ([0], [0.7], 1),
        ([0, 1, 2, 3, 4], [0.5, 0.3, 0.8, 0.2, 0.6], 5),
        (
          [18, 2, 15, 0, 9, 11, 4, 7, 17, 1, 13, 6, 10],
          [0.12, 0.25, 0.08, 0.19, 0.31, 0.07, 0.22, 0.15, 0.09, 0.28, 0.11, 0.17, 0.21],
          seqLen
        ),
      ]
      for (tokIndices, tokWeights, curSeq) in cases {
        let curHidden = Array(hidden[0..<(curSeq * hiddenSize)])
        var expected = [Float](repeating: 0, count: curSeq * hiddenSize)
        for (idx, tok) in tokIndices.enumerated() {
          var act = [Float](repeating: 0, count: interSize)
          for o in 0..<interSize {
            var gv: Float = 0
            var uv: Float = 0
            for k in 0..<hiddenSize {
              let xk = curHidden[tok * hiddenSize + k]
              gv += xk * gateF[o * hiddenSize + k]
              uv += xk * upF[o * hiddenSize + k]
            }
            act[o] = (gv / (1.0 + expf(-gv))) * uv
          }
          let w = tokWeights[idx]
          for d in 0..<hiddenSize {
            var dv: Float = 0
            for o in 0..<interSize {
              dv += act[o] * downF[d * interSize + o]
            }
            expected[tok * hiddenSize + d] += dv * w
          }
        }

        var actual = [Float](repeating: 0, count: curSeq * hiddenSize)
        let ok = gateBytes.withUnsafeBufferPointer { gBuf in
          upBytes.withUnsafeBufferPointer { uBuf in
            downBytes.withUnsafeBufferPointer { dBuf in
              let job = FastCPUQuantGEMM.ExpertJob(
                gatePtr: gBuf.baseAddress!,
                upPtr: uBuf.baseAddress!,
                downPtr: dBuf.baseAddress!,
                gateFormat: format,
                upFormat: format,
                downFormat: format,
                gateRowBytes: gateRowBytes,
                upRowBytes: upRowBytes,
                downRowBytes: downRowBytes,
                tokenIndices: tokIndices,
                tokenWeights: tokWeights
              )
              return FastCPUQuantGEMM.runMoEExpertsBatch(
                jobs: [job],
                hiddenStates: curHidden,
                seqLen: curSeq,
                hiddenSize: hiddenSize,
                moeIntermediateSize: interSize,
                accum: &actual
              )
            }
          }
        }
        #expect(ok)

        var maxErr: Float = 0
        var maxRef: Float = 1e-6
        for i in 0..<expected.count {
          maxErr = max(maxErr, abs(expected[i] - actual[i]))
          maxRef = max(maxRef, abs(expected[i]))
        }
        let relErr = maxErr / maxRef
        #expect(
          relErr < 0.02,
          "MoE batch format=\(format.displayName) seq=\(curSeq) relErr=\(relErr) maxErr=\(maxErr)"
        )
      }
    }
  }

  @Test(
    "CPUWorkerPool spin-then-park barrier handles rapid waves and sleep-wakeup without deadlock")
  func testCPUWorkerPoolSpinThenParkBarrier() {
    let pool = CPUWorkerPool(threadCount: 4)
    let count = 256
    var out = [Int](repeating: 0, count: count)

    // 1. 連続 150 バリア（スピン経路）
    for wave in 1...150 {
      out.withUnsafeMutableBufferPointer { buf in
        let addr = UInt(bitPattern: buf.baseAddress!)
        pool.parallelForRange(count: count, minChunkPerThread: 8) { start, end in
          let ptr = UnsafeMutablePointer<Int>(bitPattern: addr)!
          for i in start..<end {
            ptr[i] += wave
          }
        }
      }
    }

    // 2. ワーカーが NSCondition へスリープするまで待機し、スリープからの起床（Dekker 順序）を検証
    Thread.sleep(forTimeInterval: 0.03)

    for wave in 151...200 {
      out.withUnsafeMutableBufferPointer { buf in
        let addr = UInt(bitPattern: buf.baseAddress!)
        pool.parallelForRange(count: count, minChunkPerThread: 8) { start, end in
          let ptr = UnsafeMutablePointer<Int>(bitPattern: addr)!
          for i in start..<end {
            ptr[i] += wave
          }
        }
      }
    }

    let expectedSum = (200 * 201) / 2
    for i in 0..<count {
      #expect(out[i] == expectedSum)
    }
  }
}
