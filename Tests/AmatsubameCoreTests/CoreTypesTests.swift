import AmatsubameCore
import Testing

@Suite("DType と浮動小数点ビット変換")
struct DTypeTests {
  @Test("Safetensors 型コードの往復変換とバイトサイズが一貫している")
  func safetensorsCodeRoundTrip() throws {
    let expectedBytes: [DType: Int] = [
      .float32: 4,
      .float16: 2,
      .bfloat16: 2,
      .float8E4M3: 1,
      .int8: 1,
      .int32: 4,
      .int64: 8,
      .uint8: 1,
    ]
    for dtype in DType.allCases {
      let parsed = try DType(safetensorsCode: dtype.safetensorsCode)
      #expect(parsed == dtype)
      #expect(dtype.byteSize == expectedBytes[dtype])
    }
  }

  @Test("未対応の Safetensors 型コードはエラーになる")
  func unsupportedSafetensorsCodeThrows() {
    #expect(throws: AmatsubameError.unsupportedDType("F64")) {
      _ = try DType(safetensorsCode: "F64")
    }
  }

  @Test("BFloat16 の丸め・特殊値（0, -0, Inf, NaN, tie-to-even）が正確である")
  func bfloat16Conversions() {
    #expect(BFloat16Bits(1.0).bitPattern == 0x3F80)
    #expect(BFloat16Bits(-2.5).floatValue == -2.5)
    #expect(BFloat16Bits(0.0).bitPattern == 0x0000)
    #expect(BFloat16Bits(-0.0).bitPattern == 0x8000)
    #expect(BFloat16Bits(Float.infinity).floatValue == Float.infinity)
    #expect(BFloat16Bits(-Float.infinity).floatValue == -Float.infinity)
    #expect(BFloat16Bits(Float.nan).floatValue.isNaN)

    // Round-to-nearest-even の境界値確認
    let evenTie = Float(bitPattern: 0x3F80_8000)
    let oddTie = Float(bitPattern: 0x3F81_8000)
    #expect(BFloat16Bits(evenTie).bitPattern == 0x3F80)
    #expect(BFloat16Bits(oddTie).bitPattern == 0x3F82)
  }

  @Test("Float16 の通常値・非正規化数・オーバーフロー・特殊値が正確である")
  func float16Conversions() {
    #expect(Float16Bits(0.0).bitPattern == 0x0000)
    #expect(Float16Bits(-0.0).bitPattern == 0x8000)
    #expect(Float16Bits(1.0).bitPattern == 0x3C00)
    #expect(Float16Bits(-2.0).bitPattern == 0xC000)
    #expect(Float16Bits(65504.0).bitPattern == 0x7BFF)
    #expect(Float16Bits(65504.0).floatValue == 65504.0)

    // 最大有限値超過は Inf になる
    #expect(Float16Bits(100_000.0).bitPattern == 0x7C00)
    #expect(Float16Bits(-100_000.0).bitPattern == 0xFC00)
    #expect(Float16Bits(Float.infinity).floatValue == Float.infinity)
    #expect(Float16Bits(Float.nan).floatValue.isNaN)

    // 最小の非正規化数 2^-24（0x0001）の往復
    let minSubnormal = Float16Bits(bitPattern: 0x0001)
    #expect(minSubnormal.floatValue == Float(1.0 / 16_777_216.0))
    #expect(Float16Bits(minSubnormal.floatValue).bitPattern == 0x0001)

    // 最小の正規化数 2^-14（0x0400）の往復
    let minNormal = Float16Bits(bitPattern: 0x0400)
    #expect(minNormal.floatValue == Float(1.0 / 16_384.0))
    #expect(Float16Bits(minNormal.floatValue).bitPattern == 0x0400)

    // 極小値は符号を保って 0 へアンダーフローする
    #expect(Float16Bits(-1e-12).bitPattern == 0x8000)
  }
}

@Suite("QuantFormat とブロックサイズ計算")
struct QuantFormatTests {
  @Test("GGML 各量子化フォーマットのブロックサイズと総バイト数が仕様どおりである")
  func ggmlQuantByteCounts() throws {
    #expect(try QuantFormat.ggmlQ80.byteCount(forElementCount: 32) == 34)
    #expect(try QuantFormat.ggmlQ4K.byteCount(forElementCount: 256) == 144)
    #expect(try QuantFormat.ggmlQ5K.byteCount(forElementCount: 256) == 176)
    #expect(try QuantFormat.ggmlQ6K.byteCount(forElementCount: 256) == 210)
    #expect(try QuantFormat.ggmlIQ4NL.byteCount(forElementCount: 32) == 18)
    #expect(try QuantFormat.ggmlIQ4XS.byteCount(forElementCount: 256) == 136)
    #expect(try QuantFormat.affineQ4(groupSize: 64).byteCount(forElementCount: 64) == 36)

    // 実モデル Qwen4 Engram テーブル（128 x 160,003,584 要素, IQ4_NL）のサイズ確認（約 11.52 GB）
    let engramElements = 128 * 160_003_584
    let engramBytes = try QuantFormat.ggmlIQ4NL.byteCount(forElementCount: engramElements)
    #expect(engramBytes == 11_520_258_048)
  }

  @Test("ブロックサイズで割り切れない要素数や不正なグループサイズはエラーになる")
  func misalignedElementCountThrows() {
    #expect(
      throws: AmatsubameError.invalidQuantizedSize(
        format: "Q4_K",
        elementCount: 128,
        blockSize: 256
      )
    ) {
      _ = try QuantFormat.ggmlQ4K.byteCount(forElementCount: 128)
    }

    #expect(
      throws: AmatsubameError.invalidQuantizedSize(
        format: "Q8_0",
        elementCount: -32,
        blockSize: 32
      )
    ) {
      _ = try QuantFormat.ggmlQ80.byteCount(forElementCount: -32)
    }

    #expect(
      throws: AmatsubameError.invalidQuantizedSize(
        format: "AFFINE_Q4_G3",
        elementCount: 6,
        blockSize: 3
      )
    ) {
      _ = try QuantFormat.affineQ4(groupSize: 3).byteCount(forElementCount: 6)
    }
  }
}

@Suite("TensorShape の形状検証・ストライド・reshape")
struct TensorShapeTests {
  @Test("要素数・ストライド・バイトサイズが正しく計算される")
  func shapeMetricsAndStrides() throws {
    let shape = try TensorShape([256, 1024, 2048])
    #expect(shape.rank == 3)
    #expect(shape.elementCount == 536_870_912)
    #expect(shape.strides == [2_097_152, 2048, 1])
    #expect(try shape.byteCount(dtype: .bfloat16) == 1_073_741_824)
    #expect(try shape.byteCount(quantFormat: .ggmlQ4K) == 301_989_888)
  }

  @Test("スカラー（0次元）と空テンソルを正しく扱える")
  func scalarAndEmptyShapes() throws {
    let scalar = try TensorShape([])
    #expect(scalar.isScalar)
    #expect(scalar.elementCount == 1)
    #expect(scalar.strides.isEmpty)

    let empty = try TensorShape([4, 0, 8])
    #expect(empty.isEmpty)
    #expect(empty.elementCount == 0)
    #expect(try empty.byteCount(dtype: .float32) == 0)
  }

  @Test("負の次元や要素数オーバーフローを拒否する")
  func invalidShapesThrow() {
    #expect(throws: AmatsubameError.negativeDimension(axis: 1, size: -4)) {
      _ = try TensorShape([2, -4])
    }
    #expect(throws: AmatsubameError.elementCountOverflow(dimensions: [Int.max, 2])) {
      _ = try TensorShape([Int.max, 2])
    }
  }

  @Test("-1 推論を含む reshape とエラーケースを検証する")
  func reshapeValidation() throws {
    let original = try TensorShape([4, 2048])
    let inferred = try original.reshaped(to: [2, -1, 64])
    #expect(inferred.dimensions == [2, 64, 64])

    #expect(throws: AmatsubameError.self) {
      _ = try original.reshaped(to: [-1, -1])
    }
    #expect(throws: AmatsubameError.self) {
      _ = try original.reshaped(to: [3, -1])
    }
    #expect(throws: AmatsubameError.self) {
      _ = try original.reshaped(to: [4, 1024])
    }
  }
}
