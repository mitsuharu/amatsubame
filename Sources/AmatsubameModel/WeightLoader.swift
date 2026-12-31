import AmatsubameBackend
import AmatsubameCore
import AmatsubameWeights

// WeightStore から ComputeBackend へ形状検証付きで重みをロードする共通ヘルパー。
public enum WeightLoader {
  internal static func uploadTensor(
    named name: String,
    byteLength: Int,
    from store: any WeightStore,
    to buffer: DeviceBuffer,
    offset: Int,
    onto backend: any ComputeBackend
  ) throws {
    if byteLength >= 1 * 1024 * 1024,
      backend.supportsDirectStagingUpload,
      store.supportsDirectTensorRead
    {
      let ok = try backend.uploadFromDirectReader(
        byteCount: byteLength, to: buffer, offset: offset
      ) { dst, srcOffset, count in
        store.readTensorChunkDirect(for: name, offset: srcOffset, into: dst, count: count)
      }
      if ok { return }
    }
    try store.withTensorBytes(for: name) { raw in
      try backend.upload(raw, to: buffer, offset: offset)
    }
  }

  internal static func loadOrMapWeightBuffer(
    named name: String,
    byteLength: Int,
    from store: any WeightStore,
    onto backend: any ComputeBackend
  ) throws -> (buffer: DeviceBuffer, byteOffset: Int) {
    if let slice = store.hostMappedSlice(for: name),
      slice.tensorByteLength == byteLength,
      let mapped = try backend.tryMapReadOnlyHostSlice(
        fileBase: slice.fileBase,
        fileByteCount: slice.fileByteCount,
        tensorOffset: slice.tensorOffset,
        tensorByteLength: slice.tensorByteLength,
        owner: slice.owner
      )
    {
      return mapped
    }
    let buffer = try backend.allocate(bytes: byteLength, usage: .weights)
    do {
      try uploadTensor(
        named: name,
        byteLength: byteLength,
        from: store,
        to: buffer,
        offset: 0,
        onto: backend
      )
      return (buffer, 0)
    } catch {
      backend.release(buffer)
      throw error
    }
  }

  public static func loadTensor(
    named name: String,
    expectedShape: [Int],
    from store: any WeightStore,
    onto backend: any ComputeBackend
  ) throws -> TensorView {
    guard let meta = store.metadata(for: name) else {
      throw ModelError.missingTensor(name)
    }
    guard meta.shape.dimensions == expectedShape else {
      throw ModelError.unexpectedTensorShape(
        tensor: name,
        expected: expectedShape,
        actual: meta.shape.dimensions
      )
    }
    guard case .none(let dtype) = meta.quantFormat else {
      throw WeightsError.unsupportedFloatConversion(tensor: name, format: meta.quantFormat)
    }
    let (buffer, byteOffset) = try loadOrMapWeightBuffer(
      named: name,
      byteLength: meta.byteLength,
      from: store,
      onto: backend
    )
    return try TensorView(buffer: buffer, shape: meta.shape, dtype: dtype, byteOffset: byteOffset)
  }

  // 小規模な正規化ベクトル（q_norm / k_norm 等）を Float32 に正規化してロードする。
  // BF16 / FP16 Safetensors チェックポイントでも Float32 専用融合カーネルが透過動作するようにする。
  public static func loadTensorAsFloat32(
    named name: String,
    expectedShape: [Int],
    from store: any WeightStore,
    onto backend: any ComputeBackend
  ) throws -> TensorView {
    guard let meta = store.metadata(for: name) else {
      throw ModelError.missingTensor(name)
    }
    guard meta.shape.dimensions == expectedShape else {
      throw ModelError.unexpectedTensorShape(
        tensor: name,
        expected: expectedShape,
        actual: meta.shape.dimensions
      )
    }
    guard case .none(let dtype) = meta.quantFormat else {
      throw WeightsError.unsupportedFloatConversion(tensor: name, format: meta.quantFormat)
    }
    if dtype == .float32 {
      let buffer = try backend.allocate(bytes: meta.byteLength, usage: .weights)
      try store.withTensorBytes(for: name) { raw in
        try backend.upload(raw, to: buffer, offset: 0)
      }
      return try TensorView(buffer: buffer, shape: meta.shape, dtype: .float32)
    }
    let count = meta.shape.elementCount
    let floats: [Float] = try store.withTensorBytes(for: name) { raw in
      var out = [Float](repeating: 0, count: count)
      switch dtype {
      case .bfloat16:
        for i in 0..<count {
          let bits = UInt16(raw[i * 2]) | (UInt16(raw[i * 2 + 1]) << 8)
          out[i] = BFloat16Bits(bitPattern: bits).floatValue
        }
      case .float16:
        for i in 0..<count {
          let bits = UInt16(raw[i * 2]) | (UInt16(raw[i * 2 + 1]) << 8)
          out[i] = Float16Bits(bitPattern: bits).floatValue
        }
      default:
        throw WeightsError.unsupportedFloatConversion(tensor: name, format: meta.quantFormat)
      }
      return out
    }
    return try backend.uploadFloat32(floats, shape: meta.shape, usage: .weights)
  }

  public static func loadMatrix(
    named name: String,
    outFeatures: Int,
    inFeatures: Int,
    from store: any WeightStore,
    onto backend: any ComputeBackend
  ) throws -> MatrixWeightView {
    guard let meta = store.metadata(for: name) else {
      throw ModelError.missingTensor(name)
    }
    let expected = [outFeatures, inFeatures]
    guard meta.shape.dimensions == expected else {
      throw ModelError.unexpectedTensorShape(
        tensor: name,
        expected: expected,
        actual: meta.shape.dimensions
      )
    }
    let (buffer, byteOffset) = try loadOrMapWeightBuffer(
      named: name,
      byteLength: meta.byteLength,
      from: store,
      onto: backend
    )
    return try MatrixWeightView(
      buffer: buffer,
      outFeatures: outFeatures,
      inFeatures: inFeatures,
      quantFormat: meta.quantFormat,
      byteOffset: byteOffset
    )
  }

  // 同一 quantFormat を持つ複数の線形射影重み [out_i, inFeatures] を追加 VRAM ゼロで
  // 単一の連続バッファ [sum(out_i), inFeatures] へ結合ロードし、結合ビューと各スライスビューを返す。
  // 形式が異なる混在量子化や非 4 バイト境界の場合は nil を返し呼び出し側で個別ロードへフォールバックする。
  public static func tryLoadConcatenatedMatrices(
    specs: [(name: String, outFeatures: Int)],
    inFeatures: Int,
    from store: any WeightStore,
    onto backend: any ComputeBackend
  ) throws -> (fused: MatrixWeightView, slices: [MatrixWeightView])? {
    guard !specs.isEmpty else { return nil }
    var metas: [TensorMetadata] = []
    metas.reserveCapacity(specs.count)
    var sharedFormat: QuantFormat? = nil
    var totalOut = 0
    var totalBytes = 0

    for spec in specs {
      guard let meta = store.metadata(for: spec.name) else {
        throw ModelError.missingTensor(spec.name)
      }
      let expected = [spec.outFeatures, inFeatures]
      guard meta.shape.dimensions == expected else {
        throw ModelError.unexpectedTensorShape(
          tensor: spec.name,
          expected: expected,
          actual: meta.shape.dimensions
        )
      }
      if let fmt = sharedFormat {
        if meta.quantFormat != fmt { return nil }
      } else {
        sharedFormat = meta.quantFormat
      }
      let expectedBytes = try meta.quantFormat.byteCount(
        forElementCount: spec.outFeatures * inFeatures)
      guard meta.byteLength == expectedBytes, meta.byteLength.isMultiple(of: 4) else {
        return nil
      }
      metas.append(meta)
      totalOut += spec.outFeatures
      totalBytes += meta.byteLength
    }

    guard let fmt = sharedFormat else { return nil }
    let buffer = try backend.allocate(bytes: totalBytes, usage: .weights)
    var offset = 0
    var slices: [MatrixWeightView] = []
    slices.reserveCapacity(specs.count)
    do {
      for (spec, meta) in zip(specs, metas) {
        try uploadTensor(
          named: spec.name, byteLength: meta.byteLength, from: store, to: buffer, offset: offset,
          onto: backend)
        slices.append(
          try MatrixWeightView(
            buffer: buffer,
            outFeatures: spec.outFeatures,
            inFeatures: inFeatures,
            quantFormat: fmt,
            byteOffset: offset
          )
        )
        offset += meta.byteLength
      }
      let fused = try MatrixWeightView(
        buffer: buffer,
        outFeatures: totalOut,
        inFeatures: inFeatures,
        quantFormat: fmt,
        byteOffset: 0
      )
      return (fused: fused, slices: slices)
    } catch {
      backend.release(buffer)
      throw error
    }
  }

  public static func loadInt64Array(
    named name: String,
    from store: any WeightStore
  ) throws -> [Int64] {
    guard let meta = store.metadata(for: name) else {
      throw ModelError.missingTensor(name)
    }
    return try store.withTensorBytes(for: name) { raw in
      let count = meta.shape.elementCount
      var values = [Int64](repeating: 0, count: count)
      for index in 0..<count {
        let offset = index * 8
        var bits: UInt64 = 0
        for byteIndex in 0..<8 {
          bits |= UInt64(raw[offset + byteIndex]) << (byteIndex * 8)
        }
        values[index] = Int64(bitPattern: bits)
      }
      return values
    }
  }
}
