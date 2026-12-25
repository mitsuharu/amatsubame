import AmatsubameBackend
import AmatsubameCore
import AmatsubameWeights

// WeightStore から ComputeBackend へ形状検証付きで重みをロードする共通ヘルパー。
public enum WeightLoader {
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
    let buffer = try backend.allocate(bytes: meta.byteLength, usage: .weights)
    try store.withTensorBytes(for: name) { raw in
      try backend.upload(raw, to: buffer, offset: 0)
    }
    return try TensorView(buffer: buffer, shape: meta.shape, dtype: dtype)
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
    let buffer = try backend.allocate(bytes: meta.byteLength, usage: .weights)
    try store.withTensorBytes(for: name) { raw in
      try backend.upload(raw, to: buffer, offset: 0)
    }
    return try MatrixWeightView(
      buffer: buffer,
      outFeatures: outFeatures,
      inFeatures: inFeatures,
      quantFormat: meta.quantFormat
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
        try store.withTensorBytes(for: spec.name) { raw in
          try backend.upload(raw, to: buffer, offset: offset)
        }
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
