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
