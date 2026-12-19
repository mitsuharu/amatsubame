public struct TensorShape: Sendable, Hashable, Codable, CustomStringConvertible {
  public let dimensions: [Int]
  public let elementCount: Int

  public init(_ dimensions: [Int]) throws {
    var count = 1
    for (axis, size) in dimensions.enumerated() {
      guard size >= 0 else {
        throw AmatsubameError.negativeDimension(axis: axis, size: size)
      }
      let (next, overflow) = count.multipliedReportingOverflow(by: size)
      if overflow {
        throw AmatsubameError.elementCountOverflow(dimensions: dimensions)
      }
      count = next
    }
    self.dimensions = dimensions
    self.elementCount = count
  }

  public var rank: Int {
    dimensions.count
  }

  public var isScalar: Bool {
    dimensions.isEmpty
  }

  public var isEmpty: Bool {
    elementCount == 0
  }

  // Row-major（C 連続）ストライドを返す。最終次元が 1 要素単位で連続する。
  public var strides: [Int] {
    guard !dimensions.isEmpty else { return [] }
    var result = Array(repeating: 1, count: dimensions.count)
    var running = 1
    for index in stride(from: dimensions.count - 1, through: 0, by: -1) {
      result[index] = running
      running *= dimensions[index]
    }
    return result
  }

  public func byteCount(dtype: DType) throws -> Int {
    let (bytes, overflow) = elementCount.multipliedReportingOverflow(by: dtype.byteSize)
    if overflow {
      throw AmatsubameError.byteCountOverflow(
        elementCount: elementCount,
        elementBytes: dtype.byteSize
      )
    }
    return bytes
  }

  public func byteCount(quantFormat: QuantFormat) throws -> Int {
    try quantFormat.byteCount(forElementCount: elementCount)
  }

  // -1 を 1 箇所だけ指定して自動推論できる reshape を提供する。
  public func reshaped(to target: [Int]) throws -> TensorShape {
    var inferredAxis: Int?
    var knownProduct = 1

    for (axis, size) in target.enumerated() {
      if size == -1 {
        if inferredAxis != nil {
          throw AmatsubameError.invalidReshape(
            from: dimensions,
            to: target,
            reason: "At most one dimension can be -1."
          )
        }
        inferredAxis = axis
      } else if size < 0 {
        throw AmatsubameError.invalidReshape(
          from: dimensions,
          to: target,
          reason: "Negative dimension \(size) at axis \(axis)."
        )
      } else {
        let (next, overflow) = knownProduct.multipliedReportingOverflow(by: size)
        if overflow {
          throw AmatsubameError.elementCountOverflow(dimensions: target)
        }
        knownProduct = next
      }
    }

    var resolved = target
    if let axis = inferredAxis {
      guard knownProduct > 0, elementCount % knownProduct == 0 else {
        throw AmatsubameError.invalidReshape(
          from: dimensions,
          to: target,
          reason: "Element count \(elementCount) is not divisible by \(knownProduct)."
        )
      }
      resolved[axis] = elementCount / knownProduct
    }

    let newShape = try TensorShape(resolved)
    guard newShape.elementCount == elementCount else {
      throw AmatsubameError.invalidReshape(
        from: dimensions,
        to: target,
        reason: "Element count mismatch (\(elementCount) vs \(newShape.elementCount))."
      )
    }
    return newShape
  }

  public var description: String {
    "[\(dimensions.map(String.init).joined(separator: ", "))]"
  }
}
