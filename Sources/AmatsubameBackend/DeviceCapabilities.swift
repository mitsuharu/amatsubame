public enum KernelTier: Int, Sendable, Hashable, Comparable {
  case baselineCompute = 0
  case cooperativeMatrix = 1
  case nativeFP8 = 2
  case nativeFP4 = 3

  public static func < (lhs: KernelTier, rhs: KernelTier) -> Bool {
    lhs.rawValue < rhs.rawValue
  }
}

public struct BufferUsage: OptionSet, Sendable, Hashable {
  public let rawValue: UInt32

  public init(rawValue: UInt32) {
    self.rawValue = rawValue
  }

  public static let storage = BufferUsage(rawValue: 1 << 0)
  public static let weights = BufferUsage(rawValue: 1 << 1)
  public static let staging = BufferUsage(rawValue: 1 << 2)
  public static let state = BufferUsage(rawValue: 1 << 3)
}

public struct DeviceCapabilities: Sendable, Hashable {
  public let deviceName: String
  public let vramBytes: UInt64
  public let maxKernelTier: KernelTier
  public let subgroupSize: UInt32
  public let supportsFloat16: Bool
  public let supportsBFloat16: Bool
  public let supportsCooperativeMatrix: Bool
  public let cooperativeMatrixTile16Enabled: Bool
  public let cooperativeMatrixTiles: [String]
  public let supportsIntDotProduct: Bool
  public let supportsFloat8: Bool
  public let supportsFloat4: Bool

  public init(
    deviceName: String,
    vramBytes: UInt64,
    maxKernelTier: KernelTier,
    subgroupSize: UInt32 = 1,
    supportsFloat16: Bool = true,
    supportsBFloat16: Bool = true,
    supportsCooperativeMatrix: Bool = false,
    cooperativeMatrixTile16Enabled: Bool = false,
    cooperativeMatrixTiles: [String] = [],
    supportsIntDotProduct: Bool = false,
    supportsFloat8: Bool = false,
    supportsFloat4: Bool = false
  ) {
    self.deviceName = deviceName
    self.vramBytes = vramBytes
    self.maxKernelTier = maxKernelTier
    self.subgroupSize = subgroupSize
    self.supportsFloat16 = supportsFloat16
    self.supportsBFloat16 = supportsBFloat16
    self.supportsCooperativeMatrix = supportsCooperativeMatrix
    self.cooperativeMatrixTile16Enabled = cooperativeMatrixTile16Enabled
    self.cooperativeMatrixTiles = cooperativeMatrixTiles
    self.supportsIntDotProduct = supportsIntDotProduct
    self.supportsFloat8 = supportsFloat8
    self.supportsFloat4 = supportsFloat4
  }
}
