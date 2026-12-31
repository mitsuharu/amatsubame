import Foundation

#if os(macOS) && canImport(Metal)
  import Metal
#endif

public struct MetalDeviceTelemetryInfo: Sendable, Equatable {
  public let index: Int
  public let uuid: String
  public let name: String
  public let vramTotalBytes: UInt64
  public let vramUsedBytes: UInt64

  public init(
    index: Int,
    uuid: String,
    name: String,
    vramTotalBytes: UInt64,
    vramUsedBytes: UInt64
  ) {
    self.index = index
    self.uuid = uuid
    self.name = name
    self.vramTotalBytes = vramTotalBytes
    self.vramUsedBytes = vramUsedBytes
  }
}

public enum MetalTelemetry {
  public static func enumerateDevices() -> [MetalDeviceTelemetryInfo] {
    #if os(macOS) && canImport(Metal)
      let devices = MTLCopyAllDevices()
      return devices.enumerated().map { idx, dev in
        MetalDeviceTelemetryInfo(
          index: idx,
          uuid: String(format: "metal-%016llx", dev.registryID),
          name: dev.name,
          vramTotalBytes: UInt64(dev.recommendedMaxWorkingSetSize),
          vramUsedBytes: UInt64(dev.currentAllocatedSize)
        )
      }
    #else
      return []
    #endif
  }
}
