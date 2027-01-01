import AmatsubameCore
import Foundation

#if canImport(CVulkan)
  import CVulkan
#endif

/// Vulkan 物理デバイスの軽量テレメトリ情報（非 NVIDIA GPU を含む全ベンダー共通）。
/// `VkPhysicalDeviceIDProperties`（UUID）と `VK_EXT_memory_budget`（実 VRAM 使用量・予算）から取得する。
public struct VulkanPhysicalDeviceTelemetry: Sendable, Equatable {
  public let index: Int
  /// ハイフン付き小文字 UUID（例: `"xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx"`、`GPU-` プレフィックスなし）。
  public let uuid: String
  public let name: String
  /// `"discrete_gpu"` / `"integrated_gpu"` / `"virtual_gpu"` / `"cpu"` / `"other"`
  public let deviceType: String
  public let vendorID: UInt32
  public let vramTotalBytes: UInt64
  public let vramUsedBytes: UInt64?
  public let vramBudgetBytes: UInt64?
  public let supportsMemoryBudget: Bool
  /// Windows WDDM 等で同一物理アダプタを識別する LUID（16 桁小文字 16 進、未取得時は `nil`）。
  public let luid: String?
  /// `VkPhysicalDeviceDriverProperties.driverID` の生値（Vulkan 1.2 未満・モック時は `nil`）。
  public let driverID: UInt32?
  /// `VkPhysicalDeviceDriverProperties.driverName`（例: `"NVIDIA"`, `"Dozen"`）。
  public let driverName: String?

  /// Vulkan 仕様上の `VK_DRIVER_ID_MESA_DOZEN`（Windows 互換パックの Direct3D12 変換レイヤー）。
  public static let mesaDozenDriverID: UInt32 = 23

  public init(
    index: Int,
    uuid: String,
    name: String,
    deviceType: String,
    vendorID: UInt32,
    vramTotalBytes: UInt64,
    vramUsedBytes: UInt64? = nil,
    vramBudgetBytes: UInt64? = nil,
    supportsMemoryBudget: Bool = false,
    luid: String? = nil,
    driverID: UInt32? = nil,
    driverName: String? = nil
  ) {
    self.index = index
    self.uuid = uuid
    self.name = name
    self.deviceType = deviceType
    self.vendorID = vendorID
    self.vramTotalBytes = vramTotalBytes
    self.vramUsedBytes = vramUsedBytes
    self.vramBudgetBytes = vramBudgetBytes
    self.supportsMemoryBudget = supportsMemoryBudget
    self.luid = luid
    self.driverID = driverID
    self.driverName = driverName
  }

  /// Direct3D12 変換レイヤー（Mesa Dozen 等）由来の仮想・重複 Vulkan デバイスかを判定する。
  /// Windows の OpenCL/OpenGL/Vulkan 互換パック導入環境では同一物理 GPU が
  /// `"Microsoft Direct3D12 (<GPU名>)"` として別 UUID で二重列挙され、
  /// マルチ GPU 誤配置による VRAM 二重確保や Compute Shader 異常（NaN / 空 Top-K）を起こすため除外する。
  public static func isTranslationLayerDriver(
    driverID: UInt32?,
    driverName: String?,
    deviceName: String
  ) -> Bool {
    if driverID == mesaDozenDriverID {
      return true
    }
    if let driverName {
      let loweredDriver = driverName.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
      if loweredDriver == "dozen" || loweredDriver.contains("mesa dozen") {
        return true
      }
    }
    let loweredName = deviceName.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    if loweredName.hasPrefix("microsoft direct3d12")
      || loweredName.hasPrefix("microsoft basic render driver")
    {
      return true
    }
    return false
  }

  /// 本デバイスが Direct3D12 互換変換レイヤー（Mesa Dozen 等）由来であるか。
  public var isTranslationLayer: Bool {
    Self.isTranslationLayerDriver(driverID: driverID, driverName: driverName, deviceName: name)
  }

  private static func deviceTypePriority(_ deviceType: String) -> Int {
    switch deviceType {
    case "discrete_gpu": return 3
    case "integrated_gpu": return 2
    case "virtual_gpu": return 1
    default: return 0
    }
  }

  private static func isPreferredDuplicate(
    _ candidate: VulkanPhysicalDeviceTelemetry,
    over existing: VulkanPhysicalDeviceTelemetry
  ) -> Bool {
    let candPrio = deviceTypePriority(candidate.deviceType)
    let existPrio = deviceTypePriority(existing.deviceType)
    if candPrio != existPrio {
      return candPrio > existPrio
    }
    if candidate.vramTotalBytes != existing.vramTotalBytes {
      return candidate.vramTotalBytes > existing.vramTotalBytes
    }
    return candidate.index < existing.index
  }

  /// テレメトリ・マルチ GPU 配置対象となるハードウェア GPU を抽出する純粋フィルタ。
  /// - ソフトウェアレンダラ（`"cpu"`, Lavapipe 等）、Direct3D12 変換レイヤー（Mesa Dozen 等）、
  ///   および VRAM 0 の不明デバイスは除外する。
  /// - 同一の物理アダプタ（一致する LUID または非ゼロ UUID）が複数 ICD から列挙された場合は
  ///   最も優先度の高いネイティブデバイス 1 件へ重複排除する。
  /// - `"discrete_gpu"` が 1 台以上存在する場合は `"integrated_gpu"`（Intel UHD / AMD iGPU 等）を除外し、
  ///   単体 GPU 群のみを返す（2× R9700 + Intel UHD 730 等の混在環境で誤配置を防ぐ）。
  /// - `"discrete_gpu"` が存在しない環境（APU / ノート iGPU 専用機）では `"integrated_gpu"` / `"virtual_gpu"` を返す。
  public static func selectHardwareDevices(
    _ devices: [VulkanPhysicalDeviceTelemetry]
  ) -> [VulkanPhysicalDeviceTelemetry] {
    let hardware = devices.filter { dev in
      dev.deviceType != "cpu" && dev.vramTotalBytes > 0 && !dev.isTranslationLayer
    }

    // 同一 LUID / 同一 UUID を持つ重複 ICD エントリを優先度順に 1 件へ集約する。
    let zeroUUID = "00000000-0000-0000-0000-000000000000"
    var deduplicated: [VulkanPhysicalDeviceTelemetry] = []
    deduplicated.reserveCapacity(hardware.count)
    var indexByLUID: [String: Int] = [:]
    var indexByUUID: [String: Int] = [:]

    for dev in hardware {
      let normLUID = dev.luid?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
      let validLUID = (normLUID?.isEmpty == false) ? normLUID : nil
      let normUUID = dev.uuid.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
      let validUUID = (!normUUID.isEmpty && normUUID != zeroUUID) ? normUUID : nil

      let existingSlot =
        validLUID.flatMap { indexByLUID[$0] } ?? validUUID.flatMap { indexByUUID[$0] }
      if let slot = existingSlot {
        if isPreferredDuplicate(dev, over: deduplicated[slot]) {
          deduplicated[slot] = dev
          if let validLUID { indexByLUID[validLUID] = slot }
          if let validUUID { indexByUUID[validUUID] = slot }
        }
        continue
      }

      let slot = deduplicated.count
      deduplicated.append(dev)
      if let validLUID { indexByLUID[validLUID] = slot }
      if let validUUID { indexByUUID[validUUID] = slot }
    }

    let discrete = deduplicated.filter { $0.deviceType == "discrete_gpu" }
    if !discrete.isEmpty {
      return discrete
    }
    return deduplicated.filter {
      $0.deviceType == "integrated_gpu" || $0.deviceType == "virtual_gpu"
    }
  }
}

#if canImport(CVulkan)
  // テレメトリ定期ポーリング（0.8 秒間隔等）のたびに VkInstance を作り直さないよう、
  // 検証レイヤー無効の軽量 VkInstance を 1 本だけ遅延生成して再利用する。
  private final class VulkanTelemetrySession: @unchecked Sendable {
    static let shared = VulkanTelemetrySession()

    private let lock = NSLock()
    private var instance: VkInstance?
    private var initializationFailed = false

    private init() {}

    deinit {
      lock.lock()
      if let inst = instance {
        vkDestroyInstance(inst, nil)
        instance = nil
      }
      lock.unlock()
    }

    func enumerate() -> [VulkanPhysicalDeviceTelemetry] {
      lock.lock()
      defer { lock.unlock() }

      if initializationFailed { return [] }
      if instance == nil {
        do {
          instance = try VulkanDevice.createInstance(
            enableValidation: false,
            validationLayerName: ""
          )
        } catch {
          initializationFailed = true
          return []
        }
      }
      guard let inst = instance else { return [] }

      var count: UInt32 = 0
      guard vkEnumeratePhysicalDevices(inst, &count, nil) == VK_SUCCESS, count > 0 else {
        return []
      }
      var rawDevices = [VkPhysicalDevice?](repeating: nil, count: Int(count))
      guard vkEnumeratePhysicalDevices(inst, &count, &rawDevices) == VK_SUCCESS else {
        return []
      }

      var results: [VulkanPhysicalDeviceTelemetry] = []
      results.reserveCapacity(Int(count))
      for (index, maybeDev) in rawDevices.enumerated() {
        guard let phys = maybeDev else { continue }
        if let info = Self.inspectTelemetry(phys, index: index) {
          results.append(info)
        }
      }
      return results
    }

    private static func inspectTelemetry(
      _ phys: VkPhysicalDevice,
      index: Int
    ) -> VulkanPhysicalDeviceTelemetry? {
      // Compute キューを持たないデバイスは推論対象外。
      var qCount: UInt32 = 0
      vkGetPhysicalDeviceQueueFamilyProperties(phys, &qCount, nil)
      guard qCount > 0 else { return nil }
      var qProps = Array(repeating: VkQueueFamilyProperties(), count: Int(qCount))
      vkGetPhysicalDeviceQueueFamilyProperties(phys, &qCount, &qProps)
      let hasCompute = qProps.contains { q in
        q.queueCount > 0 && (q.queueFlags & UInt32(VK_QUEUE_COMPUTE_BIT.rawValue)) != 0
      }
      guard hasCompute else { return nil }

      var props2 = VkPhysicalDeviceProperties2()
      props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2
      var identity = VkPhysicalDeviceIDProperties()
      identity.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES
      withUnsafeMutablePointer(to: &identity) { idPtr in
        props2.pNext = UnsafeMutableRawPointer(idPtr)
        vkGetPhysicalDeviceProperties2(phys, &props2)
      }

      let baseProps = props2.properties
      let name = VulkanDevice.cString(from: baseProps.deviceName)
      let uuid = UUID(uuid: identity.deviceUUID).uuidString.lowercased()
      let luid = VulkanDevice.formatLUID(from: identity.deviceLUID, valid: identity.deviceLUIDValid)
      let (driverID, driverName) = VulkanDevice.queryDriverProperties(
        phys,
        apiVersion: baseProps.apiVersion
      )
      let deviceType: String
      switch baseProps.deviceType {
      case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:
        deviceType = "discrete_gpu"
      case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU:
        deviceType = "integrated_gpu"
      case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU:
        deviceType = "virtual_gpu"
      case VK_PHYSICAL_DEVICE_TYPE_CPU:
        deviceType = "cpu"
      default:
        deviceType = "other"
      }

      // VK_EXT_memory_budget 対応判定
      var extCount: UInt32 = 0
      var supportsMemoryBudget = false
      if vkEnumerateDeviceExtensionProperties(phys, nil, &extCount, nil) == VK_SUCCESS,
        extCount > 0
      {
        var extProps = Array(repeating: VkExtensionProperties(), count: Int(extCount))
        if vkEnumerateDeviceExtensionProperties(phys, nil, &extCount, &extProps) == VK_SUCCESS {
          for ext in extProps {
            if VulkanDevice.cString(from: ext.extensionName) == "VK_EXT_memory_budget" {
              supportsMemoryBudget = true
              break
            }
          }
        }
      }

      var memProps2 = VkPhysicalDeviceMemoryProperties2()
      memProps2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2
      var budgetProps = VkPhysicalDeviceMemoryBudgetPropertiesEXT()
      budgetProps.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT

      if supportsMemoryBudget {
        withUnsafeMutablePointer(to: &budgetProps) { budgetPtr in
          memProps2.pNext = UnsafeMutableRawPointer(budgetPtr)
          vkGetPhysicalDeviceMemoryProperties2(phys, &memProps2)
        }
      } else {
        vkGetPhysicalDeviceMemoryProperties2(phys, &memProps2)
      }

      let heapCount = Int(memProps2.memoryProperties.memoryHeapCount)
      let (vramTotal, vramUsed, vramBudget): (UInt64, UInt64?, UInt64?) = withUnsafeBytes(
        of: memProps2.memoryProperties.memoryHeaps
      ) { heapRaw in
        let heaps = heapRaw.bindMemory(to: VkMemoryHeap.self)
        var total: UInt64 = 0
        var usedSum: UInt64 = 0
        var budgetSum: UInt64 = 0

        let usageValues: [UInt64] =
          supportsMemoryBudget
          ? withUnsafeBytes(of: budgetProps.heapUsage) { raw in
            let ptr = raw.bindMemory(to: VkDeviceSize.self)
            return (0..<heapCount).map { UInt64(ptr[$0]) }
          } : []
        let budgetValues: [UInt64] =
          supportsMemoryBudget
          ? withUnsafeBytes(of: budgetProps.heapBudget) { raw in
            let ptr = raw.bindMemory(to: VkDeviceSize.self)
            return (0..<heapCount).map { UInt64(ptr[$0]) }
          } : []

        for i in 0..<heapCount {
          guard (heaps[i].flags & UInt32(VK_MEMORY_HEAP_DEVICE_LOCAL_BIT.rawValue)) != 0 else {
            continue
          }
          let size = UInt64(heaps[i].size)
          total &+= size
          if supportsMemoryBudget {
            usedSum &+= min(size, usageValues[i])
            budgetSum &+= min(size, budgetValues[i])
          }
        }
        if supportsMemoryBudget {
          return (total, usedSum, budgetSum)
        }
        return (total, nil, nil)
      }

      return VulkanPhysicalDeviceTelemetry(
        index: index,
        uuid: uuid,
        name: name,
        deviceType: deviceType,
        vendorID: baseProps.vendorID,
        vramTotalBytes: vramTotal,
        vramUsedBytes: vramUsed,
        vramBudgetBytes: vramBudget,
        supportsMemoryBudget: supportsMemoryBudget,
        luid: luid,
        driverID: driverID,
        driverName: driverName
      )
    }
  }

  extension VulkanDevice {
    /// システム上の全 Vulkan Compute 対応物理デバイスを軽量列挙し、UUID と VRAM（`VK_EXT_memory_budget`）を返す。
    /// `nvidia-smi` 非依存のため AMD（Radeon AI PRO R9700 × 2 等）や Intel Arc でもマルチ GPU 認識・監視に利用できる。
    public static func enumerateTelemetryDevices() -> [VulkanPhysicalDeviceTelemetry] {
      guard VulkanDevice.isRuntimeLibraryAvailable() else {
        return []
      }
      return VulkanTelemetrySession.shared.enumerate()
    }
  }
#else
  extension VulkanDevice {
    public static func enumerateTelemetryDevices() -> [VulkanPhysicalDeviceTelemetry] {
      []
    }
  }
#endif
