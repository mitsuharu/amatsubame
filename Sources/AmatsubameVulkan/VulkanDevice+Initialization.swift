import AmatsubameBackend

import AmatsubameCore

import Foundation

#if canImport(CVulkan)
  import CVulkan

  // VulkanDevice のインスタンス／物理デバイス列挙／論理デバイス生成／Capability 判定ヘルパ。
  extension VulkanDevice {
    // MARK: - 初期化静的ヘルパ

    internal static func isInstanceLayerAvailable(_ targetLayer: String) -> Bool {
      var count: UInt32 = 0
      guard vkEnumerateInstanceLayerProperties(&count, nil) == VK_SUCCESS, count > 0 else {
        return false
      }
      var props = Array(repeating: VkLayerProperties(), count: Int(count))
      guard vkEnumerateInstanceLayerProperties(&count, &props) == VK_SUCCESS else {
        return false
      }
      for prop in props {
        let name = cString(from: prop.layerName)
        if name == targetLayer {
          return true
        }
      }
      return false
    }

    internal static func createInstance(
      enableValidation: Bool,
      validationLayerName: String
    ) throws -> VkInstance {
      let appName = Array("amatsubame".utf8CString)
      let engineName = Array("amatsubame".utf8CString)
      let layerNameChars = Array(validationLayerName.utf8CString)

      var rawInstance: VkInstance?
      let result: VkResult = appName.withUnsafeBufferPointer { appPtr in
        engineName.withUnsafeBufferPointer { engPtr in
          layerNameChars.withUnsafeBufferPointer { layerPtr in
            var appInfo = VkApplicationInfo()
            appInfo.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO
            appInfo.pApplicationName = appPtr.baseAddress
            appInfo.applicationVersion = amatsubame_vk_make_api_version(0, 0, 1, 0)
            appInfo.pEngineName = engPtr.baseAddress
            appInfo.engineVersion = amatsubame_vk_make_api_version(0, 0, 1, 0)
            // Cooperative Matrix（SPIR-V 1.6 / Vulkan 1.3）と Baseline（Vulkan 1.2）の両方を
            // 同一インスタンスで扱えるよう、ランタイムが 1.3 以上なら Vulkan 1.3 を要求する。
            var supportedInstanceVersion: UInt32 = amatsubame_vk_make_api_version(0, 1, 2, 0)
            _ = vkEnumerateInstanceVersion(&supportedInstanceVersion)
            let v13 = amatsubame_vk_make_api_version(0, 1, 3, 0)
            let v12 = amatsubame_vk_make_api_version(0, 1, 2, 0)
            appInfo.apiVersion = supportedInstanceVersion >= v13 ? v13 : v12

            let layerPtrArray: [UnsafePointer<CChar>?] =
              enableValidation ? [layerPtr.baseAddress] : []
            return layerPtrArray.withUnsafeBufferPointer { layersBuf in
              withUnsafePointer(to: &appInfo) { appInfoPtr in
                var createInfo = VkInstanceCreateInfo()
                createInfo.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO
                createInfo.pApplicationInfo = appInfoPtr
                createInfo.enabledLayerCount = UInt32(layersBuf.count)
                createInfo.ppEnabledLayerNames = layersBuf.baseAddress
                return vkCreateInstance(&createInfo, nil, &rawInstance)
              }
            }
          }
        }
      }

      guard result == VK_SUCCESS, let instance = rawInstance else {
        throw VulkanError.vkCallFailed(function: "vkCreateInstance", code: result.rawValue)
      }
      return instance
    }

    internal static func enumeratePhysicalDevices(
      instance: VkInstance
    ) throws -> [DeviceCandidate] {
      var count: UInt32 = 0
      let countRes = vkEnumeratePhysicalDevices(instance, &count, nil)
      guard countRes == VK_SUCCESS else {
        throw VulkanError.vkCallFailed(
          function: "vkEnumeratePhysicalDevices",
          code: countRes.rawValue
        )
      }
      guard count > 0 else {
        throw VulkanError.noSuitableDevice
      }

      var rawDevices = [VkPhysicalDevice?](repeating: nil, count: Int(count))
      let enumRes = vkEnumeratePhysicalDevices(instance, &count, &rawDevices)
      guard enumRes == VK_SUCCESS else {
        throw VulkanError.vkCallFailed(
          function: "vkEnumeratePhysicalDevices",
          code: enumRes.rawValue
        )
      }

      var results: [(VkPhysicalDevice, VulkanPhysicalDeviceInfo, Int)] = []
      for (index, maybeDev) in rawDevices.enumerated() {
        guard let phys = maybeDev else { continue }
        if let inspected = inspectPhysicalDevice(phys, index: index) {
          results.append(inspected)
        }
      }
      return results
    }

    internal static func inspectPhysicalDevice(
      _ phys: VkPhysicalDevice,
      index: Int
    ) -> (VkPhysicalDevice, VulkanPhysicalDeviceInfo, Int)? {
      // キューファミリ調査（Compute 必須、専用 Transfer は任意）
      var qCount: UInt32 = 0
      vkGetPhysicalDeviceQueueFamilyProperties(phys, &qCount, nil)
      guard qCount > 0 else { return nil }
      var qProps = Array(repeating: VkQueueFamilyProperties(), count: Int(qCount))
      vkGetPhysicalDeviceQueueFamilyProperties(phys, &qCount, &qProps)

      var computeFamily: UInt32?
      var dedicatedTransferFamily: UInt32?
      for (i, q) in qProps.enumerated() where q.queueCount > 0 {
        let hasCompute = (q.queueFlags & UInt32(VK_QUEUE_COMPUTE_BIT.rawValue)) != 0
        let hasTransfer = (q.queueFlags & UInt32(VK_QUEUE_TRANSFER_BIT.rawValue)) != 0
        let hasGraphics = (q.queueFlags & UInt32(VK_QUEUE_GRAPHICS_BIT.rawValue)) != 0
        if hasCompute && computeFamily == nil {
          computeFamily = UInt32(i)
        }
        if hasTransfer && !hasGraphics && !hasCompute && dedicatedTransferFamily == nil {
          dedicatedTransferFamily = UInt32(i)
        }
      }
      guard let computeIdx = computeFamily else { return nil }

      // デバイス基本プロパティ + Subgroup プロパティ（Vulkan 1.1+ pNext チェーン）
      var subgroupProps = VkPhysicalDeviceSubgroupProperties()
      subgroupProps.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES
      var props2 = VkPhysicalDeviceProperties2()
      props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2
      var identity = VkPhysicalDeviceIDProperties()
      identity.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES
      withUnsafeMutablePointer(to: &identity) { idPtr in
        subgroupProps.pNext = UnsafeMutableRawPointer(idPtr)
        withUnsafeMutablePointer(to: &subgroupProps) { sgPtr in
          props2.pNext = UnsafeMutableRawPointer(sgPtr)
          vkGetPhysicalDeviceProperties2(phys, &props2)
        }
      }
      let baseProps = props2.properties
      let devName = cString(from: baseProps.deviceName)
      let apiMajor = amatsubame_vk_api_version_major(baseProps.apiVersion)
      let apiMinor = amatsubame_vk_api_version_minor(baseProps.apiVersion)
      let apiPatch = amatsubame_vk_api_version_patch(baseProps.apiVersion)
      let apiString = "\(apiMajor).\(apiMinor).\(apiPatch)"

      // デバイス拡張機能の列挙
      var extCount: UInt32 = 0
      var extensions: Set<String> = []
      if vkEnumerateDeviceExtensionProperties(phys, nil, &extCount, nil) == VK_SUCCESS,
        extCount > 0
      {
        var extProps = Array(repeating: VkExtensionProperties(), count: Int(extCount))
        if vkEnumerateDeviceExtensionProperties(phys, nil, &extCount, &extProps) == VK_SUCCESS {
          for ext in extProps {
            extensions.insert(cString(from: ext.extensionName))
          }
        }
      }

      // VRAM 容量（DEVICE_LOCAL ヒープの合計）
      var memProps = VkPhysicalDeviceMemoryProperties()
      vkGetPhysicalDeviceMemoryProperties(phys, &memProps)
      let vramBytes: UInt64 = withUnsafeBytes(of: memProps.memoryHeaps) { raw in
        let heaps = raw.bindMemory(to: VkMemoryHeap.self)
        var total: UInt64 = 0
        for i in 0..<Int(memProps.memoryHeapCount) {
          if (heaps[i].flags & UInt32(VK_MEMORY_HEAP_DEVICE_LOCAL_BIT.rawValue)) != 0 {
            total &+= UInt64(heaps[i].size)
          }
        }
        return total
      }

      let supportsFloat16 =
        extensions.contains("VK_KHR_shader_float16_int8")
        || apiMajor > 1
        || (apiMajor == 1 && apiMinor >= 2)
      let supportsBFloat16 = extensions.contains("VK_KHR_shader_bfloat16")
      let supportsCoopMatrix = extensions.contains("VK_KHR_cooperative_matrix")
      let supportsFloat8 = extensions.contains("VK_EXT_shader_float8")
      // RTX 5000 Blackwell 世代等が公開する公式 OCP Microscaling FP4/E8M0 拡張を検出する。
      let supportsFloat4 = extensions.contains("VK_EXT_shader_ocp_microscaling_types")

      let maxTier: KernelTier
      if supportsFloat4 {
        maxTier = .nativeFP4
      } else if supportsFloat8 {
        maxTier = .nativeFP8
      } else if supportsCoopMatrix {
        maxTier = .cooperativeMatrix
      } else {
        maxTier = .baselineCompute
      }

      let (typeString, baseScore): (String, Int)
      switch baseProps.deviceType {
      case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:
        typeString = "discrete_gpu"
        baseScore = 1000
      case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU:
        typeString = "integrated_gpu"
        baseScore = 500
      case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU:
        typeString = "virtual_gpu"
        baseScore = 200
      case VK_PHYSICAL_DEVICE_TYPE_CPU:
        typeString = "cpu"
        baseScore = 100
      default:
        typeString = "other"
        baseScore = 10
      }

      let caps = DeviceCapabilities(
        deviceName: devName,
        vramBytes: vramBytes,
        maxKernelTier: maxTier,
        subgroupSize: max(subgroupProps.subgroupSize, 1),
        supportsFloat16: supportsFloat16,
        supportsBFloat16: supportsBFloat16,
        supportsCooperativeMatrix: supportsCoopMatrix,
        supportsFloat8: supportsFloat8,
        supportsFloat4: supportsFloat4
      )

      let luid = formatLUID(from: identity.deviceLUID, valid: identity.deviceLUIDValid)
      let (driverID, driverName) = queryDriverProperties(phys, apiVersion: baseProps.apiVersion)

      let info = VulkanPhysicalDeviceInfo(
        index: index,
        uuid: UUID(uuid: identity.deviceUUID).uuidString.lowercased(),
        deviceName: devName,
        deviceType: typeString,
        apiVersion: apiString,
        vendorID: baseProps.vendorID,
        deviceID: baseProps.deviceID,
        driverVersion: baseProps.driverVersion,
        pipelineCacheUUID: UUID(uuid: baseProps.pipelineCacheUUID).uuidString.lowercased(),
        capabilities: caps,
        supportedExtensions: extensions,
        computeQueueFamilyIndex: computeIdx,
        transferQueueFamilyIndex: dedicatedTransferFamily,
        luid: luid,
        driverID: driverID,
        driverName: driverName
      )

      return (phys, info, baseScore)
    }

    internal static func selectDevice(
      from candidates: [DeviceCandidate],
      preference: VulkanDevicePreference
    ) -> DeviceCandidate? {
      switch preference {
      case .automatic:
        guard
          let selectedOffset = VulkanPhysicalDeviceInfo.selectAutomaticIndex(
            from: candidates.map(\.info)
          )
        else {
          return nil
        }
        return candidates[selectedOffset]
      case .deviceIndex(let targetIdx):
        return candidates.first { $0.info.index == targetIdx }
      case .deviceUUID(let uuid):
        return candidates.first { $0.info.uuid == uuid.lowercased() }
      case .nameContains(let needle):
        let lowered = needle.lowercased()
        return candidates.first { $0.info.deviceName.lowercased().contains(lowered) }
      }
    }

    internal static func queryCooperativeMatrixF16F32Tiles(
      instance: VkInstance,
      physicalDevice: VkPhysicalDevice,
      info: VulkanPhysicalDeviceInfo,
      supportsRequiredSubgroupSize32: Bool = false
    ) -> (tile16Enabled: Bool, tiles: [String]) {
      guard info.capabilities.supportsCooperativeMatrix,
        info.capabilities.supportsFloat16
      else {
        return (false, [])
      }
      let apiParts = info.apiVersion.split(separator: ".").compactMap { Int($0) }
      guard apiParts.count >= 2, apiParts[0] > 1 || (apiParts[0] == 1 && apiParts[1] >= 3) else {
        return (false, [])
      }

      let procName = "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"
      guard let rawFn = procName.withCString({ vkGetInstanceProcAddr(instance, $0) }) else {
        return (false, [])
      }
      let queryFn = unsafeBitCast(
        rawFn,
        to: PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR.self
      )
      var count: UInt32 = 0
      guard queryFn(physicalDevice, &count, nil) == VK_SUCCESS, count > 0 else {
        return (false, [])
      }
      var props = Array(repeating: VkCooperativeMatrixPropertiesKHR(), count: Int(count))
      for i in 0..<props.count {
        props[i].sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR
      }
      guard queryFn(physicalDevice, &count, &props) == VK_SUCCESS else {
        return (false, [])
      }
      var uniqueTiles: Set<String> = []
      var has16 = false
      for p in props {
        if p.AType == VK_COMPONENT_TYPE_FLOAT16_KHR
          && p.BType == VK_COMPONENT_TYPE_FLOAT16_KHR
          && p.CType == VK_COMPONENT_TYPE_FLOAT32_KHR
          && p.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR
          && p.scope == VK_SCOPE_SUBGROUP_KHR
        {
          uniqueTiles.insert("\(p.MSize)x\(p.NSize)x\(p.KSize)")
          if p.MSize == 16 && p.NSize == 16 && p.KSize == 16 {
            has16 = true
          }
        }
      }
      let hasWave32 = info.capabilities.subgroupSize == 32 || supportsRequiredSubgroupSize32
      let tile16Enabled = has16 && hasWave32
      return (tile16Enabled, uniqueTiles.sorted())
    }

    internal static func supportsIntegerDotProduct4x8(
      physicalDevice: VkPhysicalDevice,
      info: VulkanPhysicalDeviceInfo
    ) -> Bool {
      let apiParts = info.apiVersion.split(separator: ".").compactMap { Int($0) }
      guard apiParts.count >= 2, apiParts[0] > 1 || (apiParts[0] == 1 && apiParts[1] >= 3) else {
        return false
      }
      var dotFeatures = VkPhysicalDeviceShaderIntegerDotProductFeatures()
      dotFeatures.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES
      var feats2 = VkPhysicalDeviceFeatures2()
      feats2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2
      withUnsafeMutablePointer(to: &dotFeatures) { dfPtr in
        feats2.pNext = UnsafeMutableRawPointer(dfPtr)
        vkGetPhysicalDeviceFeatures2(physicalDevice, &feats2)
      }
      guard dotFeatures.shaderIntegerDotProduct == VkBool32(VK_TRUE) else {
        return false
      }

      var dotProps = VkPhysicalDeviceShaderIntegerDotProductProperties()
      dotProps.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_PROPERTIES
      var props2 = VkPhysicalDeviceProperties2()
      props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2
      withUnsafeMutablePointer(to: &dotProps) { dpPtr in
        props2.pNext = UnsafeMutableRawPointer(dpPtr)
        vkGetPhysicalDeviceProperties2(physicalDevice, &props2)
      }
      return dotProps.integerDotProduct4x8BitPackedSignedAccelerated == VkBool32(VK_TRUE)
    }

    // Vulkan 1.3 Subgroup Size Control により Compute Shader へ明示的な Wave32
    // (`requiredSubgroupSize = 32`) を指定可能かを判定する（Intel Arc 等の可変 Subgroup 対策）。
    internal static func supportsRequiredSubgroupSize32(
      physicalDevice: VkPhysicalDevice,
      info: VulkanPhysicalDeviceInfo
    ) -> Bool {
      let apiParts = info.apiVersion.split(separator: ".").compactMap { Int($0) }
      guard apiParts.count >= 2, apiParts[0] > 1 || (apiParts[0] == 1 && apiParts[1] >= 3) else {
        return false
      }
      var sgFeats = VkPhysicalDeviceSubgroupSizeControlFeatures()
      sgFeats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES
      var feats2 = VkPhysicalDeviceFeatures2()
      feats2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2
      withUnsafeMutablePointer(to: &sgFeats) { ptr in
        feats2.pNext = UnsafeMutableRawPointer(ptr)
        vkGetPhysicalDeviceFeatures2(physicalDevice, &feats2)
      }
      guard sgFeats.subgroupSizeControl == VkBool32(VK_TRUE) else {
        return false
      }

      var sgProps = VkPhysicalDeviceSubgroupSizeControlProperties()
      sgProps.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES
      var props2 = VkPhysicalDeviceProperties2()
      props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2
      withUnsafeMutablePointer(to: &sgProps) { ptr in
        props2.pNext = UnsafeMutableRawPointer(ptr)
        vkGetPhysicalDeviceProperties2(physicalDevice, &props2)
      }
      let computeMask = UInt32(VK_SHADER_STAGE_COMPUTE_BIT.rawValue)
      return sgProps.minSubgroupSize <= 32
        && sgProps.maxSubgroupSize >= 32
        && (sgProps.requiredSubgroupSizeStages & computeMask) != 0
    }

    internal static func createLogicalDevice(
      physicalDevice: VkPhysicalDevice,
      computeQueueFamilyIndex: UInt32,
      transferQueueFamilyIndex: UInt32?,
      enableCooperativeMatrix: Bool,
      enableIntegerDotProduct: Bool,
      enablePushDescriptor: Bool,
      enableSubgroupSizeControl: Bool
    ) throws -> VkDevice {
      var queuePriority: Float = 1.0
      let coopExtName = Array("VK_KHR_cooperative_matrix".utf8CString)
      let pushDescExtName = Array("VK_KHR_push_descriptor".utf8CString)
      var rawDevice: VkDevice?
      let result: VkResult = withUnsafePointer(to: &queuePriority) { prioPtr in
        coopExtName.withUnsafeBufferPointer { extNamePtr in
          pushDescExtName.withUnsafeBufferPointer { pushDescPtr in
            var queueInfos: [VkDeviceQueueCreateInfo] = []
            var computeInfo = VkDeviceQueueCreateInfo()
            computeInfo.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO
            computeInfo.queueFamilyIndex = computeQueueFamilyIndex
            computeInfo.queueCount = 1
            computeInfo.pQueuePriorities = prioPtr
            queueInfos.append(computeInfo)

            if let transferIdx = transferQueueFamilyIndex, transferIdx != computeQueueFamilyIndex {
              var transferInfo = VkDeviceQueueCreateInfo()
              transferInfo.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO
              transferInfo.queueFamilyIndex = transferIdx
              transferInfo.queueCount = 1
              transferInfo.pQueuePriorities = prioPtr
              queueInfos.append(transferInfo)
            }

            var enabledExtensions: [UnsafePointer<CChar>?] = []
            if enableCooperativeMatrix {
              enabledExtensions.append(extNamePtr.baseAddress)
            }
            if enablePushDescriptor {
              enabledExtensions.append(pushDescPtr.baseAddress)
            }

            var sgControlFeatures = VkPhysicalDeviceSubgroupSizeControlFeatures()
            sgControlFeatures.sType =
              VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES
            sgControlFeatures.subgroupSizeControl = VkBool32(VK_TRUE)

            var dotFeatures = VkPhysicalDeviceShaderIntegerDotProductFeatures()
            dotFeatures.sType =
              VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES
            dotFeatures.shaderIntegerDotProduct = VkBool32(VK_TRUE)

            var coopFeatures = VkPhysicalDeviceCooperativeMatrixFeaturesKHR()
            coopFeatures.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR
            coopFeatures.cooperativeMatrix = VkBool32(VK_TRUE)

            var vk12Features = VkPhysicalDeviceVulkan12Features()
            vk12Features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES
            vk12Features.shaderFloat16 = VkBool32(VK_TRUE)
            vk12Features.vulkanMemoryModel = VkBool32(VK_TRUE)
            vk12Features.vulkanMemoryModelDeviceScope = VkBool32(VK_TRUE)

            var vk11Features = VkPhysicalDeviceVulkan11Features()
            vk11Features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES
            vk11Features.storageBuffer16BitAccess = VkBool32(VK_TRUE)

            return queueInfos.withUnsafeBufferPointer { qBuf in
              enabledExtensions.withUnsafeBufferPointer { extBuf in
                withUnsafeMutablePointer(to: &sgControlFeatures) { sgPtr in
                  withUnsafeMutablePointer(to: &dotFeatures) { dotPtr in
                    var tailNext: UnsafeMutableRawPointer? = nil
                    if enableSubgroupSizeControl {
                      sgPtr.pointee.pNext = tailNext
                      tailNext = UnsafeMutableRawPointer(sgPtr)
                    }
                    if enableIntegerDotProduct {
                      dotPtr.pointee.pNext = tailNext
                      tailNext = UnsafeMutableRawPointer(dotPtr)
                    }
                    coopFeatures.pNext = tailNext
                    return withUnsafeMutablePointer(to: &coopFeatures) { coopPtr in
                      vk12Features.pNext = UnsafeMutableRawPointer(coopPtr)
                      return withUnsafeMutablePointer(to: &vk12Features) { vk12Ptr in
                        vk11Features.pNext = UnsafeMutableRawPointer(vk12Ptr)
                        return withUnsafeMutablePointer(to: &vk11Features) { vk11Ptr in
                          var deviceCreateInfo = VkDeviceCreateInfo()
                          deviceCreateInfo.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO
                          deviceCreateInfo.queueCreateInfoCount = UInt32(qBuf.count)
                          deviceCreateInfo.pQueueCreateInfos = qBuf.baseAddress
                          deviceCreateInfo.enabledExtensionCount = UInt32(extBuf.count)
                          deviceCreateInfo.ppEnabledExtensionNames = extBuf.baseAddress
                          if enableCooperativeMatrix {
                            deviceCreateInfo.pNext = UnsafeRawPointer(vk11Ptr)
                          } else {
                            deviceCreateInfo.pNext = UnsafeRawPointer(tailNext)
                          }
                          return vkCreateDevice(physicalDevice, &deviceCreateInfo, nil, &rawDevice)
                        }
                      }
                    }
                  }
                }
              }
            }
          }
        }
      }

      guard result == VK_SUCCESS, let device = rawDevice else {
        throw VulkanError.vkCallFailed(function: "vkCreateDevice", code: result.rawValue)
      }
      return device
    }

    internal static func cString<T>(from tuple: T) -> String {
      withUnsafeBytes(of: tuple) { raw in
        let bytes = raw.prefix { $0 != 0 }
        return String(decoding: bytes, as: UTF8.self)
      }
    }

    internal static func formatLUID<T>(from tuple: T, valid: VkBool32) -> String? {
      guard valid == VkBool32(VK_TRUE) else { return nil }
      return withUnsafeBytes(of: tuple) { raw in
        guard !raw.isEmpty, raw.contains(where: { $0 != 0 }) else { return nil }
        let hexDigits: [UInt8] = Array("0123456789abcdef".utf8)
        var chars: [UInt8] = []
        chars.reserveCapacity(raw.count * 2)
        for byte in raw {
          chars.append(hexDigits[Int(byte >> 4)])
          chars.append(hexDigits[Int(byte & 0x0F)])
        }
        return String(decoding: chars, as: UTF8.self)
      }
    }

    internal static func queryDriverProperties(
      _ phys: VkPhysicalDevice,
      apiVersion: UInt32
    ) -> (driverID: UInt32?, driverName: String?) {
      let apiMajor = amatsubame_vk_api_version_major(apiVersion)
      let apiMinor = amatsubame_vk_api_version_minor(apiVersion)
      guard apiMajor > 1 || (apiMajor == 1 && apiMinor >= 2) else {
        return (nil, nil)
      }
      var driverProps = VkPhysicalDeviceDriverProperties()
      driverProps.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES
      var props2 = VkPhysicalDeviceProperties2()
      props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2
      withUnsafeMutablePointer(to: &driverProps) { drvPtr in
        props2.pNext = UnsafeMutableRawPointer(drvPtr)
        vkGetPhysicalDeviceProperties2(phys, &props2)
      }
      let rawDriverID = UInt32(truncatingIfNeeded: driverProps.driverID.rawValue)
      let driverName = cString(from: driverProps.driverName)
      return (
        rawDriverID == 0 ? nil : rawDriverID,
        driverName.isEmpty ? nil : driverName
      )
    }
  }
#endif
