import AmatsubameBackend

// 物理デバイスの選択優先ポリシー。
import AmatsubameCore

// 検出された Vulkan 物理デバイスの詳細情報（Capability 判定結果を含む）。

import Foundation

#if canImport(CVulkan)
  import CVulkan
#endif
#if os(Windows)
  import WinSDK
#endif

public enum VulkanDevicePreference: Sendable, Equatable {
  // Discrete GPU > Integrated GPU > Virtual GPU > CPU（Lavapipe）の順で自動選択する。
  case automatic
  // 列挙順インデックスを明示指定する。
  case deviceIndex(Int)
  case deviceUUID(String)
  // デバイス名の部分一致（大文字小文字無視）で選択する（例: "RTX 4070", "llvmpipe"）。
  case nameContains(String)
}
public struct VulkanPhysicalDeviceInfo: Sendable, Equatable {
  public let index: Int
  public let uuid: String?
  public let deviceName: String
  public let deviceType: String
  public let apiVersion: String
  public let vendorID: UInt32
  public let deviceID: UInt32
  public let driverVersion: UInt32
  public let pipelineCacheUUID: String
  public let capabilities: DeviceCapabilities
  public let supportedExtensions: Set<String>
  public let computeQueueFamilyIndex: UInt32
  public let transferQueueFamilyIndex: UInt32?
  public let luid: String?
  public let driverID: UInt32?
  public let driverName: String?

  public init(
    index: Int,
    uuid: String? = nil,
    deviceName: String,
    deviceType: String,
    apiVersion: String,
    vendorID: UInt32,
    deviceID: UInt32,
    driverVersion: UInt32 = 0,
    pipelineCacheUUID: String = "",
    capabilities: DeviceCapabilities,
    supportedExtensions: Set<String>,
    computeQueueFamilyIndex: UInt32,
    transferQueueFamilyIndex: UInt32?,
    luid: String? = nil,
    driverID: UInt32? = nil,
    driverName: String? = nil
  ) {
    self.index = index
    self.uuid = uuid
    self.deviceName = deviceName
    self.deviceType = deviceType
    self.apiVersion = apiVersion
    self.vendorID = vendorID
    self.deviceID = deviceID
    self.driverVersion = driverVersion
    self.pipelineCacheUUID = pipelineCacheUUID
    self.capabilities = capabilities
    self.supportedExtensions = supportedExtensions
    self.computeQueueFamilyIndex = computeQueueFamilyIndex
    self.transferQueueFamilyIndex = transferQueueFamilyIndex
    self.luid = luid
    self.driverID = driverID
    self.driverName = driverName
  }

  /// Direct3D12 変換レイヤー（Mesa Dozen 等）由来のデバイスかを判定する。
  public var isTranslationLayer: Bool {
    VulkanPhysicalDeviceTelemetry.isTranslationLayerDriver(
      driverID: driverID,
      driverName: driverName,
      deviceName: deviceName
    )
  }

  /// `.automatic` ポリシーで最適なデバイスを選ぶ純粋判定ヘルパ。
  /// Direct3D12 変換レイヤー（Mesa Dozen 等）は Compute Shader 互換性不足による推論破損を防ぐため除外し、
  /// 種別スコア（Discrete > Integrated > Virtual > CPU）→ VRAM 容量の順で選択する。
  public static func selectAutomaticIndex(from devices: [VulkanPhysicalDeviceInfo]) -> Int? {
    func baseScore(for deviceType: String) -> Int {
      switch deviceType {
      case "discrete_gpu": return 1000
      case "integrated_gpu": return 500
      case "virtual_gpu": return 200
      case "cpu": return 100
      default: return 10
      }
    }
    return devices.enumerated()
      .filter { !$0.element.isTranslationLayer }
      .max { lhs, rhs in
        let lScore = baseScore(for: lhs.element.deviceType)
        let rScore = baseScore(for: rhs.element.deviceType)
        if lScore != rScore {
          return lScore < rScore
        }
        return lhs.element.capabilities.vramBytes < rhs.element.capabilities.vramBytes
      }?.offset
  }
}
#if canImport(CVulkan)

  // Vulkan インスタンス・物理/論理デバイス・キュー・メモリ確保を管理する中核クラス。
  // Compute / Staging 転送・Capability 判定を担い、deinit で逆順に全ハンドルを破棄する。
  public final class VulkanDevice: @unchecked Sendable {
    public static let backendTag = "vulkan"
    public static let isSupportedPlatform = true

    // Windows で `/DELAYLOAD:vulkan-1.dll` ビルド時にランタイム未導入環境でもクラッシュせず
    // CPU バックエンドへフォールバックできるよう、初回 Vulkan 呼び出し前に DLL 存在を確認する。
    public static func isRuntimeLibraryAvailable() -> Bool {
      #if os(Windows)
        if GetModuleHandleA("vulkan-1.dll") != nil {
          return true
        }
        return LoadLibraryA("vulkan-1.dll") != nil
      #else
        return true
      #endif
    }

    public let capabilities: DeviceCapabilities
    public let deviceInfo: VulkanPhysicalDeviceInfo
    public let validationEnabled: Bool
    public let cooperativeMatrixF16F32Tile16Enabled: Bool
    public let integerDotProduct4x8Enabled: Bool
    public let supportsRequiredSubgroupSize32: Bool
    /// ネイティブ Wave32 または Vulkan 1.3 `requiredSubgroupSize = 32` により Wave32 カーネルを実行可能か。
    public var supportsWave32: Bool {
      capabilities.subgroupSize == 32 || supportsRequiredSubgroupSize32
    }
    public let pushDescriptorEnabled: Bool
    internal let cmdPushDescriptorSetKHR: PFN_vkCmdPushDescriptorSetKHR?
    internal let timestampPeriodNs: Double
    internal var isGPUTimingEnabled: Bool { timestampQueryPool != nil }

    internal let instance: VkInstance
    internal let physicalDevice: VkPhysicalDevice
    internal let device: VkDevice
    internal let computeQueue: VkQueue
    internal let transferQueue: VkQueue
    internal let hasDedicatedTransferQueue: Bool
    internal let computeQueueFamilyIndex: UInt32
    internal let transferQueueFamilyIndex: UInt32
    internal let commandPool: VkCommandPool
    internal let transferCommandPool: VkCommandPool
    internal let submitFences: [VkFence]
    internal let batchCommandBuffers: [VkCommandBuffer]
    internal var activeBatchSlot: Int = 0
    internal var slotInFlight: [Bool] = [false, false]
    internal var slotEpochs: [UInt64] = [1, 1]
    internal var slotPendingReleases: [[BufferAllocation]] = [[], []]
    // 各バッチスロットが参照した VkBuffer を追跡し、非飛行中スロット限定の安全なバッチ内再利用を許可する。
    internal var slotTouchedBuffers: [FastUIntSet] = [
      FastUIntSet(initialCapacity: 256), FastUIntSet(initialCapacity: 256),
    ]
    internal var batchCommandBuffer: VkCommandBuffer { batchCommandBuffers[activeBatchSlot] }
    internal var hasAnyInFlight: Bool { slotInFlight[0] || slotInFlight[1] }

    internal let transferQueueLock: VulkanFastLock
    internal let queueLock = VulkanFastLock()
    private let iqGridLock = VulkanFastLock()
    private var iqGridBufferCache: (buffer: DeviceBuffer, vkBuffer: VkBuffer)? = nil
    internal let profiling: Bool
    internal let gpuTimingEnabled =
      ProcessInfo.processInfo.environment["AMATSUBAME_GPU_TIMING"] == "1"
    internal let timestampQueryPool: VkQueryPool?
    internal static let queriesPerSlot: Int = 2048
    internal var slotTimingEntries: [[(name: String, qStart: UInt32, qEnd: UInt32)]] = [[], []]
    internal var gpuTimingTotals: [String: (calls: UInt64, ms: Double)] = [:]
    internal let profileLock = VulkanFastLock()
    internal var counters = BackendProfileCounters()
    func readProfileCounters() -> BackendProfileCounters {
      profileLock.withLock { counters }
    }
    func consumeGPUTimingSummary() -> [(name: String, calls: UInt64, ms: Double)] {
      profileLock.withLock {
        let sorted = gpuTimingTotals.map { ($0.key, $0.value.calls, $0.value.ms) }
          .sorted { $0.2 > $1.2 }
        gpuTimingTotals.removeAll(keepingCapacity: true)
        return sorted
      }
    }
    internal func recordTransfer(_ start: Double, upload: Int = 0, download: Int = 0) {
      let elapsed = (BackendProfileCounters.seconds - start) * 1000
      profileLock.withLock {
        counters.transferMs += elapsed
        counters.hostUploadBytes += UInt64(upload)
        counters.hostDownloadBytes += UInt64(download)
      }
    }
    internal let bufferLock = VulkanFastLock()
    internal var allocations = AllocationSlotTable<BufferAllocation>(initialCapacity: 512)

    // VK_KHR_push_descriptor 向けの事前初期化済みディスクリプタテンプレート（queueLock 保護下）。
    // 毎ディスパッチの一時領域確保と VkWriteDescriptorSet 64B ゼロ初期化を省き、buffer フィールドのみ上書きする。
    internal static let maxPushDescriptorBindings: Int = 32
    internal let pushDescInfos: UnsafeMutablePointer<VkDescriptorBufferInfo>
    internal let pushDescWrites: UnsafeMutablePointer<VkWriteDescriptorSet>
    internal var lastBoundPipeline: VkPipeline? = nil

    // 一時計算バッファ（DEVICE_LOCAL .storage）の電源2サイズ別再利用プール。
    // 推論中の vkAllocateMemory / vkFreeMemory（カーネル ioctl）をゼロにする。
    internal struct PooledRawBuffer {
      let buffer: VkBuffer
      let memory: VkDeviceMemory
      let allocatedByteCount: Int
      let isHostVisible: Bool
    }
    // O(1) FIFO 返却・再利用リング（Array.removeFirst の O(N) シフトと CoW コピーを排除）。
    internal struct PooledBufferBucket {
      var items: [PooledRawBuffer] = []
      var head: Int = 0
      var isEmpty: Bool { head >= items.count }

      mutating func append(_ item: PooledRawBuffer) {
        items.append(item)
      }

      mutating func popFirst() -> PooledRawBuffer? {
        guard head < items.count else { return nil }
        let item = items[head]
        head += 1
        if head >= items.count {
          items.removeAll(keepingCapacity: true)
          head = 0
        } else if head >= 16 && head * 2 >= items.count {
          items.removeFirst(head)
          head = 0
        }
        return item
      }
    }
    // 4 KiB (2^12) 〜 64 MiB (2^26) の 15 電源 2 サイズを固定配列で O(1) 管理し辞書ハッシュを排除する。
    internal static let freePoolBucketCount: Int = 16
    internal var freeBufferPoolBuckets: [PooledBufferBucket] = Array(
      repeating: PooledBufferBucket(), count: VulkanDevice.freePoolBucketCount)
    @inline(__always)
    internal static func freePoolBucketIndex(forPowerOfTwoBytes bytes: Int) -> Int? {
      guard bytes >= 4096, (bytes & (bytes - 1)) == 0 else { return nil }
      let idx = bytes.trailingZeroBitCount - 12
      return (0..<freePoolBucketCount).contains(idx) ? idx : nil
    }
    internal var tinyPooledByteCount: Int = 0
    internal var mediumPooledByteCount: Int = 0
    internal var largePooledByteCount: Int = 0
    internal let tinyPoolThresholdBytes: Int = 256 * 1024
    internal let mediumPoolThresholdBytes: Int = 1 * 1024 * 1024
    internal let maxPoolableBufferBytes: Int = 64 * 1024 * 1024
    // 16 GB VRAM GPU で WDDM システム RAM 追い出しや vkAllocateMemory 枯渇を起こさないよう
    // サイズ帯別に 3 層で上限枠を分離する。
    // - Tiny (<= 256 KiB): Decode 時の全高頻度スクラッチ（計 < 4 MiB）を Prefill の 512 KiB〜16 MiB バッファから完全隔離。
    // - Medium (512 KiB〜1 MiB): pp64/pp128 中間バッファおよび lm_head 出力用。
    // - Large (2 MiB〜64 MiB): 256/512 トークン複スロット Prefill 用。
    //   20 GiB 以上の大容量 GPU（chunkSize=512 対象）では 32 MiB×3 + 16 MiB の同時保持でプール追い出しを防ぐため 192 MiB とする。
    internal let maxTinyPoolBytes: Int = 12 * 1024 * 1024
    internal let maxMediumPoolBytes: Int = 24 * 1024 * 1024
    internal var maxLargePoolBytes: Int {
      capabilities.vramBytes >= 20 * 1024 * 1024 * 1024
        ? 192 * 1024 * 1024
        : 96 * 1024 * 1024
    }

    // .state バッファ（GDN 30 層・KV 10 層・Indexer K・PLE 等）専用 VRAM サブアロケータ＆プール（bufferLock 保護下）。
    // チャンク 1 の個別 vkAllocateMemory（~90 回・WDDM で ~29 ms）を 1〜2 回のスラブ確保へ統合し、
    // さらにセッション切替・KV 拡張時は完全一致プールまたは隣接結合済みスラブから 0 ioctl で再利用する。
    internal var stateArenaSlabs: [StateArenaSlab] = []
    internal var nextStateSlabId: UInt64 = 1
    internal var stateFreeBufferPool: [Int: PooledStateBufferBucket] = [:]
    internal var statePooledByteCount: Int = 0
    internal let maxWarmEmptyStateSlabs: Int = 1
    internal var stateArenaVkAllocateCount: Int = 0
    internal var stateArenaSuballocCount: Int = 0
    internal var stateArenaPoolHitCount: Int = 0

    // コマンドバッファのバッチ記録状態（queueLock 保護下）。
    internal var batchActive: Bool = false
    internal var batchCommandCount: Int = 0
    // 40 層単一 GPU 構成（約 1,400 コマンド）でも途中強制フラッシュを起こさない上限にする。
    internal let maxBatchCommands: Int = 2048
    // RAW / WAW / WAR ハザード追跡により、互いに独立なディスパッチ間の不要な GPU パイプライン停止を省く。
    // バリア間の未同期バッファ数は通常 1〜8 個と極小なため、SipHash を伴う Set<UInt> ではなく
    // 連続配列の線形走査で毎ディスパッチのハッシュ計算コストを排除する。
    internal var dirtyReadBuffers: [UInt] = []
    internal var dirtyWriteBuffers: [UInt] = []
    // バッチ内に未同期の vkCmdCopyBuffer 書き込みがあるかを追跡する。
    // Blackwell（RTX 5060 Ti）等では Copy Engine からの転送と Compute Shader を確実に同期するため
    // Transfer 介在時のみ ALL_COMMANDS + MEMORY_WRITE/READ バリアを発行し、純粋 Compute 間は軽量バリアを保つ。
    internal var hasPendingTransferWrite: Bool = false

    // 永続マップ済み（Persistently Mapped）転送用ステージングバッファ（queueLock 保護下）。
    internal var uploadStagingBuffer: VkBuffer?
    internal var uploadStagingMemory: VkDeviceMemory?
    internal var uploadStagingPtr: UnsafeMutableRawPointer?
    internal var uploadStagingCapacity: Int = 0
    internal var uploadStagingCursor: Int = 0
    // 次段 GPU 先行コマンド記録時に、vkQueueSubmit 直前で前段 GPU の出力をステージングへ書き込むフック。
    internal var pendingPreSubmitHook: (() throws -> Void)?

    public final class AsyncDownloadState: @unchecked Sendable {
      let submittedSlot: Int
      let otherSlot: Int
      let byteCount: Int
      let transferStart: Double
      var completed: Bool = false

      init(submittedSlot: Int, otherSlot: Int, byteCount: Int, transferStart: Double) {
        self.submittedSlot = submittedSlot
        self.otherSlot = otherSlot
        self.byteCount = byteCount
        self.transferStart = transferStart
      }
    }

    internal var downloadStagingBuffer: VkBuffer?
    internal var downloadStagingMemory: VkDeviceMemory?
    internal var downloadStagingPtr: UnsafeMutableRawPointer?
    internal var downloadStagingCapacity: Int = 0

    internal typealias DeviceCandidate = (
      physicalDevice: VkPhysicalDevice,
      info: VulkanPhysicalDeviceInfo,
      score: Int
    )

    internal struct BufferAllocation {
      let buffer: VkBuffer
      let memory: VkDeviceMemory
      let logicalByteCount: Int
      let allocatedByteCount: Int
      let isHostVisible: Bool
      let usage: BufferUsage
      let stateArenaSuballoc: StateArenaSuballocation?
    }

    public init(
      preference: VulkanDevicePreference = .automatic,
      enableValidation: Bool? = nil,
      enableProfiling: Bool? = nil
    ) throws {
      guard Self.isRuntimeLibraryAvailable() else {
        throw VulkanError.unavailableOnPlatform(
          reason:
            "vulkan-1.dll was not found. Install GPU drivers or Vulkan Runtime, or use CPU backend."
        )
      }
      self.profiling =
        enableProfiling ?? (ProcessInfo.processInfo.environment["AMATSUBAME_PROFILE"] == "1")
      let requestedValidation =
        enableValidation
        ?? (ProcessInfo.processInfo.environment["AMATSUBAME_VULKAN_VALIDATION"] == "1")

      // 1. Instance 作成（要求された場合かつ利用可能な場合のみ Khronos Validation Layer を有効化）
      let validationLayerName = "VK_LAYER_KHRONOS_validation"
      let shouldEnableValidation =
        requestedValidation && Self.isInstanceLayerAvailable(validationLayerName)

      let createdInstance = try Self.createInstance(
        enableValidation: shouldEnableValidation,
        validationLayerName: validationLayerName
      )

      // 2. 物理デバイス列挙と Capability 判定
      let candidates: [DeviceCandidate]
      do {
        candidates = try Self.enumeratePhysicalDevices(instance: createdInstance)
      } catch {
        vkDestroyInstance(createdInstance, nil)
        throw error
      }

      guard let selected = Self.selectDevice(from: candidates, preference: preference) else {
        vkDestroyInstance(createdInstance, nil)
        throw VulkanError.noSuitableDevice
      }

      // 3. 論理デバイス・Compute / 専用 Transfer キュー・コマンドプール・フェンスの作成
      let computeFamily = selected.info.computeQueueFamilyIndex
      let dedicatedTransfer = selected.info.transferQueueFamilyIndex
      let effectiveTransferFamily = dedicatedTransfer ?? computeFamily
      let hasDedicatedTransfer =
        dedicatedTransfer != nil && effectiveTransferFamily != computeFamily

      let supportsReqSubgroup32 = Self.supportsRequiredSubgroupSize32(
        physicalDevice: selected.physicalDevice,
        info: selected.info
      )
      let coopQuery = Self.queryCooperativeMatrixF16F32Tiles(
        instance: createdInstance,
        physicalDevice: selected.physicalDevice,
        info: selected.info,
        supportsRequiredSubgroupSize32: supportsReqSubgroup32
      )
      let supportsCoopMatTile16 = coopQuery.tile16Enabled
      let supportsIntDot4x8 = Self.supportsIntegerDotProduct4x8(
        physicalDevice: selected.physicalDevice,
        info: selected.info
      )
      let supportsPushDescriptor = selected.info.supportedExtensions.contains(
        "VK_KHR_push_descriptor"
      )

      let createdDevice: VkDevice
      do {
        createdDevice = try Self.createLogicalDevice(
          physicalDevice: selected.physicalDevice,
          computeQueueFamilyIndex: computeFamily,
          transferQueueFamilyIndex: hasDedicatedTransfer ? effectiveTransferFamily : nil,
          enableCooperativeMatrix: supportsCoopMatTile16,
          enableIntegerDotProduct: supportsIntDot4x8,
          enablePushDescriptor: supportsPushDescriptor,
          enableSubgroupSizeControl: supportsReqSubgroup32
        )
      } catch {
        vkDestroyInstance(createdInstance, nil)
        throw error
      }

      let resolvedPushDescFn: PFN_vkCmdPushDescriptorSetKHR?
      if supportsPushDescriptor,
        let rawPushFn = "vkCmdPushDescriptorSetKHR".withCString({
          vkGetDeviceProcAddr(createdDevice, $0)
        })
      {
        resolvedPushDescFn = unsafeBitCast(rawPushFn, to: PFN_vkCmdPushDescriptorSetKHR.self)
      } else {
        resolvedPushDescFn = nil
      }

      var rawQueue: VkQueue?
      vkGetDeviceQueue(createdDevice, computeFamily, 0, &rawQueue)
      guard let queue = rawQueue else {
        vkDestroyDevice(createdDevice, nil)
        vkDestroyInstance(createdInstance, nil)
        throw VulkanError.noComputeQueue
      }

      let resolvedTransferQueue: VkQueue
      if hasDedicatedTransfer {
        var rawTransferQueue: VkQueue?
        vkGetDeviceQueue(createdDevice, effectiveTransferFamily, 0, &rawTransferQueue)
        resolvedTransferQueue = rawTransferQueue ?? queue
      } else {
        resolvedTransferQueue = queue
      }

      var poolInfo = VkCommandPoolCreateInfo()
      poolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO
      poolInfo.flags = VkCommandPoolCreateFlags(
        VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT.rawValue
      )
      poolInfo.queueFamilyIndex = computeFamily

      var rawPool: VkCommandPool?
      let poolResult = vkCreateCommandPool(createdDevice, &poolInfo, nil, &rawPool)
      guard poolResult == VK_SUCCESS, let pool = rawPool else {
        vkDestroyDevice(createdDevice, nil)
        vkDestroyInstance(createdInstance, nil)
        throw VulkanError.vkCallFailed(function: "vkCreateCommandPool", code: poolResult.rawValue)
      }

      var transferPoolInfo = VkCommandPoolCreateInfo()
      transferPoolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO
      transferPoolInfo.flags = VkCommandPoolCreateFlags(
        VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT.rawValue
      )
      transferPoolInfo.queueFamilyIndex = effectiveTransferFamily

      var rawTransferPool: VkCommandPool?
      let tPoolResult = vkCreateCommandPool(createdDevice, &transferPoolInfo, nil, &rawTransferPool)
      guard tPoolResult == VK_SUCCESS, let tPool = rawTransferPool else {
        vkDestroyCommandPool(createdDevice, pool, nil)
        vkDestroyDevice(createdDevice, nil)
        vkDestroyInstance(createdInstance, nil)
        throw VulkanError.vkCallFailed(function: "vkCreateCommandPool", code: tPoolResult.rawValue)
      }

      var fenceInfo = VkFenceCreateInfo()
      fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO
      var rawFence0: VkFence?
      var rawFence1: VkFence?
      let fenceRes0 = vkCreateFence(createdDevice, &fenceInfo, nil, &rawFence0)
      let fenceRes1 =
        fenceRes0 == VK_SUCCESS
        ? vkCreateFence(createdDevice, &fenceInfo, nil, &rawFence1)
        : fenceRes0
      guard fenceRes0 == VK_SUCCESS, fenceRes1 == VK_SUCCESS,
        let fence0 = rawFence0, let fence1 = rawFence1
      else {
        if let f0 = rawFence0 { vkDestroyFence(createdDevice, f0, nil) }
        if let f1 = rawFence1 { vkDestroyFence(createdDevice, f1, nil) }
        vkDestroyCommandPool(createdDevice, tPool, nil)
        vkDestroyCommandPool(createdDevice, pool, nil)
        vkDestroyDevice(createdDevice, nil)
        vkDestroyInstance(createdInstance, nil)
        throw VulkanError.vkCallFailed(
          function: "vkCreateFence",
          code: (fenceRes0 != VK_SUCCESS ? fenceRes0 : fenceRes1).rawValue
        )
      }

      var batchAllocInfo = VkCommandBufferAllocateInfo()
      batchAllocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO
      batchAllocInfo.commandPool = pool
      batchAllocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY
      batchAllocInfo.commandBufferCount = 2
      var rawBatchCmds: [VkCommandBuffer?] = [nil, nil]
      let batchCmdRes: VkResult = rawBatchCmds.withUnsafeMutableBufferPointer { dst in
        vkAllocateCommandBuffers(createdDevice, &batchAllocInfo, dst.baseAddress)
      }
      guard batchCmdRes == VK_SUCCESS, let batchCmd0 = rawBatchCmds[0],
        let batchCmd1 = rawBatchCmds[1]
      else {
        vkDestroyFence(createdDevice, fence1, nil)
        vkDestroyFence(createdDevice, fence0, nil)
        vkDestroyCommandPool(createdDevice, tPool, nil)
        vkDestroyCommandPool(createdDevice, pool, nil)
        vkDestroyDevice(createdDevice, nil)
        vkDestroyInstance(createdInstance, nil)
        throw VulkanError.vkCallFailed(
          function: "vkAllocateCommandBuffers(batch)",
          code: batchCmdRes.rawValue
        )
      }

      var rawQueryPool: VkQueryPool? = nil
      if ProcessInfo.processInfo.environment["AMATSUBAME_GPU_TIMING"] == "1" {
        var qpInfo = VkQueryPoolCreateInfo()
        qpInfo.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO
        qpInfo.queryType = VK_QUERY_TYPE_TIMESTAMP
        qpInfo.queryCount = UInt32(Self.queriesPerSlot * 2)
        if vkCreateQueryPool(createdDevice, &qpInfo, nil, &rawQueryPool) != VK_SUCCESS {
          rawQueryPool = nil
        }
      }
      var physProps = VkPhysicalDeviceProperties()
      vkGetPhysicalDeviceProperties(selected.physicalDevice, &physProps)

      self.instance = createdInstance
      self.physicalDevice = selected.physicalDevice
      self.device = createdDevice
      self.computeQueue = queue
      self.transferQueue = resolvedTransferQueue
      self.hasDedicatedTransferQueue = hasDedicatedTransfer
      self.transferQueueLock = hasDedicatedTransfer ? VulkanFastLock() : queueLock
      self.computeQueueFamilyIndex = computeFamily
      self.transferQueueFamilyIndex = effectiveTransferFamily
      self.commandPool = pool
      self.transferCommandPool = tPool
      self.submitFences = [fence0, fence1]
      self.batchCommandBuffers = [batchCmd0, batchCmd1]
      self.deviceInfo = selected.info
      let baseCaps = selected.info.capabilities
      self.capabilities = DeviceCapabilities(
        deviceName: baseCaps.deviceName,
        vramBytes: baseCaps.vramBytes,
        maxKernelTier: baseCaps.maxKernelTier,
        subgroupSize: baseCaps.subgroupSize,
        supportsFloat16: baseCaps.supportsFloat16,
        supportsBFloat16: baseCaps.supportsBFloat16,
        supportsCooperativeMatrix: baseCaps.supportsCooperativeMatrix,
        cooperativeMatrixTile16Enabled: supportsCoopMatTile16,
        cooperativeMatrixTiles: coopQuery.tiles,
        supportsIntDotProduct: supportsIntDot4x8,
        supportsFloat8: baseCaps.supportsFloat8,
        supportsFloat4: baseCaps.supportsFloat4
      )
      self.validationEnabled = shouldEnableValidation
      self.cooperativeMatrixF16F32Tile16Enabled = supportsCoopMatTile16
      self.integerDotProduct4x8Enabled = supportsIntDot4x8
      self.supportsRequiredSubgroupSize32 = supportsReqSubgroup32
      self.pushDescriptorEnabled = resolvedPushDescFn != nil
      self.cmdPushDescriptorSetKHR = resolvedPushDescFn
      self.timestampPeriodNs = Double(physProps.limits.timestampPeriod)
      self.timestampQueryPool = rawQueryPool
      let infosPtr = UnsafeMutablePointer<VkDescriptorBufferInfo>.allocate(
        capacity: Self.maxPushDescriptorBindings)
      let writesPtr = UnsafeMutablePointer<VkWriteDescriptorSet>.allocate(
        capacity: Self.maxPushDescriptorBindings)
      for idx in 0..<Self.maxPushDescriptorBindings {
        infosPtr.advanced(by: idx).initialize(
          to: VkDescriptorBufferInfo(buffer: nil, offset: 0, range: UInt64.max))
        var w = VkWriteDescriptorSet()
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET
        w.dstBinding = UInt32(idx)
        w.descriptorCount = 1
        w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
        w.pBufferInfo = UnsafePointer(infosPtr.advanced(by: idx))
        writesPtr.advanced(by: idx).initialize(to: w)
      }
      self.pushDescInfos = infosPtr
      self.pushDescWrites = writesPtr
      self.dirtyReadBuffers.reserveCapacity(32)
      self.dirtyWriteBuffers.reserveCapacity(32)
    }

    // IQ2_* / IQ3_* 全 5 形式の公式グリッド LUT（17,408 B）を遅延アップロードし VkBuffer を返す。
    // 実体は allocations へ登録されるため deinit 時に自動解放される。
    internal func iqGridVkBuffer() throws -> VkBuffer {
      iqGridLock.lock()
      if let cached = iqGridBufferCache {
        iqGridLock.unlock()
        return cached.vkBuffer
      }
      iqGridLock.unlock()

      let packed = GGMLDequantizer.iqGridPackedU32
      let byteCount = packed.count * MemoryLayout<UInt32>.stride
      let buf = try allocateBuffer(bytes: byteCount, usage: .weights)
      do {
        try upload(UnsafeRawBufferPointer(packed), to: buf, offset: 0)
        let vkBuf = try lookupAllocation(for: buf).buffer
        iqGridLock.lock()
        if let existing = iqGridBufferCache {
          iqGridLock.unlock()
          releaseBuffer(buf)
          return existing.vkBuffer
        }
        iqGridBufferCache = (buf, vkBuf)
        iqGridLock.unlock()
        return vkBuf
      } catch {
        releaseBuffer(buf)
        throw error
      }
    }

    internal var currentAllocatedBytes: UInt64 {
      bufferLock.lock()
      defer { bufferLock.unlock() }
      var total: UInt64 = 0
      for alloc in allocations.allValues {
        total &+= UInt64(max(0, alloc.allocatedByteCount))
      }
      return total
    }

    deinit {
      try? flushPendingCommands()
      vkDeviceWaitIdle(device)

      queueLock.lock()
      if let upMem = uploadStagingMemory, let upBuf = uploadStagingBuffer {
        vkUnmapMemory(device, upMem)
        vkDestroyBuffer(device, upBuf, nil)
        vkFreeMemory(device, upMem, nil)
        uploadStagingBuffer = nil
        uploadStagingMemory = nil
        uploadStagingPtr = nil
      }
      if let dnMem = downloadStagingMemory, let dnBuf = downloadStagingBuffer {
        vkUnmapMemory(device, dnMem)
        vkDestroyBuffer(device, dnBuf, nil)
        vkFreeMemory(device, dnMem, nil)
        downloadStagingBuffer = nil
        downloadStagingMemory = nil
        downloadStagingPtr = nil
      }
      for slot in 0..<2 {
        for alloc in slotPendingReleases[slot] {
          vkDestroyBuffer(device, alloc.buffer, nil)
          if alloc.stateArenaSuballoc == nil {
            vkFreeMemory(device, alloc.memory, nil)
          }
        }
        slotPendingReleases[slot].removeAll()
      }
      queueLock.unlock()

      bufferLock.lock()
      let remaining = allocations.allValues
      allocations.removeAll()
      var pooledAll: [PooledRawBuffer] = []
      for i in 0..<freeBufferPoolBuckets.count {
        let bucket = freeBufferPoolBuckets[i]
        if bucket.head < bucket.items.count {
          pooledAll.append(contentsOf: bucket.items[bucket.head...])
        }
        freeBufferPoolBuckets[i] = PooledBufferBucket()
      }
      tinyPooledByteCount = 0
      mediumPooledByteCount = 0
      largePooledByteCount = 0
      let pooledStates = stateFreeBufferPool.values.flatMap { bucket in
        bucket.head < bucket.items.count ? Array(bucket.items[bucket.head...]) : []
      }
      stateFreeBufferPool.removeAll()
      statePooledByteCount = 0
      let arenaSlabs = stateArenaSlabs
      stateArenaSlabs.removeAll()
      bufferLock.unlock()

      for alloc in remaining {
        vkDestroyBuffer(device, alloc.buffer, nil)
        if alloc.stateArenaSuballoc == nil {
          vkFreeMemory(device, alloc.memory, nil)
        }
      }
      for pooled in pooledStates {
        vkDestroyBuffer(device, pooled.buffer, nil)
      }
      for pooled in pooledAll {
        vkDestroyBuffer(device, pooled.buffer, nil)
        vkFreeMemory(device, pooled.memory, nil)
      }
      for slab in arenaSlabs {
        vkFreeMemory(device, slab.memory, nil)
      }

      pushDescWrites.deinitialize(count: Self.maxPushDescriptorBindings)
      pushDescWrites.deallocate()
      pushDescInfos.deinitialize(count: Self.maxPushDescriptorBindings)
      pushDescInfos.deallocate()

      var mutableBatchCmds: [VkCommandBuffer?] = batchCommandBuffers.map { Optional($0) }
      mutableBatchCmds.withUnsafeMutableBufferPointer { buf in
        vkFreeCommandBuffers(device, commandPool, UInt32(buf.count), buf.baseAddress)
      }
      for fence in submitFences {
        vkDestroyFence(device, fence, nil)
      }
      if let qp = timestampQueryPool {
        vkDestroyQueryPool(device, qp, nil)
      }
      vkDestroyCommandPool(device, transferCommandPool, nil)
      vkDestroyCommandPool(device, commandPool, nil)
      vkDestroyDevice(device, nil)
      vkDestroyInstance(instance, nil)
    }
  }
#else

  // macOS や Vulkan SDK 未導入環境でもパッケージ全体がビルドできるよう提供するフォールバックスタブ。
  public final class VulkanDevice: @unchecked Sendable {
    public static let backendTag = "vulkan"
    public static let isSupportedPlatform = false

    public static func isRuntimeLibraryAvailable() -> Bool {
      false
    }

    public let capabilities: DeviceCapabilities
    public let deviceInfo: VulkanPhysicalDeviceInfo
    public let validationEnabled: Bool
    public let cooperativeMatrixF16F32Tile16Enabled = false
    public let integerDotProduct4x8Enabled = false
    public let supportsRequiredSubgroupSize32 = false
    public var supportsWave32: Bool { false }
    public let pushDescriptorEnabled = false
    internal var currentAllocatedBytes: UInt64 { 0 }

    public init(
      preference: VulkanDevicePreference = .automatic,
      enableValidation: Bool? = nil,
      enableProfiling: Bool? = nil
    ) throws {
      throw VulkanError.unavailableOnPlatform(
        reason: "CVulkan system library is not linked on this target platform."
      )
    }

    public func allocateBuffer(bytes: Int, usage: BufferUsage) throws -> DeviceBuffer {
      throw VulkanError.unavailableOnPlatform(reason: "CVulkan is not available.")
    }

    public func releaseBuffer(_ buffer: DeviceBuffer) {}

    public func upload(
      _ data: UnsafeRawBufferPointer,
      to buffer: DeviceBuffer,
      offset: Int
    ) throws {
      throw VulkanError.unavailableOnPlatform(reason: "CVulkan is not available.")
    }

    public func uploadContiguousSegments(
      _ segments: [UnsafeRawBufferPointer],
      to buffer: DeviceBuffer,
      offset: Int
    ) throws {
      throw VulkanError.unavailableOnPlatform(reason: "CVulkan is not available.")
    }

    public func download(
      from buffer: DeviceBuffer,
      offset: Int,
      into dest: UnsafeMutableRawBufferPointer
    ) throws {
      throw VulkanError.unavailableOnPlatform(reason: "CVulkan is not available.")
    }

    public func downloadPair(
      firstBuffer: DeviceBuffer,
      firstOffset: Int,
      firstDest: UnsafeMutableRawBufferPointer,
      secondBuffer: DeviceBuffer,
      secondOffset: Int,
      secondDest: UnsafeMutableRawBufferPointer
    ) throws {
      throw VulkanError.unavailableOnPlatform(reason: "CVulkan is not available.")
    }

    public func downloadBatch(_ segments: [BufferDownloadSegment]) throws -> [Data] {
      throw VulkanError.unavailableOnPlatform(reason: "CVulkan is not available.")
    }

    public func kickPendingWork() throws {
      throw VulkanError.unavailableOnPlatform(reason: "CVulkan is not available.")
    }

    public func stateArenaStats() -> VulkanStateArenaStats {
      VulkanStateArenaStats()
    }
  }

#endif
