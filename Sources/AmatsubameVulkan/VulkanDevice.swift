import AmatsubameBackend
import AmatsubameCore
import Foundation

#if canImport(CVulkan)
  import CVulkan
#endif

// 物理デバイスの選択優先ポリシー。
public enum VulkanDevicePreference: Sendable, Equatable {
  // Discrete GPU > Integrated GPU > Virtual GPU > CPU（Lavapipe）の順で自動選択する。
  case automatic
  // 列挙順インデックスを明示指定する。
  case deviceIndex(Int)
  case deviceUUID(String)
  // デバイス名の部分一致（大文字小文字無視）で選択する（例: "RTX 4070", "llvmpipe"）。
  case nameContains(String)
}

// 検出された Vulkan 物理デバイスの詳細情報（Capability 判定結果を含む）。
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
    transferQueueFamilyIndex: UInt32?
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
  }
}

#if canImport(CVulkan)

  // Vulkan インスタンス・物理/論理デバイス・キュー・メモリ確保を管理する中核クラス。
  // Compute / Staging 転送・Capability 判定を担い、deinit で逆順に全ハンドルを破棄する。
  public final class VulkanDevice: @unchecked Sendable {
    public static let backendTag = "vulkan"
    public static let isSupportedPlatform = true

    public let capabilities: DeviceCapabilities
    public let deviceInfo: VulkanPhysicalDeviceInfo
    public let validationEnabled: Bool
    public let cooperativeMatrixF16F32Tile16Enabled: Bool
    public let integerDotProduct4x8Enabled: Bool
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
    private let batchCommandBuffers: [VkCommandBuffer]
    private var activeBatchSlot: Int = 0
    private var slotInFlight: [Bool] = [false, false]
    private var slotEpochs: [UInt64] = [1, 1]
    private var slotPendingReleases: [[BufferAllocation]] = [[], []]
    // 各バッチスロットが参照した VkBuffer を追跡し、非飛行中スロット限定の安全なバッチ内再利用を許可する。
    private var slotTouchedBuffers: [Set<UInt>] = [[], []]
    private var batchCommandBuffer: VkCommandBuffer { batchCommandBuffers[activeBatchSlot] }
    private var hasAnyInFlight: Bool { slotInFlight[0] || slotInFlight[1] }

    internal let transferQueueLock: NSLock
    private let queueLock = NSLock()
    private let profiling: Bool
    private let gpuTimingEnabled =
      ProcessInfo.processInfo.environment["AMATSUBAME_GPU_TIMING"] == "1"
    private let timestampQueryPool: VkQueryPool?
    private static let queriesPerSlot: Int = 2048
    private var slotTimingEntries: [[(name: String, qStart: UInt32, qEnd: UInt32)]] = [[], []]
    private var gpuTimingTotals: [String: (calls: UInt64, ms: Double)] = [:]
    private let profileLock = NSLock()
    private var counters = BackendProfileCounters()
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
    private func recordTransfer(_ start: Double, upload: Int = 0, download: Int = 0) {
      let elapsed = (BackendProfileCounters.seconds - start) * 1000
      profileLock.withLock {
        counters.transferMs += elapsed
        counters.hostUploadBytes += UInt64(upload)
        counters.hostDownloadBytes += UInt64(download)
      }
    }
    private let bufferLock = NSLock()
    private var nextBufferId: UInt64 = 1
    private var allocations: [UInt64: BufferAllocation] = [:]

    // 一時計算バッファ（DEVICE_LOCAL .storage）の電源2サイズ別再利用プール。
    // 推論中の vkAllocateMemory / vkFreeMemory（カーネル ioctl）をゼロにする。
    private struct PooledRawBuffer {
      let buffer: VkBuffer
      let memory: VkDeviceMemory
      let allocatedByteCount: Int
      let isHostVisible: Bool
    }
    // O(1) FIFO 返却・再利用リング（Array.removeFirst の O(N) シフトと CoW コピーを排除）。
    private struct PooledBufferBucket {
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
    private var freeBufferPool: [Int: PooledBufferBucket] = [:]
    private var tinyPooledByteCount: Int = 0
    private var mediumPooledByteCount: Int = 0
    private var largePooledByteCount: Int = 0
    private let tinyPoolThresholdBytes: Int = 256 * 1024
    private let mediumPoolThresholdBytes: Int = 1 * 1024 * 1024
    private let maxPoolableBufferBytes: Int = 64 * 1024 * 1024
    // 16 GB VRAM GPU で WDDM システム RAM 追い出しや vkAllocateMemory 枯渇を起こさないよう
    // サイズ帯別に 3 層で上限枠を分離する。
    // - Tiny (<= 256 KiB): Decode 時の全高頻度スクラッチ（計 < 4 MiB）を Prefill の 512 KiB〜16 MiB バッファから完全隔離。
    // - Medium (512 KiB〜1 MiB): pp64/pp128 中間バッファおよび lm_head 出力用。
    // - Large (2 MiB〜64 MiB): 256 トークン複スロット Prefill 用。
    private let maxTinyPoolBytes: Int = 12 * 1024 * 1024
    private let maxMediumPoolBytes: Int = 24 * 1024 * 1024
    private let maxLargePoolBytes: Int = 96 * 1024 * 1024

    // コマンドバッファのバッチ記録状態（queueLock 保護下）。
    private var batchActive: Bool = false
    private var batchCommandCount: Int = 0
    // 40 層単一 GPU 構成（約 1,400 コマンド）でも途中強制フラッシュを起こさない上限にする。
    private let maxBatchCommands: Int = 2048
    // RAW / WAW / WAR ハザード追跡により、互いに独立なディスパッチ間の不要な GPU パイプライン停止を省く。
    // バリア間の未同期バッファ数は通常 1〜8 個と極小なため、SipHash を伴う Set<UInt> ではなく
    // 連続配列の線形走査で毎ディスパッチのハッシュ計算コストを排除する。
    private var dirtyReadBuffers: [UInt] = []
    private var dirtyWriteBuffers: [UInt] = []
    // バッチ内に未同期の vkCmdCopyBuffer 書き込みがあるかを追跡する。
    // Blackwell（RTX 5060 Ti）等では Copy Engine からの転送と Compute Shader を確実に同期するため
    // Transfer 介在時のみ ALL_COMMANDS + MEMORY_WRITE/READ バリアを発行し、純粋 Compute 間は軽量バリアを保つ。
    private var hasPendingTransferWrite: Bool = false

    // 永続マップ済み（Persistently Mapped）転送用ステージングバッファ（queueLock 保護下）。
    private var uploadStagingBuffer: VkBuffer?
    private var uploadStagingMemory: VkDeviceMemory?
    private var uploadStagingPtr: UnsafeMutableRawPointer?
    private var uploadStagingCapacity: Int = 0
    private var uploadStagingCursor: Int = 0
    // 次段 GPU 先行コマンド記録時に、vkQueueSubmit 直前で前段 GPU の出力をステージングへ書き込むフック。
    private var pendingPreSubmitHook: (() throws -> Void)?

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

    private var downloadStagingBuffer: VkBuffer?
    private var downloadStagingMemory: VkDeviceMemory?
    private var downloadStagingPtr: UnsafeMutableRawPointer?
    private var downloadStagingCapacity: Int = 0

    private typealias DeviceCandidate = (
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
    }

    public init(
      preference: VulkanDevicePreference = .automatic,
      enableValidation: Bool? = nil,
      enableProfiling: Bool? = nil
    ) throws {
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

      let coopQuery = Self.queryCooperativeMatrixF16F32Tiles(
        instance: createdInstance,
        physicalDevice: selected.physicalDevice,
        info: selected.info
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
          enablePushDescriptor: supportsPushDescriptor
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
      self.transferQueueLock = hasDedicatedTransfer ? NSLock() : queueLock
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
      self.pushDescriptorEnabled = resolvedPushDescFn != nil
      self.cmdPushDescriptorSetKHR = resolvedPushDescFn
      self.timestampPeriodNs = Double(physProps.limits.timestampPeriod)
      self.timestampQueryPool = rawQueryPool
      self.dirtyReadBuffers.reserveCapacity(32)
      self.dirtyWriteBuffers.reserveCapacity(32)
      self.slotTouchedBuffers[0].reserveCapacity(64)
      self.slotTouchedBuffers[1].reserveCapacity(64)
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
          vkFreeMemory(device, alloc.memory, nil)
        }
        slotPendingReleases[slot].removeAll()
      }
      queueLock.unlock()

      bufferLock.lock()
      let remaining = Array(allocations.values)
      allocations.removeAll()
      let pooledAll = freeBufferPool.values.flatMap { bucket in
        bucket.head < bucket.items.count ? Array(bucket.items[bucket.head...]) : []
      }
      freeBufferPool.removeAll()
      tinyPooledByteCount = 0
      mediumPooledByteCount = 0
      largePooledByteCount = 0
      bufferLock.unlock()

      for alloc in remaining {
        vkDestroyBuffer(device, alloc.buffer, nil)
        vkFreeMemory(device, alloc.memory, nil)
      }
      for pooled in pooledAll {
        vkDestroyBuffer(device, pooled.buffer, nil)
        vkFreeMemory(device, pooled.memory, nil)
      }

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

    // MARK: - バッファ確保・解放・転送

    private static func nextPowerOfTwo(_ n: Int) -> Int {
      var v = max(n, 4096) - 1
      v |= v >> 1
      v |= v >> 2
      v |= v >> 4
      v |= v >> 8
      v |= v >> 16
      v |= v >> 32
      return v + 1
    }

    private func isPoolable(usage: BufferUsage, allocatedBytes: Int) -> Bool {
      // .state（KV キャッシュ・Indexer K・GDN 再帰状態）は倍増リサイズ時に旧サイズを再利用しない。
      // プールへ入れると 4〜8 MiB の旧 KV バッファが 64 MiB 上限を占有し、Decode 時の
      // 極小 .storage スクラッチが毎回 vkAllocateMemory / vkFreeMemory へ陥るため除外する。
      !usage.contains(.staging) && !usage.contains(.weights) && !usage.contains(.state)
        && allocatedBytes <= maxPoolableBufferBytes
    }

    public func allocateBuffer(bytes: Int, usage: BufferUsage) throws -> DeviceBuffer {
      guard bytes >= 0 else {
        throw VulkanError.outOfBoundsAccess(offset: 0, length: bytes, capacity: 0)
      }
      // Vulkan 仕様では size > 0 が必須であり、シェーダーの uint32 パック読み出しを
      // 常にバッファ境界内へ収めるため 4 バイト境界に切り上げて確保する。
      let minAllocBytes = (max(bytes, 4) + 3) & ~3
      let wantStaging = usage.contains(.staging)
      let usePool = isPoolable(usage: usage, allocatedBytes: minAllocBytes)
      let allocBytes = usePool ? Self.nextPowerOfTwo(minAllocBytes) : minAllocBytes

      if usePool {
        bufferLock.lock()
        // FIFO 順で最も古く解放されたバッファを O(1) で優先再利用することで、
        // 直前のディスパッチが参照中のバッファでの不要な WAR/WAW パイプラインバリアを回避する。
        if let reused = freeBufferPool[allocBytes]?.popFirst() {
          if reused.allocatedByteCount <= tinyPoolThresholdBytes {
            tinyPooledByteCount -= reused.allocatedByteCount
          } else if reused.allocatedByteCount <= mediumPoolThresholdBytes {
            mediumPooledByteCount -= reused.allocatedByteCount
          } else {
            largePooledByteCount -= reused.allocatedByteCount
          }
          let id = nextBufferId
          nextBufferId &+= 1
          allocations[id] = BufferAllocation(
            buffer: reused.buffer,
            memory: reused.memory,
            logicalByteCount: bytes,
            allocatedByteCount: reused.allocatedByteCount,
            isHostVisible: reused.isHostVisible,
            usage: usage
          )
          bufferLock.unlock()
          return DeviceBuffer(
            id: id,
            byteCount: bytes,
            usage: usage,
            backendTag: Self.backendTag
          )
        }
        bufferLock.unlock()
      }

      let vkUsage = VkBufferUsageFlags(
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT.rawValue
          | VK_BUFFER_USAGE_TRANSFER_SRC_BIT.rawValue
          | VK_BUFFER_USAGE_TRANSFER_DST_BIT.rawValue
      )

      let preferredProps: UInt32
      let fallbackProps: UInt32
      if wantStaging {
        preferredProps =
          UInt32(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT.rawValue)
          | UInt32(VK_MEMORY_PROPERTY_HOST_COHERENT_BIT.rawValue)
        fallbackProps = preferredProps
      } else {
        preferredProps = UInt32(VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT.rawValue)
        fallbackProps =
          UInt32(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT.rawValue)
          | UInt32(VK_MEMORY_PROPERTY_HOST_COHERENT_BIT.rawValue)
      }

      let rawAlloc = try createRawBuffer(
        byteCount: allocBytes,
        vkUsage: vkUsage,
        preferredMemoryProps: preferredProps,
        fallbackMemoryProps: fallbackProps
      )

      let entry = BufferAllocation(
        buffer: rawAlloc.buffer,
        memory: rawAlloc.memory,
        logicalByteCount: bytes,
        allocatedByteCount: allocBytes,
        isHostVisible: rawAlloc.isHostVisible,
        usage: usage
      )

      bufferLock.lock()
      let id = nextBufferId
      nextBufferId &+= 1
      allocations[id] = entry
      bufferLock.unlock()

      return DeviceBuffer(
        id: id,
        byteCount: bytes,
        usage: usage,
        backendTag: Self.backendTag
      )
    }

    // bufferLock を保持した状態で呼び出す。
    // 極小（<= 256 KiB）・中（<= 1 MiB）・大（> 1 MiB）で上限枠を分離しているため、
    // O(1) で判定でき、Prefill バッファが Decode スクラッチを追い出して vkAllocateMemory へ陥る現象を防ぐ。
    private func tryPoolBufferLocked(_ alloc: BufferAllocation) -> Bool {
      guard isPoolable(usage: alloc.usage, allocatedBytes: alloc.allocatedByteCount) else {
        return false
      }
      if alloc.allocatedByteCount <= tinyPoolThresholdBytes {
        guard tinyPooledByteCount + alloc.allocatedByteCount <= maxTinyPoolBytes else {
          return false
        }
        tinyPooledByteCount += alloc.allocatedByteCount
      } else if alloc.allocatedByteCount <= mediumPoolThresholdBytes {
        guard mediumPooledByteCount + alloc.allocatedByteCount <= maxMediumPoolBytes else {
          return false
        }
        mediumPooledByteCount += alloc.allocatedByteCount
      } else {
        guard largePooledByteCount + alloc.allocatedByteCount <= maxLargePoolBytes else {
          return false
        }
        largePooledByteCount += alloc.allocatedByteCount
      }
      let pooled = PooledRawBuffer(
        buffer: alloc.buffer,
        memory: alloc.memory,
        allocatedByteCount: alloc.allocatedByteCount,
        isHostVisible: alloc.isHostVisible
      )
      freeBufferPool[alloc.allocatedByteCount, default: PooledBufferBucket()].append(pooled)
      return true
    }

    // queueLock 保持下（waitSlotLocked）から呼び出す。
    private func recycleOrDestroyAllocation(_ alloc: BufferAllocation) {
      bufferLock.lock()
      let pooled = tryPoolBufferLocked(alloc)
      bufferLock.unlock()
      if !pooled {
        vkDestroyBuffer(device, alloc.buffer, nil)
        vkFreeMemory(device, alloc.memory, nil)
      }
    }

    public func releaseBuffer(_ buffer: DeviceBuffer) {
      guard buffer.backendTag == Self.backendTag else { return }
      // ロック順序を常に queueLock -> bufferLock で統一し、releaseBuffer あたりのロック獲得を最小化する。
      queueLock.lock()
      bufferLock.lock()
      guard let alloc = allocations.removeValue(forKey: buffer.id) else {
        bufferLock.unlock()
        queueLock.unlock()
        return
      }
      if batchActive {
        let otherSlot = 1 - activeBatchSlot
        let key = UInt(bitPattern: alloc.buffer)
        let usedByOtherInFlight =
          slotInFlight[otherSlot] && slotTouchedBuffers[otherSlot].contains(key)
        // 同一コマンドバッファ内でのみ使われた .storage スクラッチは、次回利用時に
        // dirtyReadBuffers / dirtyWriteBuffers による WAR/WAW バリアが自動挿入されるため
        // 即座にプールへ返却し、20 層バッチ実行時のピーク VRAM 膨張を防ぐ。
        if alloc.usage == .storage, !usedByOtherInFlight, tryPoolBufferLocked(alloc) {
          bufferLock.unlock()
          queueLock.unlock()
          return
        }
        bufferLock.unlock()
        // プール上限超過や他スロット飛行中の場合は、フラッシュ完了後に返却・破棄する。
        slotPendingReleases[activeBatchSlot].append(alloc)
        queueLock.unlock()
      } else if slotInFlight[1 - activeBatchSlot] {
        bufferLock.unlock()
        slotPendingReleases[1 - activeBatchSlot].append(alloc)
        queueLock.unlock()
      } else if slotInFlight[activeBatchSlot] {
        bufferLock.unlock()
        slotPendingReleases[activeBatchSlot].append(alloc)
        queueLock.unlock()
      } else {
        let pooled = tryPoolBufferLocked(alloc)
        bufferLock.unlock()
        queueLock.unlock()
        if !pooled {
          vkDestroyBuffer(device, alloc.buffer, nil)
          vkFreeMemory(device, alloc.memory, nil)
        }
      }
    }

    private func ensureUploadStagingLocked(minCapacity: Int) throws {
      let target = max(32 * 1024 * 1024, minCapacity)
      if uploadStagingBuffer != nil && uploadStagingCapacity >= target {
        return
      }
      if batchActive || hasAnyInFlight {
        try flushBatchLocked()
      }
      if let oldMem = uploadStagingMemory, let oldBuf = uploadStagingBuffer {
        vkUnmapMemory(device, oldMem)
        vkDestroyBuffer(device, oldBuf, nil)
        vkFreeMemory(device, oldMem, nil)
        uploadStagingBuffer = nil
        uploadStagingMemory = nil
        uploadStagingPtr = nil
        uploadStagingCapacity = 0
        uploadStagingCursor = 0
      }
      let hostProps =
        UInt32(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT.rawValue)
        | UInt32(VK_MEMORY_PROPERTY_HOST_COHERENT_BIT.rawValue)
      let raw = try createRawBuffer(
        byteCount: target,
        vkUsage: VkBufferUsageFlags(VK_BUFFER_USAGE_TRANSFER_SRC_BIT.rawValue),
        preferredMemoryProps: hostProps,
        fallbackMemoryProps: hostProps
      )
      var mapped: UnsafeMutableRawPointer?
      let mapRes = vkMapMemory(device, raw.memory, 0, VkDeviceSize(target), 0, &mapped)
      guard mapRes == VK_SUCCESS, let ptr = mapped else {
        vkDestroyBuffer(device, raw.buffer, nil)
        vkFreeMemory(device, raw.memory, nil)
        throw VulkanError.vkCallFailed(
          function: "vkMapMemory(uploadStaging)", code: mapRes.rawValue)
      }
      uploadStagingBuffer = raw.buffer
      uploadStagingMemory = raw.memory
      uploadStagingPtr = ptr
      uploadStagingCapacity = target
      uploadStagingCursor = 0
    }

    private func ensureDownloadStagingLocked(minCapacity: Int) throws {
      let target = max(8 * 1024 * 1024, (minCapacity + 4095) & ~4095)
      if downloadStagingBuffer != nil && downloadStagingCapacity >= target {
        return
      }
      if batchActive || hasAnyInFlight {
        try flushBatchLocked()
      }
      if let oldMem = downloadStagingMemory, let oldBuf = downloadStagingBuffer {
        vkUnmapMemory(device, oldMem)
        vkDestroyBuffer(device, oldBuf, nil)
        vkFreeMemory(device, oldMem, nil)
        downloadStagingBuffer = nil
        downloadStagingMemory = nil
        downloadStagingPtr = nil
        downloadStagingCapacity = 0
      }
      let preferredHostProps =
        UInt32(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT.rawValue)
        | UInt32(VK_MEMORY_PROPERTY_HOST_COHERENT_BIT.rawValue)
        | UInt32(VK_MEMORY_PROPERTY_HOST_CACHED_BIT.rawValue)
      let fallbackHostProps =
        UInt32(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT.rawValue)
        | UInt32(VK_MEMORY_PROPERTY_HOST_COHERENT_BIT.rawValue)
      let raw = try createRawBuffer(
        byteCount: target,
        vkUsage: VkBufferUsageFlags(VK_BUFFER_USAGE_TRANSFER_DST_BIT.rawValue),
        preferredMemoryProps: preferredHostProps,
        fallbackMemoryProps: fallbackHostProps
      )
      var mapped: UnsafeMutableRawPointer?
      let mapRes = vkMapMemory(device, raw.memory, 0, VkDeviceSize(target), 0, &mapped)
      guard mapRes == VK_SUCCESS, let ptr = mapped else {
        vkDestroyBuffer(device, raw.buffer, nil)
        vkFreeMemory(device, raw.memory, nil)
        throw VulkanError.vkCallFailed(
          function: "vkMapMemory(downloadStaging)",
          code: mapRes.rawValue
        )
      }
      downloadStagingBuffer = raw.buffer
      downloadStagingMemory = raw.memory
      downloadStagingPtr = ptr
      downloadStagingCapacity = target
    }

    public func upload(
      _ data: UnsafeRawBufferPointer,
      to buffer: DeviceBuffer,
      offset: Int
    ) throws {
      let alloc = try lookupAllocation(for: buffer)
      let (end, overflow) = offset.addingReportingOverflow(data.count)
      guard offset >= 0, !overflow, end <= alloc.logicalByteCount else {
        throw VulkanError.outOfBoundsAccess(
          offset: offset,
          length: data.count,
          capacity: alloc.logicalByteCount
        )
      }
      if data.isEmpty { return }
      let transferStart = profiling ? BackendProfileCounters.seconds : 0
      defer { if profiling { recordTransfer(transferStart, upload: data.count) } }

      if alloc.isHostVisible {
        queueLock.lock()
        defer { queueLock.unlock() }
        if batchActive || hasAnyInFlight {
          try flushBatchLocked()
        }
        try mapAndWrite(memory: alloc.memory, offset: offset, data: data)
      } else {
        queueLock.lock()
        defer { queueLock.unlock() }
        // 大容量テンソル（MoE 170〜370 MiB / lm_head 等）は 64 MiB（2×32 MiB）永続マップ済み
        // ダブルバッファリング・ステージング経由でストリーミング転送し、テンソル毎の
        // vkAllocateMemory と同期待ちによる PCIe バブルを排除する。
        let desiredStagingCapacity =
          data.count > 16 * 1024 * 1024 ? 64 * 1024 * 1024 : 32 * 1024 * 1024
        try ensureUploadStagingLocked(minCapacity: desiredStagingCapacity)
        let slotStagingCapacity = uploadStagingCapacity / 2
        guard let srcBase = data.baseAddress else { return }
        let dstKey = UInt(bitPattern: alloc.buffer)

        var copied = 0
        while copied < data.count {
          let remaining = data.count - copied
          let alignedCursor = (uploadStagingCursor + 15) & ~15
          let spaceInCurrentSlot = slotStagingCapacity - alignedCursor
          let needsSlotSwap =
            spaceInCurrentSlot <= 0
            || (remaining <= slotStagingCapacity && remaining > spaceInCurrentSlot)
            || batchCommandCount >= maxBatchCommands
          if needsSlotSwap {
            if batchActive && pendingPreSubmitHook == nil {
              try submitActiveBatchNonBlockingLocked()
              activeBatchSlot = 1 - activeBatchSlot
              slotEpochs[activeBatchSlot] &+= 1
            } else {
              try flushBatchLocked()
            }
          }
          // 次スロットが飛行中の場合は前段 DMA の完了だけを待ち、直前に投入した反対スロットの
          // PCIe DMA 転送と CPU 側の次チャンク memcpy を並列重複させる。
          try ensureBatchOpenLocked()
          let curAligned = (uploadStagingCursor + 15) & ~15
          let chunkBytes = min(remaining, slotStagingCapacity - curAligned)
          let slotBaseOffset = activeBatchSlot * slotStagingCapacity
          let startOffset = slotBaseOffset + curAligned
          guard let dstPtr = uploadStagingPtr, let stagingBuf = uploadStagingBuffer else {
            throw VulkanError.invalidDispatch(reason: "Upload staging buffer unavailable.")
          }
          UnsafeMutableRawBufferPointer(start: dstPtr.advanced(by: startOffset), count: chunkBytes)
            .copyMemory(
              from: UnsafeRawBufferPointer(start: srcBase.advanced(by: copied), count: chunkBytes)
            )
          // 同一バッチ内で直前バリア以前に Compute が参照・書込した再利用バッファへ
          // Copy Engine（vkCmdCopyBuffer）が先行書込する競合を防ぐため slotTouchedBuffers も確認する。
          if dirtyWriteBuffers.contains(dstKey) || dirtyReadBuffers.contains(dstKey)
            || slotTouchedBuffers[activeBatchSlot].contains(dstKey)
          {
            insertFullPipelineBarrier(cmd: batchCommandBuffer, includeTransfer: true)
            dirtyReadBuffers.removeAll(keepingCapacity: true)
            dirtyWriteBuffers.removeAll(keepingCapacity: true)
            hasPendingTransferWrite = false
          }
          var region = VkBufferCopy(
            srcOffset: VkDeviceSize(startOffset),
            dstOffset: VkDeviceSize(offset + copied),
            size: VkDeviceSize(chunkBytes)
          )
          vkCmdCopyBuffer(batchCommandBuffer, stagingBuf, alloc.buffer, 1, &region)
          if !dirtyWriteBuffers.contains(dstKey) {
            dirtyWriteBuffers.append(dstKey)
          }
          hasPendingTransferWrite = true
          slotTouchedBuffers[activeBatchSlot].insert(dstKey)
          uploadStagingCursor = curAligned + chunkBytes
          batchCommandCount += 1
          copied += chunkBytes
        }
      }
    }

    // 複数の連続セグメント（例: MoE ミニバッチの B 個の gate/up/down スライス）を
    // 永続マップ済みピン留めステージングスロットへ連続パックし、スライス間バリアゼロの
    // 単一 vkCmdCopyBuffer で転送する。
    public func uploadContiguousSegments(
      _ segments: [UnsafeRawBufferPointer],
      to buffer: DeviceBuffer,
      offset: Int
    ) throws {
      var totalBytes = 0
      for seg in segments {
        totalBytes += seg.count
      }
      if totalBytes == 0 { return }

      let alloc = try lookupAllocation(for: buffer)
      let (end, overflow) = offset.addingReportingOverflow(totalBytes)
      guard offset >= 0, !overflow, end <= alloc.logicalByteCount else {
        throw VulkanError.outOfBoundsAccess(
          offset: offset,
          length: totalBytes,
          capacity: alloc.logicalByteCount
        )
      }

      if alloc.isHostVisible {
        var cursor = offset
        for seg in segments where !seg.isEmpty {
          try upload(seg, to: buffer, offset: cursor)
          cursor += seg.count
        }
        return
      }

      let transferStart = profiling ? BackendProfileCounters.seconds : 0
      defer { if profiling { recordTransfer(transferStart, upload: totalBytes) } }

      queueLock.lock()
      defer { queueLock.unlock() }
      let desiredStagingCapacity =
        totalBytes > 16 * 1024 * 1024 ? 64 * 1024 * 1024 : 32 * 1024 * 1024
      try ensureUploadStagingLocked(minCapacity: desiredStagingCapacity)
      let slotStagingCapacity = uploadStagingCapacity / 2
      guard totalBytes <= slotStagingCapacity else {
        // 1 スロット上限（32 MiB）を超える場合は通常の分割アップロードへフォールバックする。
        queueLock.unlock()
        var cursor = offset
        do {
          for seg in segments where !seg.isEmpty {
            try upload(seg, to: buffer, offset: cursor)
            cursor += seg.count
          }
        } catch {
          queueLock.lock()
          throw error
        }
        queueLock.lock()
        return
      }

      let dstKey = UInt(bitPattern: alloc.buffer)
      let alignedCursor = (uploadStagingCursor + 15) & ~15
      let spaceInCurrentSlot = slotStagingCapacity - alignedCursor
      let needsSlotSwap =
        totalBytes > spaceInCurrentSlot || batchCommandCount >= maxBatchCommands
      if needsSlotSwap {
        if batchActive && pendingPreSubmitHook == nil {
          try submitActiveBatchNonBlockingLocked()
          activeBatchSlot = 1 - activeBatchSlot
          slotEpochs[activeBatchSlot] &+= 1
        } else {
          try flushBatchLocked()
        }
      }
      try ensureBatchOpenLocked()
      let curAligned = (uploadStagingCursor + 15) & ~15
      let slotBaseOffset = activeBatchSlot * slotStagingCapacity
      let startOffset = slotBaseOffset + curAligned
      guard let dstPtr = uploadStagingPtr, let stagingBuf = uploadStagingBuffer else {
        throw VulkanError.invalidDispatch(reason: "Upload staging buffer unavailable.")
      }

      var writeCursor = 0
      for seg in segments where !seg.isEmpty {
        guard let srcBase = seg.baseAddress else { continue }
        UnsafeMutableRawBufferPointer(
          start: dstPtr.advanced(by: startOffset + writeCursor), count: seg.count
        )
        .copyMemory(from: UnsafeRawBufferPointer(start: srcBase, count: seg.count))
        writeCursor += seg.count
      }

      if dirtyWriteBuffers.contains(dstKey) || dirtyReadBuffers.contains(dstKey)
        || slotTouchedBuffers[activeBatchSlot].contains(dstKey)
      {
        insertFullPipelineBarrier(cmd: batchCommandBuffer, includeTransfer: true)
        dirtyReadBuffers.removeAll(keepingCapacity: true)
        dirtyWriteBuffers.removeAll(keepingCapacity: true)
        hasPendingTransferWrite = false
      }
      var region = VkBufferCopy(
        srcOffset: VkDeviceSize(startOffset),
        dstOffset: VkDeviceSize(offset),
        size: VkDeviceSize(totalBytes)
      )
      vkCmdCopyBuffer(batchCommandBuffer, stagingBuf, alloc.buffer, 1, &region)
      if !dirtyWriteBuffers.contains(dstKey) {
        dirtyWriteBuffers.append(dstKey)
      }
      hasPendingTransferWrite = true
      slotTouchedBuffers[activeBatchSlot].insert(dstKey)
      uploadStagingCursor = curAligned + totalBytes
      batchCommandCount += 1
    }

    public func download(
      from buffer: DeviceBuffer,
      offset: Int,
      into dest: UnsafeMutableRawBufferPointer
    ) throws {
      let alloc = try lookupAllocation(for: buffer)
      let (end, overflow) = offset.addingReportingOverflow(dest.count)
      guard offset >= 0, !overflow, end <= alloc.logicalByteCount else {
        throw VulkanError.outOfBoundsAccess(
          offset: offset,
          length: dest.count,
          capacity: alloc.logicalByteCount
        )
      }
      if dest.isEmpty { return }
      let transferStart = profiling ? BackendProfileCounters.seconds : 0
      defer { if profiling { recordTransfer(transferStart, download: dest.count) } }

      if alloc.isHostVisible {
        queueLock.lock()
        defer { queueLock.unlock() }
        if batchActive || hasAnyInFlight {
          try flushBatchLocked()
        }
        try mapAndRead(memory: alloc.memory, offset: offset, into: dest)
      } else {
        queueLock.lock()
        defer { queueLock.unlock() }
        try ensureDownloadStagingLocked(minCapacity: dest.count)
        guard let dstBuf = downloadStagingBuffer, let mappedPtr = downloadStagingPtr else {
          throw VulkanError.invalidDispatch(reason: "Download staging buffer unavailable.")
        }
        try ensureBatchOpenLocked()
        // Compute Shader 書き込み後に別 Compute が参照して dirtyWriteBuffers から消えていた場合でも、
        // Copy Engine 転送（vkCmdCopyBuffer）へのメモリ可視性を確実に保証するためバリアを挿入する。
        if batchCommandCount > 0 {
          insertFullPipelineBarrier(cmd: batchCommandBuffer, includeTransfer: true)
          dirtyReadBuffers.removeAll(keepingCapacity: true)
          dirtyWriteBuffers.removeAll(keepingCapacity: true)
          hasPendingTransferWrite = false
        }
        var region = VkBufferCopy(
          srcOffset: VkDeviceSize(offset),
          dstOffset: 0,
          size: VkDeviceSize(dest.count)
        )
        vkCmdCopyBuffer(batchCommandBuffer, alloc.buffer, dstBuf, 1, &region)
        batchCommandCount += 1
        try flushBatchLocked()
        dest.copyMemory(from: UnsafeRawBufferPointer(start: mappedPtr, count: dest.count))
      }
    }

    // 記録済みバッチの末尾へ download コピーを追加して非ブロッキング投入し、
    // 呼び出し側が次段 GPU のコマンド記録を並列実行した後に finishAsyncDownload で完了待ちできるようにする。
    public func beginAsyncDownload(
      from buffer: DeviceBuffer,
      offset: Int,
      byteCount: Int
    ) throws -> AsyncDownloadState? {
      let alloc = try lookupAllocation(for: buffer)
      let (end, overflow) = offset.addingReportingOverflow(byteCount)
      guard offset >= 0, !overflow, end <= alloc.logicalByteCount else {
        throw VulkanError.outOfBoundsAccess(
          offset: offset,
          length: byteCount,
          capacity: alloc.logicalByteCount
        )
      }
      if byteCount == 0 || alloc.isHostVisible { return nil }
      let transferStart = profiling ? BackendProfileCounters.seconds : 0

      queueLock.lock()
      defer { queueLock.unlock() }
      try ensureDownloadStagingLocked(minCapacity: byteCount)
      guard let dstBuf = downloadStagingBuffer else {
        return nil
      }
      try ensureBatchOpenLocked()
      let srcKey = UInt(bitPattern: alloc.buffer)
      // Compute -> Transfer(Copy Engine) 間の可視性を取りこぼさないよう常にバリアを挿入する。
      if batchCommandCount > 0 {
        insertFullPipelineBarrier(cmd: batchCommandBuffer, includeTransfer: true)
        dirtyReadBuffers.removeAll(keepingCapacity: true)
        dirtyWriteBuffers.removeAll(keepingCapacity: true)
        hasPendingTransferWrite = false
      }
      var region = VkBufferCopy(
        srcOffset: VkDeviceSize(offset),
        dstOffset: 0,
        size: VkDeviceSize(byteCount)
      )
      vkCmdCopyBuffer(batchCommandBuffer, alloc.buffer, dstBuf, 1, &region)
      slotTouchedBuffers[activeBatchSlot].insert(srcKey)
      batchCommandCount += 1
      let submittedSlot = activeBatchSlot
      try submitActiveBatchNonBlockingLocked()
      activeBatchSlot = 1 - activeBatchSlot
      slotEpochs[activeBatchSlot] &+= 1
      return AsyncDownloadState(
        submittedSlot: submittedSlot,
        otherSlot: 1 - submittedSlot,
        byteCount: byteCount,
        transferStart: transferStart
      )
    }

    public func finishAsyncDownload(
      _ state: AsyncDownloadState,
      into dest: UnsafeMutableRawBufferPointer
    ) throws {
      queueLock.lock()
      defer { queueLock.unlock() }
      guard !state.completed else { return }
      state.completed = true
      if slotInFlight[state.submittedSlot] {
        try waitSlotLocked(state.submittedSlot)
      }
      if slotInFlight[state.otherSlot] {
        try waitSlotLocked(state.otherSlot)
      }
      guard let mappedPtr = downloadStagingPtr else {
        throw VulkanError.invalidDispatch(reason: "Download staging buffer unavailable.")
      }
      let copyCount = min(state.byteCount, dest.count)
      if copyCount > 0 {
        dest.copyMemory(from: UnsafeRawBufferPointer(start: mappedPtr, count: copyCount))
      }
      if profiling {
        recordTransfer(state.transferStart, download: copyCount)
      }
    }

    public func cancelAsyncDownload(_ state: AsyncDownloadState) {
      queueLock.lock()
      defer { queueLock.unlock() }
      guard !state.completed else { return }
      state.completed = true
      if slotInFlight[state.submittedSlot] {
        try? waitSlotLocked(state.submittedSlot)
      }
      if slotInFlight[state.otherSlot] {
        try? waitSlotLocked(state.otherSlot)
      }
    }

    // ステージング領域を予約して vkCmdCopyBuffer のみをコマンドバッファへ先行記録し、
    // 実際のホスト書込（fill）は vkQueueSubmit 直前まで遅延する。
    // Vulkan 仕様の HOST_COHERENT ドメイン保証により、vkQueueSubmit 前に完了したホスト書込は
    // 提出バッチ内の全コマンドから可視となる。
    public func recordDeferredUpload(
      to buffer: DeviceBuffer,
      offset: Int,
      byteCount: Int,
      fill: @escaping @Sendable (UnsafeMutableRawBufferPointer) throws -> Void
    ) throws -> Bool {
      let alloc = try lookupAllocation(for: buffer)
      let (end, overflow) = offset.addingReportingOverflow(byteCount)
      guard offset >= 0, !overflow, end <= alloc.logicalByteCount else {
        throw VulkanError.outOfBoundsAccess(
          offset: offset,
          length: byteCount,
          capacity: alloc.logicalByteCount
        )
      }
      guard !alloc.isHostVisible, byteCount > 0, byteCount <= 32 * 1024 * 1024 else {
        return false
      }

      queueLock.lock()
      defer { queueLock.unlock() }
      guard pendingPreSubmitHook == nil else { return false }
      // アクティブスロットに未投入コマンドがある場合のみ先にフラッシュし、
      // 反対スロットが飛行中（前チャンク実行中）の場合は完了待ちせず空きスロットへ先行記録して
      // マルチ GPU チャンク間のパイプライン並列重複を維持する。
      if batchActive {
        try flushBatchLocked()
      }
      try ensureUploadStagingLocked(minCapacity: max(32 * 1024 * 1024, byteCount * 2))
      try ensureBatchOpenLocked()
      let slotStagingCapacity = uploadStagingCapacity / 2
      let startOffset = activeBatchSlot * slotStagingCapacity
      guard let dstPtr = uploadStagingPtr, let stagingBuf = uploadStagingBuffer else {
        return false
      }
      let dstKey = UInt(bitPattern: alloc.buffer)
      var region = VkBufferCopy(
        srcOffset: VkDeviceSize(startOffset),
        dstOffset: VkDeviceSize(offset),
        size: VkDeviceSize(byteCount)
      )
      vkCmdCopyBuffer(batchCommandBuffer, stagingBuf, alloc.buffer, 1, &region)
      if !dirtyWriteBuffers.contains(dstKey) {
        dirtyWriteBuffers.append(dstKey)
      }
      hasPendingTransferWrite = true
      slotTouchedBuffers[activeBatchSlot].insert(dstKey)
      uploadStagingCursor = byteCount
      batchCommandCount += 1

      let stagingSlice = UnsafeMutableRawBufferPointer(
        start: dstPtr.advanced(by: startOffset),
        count: byteCount
      )
      let isProfiling = self.profiling
      pendingPreSubmitHook = { [weak self] in
        let start = isProfiling ? BackendProfileCounters.seconds : 0
        try fill(stagingSlice)
        if isProfiling {
          self?.recordTransfer(start, upload: byteCount)
        }
      }
      return true
    }

    public func clearPendingDeferredUpload() {
      queueLock.lock()
      pendingPreSubmitHook = nil
      queueLock.unlock()
    }

    // 2 つの DEVICE_LOCAL バッファを 1 回のコマンドバッチフラッシュ＋フェンス待ちでまとめて取得する。
    // MoE ハイブリッド実行時に Top-K 結果（64 B）と hiddenStates（8 KB）を 1 ラウンドトリップで取得するために使用する。
    public func downloadPair(
      firstBuffer: DeviceBuffer,
      firstOffset: Int,
      firstDest: UnsafeMutableRawBufferPointer,
      secondBuffer: DeviceBuffer,
      secondOffset: Int,
      secondDest: UnsafeMutableRawBufferPointer
    ) throws {
      let alloc1 = try lookupAllocation(for: firstBuffer)
      let alloc2 = try lookupAllocation(for: secondBuffer)
      if alloc1.isHostVisible || alloc2.isHostVisible {
        try download(from: firstBuffer, offset: firstOffset, into: firstDest)
        try download(from: secondBuffer, offset: secondOffset, into: secondDest)
        return
      }
      let alignedFirst = (firstDest.count + 15) & ~15
      let totalNeeded = alignedFirst + secondDest.count
      if totalNeeded == 0 { return }
      let transferStart = profiling ? BackendProfileCounters.seconds : 0
      defer {
        if profiling { recordTransfer(transferStart, download: firstDest.count + secondDest.count) }
      }

      queueLock.lock()
      defer { queueLock.unlock() }
      try ensureDownloadStagingLocked(minCapacity: totalNeeded)
      guard let dstBuf = downloadStagingBuffer, let mappedPtr = downloadStagingPtr else {
        throw VulkanError.invalidDispatch(reason: "Download staging buffer unavailable.")
      }
      try ensureBatchOpenLocked()
      if batchCommandCount > 0 {
        insertFullPipelineBarrier(cmd: batchCommandBuffer, includeTransfer: true)
        dirtyReadBuffers.removeAll(keepingCapacity: true)
        dirtyWriteBuffers.removeAll(keepingCapacity: true)
        hasPendingTransferWrite = false
      }
      if firstDest.count > 0 {
        var r1 = VkBufferCopy(
          srcOffset: VkDeviceSize(firstOffset),
          dstOffset: 0,
          size: VkDeviceSize(firstDest.count)
        )
        vkCmdCopyBuffer(batchCommandBuffer, alloc1.buffer, dstBuf, 1, &r1)
        batchCommandCount += 1
      }
      if secondDest.count > 0 {
        var r2 = VkBufferCopy(
          srcOffset: VkDeviceSize(secondOffset),
          dstOffset: VkDeviceSize(alignedFirst),
          size: VkDeviceSize(secondDest.count)
        )
        vkCmdCopyBuffer(batchCommandBuffer, alloc2.buffer, dstBuf, 1, &r2)
        batchCommandCount += 1
      }
      try flushBatchLocked()
      if firstDest.count > 0 {
        firstDest.copyMemory(from: UnsafeRawBufferPointer(start: mappedPtr, count: firstDest.count))
      }
      if secondDest.count > 0 {
        secondDest.copyMemory(
          from: UnsafeRawBufferPointer(
            start: mappedPtr.advanced(by: alignedFirst),
            count: secondDest.count
          )
        )
      }
    }

    // MARK: - 内部ヘルパ（PR #16 以降の Compute パイプラインでも共有）

    internal func lookupAllocation(for buffer: DeviceBuffer) throws -> BufferAllocation {
      guard buffer.backendTag == Self.backendTag else {
        throw VulkanError.invalidBufferHandle(id: buffer.id)
      }
      bufferLock.lock()
      let alloc = allocations[buffer.id]
      bufferLock.unlock()
      guard let alloc else {
        throw VulkanError.invalidBufferHandle(id: buffer.id)
      }
      return alloc
    }

    internal func lookupBuffers(
      _ b0: DeviceBuffer,
      _ b1: DeviceBuffer
    ) throws -> (VkBuffer, VkBuffer) {
      guard b0.backendTag == Self.backendTag else {
        throw VulkanError.invalidBufferHandle(id: b0.id)
      }
      guard b1.backendTag == Self.backendTag else {
        throw VulkanError.invalidBufferHandle(id: b1.id)
      }
      bufferLock.lock()
      let a0 = allocations[b0.id]
      let a1 = allocations[b1.id]
      bufferLock.unlock()
      guard let a0 else { throw VulkanError.invalidBufferHandle(id: b0.id) }
      guard let a1 else { throw VulkanError.invalidBufferHandle(id: b1.id) }
      return (a0.buffer, a1.buffer)
    }

    internal func lookupBuffers(
      _ b0: DeviceBuffer,
      _ b1: DeviceBuffer,
      _ b2: DeviceBuffer
    ) throws -> (VkBuffer, VkBuffer, VkBuffer) {
      guard b0.backendTag == Self.backendTag else {
        throw VulkanError.invalidBufferHandle(id: b0.id)
      }
      guard b1.backendTag == Self.backendTag else {
        throw VulkanError.invalidBufferHandle(id: b1.id)
      }
      guard b2.backendTag == Self.backendTag else {
        throw VulkanError.invalidBufferHandle(id: b2.id)
      }
      bufferLock.lock()
      let a0 = allocations[b0.id]
      let a1 = allocations[b1.id]
      let a2 = allocations[b2.id]
      bufferLock.unlock()
      guard let a0 else { throw VulkanError.invalidBufferHandle(id: b0.id) }
      guard let a1 else { throw VulkanError.invalidBufferHandle(id: b1.id) }
      guard let a2 else { throw VulkanError.invalidBufferHandle(id: b2.id) }
      return (a0.buffer, a1.buffer, a2.buffer)
    }

    internal func lookupBuffers(
      _ b0: DeviceBuffer,
      _ b1: DeviceBuffer,
      _ b2: DeviceBuffer,
      _ b3: DeviceBuffer
    ) throws -> (VkBuffer, VkBuffer, VkBuffer, VkBuffer) {
      guard b0.backendTag == Self.backendTag else {
        throw VulkanError.invalidBufferHandle(id: b0.id)
      }
      guard b1.backendTag == Self.backendTag else {
        throw VulkanError.invalidBufferHandle(id: b1.id)
      }
      guard b2.backendTag == Self.backendTag else {
        throw VulkanError.invalidBufferHandle(id: b2.id)
      }
      guard b3.backendTag == Self.backendTag else {
        throw VulkanError.invalidBufferHandle(id: b3.id)
      }
      bufferLock.lock()
      let a0 = allocations[b0.id]
      let a1 = allocations[b1.id]
      let a2 = allocations[b2.id]
      let a3 = allocations[b3.id]
      bufferLock.unlock()
      guard let a0 else { throw VulkanError.invalidBufferHandle(id: b0.id) }
      guard let a1 else { throw VulkanError.invalidBufferHandle(id: b1.id) }
      guard let a2 else { throw VulkanError.invalidBufferHandle(id: b2.id) }
      guard let a3 else { throw VulkanError.invalidBufferHandle(id: b3.id) }
      return (a0.buffer, a1.buffer, a2.buffer, a3.buffer)
    }

    internal func lookupBuffers(
      _ b0: DeviceBuffer,
      _ b1: DeviceBuffer,
      _ b2: DeviceBuffer,
      _ b3: DeviceBuffer,
      _ b4: DeviceBuffer
    ) throws -> (VkBuffer, VkBuffer, VkBuffer, VkBuffer, VkBuffer) {
      guard b0.backendTag == Self.backendTag else {
        throw VulkanError.invalidBufferHandle(id: b0.id)
      }
      guard b1.backendTag == Self.backendTag else {
        throw VulkanError.invalidBufferHandle(id: b1.id)
      }
      guard b2.backendTag == Self.backendTag else {
        throw VulkanError.invalidBufferHandle(id: b2.id)
      }
      guard b3.backendTag == Self.backendTag else {
        throw VulkanError.invalidBufferHandle(id: b3.id)
      }
      guard b4.backendTag == Self.backendTag else {
        throw VulkanError.invalidBufferHandle(id: b4.id)
      }
      bufferLock.lock()
      let a0 = allocations[b0.id]
      let a1 = allocations[b1.id]
      let a2 = allocations[b2.id]
      let a3 = allocations[b3.id]
      let a4 = allocations[b4.id]
      bufferLock.unlock()
      guard let a0 else { throw VulkanError.invalidBufferHandle(id: b0.id) }
      guard let a1 else { throw VulkanError.invalidBufferHandle(id: b1.id) }
      guard let a2 else { throw VulkanError.invalidBufferHandle(id: b2.id) }
      guard let a3 else { throw VulkanError.invalidBufferHandle(id: b3.id) }
      guard let a4 else { throw VulkanError.invalidBufferHandle(id: b4.id) }
      return (a0.buffer, a1.buffer, a2.buffer, a3.buffer, a4.buffer)
    }

    internal func lookupBuffers(
      _ b0: DeviceBuffer,
      _ b1: DeviceBuffer,
      _ b2: DeviceBuffer,
      _ b3: DeviceBuffer,
      _ b4: DeviceBuffer,
      _ b5: DeviceBuffer
    ) throws -> (VkBuffer, VkBuffer, VkBuffer, VkBuffer, VkBuffer, VkBuffer) {
      guard b0.backendTag == Self.backendTag else {
        throw VulkanError.invalidBufferHandle(id: b0.id)
      }
      guard b1.backendTag == Self.backendTag else {
        throw VulkanError.invalidBufferHandle(id: b1.id)
      }
      guard b2.backendTag == Self.backendTag else {
        throw VulkanError.invalidBufferHandle(id: b2.id)
      }
      guard b3.backendTag == Self.backendTag else {
        throw VulkanError.invalidBufferHandle(id: b3.id)
      }
      guard b4.backendTag == Self.backendTag else {
        throw VulkanError.invalidBufferHandle(id: b4.id)
      }
      guard b5.backendTag == Self.backendTag else {
        throw VulkanError.invalidBufferHandle(id: b5.id)
      }
      bufferLock.lock()
      let a0 = allocations[b0.id]
      let a1 = allocations[b1.id]
      let a2 = allocations[b2.id]
      let a3 = allocations[b3.id]
      let a4 = allocations[b4.id]
      let a5 = allocations[b5.id]
      bufferLock.unlock()
      guard let a0 else { throw VulkanError.invalidBufferHandle(id: b0.id) }
      guard let a1 else { throw VulkanError.invalidBufferHandle(id: b1.id) }
      guard let a2 else { throw VulkanError.invalidBufferHandle(id: b2.id) }
      guard let a3 else { throw VulkanError.invalidBufferHandle(id: b3.id) }
      guard let a4 else { throw VulkanError.invalidBufferHandle(id: b4.id) }
      guard let a5 else { throw VulkanError.invalidBufferHandle(id: b5.id) }
      return (a0.buffer, a1.buffer, a2.buffer, a3.buffer, a4.buffer, a5.buffer)
    }

    // MARK: - バッチコマンド記録・フラッシュ（queueLock 保護）

    private func insertFullPipelineBarrier(cmd: VkCommandBuffer, includeTransfer: Bool = false) {
      var barrier = VkMemoryBarrier()
      barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER
      let srcStage: VkPipelineStageFlags
      let dstStage: VkPipelineStageFlags
      if includeTransfer {
        // vkCmdCopyBuffer（Transfer/Copy Engine）と Compute Shader 間のメモリ可視性を
        // Blackwell 等の実機ドライバでも取りこぼさないよう ALL_COMMANDS + MEMORY バリアで確実に同期する。
        barrier.srcAccessMask = VkAccessFlags(VK_ACCESS_MEMORY_WRITE_BIT.rawValue)
        barrier.dstAccessMask = VkAccessFlags(
          VK_ACCESS_MEMORY_READ_BIT.rawValue | VK_ACCESS_MEMORY_WRITE_BIT.rawValue
        )
        srcStage = VkPipelineStageFlags(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT.rawValue)
        dstStage = VkPipelineStageFlags(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT.rawValue)
      } else {
        barrier.srcAccessMask = VkAccessFlags(VK_ACCESS_SHADER_WRITE_BIT.rawValue)
        barrier.dstAccessMask = VkAccessFlags(
          VK_ACCESS_SHADER_READ_BIT.rawValue | VK_ACCESS_SHADER_WRITE_BIT.rawValue
        )
        srcStage = VkPipelineStageFlags(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT.rawValue)
        dstStage = VkPipelineStageFlags(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT.rawValue)
      }
      vkCmdPipelineBarrier(
        cmd,
        srcStage,
        dstStage,
        0,
        1,
        &barrier,
        0,
        nil,
        0,
        nil
      )
    }

    private func waitSlotLocked(_ slot: Int) throws {
      guard slotInFlight[slot] else { return }
      var fenceOpt: VkFence? = submitFences[slot]
      let waitStart = profiling ? BackendProfileCounters.seconds : 0
      let waitRes = vkWaitForFences(device, 1, &fenceOpt, VkBool32(VK_TRUE), UInt64.max)
      if profiling {
        let elapsed = (BackendProfileCounters.seconds - waitStart) * 1000
        profileLock.withLock {
          counters.fenceWaits += 1
          counters.fenceWaitMs += elapsed
        }
      }
      slotInFlight[slot] = false
      if let qp = timestampQueryPool, !slotTimingEntries[slot].isEmpty, waitRes == VK_SUCCESS {
        let entries = slotTimingEntries[slot]
        slotTimingEntries[slot].removeAll(keepingCapacity: true)
        let firstQ = UInt32(slot * Self.queriesPerSlot)
        let queryCount = UInt32(entries.count * 2)
        var results = [UInt64](repeating: 0, count: Int(queryCount))
        let qRes = results.withUnsafeMutableBytes { raw in
          vkGetQueryPoolResults(
            device, qp, firstQ, queryCount, raw.count, raw.baseAddress,
            VkDeviceSize(MemoryLayout<UInt64>.stride),
            VkQueryResultFlags(VK_QUERY_RESULT_64_BIT.rawValue | VK_QUERY_RESULT_WAIT_BIT.rawValue)
          )
        }
        if qRes == VK_SUCCESS {
          let nsToMs = timestampPeriodNs * 1e-6
          profileLock.withLock {
            for (idx, entry) in entries.enumerated() {
              let t0 = results[idx * 2]
              let t1 = results[idx * 2 + 1]
              let ms = t1 >= t0 ? Double(t1 - t0) * nsToMs : 0
              let prev = gpuTimingTotals[entry.name] ?? (0, 0)
              gpuTimingTotals[entry.name] = (prev.calls + 1, prev.ms + ms)
            }
          }
        }
      }
      let toRelease = slotPendingReleases[slot]
      slotPendingReleases[slot].removeAll(keepingCapacity: true)
      slotTouchedBuffers[slot].removeAll(keepingCapacity: true)
      for alloc in toRelease {
        recycleOrDestroyAllocation(alloc)
      }
      guard waitRes == VK_SUCCESS else {
        throw VulkanError.vkCallFailed(function: "vkWaitForFences", code: waitRes.rawValue)
      }
    }

    private func ensureBatchOpenLocked() throws {
      if batchActive { return }
      if slotInFlight[activeBatchSlot] {
        try waitSlotLocked(activeBatchSlot)
      }
      let cmd = batchCommandBuffer
      let resetRes = vkResetCommandBuffer(cmd, 0)
      guard resetRes == VK_SUCCESS else {
        throw VulkanError.vkCallFailed(function: "vkResetCommandBuffer", code: resetRes.rawValue)
      }
      var beginInfo = VkCommandBufferBeginInfo()
      beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO
      beginInfo.flags = VkCommandBufferUsageFlags(
        VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT.rawValue
      )
      let beginRes = vkBeginCommandBuffer(cmd, &beginInfo)
      guard beginRes == VK_SUCCESS else {
        throw VulkanError.vkCallFailed(function: "vkBeginCommandBuffer", code: beginRes.rawValue)
      }
      batchActive = true
      batchCommandCount = 0
      uploadStagingCursor = 0
      dirtyReadBuffers.removeAll(keepingCapacity: true)
      dirtyWriteBuffers.removeAll(keepingCapacity: true)
      hasPendingTransferWrite = false
      if let qp = timestampQueryPool {
        slotTimingEntries[activeBatchSlot].removeAll(keepingCapacity: true)
        vkCmdResetQueryPool(
          cmd, qp, UInt32(activeBatchSlot * Self.queriesPerSlot), UInt32(Self.queriesPerSlot))
      }
      // 前スロットが GPU で飛行中の場合、先頭にバリアを置いてサブミッション間 RAW/WAW 整合性を保証する。
      if slotInFlight[1 - activeBatchSlot] {
        insertFullPipelineBarrier(cmd: cmd, includeTransfer: true)
      }
    }

    private func submitActiveBatchNonBlockingLocked() throws {
      guard batchActive else { return }
      let slot = activeBatchSlot
      let cmd = batchCommandBuffers[slot]
      let endRes = vkEndCommandBuffer(cmd)
      batchActive = false
      batchCommandCount = 0
      uploadStagingCursor = 0
      dirtyReadBuffers.removeAll(keepingCapacity: true)
      dirtyWriteBuffers.removeAll(keepingCapacity: true)
      hasPendingTransferWrite = false
      guard endRes == VK_SUCCESS else {
        pendingPreSubmitHook = nil
        throw VulkanError.vkCallFailed(function: "vkEndCommandBuffer", code: endRes.rawValue)
      }

      // 遅延ステージングアップロードが設定されている場合、vkQueueSubmit 直前で前段 GPU 完了待ちと
      // HOST_COHERENT ステージング書込を完結させる。
      if let hook = pendingPreSubmitHook {
        pendingPreSubmitHook = nil
        try hook()
      }

      var fenceOpt: VkFence? = submitFences[slot]
      let resetRes = vkResetFences(device, 1, &fenceOpt)
      guard resetRes == VK_SUCCESS else {
        throw VulkanError.vkCallFailed(function: "vkResetFences", code: resetRes.rawValue)
      }

      var cmdOpt: VkCommandBuffer? = cmd
      let submitRes: VkResult = withUnsafePointer(to: &cmdOpt) { cmdPtr in
        var submitInfo = VkSubmitInfo()
        submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO
        submitInfo.commandBufferCount = 1
        submitInfo.pCommandBuffers = cmdPtr
        return vkQueueSubmit(computeQueue, 1, &submitInfo, submitFences[slot])
      }
      if profiling && submitRes == VK_SUCCESS {
        profileLock.withLock { counters.queueSubmits += 1 }
      }
      guard submitRes == VK_SUCCESS else {
        throw VulkanError.vkCallFailed(function: "vkQueueSubmit", code: submitRes.rawValue)
      }
      slotInFlight[slot] = true
    }

    // 記録済み GPU バッチをフェンス待ちせず即座に投入し、次スロットへ切り替える（CPU 並列処理との重複実行用）。
    public func kickPendingWork() throws {
      queueLock.lock()
      defer { queueLock.unlock() }
      // 遅延ステージングアップロード待ちのバッチは全コマンドを 1 バッチへまとめて記録し、
      // 最終フラッシュ直前に前段 GPU から受け取って 1 回の vkQueueSubmit で即投入する。
      guard batchActive, pendingPreSubmitHook == nil else { return }
      try submitActiveBatchNonBlockingLocked()
      activeBatchSlot = 1 - activeBatchSlot
      slotEpochs[activeBatchSlot] &+= 1
    }

    // 遅延ステージングアップロード付きバッチを、前段 GPU からのコピーを完了させた直後に
    // 非ブロッキング投入して次スロットへ切り替える（マルチ GPU チャンク Prefill 並列重複用）。
    public func submitDeferredBatchNonBlocking() throws {
      queueLock.lock()
      defer { queueLock.unlock() }
      guard batchActive else { return }
      try submitActiveBatchNonBlockingLocked()
      activeBatchSlot = 1 - activeBatchSlot
      slotEpochs[activeBatchSlot] &+= 1
    }

    internal func flushBatchLocked() throws {
      let submittedSlot = activeBatchSlot
      if batchActive {
        try submitActiveBatchNonBlockingLocked()
      }
      let otherSlot = 1 - submittedSlot
      if slotInFlight[submittedSlot] {
        try waitSlotLocked(submittedSlot)
      }
      if slotInFlight[otherSlot] {
        try waitSlotLocked(otherSlot)
      }
      slotEpochs[activeBatchSlot] &+= 1
    }

    public func flushPendingCommands() throws {
      queueLock.lock()
      defer { queueLock.unlock() }
      try flushBatchLocked()
    }

    // VK_KHR_push_descriptor 利用時のゼロヒープ確保バッチディスパッチ高速経路。
    // [VkBuffer] 配列やクロージャのヒープ確保を完全に排除し、毎トークン約 800 回の CPU 記録時間を短縮する。
    internal func recordBatchedPushDispatch(
      label: String,
      pipeline: VkPipeline,
      pipelineLayout: VkPipelineLayout,
      buffers: UnsafeBufferPointer<VkBuffer>,
      writeMask: UInt32,
      pushConstants: UnsafeRawPointer?,
      pushConstantSize: Int,
      groupCountX: UInt32,
      groupCountY: UInt32,
      groupCountZ: UInt32
    ) throws {
      guard let pushDescFn = cmdPushDescriptorSetKHR else {
        throw VulkanError.invalidDispatch(reason: "VK_KHR_push_descriptor is unavailable.")
      }
      queueLock.lock()
      defer { queueLock.unlock() }

      if batchCommandCount >= maxBatchCommands {
        try flushBatchLocked()
      }
      try ensureBatchOpenLocked()

      let count = buffers.count
      var needsBarrier = false
      if !dirtyWriteBuffers.isEmpty || !dirtyReadBuffers.isEmpty {
        for idx in 0..<count {
          let key = UInt(bitPattern: buffers[idx])
          let isWrite = (writeMask & (1 << UInt32(idx))) != 0
          if isWrite {
            if dirtyWriteBuffers.contains(key) || dirtyReadBuffers.contains(key) {
              needsBarrier = true
              break
            }
          } else {
            if dirtyWriteBuffers.contains(key) {
              needsBarrier = true
              break
            }
          }
        }
      }
      if needsBarrier {
        insertFullPipelineBarrier(
          cmd: batchCommandBuffer, includeTransfer: hasPendingTransferWrite)
        dirtyReadBuffers.removeAll(keepingCapacity: true)
        dirtyWriteBuffers.removeAll(keepingCapacity: true)
        hasPendingTransferWrite = false
      }

      let cmd = batchCommandBuffer
      var timingQueryEnd: UInt32? = nil
      if let qp = timestampQueryPool, !label.isEmpty,
        slotTimingEntries[activeBatchSlot].count * 2 + 2 <= Self.queriesPerSlot
      {
        insertFullPipelineBarrier(cmd: cmd)
        let qStart = UInt32(
          activeBatchSlot * Self.queriesPerSlot + slotTimingEntries[activeBatchSlot].count * 2)
        let qEnd = qStart + 1
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, qStart)
        slotTimingEntries[activeBatchSlot].append((label, qStart, qEnd))
        timingQueryEnd = qEnd
      }

      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline)
      withUnsafeTemporaryAllocation(of: VkDescriptorBufferInfo.self, capacity: count) { infoBuf in
        withUnsafeTemporaryAllocation(of: VkWriteDescriptorSet.self, capacity: count) { writeBuf in
          for idx in 0..<count {
            infoBuf[idx] = VkDescriptorBufferInfo(
              buffer: buffers[idx],
              offset: 0,
              range: UInt64.max
            )
            var w = VkWriteDescriptorSet()
            w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET
            w.dstBinding = UInt32(idx)
            w.descriptorCount = 1
            w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
            w.pBufferInfo = UnsafePointer(infoBuf.baseAddress!.advanced(by: idx))
            writeBuf[idx] = w
          }
          pushDescFn(
            cmd,
            VK_PIPELINE_BIND_POINT_COMPUTE,
            pipelineLayout,
            0,
            UInt32(count),
            writeBuf.baseAddress
          )
        }
      }
      if pushConstantSize > 0, let pcPtr = pushConstants {
        vkCmdPushConstants(
          cmd,
          pipelineLayout,
          VkShaderStageFlags(VK_SHADER_STAGE_COMPUTE_BIT.rawValue),
          0,
          UInt32(pushConstantSize),
          pcPtr
        )
      }
      vkCmdDispatch(cmd, groupCountX, groupCountY, groupCountZ)

      if let qp = timestampQueryPool, let qEnd = timingQueryEnd {
        insertFullPipelineBarrier(cmd: cmd)
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, qEnd)
      }

      for idx in 0..<count {
        let key = UInt(bitPattern: buffers[idx])
        slotTouchedBuffers[activeBatchSlot].insert(key)
        let isWrite = (writeMask & (1 << UInt32(idx))) != 0
        if isWrite {
          if !dirtyWriteBuffers.contains(key) { dirtyWriteBuffers.append(key) }
        } else {
          if !dirtyReadBuffers.contains(key) { dirtyReadBuffers.append(key) }
        }
      }
      batchCommandCount += 1
    }

    // パイプラインのディスクリプタリングとコマンド記録を単一の queueLock 下で原子的かつバッチ実行する。
    internal func recordBatchedCompute(
      label: String = "",
      buffers: [VkBuffer],
      writeMask: UInt32,
      _ record: (VkCommandBuffer, Int, UInt64, () throws -> (Int, UInt64)) throws -> Void
    ) throws {
      queueLock.lock()
      defer { queueLock.unlock() }

      if batchCommandCount >= maxBatchCommands {
        try flushBatchLocked()
      }
      let flushCallback: () throws -> (Int, UInt64) = {
        try self.flushBatchLocked()
        try self.ensureBatchOpenLocked()
        return (self.activeBatchSlot, self.slotEpochs[self.activeBatchSlot])
      }
      try ensureBatchOpenLocked()

      var needsBarrier = false
      if !dirtyWriteBuffers.isEmpty || !dirtyReadBuffers.isEmpty {
        for (idx, buf) in buffers.enumerated() {
          let key = UInt(bitPattern: buf)
          let isWrite = (writeMask & (1 << UInt32(idx))) != 0
          if isWrite {
            if dirtyWriteBuffers.contains(key) || dirtyReadBuffers.contains(key) {
              needsBarrier = true
              break
            }
          } else {
            if dirtyWriteBuffers.contains(key) {
              needsBarrier = true
              break
            }
          }
        }
      }
      if needsBarrier {
        insertFullPipelineBarrier(
          cmd: batchCommandBuffer, includeTransfer: hasPendingTransferWrite)
        dirtyReadBuffers.removeAll(keepingCapacity: true)
        dirtyWriteBuffers.removeAll(keepingCapacity: true)
        hasPendingTransferWrite = false
      }

      var timingQueryEnd: UInt32? = nil
      if let qp = timestampQueryPool, !label.isEmpty,
        slotTimingEntries[activeBatchSlot].count * 2 + 2 <= Self.queriesPerSlot
      {
        insertFullPipelineBarrier(cmd: batchCommandBuffer)
        let qStart = UInt32(
          activeBatchSlot * Self.queriesPerSlot + slotTimingEntries[activeBatchSlot].count * 2)
        let qEnd = qStart + 1
        vkCmdWriteTimestamp(batchCommandBuffer, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, qStart)
        slotTimingEntries[activeBatchSlot].append((label, qStart, qEnd))
        timingQueryEnd = qEnd
      }

      try record(batchCommandBuffer, activeBatchSlot, slotEpochs[activeBatchSlot], flushCallback)

      if let qp = timestampQueryPool, let qEnd = timingQueryEnd {
        insertFullPipelineBarrier(cmd: batchCommandBuffer)
        vkCmdWriteTimestamp(batchCommandBuffer, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, qEnd)
      }

      for (idx, buf) in buffers.enumerated() {
        let key = UInt(bitPattern: buf)
        slotTouchedBuffers[activeBatchSlot].insert(key)
        let isWrite = (writeMask & (1 << UInt32(idx))) != 0
        if isWrite {
          if !dirtyWriteBuffers.contains(key) { dirtyWriteBuffers.append(key) }
        } else {
          if !dirtyReadBuffers.contains(key) { dirtyReadBuffers.append(key) }
        }
      }
      batchCommandCount += 1
    }

    internal func submitSingleTimeCommands(
      _ record: (VkCommandBuffer) throws -> Void
    ) throws {
      queueLock.lock()
      defer { queueLock.unlock() }
      if batchActive || hasAnyInFlight {
        try flushBatchLocked()
      }

      var allocInfo = VkCommandBufferAllocateInfo()
      allocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO
      allocInfo.commandPool = commandPool
      allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY
      allocInfo.commandBufferCount = 1

      var rawCmd: VkCommandBuffer?
      let allocRes = vkAllocateCommandBuffers(device, &allocInfo, &rawCmd)
      guard allocRes == VK_SUCCESS, let cmd = rawCmd else {
        throw VulkanError.vkCallFailed(
          function: "vkAllocateCommandBuffers",
          code: allocRes.rawValue
        )
      }
      defer {
        var mutableCmd: VkCommandBuffer? = cmd
        vkFreeCommandBuffers(device, commandPool, 1, &mutableCmd)
      }

      var beginInfo = VkCommandBufferBeginInfo()
      beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO
      beginInfo.flags = VkCommandBufferUsageFlags(
        VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT.rawValue
      )
      let beginRes = vkBeginCommandBuffer(cmd, &beginInfo)
      guard beginRes == VK_SUCCESS else {
        throw VulkanError.vkCallFailed(function: "vkBeginCommandBuffer", code: beginRes.rawValue)
      }

      try record(cmd)

      let endRes = vkEndCommandBuffer(cmd)
      guard endRes == VK_SUCCESS else {
        throw VulkanError.vkCallFailed(function: "vkEndCommandBuffer", code: endRes.rawValue)
      }

      var fenceOpt: VkFence? = submitFences[0]
      let resetRes = vkResetFences(device, 1, &fenceOpt)
      guard resetRes == VK_SUCCESS else {
        throw VulkanError.vkCallFailed(function: "vkResetFences", code: resetRes.rawValue)
      }

      var cmdOpt: VkCommandBuffer? = cmd
      let submitRes: VkResult = withUnsafePointer(to: &cmdOpt) { cmdPtr in
        var submitInfo = VkSubmitInfo()
        submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO
        submitInfo.commandBufferCount = 1
        submitInfo.pCommandBuffers = cmdPtr
        return vkQueueSubmit(computeQueue, 1, &submitInfo, submitFences[0])
      }
      if profiling && submitRes == VK_SUCCESS {
        profileLock.withLock { counters.queueSubmits += 1 }
      }
      guard submitRes == VK_SUCCESS else {
        throw VulkanError.vkCallFailed(function: "vkQueueSubmit", code: submitRes.rawValue)
      }

      let waitStart = profiling ? BackendProfileCounters.seconds : 0
      let waitRes = vkWaitForFences(device, 1, &fenceOpt, VkBool32(VK_TRUE), UInt64.max)
      if profiling {
        let elapsed = (BackendProfileCounters.seconds - waitStart) * 1000
        profileLock.withLock {
          counters.fenceWaits += 1
          counters.fenceWaitMs += elapsed
        }
      }
      guard waitRes == VK_SUCCESS else {
        throw VulkanError.vkCallFailed(function: "vkWaitForFences", code: waitRes.rawValue)
      }
    }

    // MARK: - プライベート低レベル操作

    internal func createRawBuffer(
      byteCount: Int,
      vkUsage: VkBufferUsageFlags,
      preferredMemoryProps: UInt32,
      fallbackMemoryProps: UInt32
    ) throws -> (buffer: VkBuffer, memory: VkDeviceMemory, isHostVisible: Bool) {
      let familyIndices: [UInt32] =
        hasDedicatedTransferQueue ? [computeQueueFamilyIndex, transferQueueFamilyIndex] : []

      var rawBuffer: VkBuffer?
      let bufRes: VkResult = familyIndices.withUnsafeBufferPointer { idxBuf in
        var bufferInfo = VkBufferCreateInfo()
        bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO
        bufferInfo.size = VkDeviceSize(byteCount)
        bufferInfo.usage = vkUsage
        if hasDedicatedTransferQueue {
          // Compute キューと専用 Transfer キューの両方から所有権移行バリアなしで
          // 安全に DMA コピーできるよう CONCURRENT 共有モードで作成する。
          bufferInfo.sharingMode = VK_SHARING_MODE_CONCURRENT
          bufferInfo.queueFamilyIndexCount = UInt32(idxBuf.count)
          bufferInfo.pQueueFamilyIndices = idxBuf.baseAddress
        } else {
          bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE
        }
        return vkCreateBuffer(device, &bufferInfo, nil, &rawBuffer)
      }
      guard bufRes == VK_SUCCESS, let vkBuffer = rawBuffer else {
        throw VulkanError.vkCallFailed(function: "vkCreateBuffer", code: bufRes.rawValue)
      }

      var memReqs = VkMemoryRequirements()
      vkGetBufferMemoryRequirements(device, vkBuffer, &memReqs)

      let selectedMem: (index: UInt32, flags: UInt32)
      do {
        if let preferred = findMemoryType(
          typeFilter: memReqs.memoryTypeBits,
          requiredProperties: preferredMemoryProps
        ) {
          selectedMem = preferred
        } else if let fallback = findMemoryType(
          typeFilter: memReqs.memoryTypeBits,
          requiredProperties: fallbackMemoryProps
        ) {
          selectedMem = fallback
        } else {
          throw VulkanError.memoryTypeNotFound(requiredProperties: preferredMemoryProps)
        }
      } catch {
        vkDestroyBuffer(device, vkBuffer, nil)
        throw error
      }

      var allocInfo = VkMemoryAllocateInfo()
      allocInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO
      allocInfo.allocationSize = memReqs.size
      allocInfo.memoryTypeIndex = selectedMem.index

      var rawMem: VkDeviceMemory?
      let memRes = vkAllocateMemory(device, &allocInfo, nil, &rawMem)
      guard memRes == VK_SUCCESS, let vkMemory = rawMem else {
        vkDestroyBuffer(device, vkBuffer, nil)
        throw VulkanError.vkCallFailed(function: "vkAllocateMemory", code: memRes.rawValue)
      }

      let bindRes = vkBindBufferMemory(device, vkBuffer, vkMemory, 0)
      guard bindRes == VK_SUCCESS else {
        vkFreeMemory(device, vkMemory, nil)
        vkDestroyBuffer(device, vkBuffer, nil)
        throw VulkanError.vkCallFailed(function: "vkBindBufferMemory", code: bindRes.rawValue)
      }

      let hostVisibleMask =
        UInt32(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT.rawValue)
        | UInt32(VK_MEMORY_PROPERTY_HOST_COHERENT_BIT.rawValue)
      let isHostVisible = (selectedMem.flags & hostVisibleMask) == hostVisibleMask
      return (vkBuffer, vkMemory, isHostVisible)
    }

    private func findMemoryType(
      typeFilter: UInt32,
      requiredProperties: UInt32
    ) -> (index: UInt32, flags: UInt32)? {
      var memProps = VkPhysicalDeviceMemoryProperties()
      vkGetPhysicalDeviceMemoryProperties(physicalDevice, &memProps)

      return withUnsafeBytes(of: memProps.memoryTypes) { raw in
        let types = raw.bindMemory(to: VkMemoryType.self)
        for i in 0..<Int(memProps.memoryTypeCount) {
          let bitSupported = (typeFilter & (1 << UInt32(i))) != 0
          let flags = types[i].propertyFlags
          if bitSupported && (flags & requiredProperties) == requiredProperties {
            return (UInt32(i), flags)
          }
        }
        return nil
      }
    }

    private func mapAndWrite(
      memory: VkDeviceMemory,
      offset: Int,
      data: UnsafeRawBufferPointer
    ) throws {
      var mapped: UnsafeMutableRawPointer?
      let mapRes = vkMapMemory(
        device,
        memory,
        VkDeviceSize(offset),
        VkDeviceSize(data.count),
        0,
        &mapped
      )
      guard mapRes == VK_SUCCESS, let ptr = mapped else {
        throw VulkanError.vkCallFailed(function: "vkMapMemory", code: mapRes.rawValue)
      }
      if let srcBase = data.baseAddress {
        UnsafeMutableRawBufferPointer(start: ptr, count: data.count)
          .copyMemory(from: UnsafeRawBufferPointer(start: srcBase, count: data.count))
      }
      vkUnmapMemory(device, memory)
    }

    private func mapAndRead(
      memory: VkDeviceMemory,
      offset: Int,
      into dest: UnsafeMutableRawBufferPointer
    ) throws {
      var mapped: UnsafeMutableRawPointer?
      let mapRes = vkMapMemory(
        device,
        memory,
        VkDeviceSize(offset),
        VkDeviceSize(dest.count),
        0,
        &mapped
      )
      guard mapRes == VK_SUCCESS, let ptr = mapped else {
        throw VulkanError.vkCallFailed(function: "vkMapMemory", code: mapRes.rawValue)
      }
      dest.copyMemory(from: UnsafeRawBufferPointer(start: ptr, count: dest.count))
      vkUnmapMemory(device, memory)
    }

    private func copyRawBuffer(
      src: VkBuffer,
      srcOffset: UInt64,
      dst: VkBuffer,
      dstOffset: UInt64,
      size: UInt64
    ) throws {
      try submitSingleTimeCommands { cmd in
        var region = VkBufferCopy(
          srcOffset: VkDeviceSize(srcOffset),
          dstOffset: VkDeviceSize(dstOffset),
          size: VkDeviceSize(size)
        )
        vkCmdCopyBuffer(cmd, src, dst, 1, &region)
      }
    }

    // MARK: - 初期化静的ヘルパ

    private static func isInstanceLayerAvailable(_ targetLayer: String) -> Bool {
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

    private static func createInstance(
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

    private static func enumeratePhysicalDevices(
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

    private static func inspectPhysicalDevice(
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
      let supportsFloat4 = false

      // 将来のネイティブ FP4（Blackwell 世代等）対応時に .nativeFP4 判定を追加する。
      let maxTier: KernelTier
      if supportsFloat8 {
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
        transferQueueFamilyIndex: dedicatedTransferFamily
      )

      return (phys, info, baseScore)
    }

    private static func selectDevice(
      from candidates: [DeviceCandidate],
      preference: VulkanDevicePreference
    ) -> DeviceCandidate? {
      switch preference {
      case .automatic:
        return candidates.max { lhs, rhs in
          if lhs.score != rhs.score {
            return lhs.score < rhs.score
          }
          return lhs.info.capabilities.vramBytes < rhs.info.capabilities.vramBytes
        }
      case .deviceIndex(let targetIdx):
        return candidates.first { $0.info.index == targetIdx }
      case .deviceUUID(let uuid):
        return candidates.first { $0.info.uuid == uuid.lowercased() }
      case .nameContains(let needle):
        let lowered = needle.lowercased()
        return candidates.first { $0.info.deviceName.lowercased().contains(lowered) }
      }
    }

    private static func queryCooperativeMatrixF16F32Tiles(
      instance: VkInstance,
      physicalDevice: VkPhysicalDevice,
      info: VulkanPhysicalDeviceInfo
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
      let tile16Enabled = has16 && info.capabilities.subgroupSize == 32
      return (tile16Enabled, uniqueTiles.sorted())
    }

    private static func supportsIntegerDotProduct4x8(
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

    private static func createLogicalDevice(
      physicalDevice: VkPhysicalDevice,
      computeQueueFamilyIndex: UInt32,
      transferQueueFamilyIndex: UInt32?,
      enableCooperativeMatrix: Bool,
      enableIntegerDotProduct: Bool,
      enablePushDescriptor: Bool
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
                withUnsafeMutablePointer(to: &dotFeatures) { dotPtr in
                  if enableIntegerDotProduct {
                    coopFeatures.pNext = UnsafeMutableRawPointer(dotPtr)
                  }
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
                        } else if enableIntegerDotProduct {
                          deviceCreateInfo.pNext = UnsafeRawPointer(dotPtr)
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

      guard result == VK_SUCCESS, let device = rawDevice else {
        throw VulkanError.vkCallFailed(function: "vkCreateDevice", code: result.rawValue)
      }
      return device
    }

    private static func cString<T>(from tuple: T) -> String {
      withUnsafeBytes(of: tuple) { raw in
        let bytes = raw.prefix { $0 != 0 }
        return String(decoding: bytes, as: UTF8.self)
      }
    }
  }

#else

  // macOS や Vulkan SDK 未導入環境でもパッケージ全体がビルドできるよう提供するフォールバックスタブ。
  public final class VulkanDevice: @unchecked Sendable {
    public static let backendTag = "vulkan"
    public static let isSupportedPlatform = false

    public let capabilities: DeviceCapabilities
    public let deviceInfo: VulkanPhysicalDeviceInfo
    public let validationEnabled: Bool
    public let cooperativeMatrixF16F32Tile16Enabled = false
    public let integerDotProduct4x8Enabled = false
    public let pushDescriptorEnabled = false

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

    public func kickPendingWork() throws {
      throw VulkanError.unavailableOnPlatform(reason: "CVulkan is not available.")
    }
  }

#endif
