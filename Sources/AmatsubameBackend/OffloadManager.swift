// 3 階層オフロード（VRAM スラブキャッシュ / RAM / mmap）を統括するマネージャ。
// ComputeBackend 上に固定サイズの VRAM スラブプールを事前確保し、
// MoE エキスパートのキャッシュ判定・DMA 転送・ピン保護・CPU フォールバックを一元管理する。
public final class OffloadManager: @unchecked Sendable {
  public enum AcquiredExpert: Sendable, Equatable {
    case vramSlab(
      key: ExpertKey,
      slabIndex: Int,
      buffer: DeviceBuffer,
      byteOffset: Int,
      byteLength: Int,
      cacheHit: Bool
    )
    case cpuFallback(key: ExpertKey)

    public var key: ExpertKey {
      switch self {
      case .vramSlab(let key, _, _, _, _, _):
        return key
      case .cpuFallback(let key):
        return key
      }
    }

    public var isVRAMResident: Bool {
      if case .vramSlab = self {
        return true
      }
      return false
    }
  }

  public let policy: OffloadPolicy
  public let backend: any ComputeBackend

  private let cache: ExpertLRUCache
  private let arenaBuffers: [DeviceBuffer]
  private let alignedSlabStride: Int
  private let slabsPerArena: Int

  // 同一アリーナバッファ内の連続スラブ間隔（256B アライン）。
  // スラブヒット群をアリーナごとの ExpertMatrix として間接バッチ実行する際に使用する。
  public var slabStrideBytes: Int { alignedSlabStride }

  public init(policy: OffloadPolicy, backend: any ComputeBackend) throws {
    self.policy = policy
    self.backend = backend
    self.cache = try ExpertLRUCache(capacity: policy.expertSlabCount)

    // 複数スラブを最大 256 MiB 単位のアリーナバッファへまとめてサブ割り当てすることで、
    // NVIDIA Vulkan の maxMemoryAllocationCount (4096) 制約を受けずに数千スラブを確保できる。
    let alignedStride = max(256, (policy.expertSlabBytes + 255) & ~255)
    let maxArenaBytes = 256 * 1024 * 1024
    let perArena = max(1, maxArenaBytes / alignedStride)
    self.alignedSlabStride = alignedStride
    self.slabsPerArena = perArena

    var allocated: [DeviceBuffer] = []
    if policy.expertSlabCount > 0 {
      let arenaCount = (policy.expertSlabCount + perArena - 1) / perArena
      allocated.reserveCapacity(arenaCount)
      do {
        var remainingSlabs = policy.expertSlabCount
        for _ in 0..<arenaCount {
          let chunkSlabs = min(remainingSlabs, perArena)
          let chunkBytes = chunkSlabs * alignedStride
          let buffer = try backend.allocate(bytes: chunkBytes, usage: .weights)
          allocated.append(buffer)
          remainingSlabs -= chunkSlabs
        }
      } catch {
        // 途中で確保に失敗した場合は確保済みアリーナをすべて解放してリークを防ぐ。
        for buf in allocated {
          backend.release(buf)
        }
        throw error
      }
    }
    self.arenaBuffers = allocated
  }

  deinit {
    for buf in arenaBuffers {
      backend.release(buf)
    }
  }

  private func slabLocation(for slabIndex: Int) -> (buffer: DeviceBuffer, byteOffset: Int) {
    let arenaIdx = slabIndex / slabsPerArena
    let localIdx = slabIndex % slabsPerArena
    return (arenaBuffers[arenaIdx], localIdx * alignedSlabStride)
  }

  public func placementTier(for category: WeightCategory) -> MemoryTier {
    policy.placementTier(for: category)
  }

  // ホットエキスパートを推論開始前に VRAM スラブへ事前配置する。
  // hybridCPUFallback 運用時に頻出エキスパートを VRAM へ常駐させる用途にも使える。
  public func preloadExpert(
    key: ExpertKey,
    byteLength: Int,
    provideBytes: ((UnsafeRawBufferPointer) throws -> Void) throws -> Void
  ) throws -> Bool {
    guard policy.expertSlabCount > 0 else { return false }
    let acquired = try acquireInternal(
      key: key,
      byteLength: byteLength,
      allocateOnMiss: true,
      allowCPUFallback: false,
      provideBytes: provideBytes
    )
    try releaseExpert(acquired)
    return acquired.isVRAMResident
  }

  // MoE エキスパート重みへのアクセスを取得する。
  // `.vramSlab` を受け取った呼び出し側は使用後に必ず `releaseExpert` を呼ぶこと。
  // リーク防止には `withExpert` の使用を推奨する。
  public func acquireExpert(
    key: ExpertKey,
    byteLength: Int,
    provideBytes: ((UnsafeRawBufferPointer) throws -> Void) throws -> Void
  ) throws -> AcquiredExpert {
    let allocateOnMiss: Bool
    let allowCPUFallback: Bool
    let allowEviction: Bool
    switch policy.missStrategy {
    case .dmaToVRAM:
      allocateOnMiss = true
      allowCPUFallback = false
      allowEviction = true
    case .hybridCPUFallback:
      allocateOnMiss = false
      allowCPUFallback = true
      allowEviction = false
    case .dmaWithCPUFallback:
      allocateOnMiss = true
      allowCPUFallback = true
      allowEviction = true
    case .hybridWarmupCPU:
      allocateOnMiss = true
      allowCPUFallback = true
      allowEviction = false
    }

    return try acquireInternal(
      key: key,
      byteLength: byteLength,
      allocateOnMiss: allocateOnMiss,
      allowCPUFallback: allowCPUFallback,
      allowEviction: allowEviction,
      provideBytes: provideBytes
    )
  }

  // スコープ終了時に必ずピン解除（unpin）を行う RAII ヘルパ。
  public func withExpert<T>(
    key: ExpertKey,
    byteLength: Int,
    provideBytes: ((UnsafeRawBufferPointer) throws -> Void) throws -> Void,
    body: (AcquiredExpert) throws -> T
  ) throws -> T {
    let acquired = try acquireExpert(
      key: key,
      byteLength: byteLength,
      provideBytes: provideBytes
    )
    defer {
      try? releaseExpert(acquired)
    }
    return try body(acquired)
  }

  // 複数セグメント（gate / up / down）を中間コピーなしで mmap からスラブへ直接 DMA アップロードして取得する。
  public func acquireExpertSegmented(
    key: ExpertKey,
    byteLength: Int,
    provideSegments: ((Int, UnsafeRawBufferPointer) throws -> Void) throws -> Void
  ) throws -> AcquiredExpert {
    let allocateOnMiss: Bool
    let allowCPUFallback: Bool
    let allowEviction: Bool
    switch policy.missStrategy {
    case .dmaToVRAM:
      allocateOnMiss = true
      allowCPUFallback = false
      allowEviction = true
    case .hybridCPUFallback:
      allocateOnMiss = false
      allowCPUFallback = true
      allowEviction = false
    case .dmaWithCPUFallback:
      allocateOnMiss = true
      allowCPUFallback = true
      allowEviction = true
    case .hybridWarmupCPU:
      allocateOnMiss = true
      allowCPUFallback = true
      allowEviction = false
    }
    return try acquireSegmentedInternal(
      key: key,
      byteLength: byteLength,
      allocateOnMiss: allocateOnMiss,
      allowCPUFallback: allowCPUFallback,
      allowEviction: allowEviction,
      provideSegments: provideSegments
    )
  }

  // 複数セグメント（gate / up / down）を中間コピーなしで mmap からスラブへ直接 DMA アップロードする RAII ヘルパ。
  public func withExpertSegmented<T>(
    key: ExpertKey,
    byteLength: Int,
    provideSegments: ((Int, UnsafeRawBufferPointer) throws -> Void) throws -> Void,
    body: (AcquiredExpert) throws -> T
  ) throws -> T {
    let acquired = try acquireExpertSegmented(
      key: key,
      byteLength: byteLength,
      provideSegments: provideSegments
    )
    defer {
      try? releaseExpert(acquired)
    }
    return try body(acquired)
  }

  public func releaseExpert(_ acquired: AcquiredExpert) throws {
    switch acquired {
    case .vramSlab(let key, _, _, _, _, _):
      try cache.unpin(key: key)
    case .cpuFallback:
      break
    }
  }

  public func isResidentInVRAM(_ key: ExpertKey) -> Bool {
    cache.contains(key)
  }

  public func evictAllUnpinned() -> Int {
    cache.evictAllUnpinned()
  }

  public func lruOrderKeys() -> [ExpertKey] {
    cache.lruOrderKeys()
  }

  public func stats() -> OffloadStats {
    cache.stats()
  }

  // MARK: - 内部実装

  private func acquireInternal(
    key: ExpertKey,
    byteLength: Int,
    allocateOnMiss: Bool,
    allowCPUFallback: Bool,
    allowEviction: Bool = true,
    provideBytes: ((UnsafeRawBufferPointer) throws -> Void) throws -> Void
  ) throws -> AcquiredExpert {
    guard byteLength >= 0 else {
      throw OffloadError.invalidConfiguration(reason: "byteLength must be >= 0.")
    }
    if policy.expertSlabCount > 0 && byteLength > policy.expertSlabBytes {
      throw OffloadError.slabPayloadTooLarge(
        requestedBytes: byteLength,
        slabCapacityBytes: policy.expertSlabBytes
      )
    }

    let decision = try cache.acquire(
      key: key,
      allocateOnMiss: allocateOnMiss,
      allowCPUFallback: allowCPUFallback,
      allowEviction: allowEviction
    )

    switch decision {
    case .hit(let slabIndex):
      let loc = slabLocation(for: slabIndex)
      return .vramSlab(
        key: key,
        slabIndex: slabIndex,
        buffer: loc.buffer,
        byteOffset: loc.byteOffset,
        byteLength: byteLength,
        cacheHit: true
      )

    case .missNeedsLoad(let slabIndex, _):
      let loc = slabLocation(for: slabIndex)
      var uploadedBytes = 0
      do {
        try provideBytes { raw in
          guard raw.count == byteLength else {
            throw OffloadError.invalidConfiguration(
              reason:
                "Expert \(key) byte provider returned \(raw.count) bytes, expected \(byteLength)."
            )
          }
          try backend.upload(raw, to: loc.buffer, offset: loc.byteOffset)
          uploadedBytes = raw.count
        }
        guard uploadedBytes == byteLength else {
          throw OffloadError.invalidConfiguration(
            reason: "Expert \(key) byte provider did not invoke upload callback."
          )
        }
      } catch {
        cache.abortLoad(key: key, slabIndex: slabIndex)
        throw error
      }
      cache.finishLoad(key: key, slabIndex: slabIndex, bytesTransferred: UInt64(uploadedBytes))
      return .vramSlab(
        key: key,
        slabIndex: slabIndex,
        buffer: loc.buffer,
        byteOffset: loc.byteOffset,
        byteLength: byteLength,
        cacheHit: false
      )

    case .cpuFallback:
      return .cpuFallback(key: key)
    }
  }

  private func acquireSegmentedInternal(
    key: ExpertKey,
    byteLength: Int,
    allocateOnMiss: Bool,
    allowCPUFallback: Bool,
    allowEviction: Bool = true,
    provideSegments: ((Int, UnsafeRawBufferPointer) throws -> Void) throws -> Void
  ) throws -> AcquiredExpert {
    guard byteLength >= 0 else {
      throw OffloadError.invalidConfiguration(reason: "byteLength must be >= 0.")
    }
    if policy.expertSlabCount > 0 && byteLength > policy.expertSlabBytes {
      throw OffloadError.slabPayloadTooLarge(
        requestedBytes: byteLength,
        slabCapacityBytes: policy.expertSlabBytes
      )
    }

    let decision = try cache.acquire(
      key: key,
      allocateOnMiss: allocateOnMiss,
      allowCPUFallback: allowCPUFallback,
      allowEviction: allowEviction
    )

    switch decision {
    case .hit(let slabIndex):
      let loc = slabLocation(for: slabIndex)
      return .vramSlab(
        key: key,
        slabIndex: slabIndex,
        buffer: loc.buffer,
        byteOffset: loc.byteOffset,
        byteLength: byteLength,
        cacheHit: true
      )

    case .missNeedsLoad(let slabIndex, _):
      let loc = slabLocation(for: slabIndex)
      var uploadedBytes = 0
      do {
        try provideSegments { relOffset, raw in
          guard relOffset >= 0, relOffset + raw.count <= byteLength else {
            throw OffloadError.invalidConfiguration(
              reason:
                "Expert \(key) segment [\(relOffset)..<\(relOffset + raw.count)] exceeds \(byteLength)."
            )
          }
          try backend.upload(raw, to: loc.buffer, offset: loc.byteOffset + relOffset)
          uploadedBytes += raw.count
        }
        guard uploadedBytes == byteLength else {
          throw OffloadError.invalidConfiguration(
            reason:
              "Expert \(key) uploaded \(uploadedBytes) bytes, expected \(byteLength)."
          )
        }
      } catch {
        cache.abortLoad(key: key, slabIndex: slabIndex)
        throw error
      }
      cache.finishLoad(key: key, slabIndex: slabIndex, bytesTransferred: UInt64(uploadedBytes))
      return .vramSlab(
        key: key,
        slabIndex: slabIndex,
        buffer: loc.buffer,
        byteOffset: loc.byteOffset,
        byteLength: byteLength,
        cacheHit: false
      )

    case .cpuFallback:
      return .cpuFallback(key: key)
    }
  }
}
