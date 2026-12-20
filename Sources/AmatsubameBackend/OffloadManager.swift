// 3 階層オフロード（VRAM スラブキャッシュ / RAM / mmap）を統括するマネージャ。
// ComputeBackend 上に固定サイズの VRAM スラブプールを事前確保し、
// MoE エキスパートのキャッシュ判定・DMA 転送・ピン保護・CPU フォールバックを一元管理する。
public final class OffloadManager: @unchecked Sendable {
  public enum AcquiredExpert: Sendable, Equatable {
    case vramSlab(
      key: ExpertKey,
      slabIndex: Int,
      buffer: DeviceBuffer,
      byteLength: Int,
      cacheHit: Bool
    )
    case cpuFallback(key: ExpertKey)

    public var key: ExpertKey {
      switch self {
      case .vramSlab(let key, _, _, _, _):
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
  private let slabBuffers: [DeviceBuffer]

  public init(policy: OffloadPolicy, backend: any ComputeBackend) throws {
    self.policy = policy
    self.backend = backend
    self.cache = try ExpertLRUCache(capacity: policy.expertSlabCount)

    var allocated: [DeviceBuffer] = []
    allocated.reserveCapacity(policy.expertSlabCount)
    do {
      for _ in 0..<policy.expertSlabCount {
        let buffer = try backend.allocate(bytes: policy.expertSlabBytes, usage: .weights)
        allocated.append(buffer)
      }
    } catch {
      // 途中で確保に失敗した場合は確保済みスラブをすべて解放してリークを防ぐ。
      for buf in allocated {
        backend.release(buf)
      }
      throw error
    }
    self.slabBuffers = allocated
  }

  deinit {
    for buf in slabBuffers {
      backend.release(buf)
    }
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
    switch policy.missStrategy {
    case .dmaToVRAM:
      allocateOnMiss = true
      allowCPUFallback = false
    case .hybridCPUFallback:
      allocateOnMiss = false
      allowCPUFallback = true
    case .dmaWithCPUFallback:
      allocateOnMiss = true
      allowCPUFallback = true
    }

    return try acquireInternal(
      key: key,
      byteLength: byteLength,
      allocateOnMiss: allocateOnMiss,
      allowCPUFallback: allowCPUFallback,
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

  public func releaseExpert(_ acquired: AcquiredExpert) throws {
    switch acquired {
    case .vramSlab(let key, _, _, _, _):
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
      allowCPUFallback: allowCPUFallback
    )

    switch decision {
    case .hit(let slabIndex):
      return .vramSlab(
        key: key,
        slabIndex: slabIndex,
        buffer: slabBuffers[slabIndex],
        byteLength: byteLength,
        cacheHit: true
      )

    case .missNeedsLoad(let slabIndex, _):
      let targetBuffer = slabBuffers[slabIndex]
      var uploadedBytes = 0
      do {
        try provideBytes { raw in
          guard raw.count == byteLength else {
            throw OffloadError.invalidConfiguration(
              reason:
                "Expert \(key) byte provider returned \(raw.count) bytes, expected \(byteLength)."
            )
          }
          try backend.upload(raw, to: targetBuffer, offset: 0)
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
        buffer: targetBuffer,
        byteLength: byteLength,
        cacheHit: false
      )

    case .cpuFallback:
      return .cpuFallback(key: key)
    }
  }
}
