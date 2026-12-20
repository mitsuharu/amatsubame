import AmatsubameBackend

// MoE エキスパートを VRAM スラブキャッシュ（DMA）＋ CPU ハイブリッド実行で
// 階層オフロードするための実行コンテキスト。
public struct MoEOffloadContext: Sendable {
  public let offloadManager: OffloadManager
  public let cpuFallbackBackend: any ComputeBackend

  public init(
    offloadManager: OffloadManager,
    cpuFallbackBackend: any ComputeBackend
  ) {
    self.offloadManager = offloadManager
    self.cpuFallbackBackend = cpuFallbackBackend
  }
}
