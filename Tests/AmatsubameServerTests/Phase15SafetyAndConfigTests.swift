import AmatsubameCPU
import AmatsubameCore
import AmatsubameModel
import AmatsubameServer
import AmatsubameWeights
import Foundation
import Testing

@Suite("Phase 15-1: KV Fallback Parity, Profile Shard Merge & GPU Index Selection Tests")
struct Phase15SafetyAndConfigTests {
  @Test("Host KV fallback after restoreFromFullSnapshot preserves pastLen & rollback")
  func hostKVFallbackPreservesForwardParity() throws {
    let backend = CPUBackend()
    let numKV = 2
    let hd = 32
    let q8Bytes = numKV * Q8KVBlockLayout.headRowBytes(headDim: hd)
    let devBox = AttentionDeviceKVBox(backend: backend, storageDType: .int8)
    var cache = Qwen4Cache(
      kvCaches: [0: LayerKVCache(numKVHeads: numKV, headDim: hd)],
      deltaNetStates: [:],
      pleStates: [:],
      attentionDeviceKV: devBox
    )
    let stale = LayerKVSnapshot(
      seqLen: 4,
      numKVHeads: numKV,
      headDim: hd,
      storageDType: .int8,
      kRawBytes: Data(repeating: 1, count: 4 * q8Bytes),
      vRawBytes: Data(repeating: 1, count: 4 * q8Bytes)
    )
    #expect(try devBox.restoreLayerRaw(layerIndex: 0, snapshot: stale))
    let hostBytes = Data(repeating: 0, count: 3 * numKV * hd * 4)
    let fp32Snap = LayerKVSnapshot(
      seqLen: 3,
      numKVHeads: numKV,
      headDim: hd,
      storageDType: .float32,
      kRawBytes: hostBytes,
      vRawBytes: hostBytes
    )
    try cache.restoreFromFullSnapshot(
      Qwen4FullPrefixSnapshot(
        tokenCount: 3,
        kvPrecision: .float32,
        kvLayers: [0: fp32Snap],
        stepState: Qwen4StepStateSnapshot()
      )
    )
    // devPastLen ?? cache.seqLen が 0 ではなく 3 となり、rollback もホスト側を 1 へ切り詰められること。
    let resolvedPastLen = devBox.seqLen(for: 0) ?? (cache.kvCaches[0]?.seqLen ?? 0)
    #expect(resolvedPastLen == 3)
    try cache.rollback(to: 1, snapshot: Qwen4StepStateSnapshot())
    #expect(cache.kvCaches[0]?.seqLen == 1)
  }

  @Test("AppSettings.normalizeModelProfiles merges split-shard key into parent directory key")
  func normalizeModelProfilesMergesShardAndDirectory() {
    let dirKey = "C:/models/UD-Q4_K_M"
    let shardKey = "C:/models/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"

    let olderDir = ModelProfileSettings(
      engine: EngineLoadSettings(backend: "vulkan", kvPrecision: "f16", speculative: false),
      mmprojPath: "C:/models/mmproj-F16.gguf",
      samplingPresetId: "builtin:thinking",
      updatedAt: 1000
    )
    let newerShard = ModelProfileSettings(
      engine: EngineLoadSettings(
        backend: "vulkan", kvPrecision: "q8", speculative: true, draftTokens: 2
      ),
      mmprojPath: nil,
      samplingPresetId: "builtin:fast",
      updatedAt: 2000
    )

    let merged = AppSettings.normalizeModelProfiles([
      dirKey: olderDir,
      shardKey: newerShard,
    ])
    #expect(merged.count == 1)
    #expect(merged[dirKey]?.engine.kvPrecision == "q8")
    #expect(merged[dirKey]?.engine.speculative == true)
    #expect(merged[dirKey]?.mmprojPath == "C:/models/mmproj-F16.gguf")
    #expect(merged[dirKey]?.samplingPresetId == "builtin:fast")

    // Linux POSIX パスでも同一の統合が行われること。
    let posixDir = "/home/user/models/UD-Q4_K_M"
    let posixShard = "/home/user/models/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
    let mergedPosix = AppSettings.normalizeModelProfiles([
      posixDir: olderDir,
      posixShard: newerShard,
    ])
    #expect(mergedPosix.count == 1)
    #expect(mergedPosix[posixDir]?.engine.kvPrecision == "q8")
  }

  @Test(
    "Subdirectory with two distinct single-file GGUFs lists two cards and blocks mixed dir load"
  )
  func multiSingleGGUFSubdirectorySafety() throws {
    let root = FileManager.default.temporaryDirectory
      .appendingPathComponent("amatsubame-p15-multigguf-\(UUID().uuidString)")
    let sub = root.appendingPathComponent("mixed")
    try FileManager.default.createDirectory(at: sub, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: root) }

    // 最小 GGUF v3 ヘッダ（magic "GGUF" + version 3 + tensorCount 0 + kvCount 0 = 24B）
    var header = Data("GGUF".utf8)
    var ver: UInt32 = 3
    var zero: UInt64 = 0
    withUnsafeBytes(of: &ver) { header.append(contentsOf: $0) }
    withUnsafeBytes(of: &zero) { header.append(contentsOf: $0) }
    withUnsafeBytes(of: &zero) { header.append(contentsOf: $0) }

    let fileA = sub.appendingPathComponent("Qwen4-Q4_K_M.gguf")
    let fileB = sub.appendingPathComponent("Qwen4-Q8_0.gguf")
    try header.write(to: fileA)
    try header.write(to: fileB)

    let store = AppSettingsStore(
      configURL: root.appendingPathComponent("config.json"),
      extraModelsDirs: [root.path]
    )
    let manager = ModelSessionManager(initialBackend: nil, settingsStore: store)
    let scanned = manager.scanLocalModels()
    #expect(scanned.count == 2)

    #expect(throws: WeightsError.self) {
      _ = try GGUFWeightStore.discoverModelGGUFURLs(at: sub, isDirectory: true)
    }
  }

  @Test("GPUPlacement supports numeric GPU indices (--gpus 0 and --gpus 1) alongside UUIDs")
  func gpuPlacementSupportsNumericIndices() throws {
    let gpus = [
      GPUHardwareMetrics(
        name: "RTX 5060 Ti #0",
        index: 0,
        uuid: "GPU-aaaa1111",
        vramUsedBytes: 0,
        vramTotalBytes: 16 * 1024 * 1024 * 1024
      ),
      GPUHardwareMetrics(
        name: "RTX 5060 Ti #1",
        index: 1,
        uuid: "GPU-bbbb2222",
        vramUsedBytes: 0,
        vramTotalBytes: 16 * 1024 * 1024 * 1024
      ),
    ]

    let sel1 = try GPUPlacement.parseSelectionFlag("1")
    let filtered1 = GPUPlacement.filterSelectedDevices(gpus, selected: sel1)
    #expect(filtered1.count == 1)
    #expect(filtered1.first?.uuid == "GPU-bbbb2222")

    let selBoth = try GPUPlacement.parseSelectionFlag("0,1")
    let filteredBoth = GPUPlacement.filterSelectedDevices(gpus, selected: selBoth)
    #expect(filteredBoth.count == 2)
  }
}
