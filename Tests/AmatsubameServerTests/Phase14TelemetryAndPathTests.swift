import AmatsubameModel
import AmatsubameServer
import Dispatch
import Foundation
import Testing

@Suite("Phase 14-4: Telemetry, Path Normalization & Atomic Settings Tests")
struct Phase14TelemetryAndPathTests {
  @Test("Host RSS, RAM, and CPU telemetry return real values on Linux and Windows")
  func hostTelemetryReturnsMetrics() {
    #if os(Linux) || os(Windows)
      let rss = ModelBenchmark.readHostRSSBytes()
      #expect(rss != nil && (rss ?? 0) > 0)

      let collector = SystemTelemetryCollector()
      let s1 = collector.sample(minIntervalSec: 0)
      #expect(s1.ramUsedBytes != nil && (s1.ramUsedBytes ?? 0) > 0)
      #expect(s1.ramTotalBytes > 0)
      #expect(s1.processRSSBytes != nil && (s1.processRSSBytes ?? 0) > 0)

      // 短い計算を挟んで 2 回目のサンプルを取得し、CPU 使用率が有限値で得られること。
      var acc: UInt64 = 0
      for i in 0..<50_000 { acc &+= UInt64(i) }
      _ = acc
      let s2 = collector.sample(minIntervalSec: 0)
      if let cpu = s2.cpuUsagePercent {
        #expect(cpu >= 0.0 && cpu <= 100.0)
      }
    #endif
  }

  @Test("AppSettings normalizes Windows slash variants and merges duplicate model_profiles")
  func normalizePathKeysAndMergeProfiles() throws {
    #expect(
      AppSettings.normalizePathKey("c:\\Users\\mitsuharu\\models\\UD-Q4_K_M\\")
        == "C:/Users/mitsuharu/models/UD-Q4_K_M"
    )
    #expect(AppSettings.normalizePathKey("C:\\") == "C:/")

    let oldProfile = ModelProfileSettings(
      engine: EngineLoadSettings(kvPrecision: "f16"),
      mmprojPath: "C:/models/mmproj.gguf",
      samplingPresetId: "builtin:fast",
      updatedAt: 100
    )
    let newProfile = ModelProfileSettings(
      engine: EngineLoadSettings(kvPrecision: "q8"),
      mmprojPath: nil,
      samplingPresetId: nil,
      updatedAt: 200
    )
    let merged = AppSettings.normalizeModelProfiles([
      "C:\\Users\\test\\UD-Q4_K_M": oldProfile,
      "C:/Users/test/UD-Q4_K_M/": newProfile,
    ])
    #expect(merged.count == 1)
    let entry = try #require(merged["C:/Users/test/UD-Q4_K_M"])
    #expect(entry.engine.kvPrecision == "q8")
    #expect(entry.samplingPresetId == "builtin:fast")
    #expect(entry.mmprojPath == "C:/models/mmproj.gguf")
    #expect(entry.updatedAt == 200)
  }

  @Test("ModelSessionManager deduplicates shard file vs parent directory card and formats name")
  func shardVsDirectoryDeduplication() throws {
    #expect(
      ModelSessionManager.displayModelName(
        for: "C:/models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
      ) == "Qwen4-35B-A3B-UD-Q4_K_M"
    )

    let root = FileManager.default.temporaryDirectory
      .appendingPathComponent("amatsubame-dedup-\(UUID().uuidString)", isDirectory: true)
    let subDir = root.appendingPathComponent("UD-Q4_K_M", isDirectory: true)
    try FileManager.default.createDirectory(at: subDir, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: root) }

    let shard1 = subDir.appendingPathComponent("Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf")
    let shard2 = subDir.appendingPathComponent("Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf")
    try Data([0x47, 0x47, 0x55, 0x46]).write(to: shard1)
    try Data([0x47, 0x47, 0x55, 0x46]).write(to: shard2)

    let cfgURL = root.appendingPathComponent("config.json")
    let store = AppSettingsStore(configURL: cfgURL, extraModelsDirs: [root.path])
    let manager = ModelSessionManager(
      initialBackend: nil,
      initialModelPath: shard1.path,
      settingsStore: store
    )

    let scanned = manager.scanLocalModels()
    #expect(scanned.count == 1)
    #expect(scanned[0].isLoaded)
    #expect(scanned[0].name == "UD-Q4_K_M")

    // 親ディレクトリとサブディレクトリの両方が models_dirs に含まれても二重カードにならないこと。
    let storeBoth = AppSettingsStore(
      configURL: root.appendingPathComponent("config-both.json"),
      extraModelsDirs: [subDir.path, root.path]
    )
    let managerBoth = ModelSessionManager(
      initialBackend: nil,
      initialModelPath: shard1.path,
      settingsStore: storeBoth
    )
    let scannedBoth = managerBoth.scanLocalModels()
    #expect(scannedBoth.count == 1)
    #expect(scannedBoth[0].isLoaded)
  }

  @Test("AppSettingsStore.mutate performs atomic read-modify-write under concurrency")
  func settingsStoreAtomicMutate() throws {
    let dir = FileManager.default.temporaryDirectory
      .appendingPathComponent("amatsubame-atomic-\(UUID().uuidString)", isDirectory: true)
    try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: dir) }

    let store = AppSettingsStore(configURL: dir.appendingPathComponent("config.json"))
    DispatchQueue.concurrentPerform(iterations: 12) { idx in
      _ = try? store.mutate { settings in
        settings.modelProfiles["/models/m-\(idx)"] = ModelProfileSettings(
          engine: settings.engine,
          samplingPresetId: "p-\(idx)",
          updatedAt: idx
        )
      }
    }
    let finalProfiles = store.current().modelProfiles
    #expect(finalProfiles.count == 12)
  }
}
