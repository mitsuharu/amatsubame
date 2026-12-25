import AmatsubameWeights
import Foundation
import Testing

@Suite("Phase 14-2: GGUF Discovery & Strict Split Shard Tests")
struct SplitGGUFDiscoveryTests {
  private func makeTempDir() throws -> URL {
    let dir = FileManager.default.temporaryDirectory
      .appendingPathComponent("amatsubame-gguf-discovery-\(UUID().uuidString)", isDirectory: true)
    try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
    return dir
  }

  @Test("discoverModelGGUFURLs excludes mmproj even when it sorts before the LLM file")
  func excludesMMProjInDirectory() throws {
    let dir = try makeTempDir()
    defer { try? FileManager.default.removeItem(at: dir) }

    // ASCII 順で 'm' < 'q' かつ大文字拡張子 .GGUF でも mmproj を除外して本体のみ返すこと。
    let mmproj = dir.appendingPathComponent("mmproj-F16.gguf")
    let model = dir.appendingPathComponent("qwen4-35b-a3b-q4_k_m.GGUF")
    try Data().write(to: mmproj)
    try Data().write(to: model)

    let discovered = try GGUFWeightStore.discoverModelGGUFURLs(at: dir, isDirectory: true)
    #expect(discovered.count == 1)
    #expect(discovered[0].lastPathComponent == "qwen4-35b-a3b-q4_k_m.GGUF")
  }

  @Test("resolveSplitShardURLsStrict and discoverModelGGUFURLs fail fast on missing shards")
  func missingSplitShardsThrowImmediately() throws {
    let dir = try makeTempDir()
    defer { try? FileManager.default.removeItem(at: dir) }

    let s1 = dir.appendingPathComponent("qwen4-00001-of-00003.gguf")
    let s3 = dir.appendingPathComponent("qwen4-00003-of-00003.gguf")
    try Data().write(to: s1)
    try Data().write(to: s3)

    let inspection = GGUFWeightStore.inspectSplitShards(for: s1)
    #expect(inspection.expectedTotal == 3)
    #expect(inspection.resolved.count == 2)
    #expect(inspection.missing == ["qwen4-00002-of-00003.gguf"])

    #expect(throws: WeightsError.self) {
      _ = try GGUFWeightStore.resolveSplitShardURLsStrict(for: s1)
    }
    #expect(throws: WeightsError.self) {
      _ = try GGUFWeightStore.discoverModelGGUFURLs(at: dir, isDirectory: true)
    }

    // 欠損シャードを補完すれば成功すること。
    let s2 = dir.appendingPathComponent("qwen4-00002-of-00003.gguf")
    try Data().write(to: s2)
    let complete = try GGUFWeightStore.discoverModelGGUFURLs(at: s3, isDirectory: false)
    let expectedNames = [
      "qwen4-00001-of-00003.gguf",
      "qwen4-00002-of-00003.gguf",
      "qwen4-00003-of-00003.gguf",
    ]
    #expect(complete.map(\.lastPathComponent) == expectedNames)
  }
}
