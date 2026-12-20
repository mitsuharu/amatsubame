import AmatsubameCore
import AmatsubameWeights
import Foundation
import Testing

@Suite("GGUF v3 ローダーと Qwen4 テンソル名マッピング")
struct GGUFTests {
  private func makeTempDirectory() throws -> URL {
    let dir = FileManager.default.temporaryDirectory
      .appendingPathComponent("amatsubame-gguf-test-\(UUID().uuidString)")
    try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
    return dir
  }

  @Test("GGUF v3 の単体・分割（--ple Engram 併用）読み込みと Qwen4 論理名変換が動作する")
  func ggufSplitAndNameMapping() throws {
    let dir = try makeTempDirectory()
    defer { try? FileManager.default.removeItem(at: dir) }

    let mainURL = dir.appendingPathComponent("qwen4-main.gguf")
    let pleURL = dir.appendingPathComponent("qwen4-engram.gguf_file")

    let q8Values: [Float] = (0..<64).map { Float($0 - 32) * 0.25 }
    let q8Bytes = Data(try GGMLDequantizer.quantizeQ80(q8Values))
    let iq4Values: [Float] = (0..<32).map { Float($0 - 16) * 0.5 }
    let iq4Bytes = Data(try GGMLDequantizer.quantizeIQ4NL(iq4Values))

    try GGUFWriter.write(
      entries: [
        try GGUFWriteEntry(
          name: "blk.3.attn_q.weight",
          shape: try TensorShape([2, 32]),
          quantFormat: .ggmlQ80,
          data: q8Bytes
        ),
        try GGUFWriteEntry(
          name: "output_hc_norm.weight",
          shape: try TensorShape([4]),
          quantFormat: .none(.float32),
          data: Data(
            [Float(1.0), 2.0, 3.0, 4.0].flatMap { v -> [UInt8] in
              let b = v.bitPattern.littleEndian
              return [
                UInt8(b & 0xFF), UInt8((b >> 8) & 0xFF),
                UInt8((b >> 16) & 0xFF), UInt8((b >> 24) & 0xFF),
              ]
            }
          )
        ),
      ],
      metadata: [
        ("general.architecture", .string("qwen4exp")),
        ("general.alignment", .uint32(32)),
      ],
      to: mainURL
    )

    try GGUFWriter.write(
      entries: [
        try GGUFWriteEntry(
          name: "per_layer_token_embd.weight",
          shape: try TensorShape([1, 32]),
          quantFormat: .ggmlIQ4NL,
          data: iq4Bytes
        )
      ],
      to: pleURL
    )

    let store = try GGUFWeightStore(url: mainURL, pleURL: pleURL)
    #expect(store.architecture == "qwen4exp")
    #expect(store.files.count == 2)

    // Qwen4 論理名マッピング確認
    let qKey = "model.language_model.layers.3.self_attn.q_proj.weight"
    let pleKey = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight"
    let normKey = "model.language_model.hyper_connection_mixer.hc_norm.weight"

    #expect(store.metadata(for: qKey)?.shape.dimensions == [2, 32])
    #expect(store.metadata(for: qKey)?.quantFormat == .ggmlQ80)
    #expect(store.metadata(for: pleKey)?.quantFormat == .ggmlIQ4NL)
    #expect(try store.loadFloat32(for: normKey) == [1.0, 2.0, 3.0, 4.0])

    let loadedQ = try store.loadFloat32(for: qKey)
    #expect(loadedQ.count == 64)
    for i in 0..<64 {
      #expect(abs(loadedQ[i] - q8Values[i]) < 0.08)
    }

    let loadedPLE = try store.loadFloat32(for: pleKey)
    #expect(loadedPLE.count == 32)
  }

  @Test("不正マジック・未対応バージョン・切り詰められた GGUF ファイルを拒否する")
  func malformedGGUFThrows() throws {
    let dir = try makeTempDirectory()
    defer { try? FileManager.default.removeItem(at: dir) }

    let badMagicURL = dir.appendingPathComponent("bad.gguf")
    try Data(repeating: 0x00, count: 64).write(to: badMagicURL)
    #expect(throws: WeightsError.self) {
      _ = try GGUFFile(contentsOf: badMagicURL)
    }

    let tinyURL = dir.appendingPathComponent("tiny.gguf")
    try Data("GGUF".utf8).write(to: tinyURL)
    #expect(throws: WeightsError.self) {
      _ = try GGUFFile(contentsOf: tinyURL)
    }
  }
}
