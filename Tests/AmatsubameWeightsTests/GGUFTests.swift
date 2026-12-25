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

  @Test("実モデル qwen4exp の融合テンソル行スライス・分割 MoE・仮想 PLE 定数・設定抽出が動作する")
  func qwen4ExpFusedSlicingAndConfigExtraction() throws {
    let dir = try makeTempDirectory()
    defer { try? FileManager.default.removeItem(at: dir) }

    func encodeF32(_ values: [Float]) -> Data {
      Data(
        values.flatMap { v -> [UInt8] in
          let b = v.bitPattern.littleEndian
          return [
            UInt8(b & 0xFF), UInt8((b >> 8) & 0xFF),
            UInt8((b >> 16) & 0xFF), UInt8((b >> 24) & 0xFF),
          ]
        }
      )
    }

    let url = dir.appendingPathComponent("qwen4exp-real-schema.gguf")
    // hc_count=2, hc_lowrank=3, hidden=4 -> hcWidth=8
    // hc_attn_down_inject: [3 + 2, 8] = [5, 8]
    let hcDownInject: [Float] = (0..<(5 * 8)).map { Float($0) }
    // ssm_beta_alpha: [4 + 4, 4] = [8, 4] (numVHeads=4, hidden=4)
    let betaAlpha: [Float] = (0..<(8 * 4)).map { Float($0 + 100) }
    // attn_qkv_gate: [12 + 4, 4] = [16, 4] (keyDim=4 -> convDim=12, valueDim=4)
    let qkvGate: [Float] = (0..<(16 * 4)).map { Float($0 + 200) }
    // indexer q_proj [4, 4] + k_proj [2, 4] -> index_qk_proj [6, 4]
    let idxQ: [Float] = (0..<(4 * 4)).map { Float($0 + 1) }
    let idxK: [Float] = (0..<(2 * 4)).map { Float($0 + 50) }

    try GGUFWriter.write(
      entries: [
        try GGUFWriteEntry(
          name: "blk.0.hc_attn_down_inject.weight",
          shape: try TensorShape([5, 8]),
          quantFormat: .none(.float32),
          data: encodeF32(hcDownInject)
        ),
        try GGUFWriteEntry(
          name: "blk.0.ssm_beta_alpha.weight",
          shape: try TensorShape([8, 4]),
          quantFormat: .none(.float32),
          data: encodeF32(betaAlpha)
        ),
        try GGUFWriteEntry(
          name: "blk.0.attn_qkv_gate.weight",
          shape: try TensorShape([16, 4]),
          quantFormat: .none(.float32),
          data: encodeF32(qkvGate)
        ),
        try GGUFWriteEntry(
          name: "blk.0.ffn_gate_exps.weight",
          shape: try TensorShape([2, 4, 4]),
          quantFormat: .none(.float32),
          data: encodeF32([Float](repeating: 1.5, count: 32))
        ),
        try GGUFWriteEntry(
          name: "blk.0.ffn_up_exps.weight",
          shape: try TensorShape([2, 4, 4]),
          quantFormat: .none(.float32),
          data: encodeF32([Float](repeating: 2.5, count: 32))
        ),
        try GGUFWriteEntry(
          name: "blk.1.indexer.q_proj.weight",
          shape: try TensorShape([4, 4]),
          quantFormat: .none(.float32),
          data: encodeF32(idxQ)
        ),
        try GGUFWriteEntry(
          name: "blk.1.indexer.k_proj.weight",
          shape: try TensorShape([2, 4]),
          quantFormat: .none(.float32),
          data: encodeF32(idxK)
        ),
        try GGUFWriteEntry(
          name: "blk.2.nextn.enorm.weight",
          shape: try TensorShape([4]),
          quantFormat: .none(.float32),
          data: encodeF32([0.1, 0.2, 0.3, 0.4])
        ),
        try GGUFWriteEntry(
          name: "blk.2.nextn.hnorm.weight",
          shape: try TensorShape([8]),
          quantFormat: .none(.float32),
          data: encodeF32([0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2])
        ),
        try GGUFWriteEntry(
          name: "blk.2.nextn.eh_proj.weight",
          shape: try TensorShape([4, 8]),
          quantFormat: .none(.float32),
          data: encodeF32((0..<32).map { Float($0) * 0.1 })
        ),
        try GGUFWriteEntry(
          name: "blk.2.hc_attn_down_inject.weight",
          shape: try TensorShape([5, 8]),
          quantFormat: .none(.float32),
          data: encodeF32(hcDownInject)
        ),
      ],
      metadata: [
        ("general.architecture", .string("qwen4exp")),
        ("qwen4exp.embedding_length", .uint32(4)),
        ("qwen4exp.block_count", .uint32(3)),
        ("qwen4exp.nextn_predict_layers", .uint32(1)),
        ("qwen4exp.vocab_size", .uint32(64)),
        ("qwen4exp.hyper_connection.count", .uint32(2)),
        ("qwen4exp.hyper_connection.low_rank", .uint32(3)),
        ("qwen4exp.ssm.state_size", .uint32(2)),
        ("qwen4exp.ssm.group_count", .uint32(2)),
        ("qwen4exp.ssm.time_step_rank", .uint32(4)),
        ("qwen4exp.ssm.inner_size", .uint32(4)),
        ("qwen4exp.attention.recurrent_layers", .array([.bool(true), .bool(false)])),
        ("qwen4exp.ple.layers", .array([.uint32(1)])),
        ("qwen4exp.ple.ngram_size", .uint32(3)),
        ("qwen4exp.ple.heads_per_ngram", .uint32(2)),
        ("qwen4exp.ple.layer_multipliers", .array([.uint64(11), .uint64(13), .uint64(17)])),
        (
          "qwen4exp.ple.head_vocab_sizes",
          .array([.uint64(101), .uint64(103), .uint64(107), .uint64(109)])
        ),
        (
          "qwen4exp.ple.head_offsets",
          .array([.uint64(0), .uint64(101), .uint64(204), .uint64(311)])
        ),
      ],
      to: url
    )

    let store = try GGUFWeightStore(url: url)
    #expect(store.usesGGUFFoldedWeights)

    // 1. GGUFConfigExtractor が nextn_predict_layers を差し引き ple.layers を 1-based に変換する
    let config = try GGUFConfigExtractor.extract(from: store)
    #expect(config.numHiddenLayers == 2)
    #expect(config.layerTypes == [.linearAttention, .fullAttention])
    #expect(config.pleLayerIds == [2])

    // 2. hc_attn_down_inject のゼロコピー行スライス検証
    let downVals = try store.loadFloat32(
      for: "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.weight"
    )
    let injectVals = try store.loadFloat32(
      for: "model.language_model.layers.0.attn_hyper_connection.block_inject_weight.weight"
    )
    #expect(downVals == Array(hcDownInject[0..<(3 * 8)]))
    #expect(injectVals == Array(hcDownInject[(3 * 8)..<(5 * 8)]))

    // 3. ssm_beta_alpha と attn_qkv_gate のゼロコピー行スライス検証
    let betaVals = try store.loadFloat32(
      for: "model.language_model.layers.0.linear_attn.in_proj_b.weight")
    let alphaVals = try store.loadFloat32(
      for: "model.language_model.layers.0.linear_attn.in_proj_a.weight")
    #expect(betaVals == Array(betaAlpha[0..<(4 * 4)]))
    #expect(alphaVals == Array(betaAlpha[(4 * 4)..<(8 * 4)]))

    let qkvVals = try store.loadFloat32(
      for: "model.language_model.layers.0.linear_attn.in_proj_qkv.weight")
    let zVals = try store.loadFloat32(
      for: "model.language_model.layers.0.linear_attn.in_proj_z.weight")
    #expect(qkvVals == Array(qkvGate[0..<(12 * 4)]))
    #expect(zVals == Array(qkvGate[(12 * 4)..<(16 * 4)]))

    // 4. 分割 MoE エキスパート（ffn_gate_exps / ffn_up_exps）と連結 Indexer QK
    #expect(
      store.metadata(for: "model.language_model.layers.0.mlp.experts.gate_proj")?.shape.dimensions
        == [2, 4, 4]
    )
    #expect(
      store.metadata(for: "model.language_model.layers.0.mlp.experts.up_proj")?.shape.dimensions
        == [2, 4, 4]
    )
    let qkVals = try store.loadFloat32(
      for: "model.language_model.layers.1.self_attn.indexer.index_qk_proj.weight"
    )
    #expect(qkVals == idxQ + idxK)

    // 5. メタデータから合成された仮想 Int64 PLE ハッシュ定数テンソル
    let mults: [Int64] = try store.withTensorBytes(
      for: "model.language_model.layers.1.ple.ple_embedding.layer_multipliers"
    ) { raw in
      Array(raw.bindMemory(to: Int64.self))
    }
    #expect(mults == [11, 13, 17])

    // 6. blk.2（nextn_predict_layers = 1）が mtp.* / mtp.layers.0.* へ正規化され config.mtp が復元される
    #expect(config.mtp?.numHiddenLayers == 1)
    #expect(config.mtp?.layerTypes == [.fullAttention])
    #expect(store.metadata(for: "mtp.pre_fc_norm_embedding.weight")?.shape.dimensions == [4])
    #expect(store.metadata(for: "mtp.pre_fc_norm_hidden.weight")?.shape.dimensions == [8])
    #expect(store.metadata(for: "mtp.eh_proj.weight")?.shape.dimensions == [4, 8])
    let mtpInjectVals = try store.loadFloat32(
      for: "mtp.layers.0.attn_hyper_connection.block_inject_weight.weight"
    )
    #expect(mtpInjectVals == Array(hcDownInject[(3 * 8)..<(5 * 8)]))
  }

  @Test("分割 GGUF（*-00001-of-0000N.gguf）の単一ファイル指定から兄弟シャードを自動解決する")
  func testResolveSplitShardURLs() throws {
    let dir = FileManager.default.temporaryDirectory
      .appendingPathComponent(
        "amatsubame-split-gguf-\(UUID().uuidString)",
        isDirectory: true
      )
    try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: dir) }

    let s1 = dir.appendingPathComponent("Qwen4-UD-Q4_K_M-00001-of-00003.gguf")
    let s2 = dir.appendingPathComponent("Qwen4-UD-Q4_K_M-00002-of-00003.gguf")
    let s3 = dir.appendingPathComponent("Qwen4-UD-Q4_K_M-00003-of-00003.gguf")
    let single = dir.appendingPathComponent("Qwen4-single.gguf")
    for f in [s1, s2, s3, single] {
      try Data("stub".utf8).write(to: f)
    }

    // シャード 1 でもシャード 2 指定でも全 3 ファイルを番号順に返すこと
    let from1 = GGUFWeightStore.resolveSplitShardURLs(for: s1)
    let from2 = GGUFWeightStore.resolveSplitShardURLs(for: s2)
    let expectedAll = [
      "Qwen4-UD-Q4_K_M-00001-of-00003.gguf",
      "Qwen4-UD-Q4_K_M-00002-of-00003.gguf",
      "Qwen4-UD-Q4_K_M-00003-of-00003.gguf",
    ]
    #expect(from1.map(\.lastPathComponent) == expectedAll)
    #expect(from2.map(\.lastPathComponent) == from1.map(\.lastPathComponent))

    // 単一ファイルはそのまま 1 要素で返ること
    let fromSingle = GGUFWeightStore.resolveSplitShardURLs(for: single)
    #expect(fromSingle.map(\.lastPathComponent) == ["Qwen4-single.gguf"])

    // 一部欠損しても存在するシャードだけを安全に返すこと
    try FileManager.default.removeItem(at: s2)
    let partial = GGUFWeightStore.resolveSplitShardURLs(for: s1)
    let expectedPartial = [
      "Qwen4-UD-Q4_K_M-00001-of-00003.gguf",
      "Qwen4-UD-Q4_K_M-00003-of-00003.gguf",
    ]
    #expect(partial.map(\.lastPathComponent) == expectedPartial)
  }
}
