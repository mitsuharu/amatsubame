import AmatsubameCore
import Foundation

// unsloth/Qwen4-35B-A3B-GGUF の実ヘッダから確認したテンソル名を
// AmatsubameModel の論理テンソル名へ正規化するマッパー。
public enum Qwen4GGUFNameMapper {
  public static func canonicalName(
    forGGUFName rawName: String,
    mtpStartLayer: Int? = nil
  ) -> String {
    switch rawName {
    case "token_embd.weight":
      return "model.language_model.embed_tokens.weight"
    case "output.weight":
      return "lm_head.weight"
    case "output_hc_norm.weight":
      return "model.language_model.hyper_connection_mixer.hc_norm.weight"
    case "output_hc_down.weight":
      return "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight"
    case "output_hc_up.weight":
      return "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight"
    case "per_layer_token_embd.weight":
      return "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight"
    default:
      break
    }

    guard rawName.hasPrefix("blk.") else {
      return rawName
    }
    let rest = rawName.dropFirst(4)
    guard let dotIdx = rest.firstIndex(of: "."),
      let layerIdx = Int(rest[..<dotIdx])
    else {
      return rawName
    }
    let suffix = String(rest[rest.index(after: dotIdx)...])

    let prefix: String
    if let mtpStart = mtpStartLayer, layerIdx >= mtpStart {
      switch suffix {
      case "nextn.enorm.weight": return "mtp.pre_fc_norm_embedding.weight"
      case "nextn.hnorm.weight": return "mtp.pre_fc_norm_hidden.weight"
      case "nextn.eh_proj.weight": return "mtp.eh_proj.weight"
      case "nextn.hc_head_norm.weight": return "mtp.hyper_connection_mixer.hc_norm.weight"
      case "nextn.hc_head_down.weight":
        return "mtp.hyper_connection_mixer.input_mix_weight_down.weight"
      case "nextn.hc_head_up.weight":
        return "mtp.hyper_connection_mixer.input_mix_weight_up.weight"
      default:
        prefix = "mtp.layers.\(layerIdx - mtpStart)"
      }
    } else {
      prefix = "model.language_model.layers.\(layerIdx)"
    }

    switch suffix {
    case "hc_attn_norm.weight": return "\(prefix).attn_hyper_connection.hc_norm.weight"
    case "hc_attn_down.weight":
      return "\(prefix).attn_hyper_connection.input_mix_weight_down.weight"
    case "hc_attn_up.weight": return "\(prefix).attn_hyper_connection.input_mix_weight_up.weight"
    case "hc_attn_inject.weight":
      return "\(prefix).attn_hyper_connection.block_inject_weight.weight"
    case "hc_ffn_norm.weight": return "\(prefix).mlp_hyper_connection.hc_norm.weight"
    case "hc_ffn_down.weight": return "\(prefix).mlp_hyper_connection.input_mix_weight_down.weight"
    case "hc_ffn_up.weight": return "\(prefix).mlp_hyper_connection.input_mix_weight_up.weight"
    case "hc_ffn_inject.weight": return "\(prefix).mlp_hyper_connection.block_inject_weight.weight"
    case "attn_q.weight": return "\(prefix).self_attn.q_proj.weight"
    case "attn_k.weight": return "\(prefix).self_attn.k_proj.weight"
    case "attn_v.weight": return "\(prefix).self_attn.v_proj.weight"
    case "attn_output.weight": return "\(prefix).self_attn.o_proj.weight"
    case "attn_q_norm.weight": return "\(prefix).self_attn.q_norm.weight"
    case "attn_k_norm.weight": return "\(prefix).self_attn.k_norm.weight"
    case "indexer.q_norm.weight": return "\(prefix).self_attn.indexer.q_layernorm.weight"
    case "indexer.k_norm.weight": return "\(prefix).self_attn.indexer.k_layernorm.weight"
    case "attn_qkv.weight": return "\(prefix).linear_attn.in_proj_qkv.weight"
    case "attn_gate.weight": return "\(prefix).linear_attn.in_proj_z.weight"
    case "ssm_beta.weight": return "\(prefix).linear_attn.in_proj_b.weight"
    case "ssm_alpha.weight": return "\(prefix).linear_attn.in_proj_a.weight"
    case "ssm_conv1d.weight": return "\(prefix).linear_attn.conv1d.weight"
    case "ssm_dt.bias": return "\(prefix).linear_attn.dt_bias"
    case "ssm_a": return "\(prefix).linear_attn.A_log"
    case "ssm_norm.weight": return "\(prefix).linear_attn.norm.weight"
    case "ssm_out.weight": return "\(prefix).linear_attn.out_proj.weight"
    case "ffn_gate_inp.weight": return "\(prefix).mlp.gate.weight"
    case "ffn_gate_exps.weight": return "\(prefix).mlp.experts.gate_proj"
    case "ffn_up_exps.weight": return "\(prefix).mlp.experts.up_proj"
    case "ffn_down_exps.weight": return "\(prefix).mlp.experts.down_proj"
    case "ffn_gate_shexp.weight": return "\(prefix).mlp.shared_expert.gate_proj.weight"
    case "ffn_up_shexp.weight": return "\(prefix).mlp.shared_expert.up_proj.weight"
    case "ffn_down_shexp.weight": return "\(prefix).mlp.shared_expert.down_proj.weight"
    case "ffn_gate_inp_shexp.weight": return "\(prefix).mlp.shared_expert_gate.weight"
    case "ple_key.weight": return "\(prefix).ple.key_proj.weight"
    case "ple_value.weight": return "\(prefix).ple.value_proj.weight"
    case "ple_norm_key.weight": return "\(prefix).ple.norm_key.weight"
    case "ple_norm_query.weight": return "\(prefix).ple.norm_query.weight"
    case "ple_norm_conv.weight": return "\(prefix).ple.norm_conv.weight"
    case "ple_conv1d.weight": return "\(prefix).ple.conv1d.weight"
    default:
      // 結合テンソル（hc_attn_down_inject, attn_qkv_gate, ssm_beta_alpha 等）は
      // プレフィックス付きの明確な論理名でも参照しつつ、GGUFWeightStore がゼロコピー仮想スライスを提供する。
      return "\(prefix).gguf.\(suffix)"
    }
  }
}

// 1 つ以上の GGUF ファイル（分割 GGUF や別添 --ple Engram ファイルを含む）を統合する WeightStore。
// 実モデル（unsloth/Qwen4-35B-A3B-GGUF）の結合テンソル（hc_*_down_inject, attn_qkv_gate, ssm_beta_alpha）は
// mmap バイト列に対するゼロコピー仮想スライスとして公開し、PLE ハッシュ定数メタデータも論理テンソルとして提供する。
public final class GGUFWeightStore: WeightStore {
  private enum EntrySource: Sendable {
    case fileSlice(fileIndex: Int, rawName: String, byteSubrange: Range<Int>?)
    case concatenated([(fileIndex: Int, rawName: String)])
    case syntheticData(Data)
  }

  public let files: [GGUFFile]
  public let tensorNames: [String]
  public let metadata: [String: GGUFMetadataValue]
  public let usesGGUFFoldedWeights: Bool

  private let lookupTable: [String: (source: EntrySource, meta: TensorMetadata)]

  public struct SplitShardInspection: Sendable, Equatable {
    public let resolved: [URL]
    public let missing: [String]
    public let expectedTotal: Int
  }

  // `*-00001-of-0000N.gguf`（任意シャード番号指定含む）の単一ファイルから
  // 同一ディレクトリ内の兄弟シャード（00001..0000N）の存在と欠損を検査する。
  public static func inspectSplitShards(for url: URL) -> SplitShardInspection {
    let ext = url.pathExtension
    guard ext.lowercased() == "gguf" || ext.lowercased() == "gguf_file" else {
      return SplitShardInspection(resolved: [url], missing: [], expectedTotal: 1)
    }
    let stem = url.deletingPathExtension().lastPathComponent
    guard let ofRange = stem.range(of: "-of-", options: .backwards) else {
      return SplitShardInspection(resolved: [url], missing: [], expectedTotal: 1)
    }
    let totalStr = String(stem[ofRange.upperBound...])
    let beforeOf = stem[..<ofRange.lowerBound]
    guard let idxDash = beforeOf.lastIndex(of: "-") else {
      return SplitShardInspection(resolved: [url], missing: [], expectedTotal: 1)
    }
    let idxStr = String(beforeOf[beforeOf.index(after: idxDash)...])
    guard idxStr.count >= 4, totalStr.count >= 4,
      idxStr.allSatisfy(\.isNumber), totalStr.allSatisfy(\.isNumber),
      let shardIndex = Int(idxStr), let totalShards = Int(totalStr),
      totalShards >= 2, shardIndex >= 1, shardIndex <= totalShards
    else {
      return SplitShardInspection(resolved: [url], missing: [], expectedTotal: 1)
    }

    let prefix = String(beforeOf[..<idxDash])
    let width = idxStr.count
    let dir = url.deletingLastPathComponent()
    let fm = FileManager.default

    var resolved: [URL] = []
    var missing: [String] = []
    resolved.reserveCapacity(totalShards)
    for idx in 1...totalShards {
      let padded = String(format: "%0\(width)d", idx)
      let candidateName = "\(prefix)-\(padded)-of-\(totalStr).\(ext)"
      let candidateURL = dir.appendingPathComponent(candidateName)
      if fm.fileExists(atPath: candidateURL.path) {
        resolved.append(candidateURL)
      } else {
        missing.append(candidateName)
      }
    }
    return SplitShardInspection(
      resolved: resolved.isEmpty ? [url] : resolved,
      missing: missing,
      expectedTotal: totalShards
    )
  }

  // `*-00001-of-0000N.gguf`（任意シャード番号指定含む）の単一ファイルが渡されたとき、
  // 同一ディレクトリ内の兄弟シャード（00001..0000N）を番号順に自動解決して返す（llama.cpp 互換 UX）。
  public static func resolveSplitShardURLs(for url: URL) -> [URL] {
    inspectSplitShards(for: url).resolved
  }

  // 欠損シャードが存在する場合は即座に `WeightsError.missingSplitShards` を投げる厳格版。
  public static func resolveSplitShardURLsStrict(for url: URL) throws -> [URL] {
    let inspection = inspectSplitShards(for: url)
    if !inspection.missing.isEmpty {
      throw WeightsError.missingSplitShards(
        requested: url.lastPathComponent,
        missing: inspection.missing
      )
    }
    return inspection.resolved
  }

  // モデル本体用の GGUF ファイル一覧を探索する（大文字小文字非依存・ディレクトリ内の `mmproj*` を自動除外・
  // 分割シャード欠損時はロード前に即時エラー化）。
  public static func discoverModelGGUFURLs(
    at url: URL,
    isDirectory: Bool,
    plePath: String? = nil
  ) throws -> [URL] {
    var urls: [URL] = []
    if !isDirectory {
      let ext = url.pathExtension.lowercased()
      if ext == "gguf" || ext == "gguf_file" {
        urls.append(contentsOf: try resolveSplitShardURLsStrict(for: url))
      }
    } else if let entries = try? FileManager.default.contentsOfDirectory(
      at: url,
      includingPropertiesForKeys: nil
    ) {
      let shards = entries.filter { entry in
        let ext = entry.pathExtension.lowercased()
        guard ext == "gguf" || ext == "gguf_file" else { return false }
        return !entry.lastPathComponent.lowercased().contains("mmproj")
      }.sorted { $0.lastPathComponent < $1.lastPathComponent }
      // ディレクトリ内の分割シャードに欠損がある場合は重み読み込み前に即座に検出する。
      // また同一フォルダに無関係な複数モデル（例: Q4_K_M.gguf と Q8_0.gguf）が混在している場合も誤結合を防ぐ。
      var checkedPrefixes: Set<String> = []
      var distinctMainGroups: [String] = []
      var visitedGroupFiles: Set<String> = []
      for shard in shards {
        let inspection = inspectSplitShards(for: shard)
        if inspection.expectedTotal > 1 {
          let key = shard.deletingPathExtension().lastPathComponent
          if !checkedPrefixes.contains(key) {
            checkedPrefixes.insert(key)
            if !inspection.missing.isEmpty {
              throw WeightsError.missingSplitShards(
                requested: shard.lastPathComponent,
                missing: inspection.missing
              )
            }
          }
        }
        let lowName = shard.lastPathComponent.lowercased()
        let isAuxiliaryPLE = lowName.contains("engram") || lowName.hasPrefix("ple")
        let stdPath = shard.standardizedFileURL.path
        if !isAuxiliaryPLE && !visitedGroupFiles.contains(stdPath) {
          for member in inspection.resolved {
            visitedGroupFiles.insert(member.standardizedFileURL.path)
          }
          distinctMainGroups.append((inspection.resolved.first ?? shard).lastPathComponent)
        }
      }
      if distinctMainGroups.count > 1 {
        let joined = distinctMainGroups.joined(separator: ", ")
        throw WeightsError.invalidGGUFFile(
          path: url.path,
          reason:
            "Directory contains multiple distinct GGUF models (\(joined)); specify the target .gguf file path."
        )
      }
      urls.append(contentsOf: shards)
    }
    if let plePath {
      let pleURL = URL(fileURLWithPath: plePath)
      if !urls.contains(where: { $0.standardizedFileURL == pleURL.standardizedFileURL }) {
        urls.append(pleURL)
      }
    }
    return urls
  }

  public init(urls: [URL], mapQwen4Names: Bool = true) throws {
    guard !urls.isEmpty else {
      throw WeightsError.noWeightsFound(path: "<empty GGUF file list>")
    }
    self.usesGGUFFoldedWeights = mapQwen4Names

    var loadedFiles: [GGUFFile] = []
    loadedFiles.reserveCapacity(urls.count)
    var mergedMeta: [String: GGUFMetadataValue] = [:]
    var table: [String: (source: EntrySource, meta: TensorMetadata)] = [:]
    var rawEntriesByName: [String: (fileIndex: Int, meta: TensorMetadata)] = [:]

    for url in urls {
      let file = try GGUFFile(contentsOf: url)
      loadedFiles.append(file)
      for (k, v) in file.metadata where mergedMeta[k] == nil {
        mergedMeta[k] = v
      }
    }

    let arch = mergedMeta["general.architecture"]?.stringValue ?? "qwen4exp"
    let nextnLayers = mergedMeta["\(arch).nextn_predict_layers"]?.intValue ?? 0
    let totalBlockCount = mergedMeta["\(arch).block_count"]?.intValue
    let mtpStartLayer: Int? =
      (nextnLayers > 0 && totalBlockCount != nil)
      ? max(1, totalBlockCount! - nextnLayers)
      : nil

    for (fileIndex, file) in loadedFiles.enumerated() {
      for rawName in file.tensorNames {
        guard let rawMeta = file.metadata(for: rawName) else { continue }
        rawEntriesByName[rawName] = (fileIndex, rawMeta)
        let logicalName =
          mapQwen4Names
          ? Qwen4GGUFNameMapper.canonicalName(
            forGGUFName: rawName,
            mtpStartLayer: mtpStartLayer
          )
          : rawName
        let normalizedShape =
          mapQwen4Names
          ? Self.normalizedShape(forLogicalName: logicalName, rawShape: rawMeta.shape)
          : rawMeta.shape
        let normalizedMeta = TensorMetadata(
          name: logicalName,
          shape: normalizedShape,
          quantFormat: rawMeta.quantFormat,
          byteOffset: rawMeta.byteOffset,
          byteLength: rawMeta.byteLength,
          shardName: rawMeta.shardName
        )
        table[logicalName] = (
          .fileSlice(fileIndex: fileIndex, rawName: rawName, byteSubrange: nil),
          normalizedMeta
        )
      }
    }

    if mapQwen4Names {
      let hcCount = mergedMeta["\(arch).hyper_connection.count"]?.intValue ?? 4
      let hcLowrank = mergedMeta["\(arch).hyper_connection.low_rank"]?.intValue ?? 256
      let ssmKeyDim =
        (mergedMeta["\(arch).ssm.group_count"]?.intValue ?? 16)
        * (mergedMeta["\(arch).ssm.state_size"]?.intValue ?? 128)
      let ssmValDim = mergedMeta["\(arch).ssm.inner_size"]?.intValue ?? 4096
      let ssmQKVDim = ssmKeyDim * 2 + ssmValDim
      let ssmVHeads = mergedMeta["\(arch).ssm.time_step_rank"]?.intValue ?? 32

      // 1. 結合テンソルのゼロコピー行スライス展開（hc_*_down_inject, attn_qkv_gate, ssm_beta_alpha）
      for (rawName, entry) in rawEntriesByName {
        guard rawName.hasPrefix("blk.") else { continue }
        let rest = rawName.dropFirst(4)
        guard let dotIdx = rest.firstIndex(of: "."),
          let layerIdx = Int(rest[..<dotIdx])
        else { continue }
        let suffix = String(rest[rest.index(after: dotIdx)...])
        let prefix: String
        if let mtpStart = mtpStartLayer, layerIdx >= mtpStart {
          prefix = "mtp.layers.\(layerIdx - mtpStart)"
        } else {
          prefix = "model.language_model.layers.\(layerIdx)"
        }

        func registerRowSplit(
          firstName: String,
          firstRows: Int,
          secondName: String,
          secondRows: Int
        ) throws {
          guard entry.meta.shape.rank == 2,
            entry.meta.shape.dimensions[0] == firstRows + secondRows
          else { return }
          let cols = entry.meta.shape.dimensions[1]
          let rowBytes = try entry.meta.quantFormat.byteCount(forElementCount: cols)
          let firstBytes = firstRows * rowBytes
          let secondBytes = secondRows * rowBytes
          guard firstBytes + secondBytes <= entry.meta.byteLength else { return }

          let firstMeta = TensorMetadata(
            name: firstName,
            shape: try TensorShape([firstRows, cols]),
            quantFormat: entry.meta.quantFormat,
            byteOffset: entry.meta.byteOffset,
            byteLength: firstBytes,
            shardName: entry.meta.shardName
          )
          let secondMeta = TensorMetadata(
            name: secondName,
            shape: try TensorShape([secondRows, cols]),
            quantFormat: entry.meta.quantFormat,
            byteOffset: entry.meta.byteOffset + firstBytes,
            byteLength: secondBytes,
            shardName: entry.meta.shardName
          )
          table[firstName] = (
            .fileSlice(fileIndex: entry.fileIndex, rawName: rawName, byteSubrange: 0..<firstBytes),
            firstMeta
          )
          table[secondName] = (
            .fileSlice(
              fileIndex: entry.fileIndex,
              rawName: rawName,
              byteSubrange: firstBytes..<(firstBytes + secondBytes)
            ),
            secondMeta
          )
        }

        switch suffix {
        case "hc_attn_down_inject.weight":
          try registerRowSplit(
            firstName: "\(prefix).attn_hyper_connection.input_mix_weight_down.weight",
            firstRows: hcLowrank,
            secondName: "\(prefix).attn_hyper_connection.block_inject_weight.weight",
            secondRows: hcCount
          )
        case "hc_ffn_down_inject.weight":
          try registerRowSplit(
            firstName: "\(prefix).mlp_hyper_connection.input_mix_weight_down.weight",
            firstRows: hcLowrank,
            secondName: "\(prefix).mlp_hyper_connection.block_inject_weight.weight",
            secondRows: hcCount
          )
        case "attn_qkv_gate.weight":
          try registerRowSplit(
            firstName: "\(prefix).linear_attn.in_proj_qkv.weight",
            firstRows: ssmQKVDim,
            secondName: "\(prefix).linear_attn.in_proj_z.weight",
            secondRows: ssmValDim
          )
        case "ssm_beta_alpha.weight":
          try registerRowSplit(
            firstName: "\(prefix).linear_attn.in_proj_b.weight",
            firstRows: ssmVHeads,
            secondName: "\(prefix).linear_attn.in_proj_a.weight",
            secondRows: ssmVHeads
          )
        case "indexer.q_proj.weight":
          // indexer.q_proj + indexer.k_proj を連結した仮想 index_qk_proj.weight を登録する
          let kRaw = "blk.\(layerIdx).indexer.k_proj.weight"
          if let kEntry = rawEntriesByName[kRaw],
            entry.meta.quantFormat == kEntry.meta.quantFormat,
            entry.meta.shape.rank == 2,
            kEntry.meta.shape.rank == 2,
            entry.meta.shape.dimensions[1] == kEntry.meta.shape.dimensions[1]
          {
            let totalRows = entry.meta.shape.dimensions[0] + kEntry.meta.shape.dimensions[0]
            let cols = entry.meta.shape.dimensions[1]
            let fusedName = "\(prefix).self_attn.indexer.index_qk_proj.weight"
            let fusedMeta = TensorMetadata(
              name: fusedName,
              shape: try TensorShape([totalRows, cols]),
              quantFormat: entry.meta.quantFormat,
              byteOffset: 0,
              byteLength: entry.meta.byteLength + kEntry.meta.byteLength,
              shardName: entry.meta.shardName
            )
            table[fusedName] = (
              .concatenated([(entry.fileIndex, rawName), (kEntry.fileIndex, kRaw)]),
              fusedMeta
            )
          }
        default:
          break
        }
      }

      // 2. GGUF メタデータ内の PLE N-gram ハッシュ定数配列を論理 Int64 テンソルとして公開する
      let pleLayerIndices =
        mergedMeta["\(arch).ple.layers"]?.int64ArrayValue?.map(Int.init) ?? [1]
      if let mults = mergedMeta["\(arch).ple.layer_multipliers"]?.int64ArrayValue,
        let vocabs = mergedMeta["\(arch).ple.head_vocab_sizes"]?.int64ArrayValue,
        let offsets = mergedMeta["\(arch).ple.head_offsets"]?.int64ArrayValue
      {
        func encodeInt64Tensor(_ name: String, _ values: [Int64]) throws {
          var bytes = Data()
          bytes.reserveCapacity(values.count * 8)
          for v in values {
            var le = v.littleEndian
            withUnsafeBytes(of: &le) { bytes.append(contentsOf: $0) }
          }
          let meta = TensorMetadata(
            name: name,
            shape: try TensorShape([values.count]),
            quantFormat: .none(.int64),
            byteOffset: 0,
            byteLength: bytes.count
          )
          table[name] = (.syntheticData(bytes), meta)
        }
        for pleLayer in pleLayerIndices {
          let embPrefix = "model.language_model.layers.\(pleLayer).ple.ple_embedding"
          try encodeInt64Tensor("\(embPrefix).layer_multipliers", mults)
          try encodeInt64Tensor("\(embPrefix).ngram_heads_vocab_sizes", vocabs)
          try encodeInt64Tensor("\(embPrefix).ngram_heads_offsets", offsets)
        }
      }
    }

    self.files = loadedFiles
    self.metadata = mergedMeta
    self.lookupTable = table
    self.tensorNames = table.keys.sorted()
  }

  public convenience init(url: URL, pleURL: URL? = nil, mapQwen4Names: Bool = true) throws {
    var urls = [url]
    if let pleURL {
      urls.append(pleURL)
    }
    try self.init(urls: urls, mapQwen4Names: mapQwen4Names)
  }

  public var architecture: String? {
    metadata["general.architecture"]?.stringValue
  }

  public func metadata(for name: String) -> TensorMetadata? {
    lookupTable[name]?.meta
  }

  public func withTensorBytes<R>(
    for name: String,
    _ body: (UnsafeRawBufferPointer) throws -> R
  ) throws -> R {
    guard let entry = lookupTable[name] else {
      throw WeightsError.tensorNotFound(name)
    }
    switch entry.source {
    case .fileSlice(let fileIndex, let rawName, let subrange):
      return try files[fileIndex].withTensorBytes(for: rawName) { fullRaw in
        guard let subrange else {
          return try body(fullRaw)
        }
        let slice = UnsafeRawBufferPointer(rebasing: fullRaw[subrange])
        return try body(slice)
      }

    case .concatenated(let parts):
      var combined = Data()
      combined.reserveCapacity(entry.meta.byteLength)
      for (fileIndex, rawName) in parts {
        try files[fileIndex].withTensorBytes(for: rawName) { raw in
          if let base = raw.baseAddress {
            combined.append(base.assumingMemoryBound(to: UInt8.self), count: raw.count)
          }
        }
      }
      return try combined.withUnsafeBytes(body)

    case .syntheticData(let data):
      return try data.withUnsafeBytes(body)
    }
  }

  public var supportsDirectTensorRead: Bool {
    MappedFile.supportsDirectRead
  }

  public func readTensorChunkDirect(
    for name: String,
    offset: Int,
    into destination: UnsafeMutableRawPointer,
    count: Int
  ) -> Bool {
    guard let entry = lookupTable[name], offset >= 0, count >= 0,
      offset + count <= entry.meta.byteLength
    else {
      return false
    }
    switch entry.source {
    case .fileSlice(let fileIndex, let rawName, let subrange):
      let baseOffset = subrange?.lowerBound ?? 0
      return files[fileIndex].readTensorChunkDirect(
        for: rawName,
        offset: baseOffset + offset,
        into: destination,
        count: count
      )
    case .concatenated, .syntheticData:
      return false
    }
  }

  public func hostMappedSlice(for name: String) -> HostMappedSlice? {
    guard let entry = lookupTable[name] else { return nil }
    switch entry.source {
    case .fileSlice(let fileIndex, let rawName, let subrange):
      return files[fileIndex].hostMappedSlice(for: rawName, byteSubrange: subrange)
    case .concatenated, .syntheticData:
      return nil
    }
  }

  @discardableResult
  public func prefetchTensors(
    _ names: [String],
    maxBytes: Int? = nil,
    isCancelled: @Sendable () -> Bool = { false }
  ) -> Int {
    let limit = maxBytes ?? Int.max
    guard limit > 0, !names.isEmpty else { return 0 }

    var rangesByFile: [Int: [Range<Int>]] = [:]
    var fileOrder: [Int] = []
    var accumulated = 0

    for name in names {
      if accumulated >= limit || isCancelled() {
        break
      }
      guard let entry = lookupTable[name] else { continue }
      switch entry.source {
      case .fileSlice(let fileIndex, let rawName, let subrange):
        guard let rawMeta = files[fileIndex].metadata(for: rawName) else { continue }
        let start = rawMeta.byteOffset + (subrange?.lowerBound ?? 0)
        let fullLen = subrange?.count ?? rawMeta.byteLength
        let clampedLen = min(fullLen, limit - accumulated)
        guard clampedLen > 0 else { continue }
        if rangesByFile[fileIndex] == nil {
          fileOrder.append(fileIndex)
        }
        rangesByFile[fileIndex, default: []].append(start..<(start + clampedLen))
        accumulated += clampedLen

      case .concatenated(let parts):
        for (fileIndex, rawName) in parts {
          if accumulated >= limit { break }
          guard let rawMeta = files[fileIndex].metadata(for: rawName) else { continue }
          let clampedLen = min(rawMeta.byteLength, limit - accumulated)
          guard clampedLen > 0 else { continue }
          if rangesByFile[fileIndex] == nil {
            fileOrder.append(fileIndex)
          }
          rangesByFile[fileIndex, default: []].append(
            rawMeta.byteOffset..<(rawMeta.byteOffset + clampedLen)
          )
          accumulated += clampedLen
        }

      case .syntheticData:
        continue
      }
    }

    var total = 0
    for fileIndex in fileOrder {
      if isCancelled() { break }
      guard let ranges = rangesByFile[fileIndex], !ranges.isEmpty else { continue }
      total += files[fileIndex].prefetchRanges(ranges, isCancelled: isCancelled)
    }
    return total
  }

  private static func normalizedShape(
    forLogicalName name: String,
    rawShape: TensorShape
  ) -> TensorShape {
    // GGUF の 2D Conv1D 重み [C, K] を Safetensors 規約の [C, 1, K] へ正規化する
    if name.hasSuffix(".linear_attn.conv1d.weight") || name.hasSuffix(".ple.conv1d.weight"),
      rawShape.rank == 2,
      let normalized = try? TensorShape([rawShape.dimensions[0], 1, rawShape.dimensions[1]])
    {
      return normalized
    }
    // GGUF の 1D shared_expert_gate [H] を [1, H] へ正規化する
    if name.hasSuffix(".mlp.shared_expert_gate.weight"),
      rawShape.rank == 1,
      let normalized = try? TensorShape([1, rawShape.dimensions[0]])
    {
      return normalized
    }
    return rawShape
  }
}
