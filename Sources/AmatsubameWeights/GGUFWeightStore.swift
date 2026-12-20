import AmatsubameCore
import Foundation

// unsloth/Qwen4-35B-A3B-GGUF の実ヘッダから確認したテンソル名を
// AmatsubameModel の論理テンソル名へ正規化するマッパー。
public enum Qwen4GGUFNameMapper {
  public static func canonicalName(forGGUFName rawName: String) -> String {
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
    let prefix = "model.language_model.layers.\(layerIdx)"

    switch suffix {
    case "hc_attn_norm.weight": return "\(prefix).attn_hyper_connection.hc_norm.weight"
    case "hc_attn_up.weight": return "\(prefix).attn_hyper_connection.input_mix_weight_up.weight"
    case "hc_ffn_norm.weight": return "\(prefix).mlp_hyper_connection.hc_norm.weight"
    case "hc_ffn_up.weight": return "\(prefix).mlp_hyper_connection.input_mix_weight_up.weight"
    case "attn_q.weight": return "\(prefix).self_attn.q_proj.weight"
    case "attn_k.weight": return "\(prefix).self_attn.k_proj.weight"
    case "attn_v.weight": return "\(prefix).self_attn.v_proj.weight"
    case "attn_output.weight": return "\(prefix).self_attn.o_proj.weight"
    case "attn_q_norm.weight": return "\(prefix).self_attn.q_norm.weight"
    case "attn_k_norm.weight": return "\(prefix).self_attn.k_norm.weight"
    case "ssm_conv1d.weight": return "\(prefix).linear_attn.conv1d.weight"
    case "ssm_dt.bias": return "\(prefix).linear_attn.dt_bias"
    case "ssm_a": return "\(prefix).linear_attn.A_log"
    case "ssm_norm.weight": return "\(prefix).linear_attn.norm.weight"
    case "ssm_out.weight": return "\(prefix).linear_attn.out_proj.weight"
    case "ffn_gate_inp.weight": return "\(prefix).mlp.gate.weight"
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
      // プレフィックス付きの明確な論理名で保持する。
      return "\(prefix).gguf.\(suffix)"
    }
  }
}

// 1 つ以上の GGUF ファイル（分割 GGUF や別添 --ple Engram ファイルを含む）を統合する WeightStore。
public final class GGUFWeightStore: WeightStore {
  public let files: [GGUFFile]
  public let tensorNames: [String]
  public let metadata: [String: GGUFMetadataValue]

  private let lookupTable: [String: (fileIndex: Int, rawName: String, meta: TensorMetadata)]

  public init(urls: [URL], mapQwen4Names: Bool = true) throws {
    guard !urls.isEmpty else {
      throw WeightsError.noWeightsFound(path: "<empty GGUF file list>")
    }
    var loadedFiles: [GGUFFile] = []
    loadedFiles.reserveCapacity(urls.count)
    var mergedMeta: [String: GGUFMetadataValue] = [:]
    var table: [String: (Int, String, TensorMetadata)] = [:]

    for (fileIndex, url) in urls.enumerated() {
      let file = try GGUFFile(contentsOf: url)
      loadedFiles.append(file)
      for (k, v) in file.metadata where mergedMeta[k] == nil {
        mergedMeta[k] = v
      }
      for rawName in file.tensorNames {
        guard let rawMeta = file.metadata(for: rawName) else { continue }
        let logicalName =
          mapQwen4Names ? Qwen4GGUFNameMapper.canonicalName(forGGUFName: rawName) : rawName
        let normalizedMeta = TensorMetadata(
          name: logicalName,
          shape: rawMeta.shape,
          quantFormat: rawMeta.quantFormat,
          byteOffset: rawMeta.byteOffset,
          byteLength: rawMeta.byteLength,
          shardName: rawMeta.shardName
        )
        table[logicalName] = (fileIndex, rawName, normalizedMeta)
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
    return try files[entry.fileIndex].withTensorBytes(for: entry.rawName, body)
  }
}
