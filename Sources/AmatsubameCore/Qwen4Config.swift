import Foundation

public enum Qwen4LayerType: String, Sendable, Hashable, Codable {
  case linearAttention = "linear_attention"
  case fullAttention = "full_attention"
}

public struct Qwen4RoPEParameters: Sendable, Hashable, Codable {
  public let mropeInterleaved: Bool
  public let mropeSection: [Int]
  public let partialRotaryFactor: Double
  public let ropeTheta: Double
  public let ropeType: String

  enum CodingKeys: String, CodingKey {
    case mropeInterleaved = "mrope_interleaved"
    case mropeSection = "mrope_section"
    case partialRotaryFactor = "partial_rotary_factor"
    case ropeTheta = "rope_theta"
    case ropeType = "rope_type"
  }

  public init(
    mropeInterleaved: Bool = true,
    mropeSection: [Int],
    partialRotaryFactor: Double,
    ropeTheta: Double,
    ropeType: String = "default"
  ) {
    self.mropeInterleaved = mropeInterleaved
    self.mropeSection = mropeSection
    self.partialRotaryFactor = partialRotaryFactor
    self.ropeTheta = ropeTheta
    self.ropeType = ropeType
  }
}

public struct Qwen4MTPConfig: Sendable, Hashable, Codable {
  public let hybrid: Bool
  public let layerTypes: [Qwen4LayerType]
  public let numHiddenLayers: Int
  public let ropeTheta: Double

  enum CodingKeys: String, CodingKey {
    case hybrid
    case layerTypes = "layer_types"
    case numHiddenLayers = "num_hidden_layers"
    case ropeTheta = "rope_theta"
  }

  public init(
    hybrid: Bool = true,
    layerTypes: [Qwen4LayerType],
    numHiddenLayers: Int,
    ropeTheta: Double
  ) {
    self.hybrid = hybrid
    self.layerTypes = layerTypes
    self.numHiddenLayers = numHiddenLayers
    self.ropeTheta = ropeTheta
  }
}

// Qwen/Qwen4-35B-A3B の公式 config.json（text_config）を厳密に表現する設定型。
// {"text_config": ...} 形式とテキスト単体 JSON の両方をデコードできる。
public struct Qwen4Config: Sendable, Hashable, Codable {
  public let modelType: String
  public let hiddenSize: Int
  public let numHiddenLayers: Int
  public let layerTypes: [Qwen4LayerType]
  public let fullAttentionInterval: Int
  public let vocabSize: Int
  public let maxPositionEmbeddings: Int
  public let rmsNormEps: Double
  public let tieWordEmbeddings: Bool
  public let bosTokenId: Int?
  public let eosTokenId: Int?
  public let padTokenId: Int?

  // Hyper-Connections（4 ストリーム残差接続）
  public let hcCount: Int
  public let hcLowrank: Int

  // Qwen Sparse Attention（full_attention 層）
  public let numAttentionHeads: Int
  public let numKeyValueHeads: Int
  public let headDim: Int
  public let partialRotaryFactor: Double
  public let outputGateType: String
  public let ropeParameters: Qwen4RoPEParameters
  public let indexerBudget: Int
  public let indexerCompressRatio: Int
  public let indexerHeadDim: Int
  public let indexerKVHeads: Int
  public let indexerNHeads: Int

  // GatedDeltaNet（linear_attention 層）
  public let linearConvKernelDim: Int
  public let linearKeyHeadDim: Int
  public let linearNumKeyHeads: Int
  public let linearNumValueHeads: Int
  public let linearValueHeadDim: Int
  public let mambaSSMDtype: String

  // MoE
  public let numExperts: Int
  public let numExpertsPerTok: Int
  public let moeIntermediateSize: Int
  public let sharedExpertIntermediateSize: Int

  // Engram / PLE（Per-Layer Embedding）
  // 公式 config.json の ple_layer_ids は 1-based（[2] -> 実テンソルは layers.1.ple）
  public let pleLayerIds: [Int]
  public let pleEmbedDim: Int
  public let pleConvKernelSize: Int
  public let ngramSize: Int
  public let ngramVocabSizeBase: Int
  public let headsPerNgram: Int
  public let splitNgramParts: Int
  public let makeNgramVocabSizeDivisibleBy: Int

  // MTP（Multi-Token Prediction）
  public let mtp: Qwen4MTPConfig?

  enum CodingKeys: String, CodingKey {
    case modelType = "model_type"
    case hiddenSize = "hidden_size"
    case numHiddenLayers = "num_hidden_layers"
    case layerTypes = "layer_types"
    case fullAttentionInterval = "full_attention_interval"
    case vocabSize = "vocab_size"
    case maxPositionEmbeddings = "max_position_embeddings"
    case rmsNormEps = "rms_norm_eps"
    case tieWordEmbeddings = "tie_word_embeddings"
    case bosTokenId = "bos_token_id"
    case eosTokenId = "eos_token_id"
    case padTokenId = "pad_token_id"
    case hcCount = "hc_count"
    case hcLowrank = "hc_lowrank"
    case numAttentionHeads = "num_attention_heads"
    case numKeyValueHeads = "num_key_value_heads"
    case headDim = "head_dim"
    case partialRotaryFactor = "partial_rotary_factor"
    case outputGateType = "output_gate_type"
    case ropeParameters = "rope_parameters"
    case indexerBudget = "indexer_budget"
    case indexerCompressRatio = "indexer_compress_ratio"
    case indexerHeadDim = "indexer_head_dim"
    case indexerKVHeads = "indexer_kv_heads"
    case indexerNHeads = "indexer_n_heads"
    case linearConvKernelDim = "linear_conv_kernel_dim"
    case linearKeyHeadDim = "linear_key_head_dim"
    case linearNumKeyHeads = "linear_num_key_heads"
    case linearNumValueHeads = "linear_num_value_heads"
    case linearValueHeadDim = "linear_value_head_dim"
    case mambaSSMDtype = "mamba_ssm_dtype"
    case numExperts = "num_experts"
    case numExpertsPerTok = "num_experts_per_tok"
    case moeIntermediateSize = "moe_intermediate_size"
    case sharedExpertIntermediateSize = "shared_expert_intermediate_size"
    case pleLayerIds = "ple_layer_ids"
    case pleEmbedDim = "ple_embed_dim"
    case pleConvKernelSize = "ple_conv_kernel_size"
    case ngramSize = "ngram_size"
    case ngramVocabSizeBase = "ngram_vocab_size_base"
    case headsPerNgram = "heads_per_ngram"
    case splitNgramParts = "split_ngram_parts"
    case makeNgramVocabSizeDivisibleBy = "make_ngram_vocab_size_divisible_by"
    case mtp
  }

  private struct RootWrapper: Decodable {
    let textConfig: Qwen4Config

    enum CodingKeys: String, CodingKey {
      case textConfig = "text_config"
    }
  }

  public static func decode(from data: Data) throws -> Qwen4Config {
    let decoder = JSONDecoder()
    let config: Qwen4Config
    if let wrapper = try? decoder.decode(RootWrapper.self, from: data) {
      config = wrapper.textConfig
    } else {
      config = try decoder.decode(Qwen4Config.self, from: data)
    }
    try config.validate()
    return config
  }

  // MARK: - 派生寸法（Safetensors 実テンソル形状と一致）

  public var hyperConnectionWidth: Int {
    hcCount * hiddenSize
  }

  public var rotaryDim: Int {
    Int((Double(headDim) * partialRotaryFactor).rounded())
  }

  public var gqaGroupSize: Int {
    numAttentionHeads / numKeyValueHeads
  }

  public var linearKeyDim: Int {
    linearNumKeyHeads * linearKeyHeadDim
  }

  public var linearValueDim: Int {
    linearNumValueHeads * linearValueHeadDim
  }

  public var linearQKVDim: Int {
    linearKeyDim * 2 + linearValueDim
  }

  public var indexerQKDim: Int {
    (indexerNHeads + indexerKVHeads) * indexerHeadDim
  }

  // 公式 config.json の ple_layer_ids（1-based）を 0-based の層番号に変換する。
  public var zeroBasedPLELayerIndices: [Int] {
    pleLayerIds.map { $0 - 1 }
  }

  public var fullAttentionLayerIndices: [Int] {
    layerTypes.enumerated().compactMap { $0.element == .fullAttention ? $0.offset : nil }
  }

  public var linearAttentionLayerIndices: [Int] {
    layerTypes.enumerated().compactMap { $0.element == .linearAttention ? $0.offset : nil }
  }

  // GatedDeltaNet の 1 層あたり SSM 再帰状態バイト数（通常 float32: 4B）
  public var ssmStateBytesPerLayer: Int {
    let dtypeBytes = mambaSSMDtype == "float32" ? 4 : 2
    return linearNumValueHeads * linearKeyHeadDim * linearValueHeadDim * dtypeBytes
  }

  public func validate() throws {
    guard hiddenSize > 0 else {
      throw AmatsubameError.invalidConfiguration("hidden_size must be positive.")
    }
    guard numHiddenLayers > 0 else {
      throw AmatsubameError.invalidConfiguration("num_hidden_layers must be positive.")
    }
    guard layerTypes.count == numHiddenLayers else {
      throw AmatsubameError.invalidConfiguration(
        "layer_types count \(layerTypes.count) != num_hidden_layers \(numHiddenLayers)."
      )
    }
    guard vocabSize > 0 else {
      throw AmatsubameError.invalidConfiguration("vocab_size must be positive.")
    }
    guard rmsNormEps > 0 else {
      throw AmatsubameError.invalidConfiguration("rms_norm_eps must be positive.")
    }
    guard hcCount > 0, hcLowrank > 0 else {
      throw AmatsubameError.invalidConfiguration("hc_count and hc_lowrank must be positive.")
    }
    guard numAttentionHeads > 0, numKeyValueHeads > 0,
      numAttentionHeads % numKeyValueHeads == 0
    else {
      throw AmatsubameError.invalidConfiguration(
        "num_attention_heads \(numAttentionHeads) not divisible by \(numKeyValueHeads)."
      )
    }
    guard headDim > 0 else {
      throw AmatsubameError.invalidConfiguration("head_dim must be positive.")
    }
    guard partialRotaryFactor > 0, partialRotaryFactor <= 1.0,
      rotaryDim > 0, rotaryDim % 2 == 0
    else {
      throw AmatsubameError.invalidConfiguration(
        "partial_rotary_factor \(partialRotaryFactor) yields invalid rotary_dim \(rotaryDim)."
      )
    }
    if !ropeParameters.mropeSection.isEmpty {
      let sectionPairs = ropeParameters.mropeSection.reduce(0, +)
      guard sectionPairs * 2 == rotaryDim else {
        throw AmatsubameError.invalidConfiguration(
          "2 * sum(mrope_section) \(sectionPairs * 2) != rotary_dim \(rotaryDim)."
        )
      }
    }
    guard linearNumKeyHeads > 0, linearNumValueHeads > 0,
      linearNumValueHeads % linearNumKeyHeads == 0
    else {
      throw AmatsubameError.invalidConfiguration(
        "linear_num_value_heads must be divisible by linear_num_key_heads."
      )
    }
    guard numExperts > 0, numExpertsPerTok > 0, numExpertsPerTok <= numExperts else {
      throw AmatsubameError.invalidConfiguration(
        "num_experts_per_tok (\(numExpertsPerTok)) must be in 1...\(numExperts)."
      )
    }
    for layerId in pleLayerIds {
      guard layerId >= 1 && layerId <= numHiddenLayers else {
        throw AmatsubameError.invalidConfiguration(
          "ple_layer_ids entry \(layerId) is out of 1...\(numHiddenLayers)."
        )
      }
    }
    if let mtp {
      guard mtp.numHiddenLayers == mtp.layerTypes.count else {
        throw AmatsubameError.invalidConfiguration(
          "mtp.layer_types count must match mtp.num_hidden_layers."
        )
      }
    }
  }

  // Tier 1 / Tier 2 テスト用の極小 Qwen4 互換モデル設定（3:1 Hybrid + HC + MoE + PLE）
  public static func tinyReference() -> Qwen4Config {
    Qwen4Config(
      modelType: "qwen4_moe_text",
      hiddenSize: 64,
      numHiddenLayers: 4,
      layerTypes: [.linearAttention, .linearAttention, .linearAttention, .fullAttention],
      fullAttentionInterval: 4,
      vocabSize: 256,
      maxPositionEmbeddings: 1024,
      rmsNormEps: 1e-6,
      tieWordEmbeddings: false,
      bosTokenId: 1,
      eosTokenId: 2,
      padTokenId: 0,
      hcCount: 4,
      hcLowrank: 16,
      numAttentionHeads: 4,
      numKeyValueHeads: 2,
      headDim: 32,
      partialRotaryFactor: 0.5,
      outputGateType: "sigmoid",
      ropeParameters: Qwen4RoPEParameters(
        mropeInterleaved: true,
        mropeSection: [3, 3, 2],
        partialRotaryFactor: 0.5,
        ropeTheta: 10_000,
        ropeType: "default"
      ),
      indexerBudget: 32,
      indexerCompressRatio: 2,
      indexerHeadDim: 16,
      indexerKVHeads: 1,
      indexerNHeads: 2,
      linearConvKernelDim: 4,
      linearKeyHeadDim: 16,
      linearNumKeyHeads: 2,
      linearNumValueHeads: 4,
      linearValueHeadDim: 16,
      mambaSSMDtype: "float32",
      numExperts: 8,
      numExpertsPerTok: 2,
      moeIntermediateSize: 32,
      sharedExpertIntermediateSize: 32,
      pleLayerIds: [2],
      pleEmbedDim: 64,
      pleConvKernelSize: 4,
      ngramSize: 3,
      ngramVocabSizeBase: 1024,
      headsPerNgram: 4,
      splitNgramParts: 2,
      makeNgramVocabSizeDivisibleBy: 16,
      mtp: Qwen4MTPConfig(
        hybrid: true,
        layerTypes: [.fullAttention],
        numHiddenLayers: 1,
        ropeTheta: 10_000
      )
    )
  }
}
