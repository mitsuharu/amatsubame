import AmatsubameCore
import Foundation

// GGUF メタデータ（qwen4moe.* 等）から Qwen4Config を再構成するエクストラクタ。
// 実モデル GGUF に config.json が同梱されていない場合でも推論・ベンチマーク設定を復元できる。
public enum GGUFConfigExtractor {
  private struct RawConfigPayload: Encodable {
    let modelType: String
    let hiddenSize: Int
    let numHiddenLayers: Int
    let layerTypes: [String]
    let fullAttentionInterval: Int
    let vocabSize: Int
    let maxPositionEmbeddings: Int
    let rmsNormEps: Double
    let tieWordEmbeddings: Bool
    let bosTokenId: Int?
    let eosTokenId: Int?
    let padTokenId: Int?
    let hcCount: Int
    let hcLowrank: Int
    let numAttentionHeads: Int
    let numKeyValueHeads: Int
    let headDim: Int
    let partialRotaryFactor: Double
    let outputGateType: String
    let ropeParameters: Qwen4RoPEParameters
    let indexerBudget: Int
    let indexerCompressRatio: Int
    let indexerHeadDim: Int
    let indexerKVHeads: Int
    let indexerNHeads: Int
    let linearConvKernelDim: Int
    let linearKeyHeadDim: Int
    let linearNumKeyHeads: Int
    let linearNumValueHeads: Int
    let linearValueHeadDim: Int
    let mambaSSMDtype: String
    let numExperts: Int
    let numExpertsPerTok: Int
    let moeIntermediateSize: Int
    let sharedExpertIntermediateSize: Int
    let pleLayerIds: [Int]
    let pleEmbedDim: Int
    let pleConvKernelSize: Int
    let ngramSize: Int
    let ngramVocabSizeBase: Int
    let headsPerNgram: Int
    let splitNgramParts: Int
    let makeNgramVocabSizeDivisibleBy: Int
    let mtp: Qwen4MTPConfig?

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
  }

  public static func extract(from store: GGUFWeightStore) throws -> Qwen4Config {
    let meta = store.metadata
    let arch = store.architecture ?? "qwen4moe"

    func intValue(_ keys: [String], default fallback: Int) -> Int {
      for key in keys {
        if let v = meta[key] {
          switch v {
          case .uint32(let x): return Int(x)
          case .int32(let x): return Int(x)
          case .uint64(let x): return Int(x)
          case .int64(let x): return Int(x)
          case .uint16(let x): return Int(x)
          case .int16(let x): return Int(x)
          case .uint8(let x): return Int(x)
          case .int8(let x): return Int(x)
          default: break
          }
        }
      }
      return fallback
    }

    func doubleValue(_ keys: [String], default fallback: Double) -> Double {
      for key in keys {
        if let v = meta[key] {
          switch v {
          case .float32(let x): return Double(x)
          case .float64(let x): return x
          case .uint32(let x): return Double(x)
          case .int32(let x): return Double(x)
          default: break
          }
        }
      }
      return fallback
    }

    let hiddenSize = intValue(["\(arch).embedding_length"], default: 2048)
    let totalBlockCount = intValue(["\(arch).block_count"], default: 40)
    let nextnLayers = intValue(["\(arch).nextn_predict_layers"], default: 0)
    let numLayers = max(1, totalBlockCount - nextnLayers)
    let fullAttnInterval = max(1, intValue(["\(arch).full_attention_interval"], default: 4))
    let vocabSizeFromTensor = store.metadata(for: "model.language_model.embed_tokens.weight")?
      .shape.dimensions.first
    let vocabSize = intValue(
      ["\(arch).vocab_size"],
      default: vocabSizeFromTensor ?? 248_320
    )
    let maxPos = intValue(["\(arch).context_length"], default: 1_048_576)
    let rmsEps = doubleValue(["\(arch).attention.layer_norm_rms_epsilon"], default: 1e-6)

    let numHeads = intValue(["\(arch).attention.head_count"], default: 16)
    let numKVHeads = intValue(["\(arch).attention.head_count_kv"], default: 2)
    let headDim = intValue(["\(arch).attention.key_length"], default: 256)
    let ropeDim = intValue(["\(arch).rope.dimension_count"], default: headDim / 4)
    let partialRotary = Double(ropeDim) / Double(max(headDim, 1))
    let ropeTheta = doubleValue(["\(arch).rope.freq_base"], default: 10_000_000.0)

    let hcCount = intValue(
      ["\(arch).hyper_connection.count", "\(arch).hc_count", "\(arch).hyper_connection_count"],
      default: 4
    )
    let hcLowrank = intValue(
      ["\(arch).hyper_connection.low_rank", "\(arch).hc_lowrank"],
      default: 256
    )

    let convKernel = intValue(["\(arch).ssm.conv_kernel"], default: 4)
    let linearKeyDim = intValue(["\(arch).ssm.state_size"], default: 128)
    let linearNumKHeads = intValue(["\(arch).ssm.group_count"], default: 16)
    let linearNumVHeads = intValue(["\(arch).ssm.time_step_rank"], default: 32)
    let linearValDim = intValue(["\(arch).ssm.value_head_dim"], default: linearKeyDim)

    let numExperts = intValue(["\(arch).expert_count"], default: 256)
    let topK = intValue(["\(arch).expert_used_count"], default: 8)
    let moeInter = intValue(["\(arch).expert_feed_forward_length"], default: 512)
    let sharedInter = intValue(
      ["\(arch).expert_shared_feed_forward_length"],
      default: moeInter
    )

    let pleEosId = meta["\(arch).ple.eos_token_id"]?.intValue
    let tokEosId = meta["tokenizer.ggml.eos_token_id"]?.intValue
    // PLE セグメント境界に使う eos_token_id（実モデルでは 248044）を優先して設定する。
    let eosId = pleEosId ?? tokEosId ?? 151_645
    let bosId = meta["tokenizer.ggml.bos_token_id"]?.intValue
    let padId = meta["tokenizer.ggml.padding_token_id"]?.intValue

    let layerTypes: [String]
    if let recurrent = meta["\(arch).attention.recurrent_layers"]?.boolArrayValue,
      recurrent.count >= numLayers
    {
      layerTypes = (0..<numLayers).map { idx in
        recurrent[idx] ? "linear_attention" : "full_attention"
      }
    } else {
      layerTypes = (0..<numLayers).map { idx in
        ((idx + 1) % fullAttnInterval == 0) ? "full_attention" : "linear_attention"
      }
    }

    let pleLayerIds: [Int]
    if let zeroBasedPLE = meta["\(arch).ple.layers"]?.int64ArrayValue, !zeroBasedPLE.isEmpty {
      pleLayerIds = zeroBasedPLE.map { Int($0) + 1 }.filter { $0 >= 1 && $0 <= numLayers }
    } else {
      let hasPLE =
        store.metadata(
          for: "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight")
        != nil
      pleLayerIds = (hasPLE && numLayers >= 2) ? [2] : []
    }

    let ngramSize = intValue(["\(arch).ple.ngram_size"], default: 3)
    let headsPerNgram = intValue(["\(arch).ple.heads_per_ngram"], default: 8)
    let pleConvKernel = intValue(["\(arch).ple.conv_kernel"], default: 4)
    let pleHeadDim = intValue(["\(arch).embedding_length_per_layer_input"], default: 128)
    let pleEmbedDim = max(1, (ngramSize - 1) * headsPerNgram * pleHeadDim)

    let indexerBudget = intValue(["\(arch).attention.indexer.top_k"], default: 2048)
    let indexerHeadDim = intValue(["\(arch).attention.indexer.key_length"], default: 128)
    let indexerNHeads = intValue(["\(arch).attention.indexer.head_count"], default: 4)
    let indexerCompressRatio: Int
    if let ratios = meta["\(arch).attention.compress_ratios"]?.int64ArrayValue,
      let nonZero = ratios.first(where: { $0 > 0 })
    {
      indexerCompressRatio = Int(nonZero)
    } else {
      indexerCompressRatio = 4
    }

    let mropeSection: [Int]
    if let sections = meta["\(arch).rope.dimension_sections"]?.int64ArrayValue {
      let trimmed = sections.prefix(3).map(Int.init)
      if trimmed.reduce(0, +) * 2 == ropeDim {
        mropeSection = trimmed
      } else {
        let halfRotary = max(1, ropeDim / 2)
        let basePart = halfRotary / 3
        let rem = halfRotary % 3
        mropeSection = [
          basePart + (rem >= 1 ? 1 : 0),
          basePart + (rem >= 2 ? 1 : 0),
          basePart,
        ]
      }
    } else {
      let halfRotary = max(1, ropeDim / 2)
      let basePart = halfRotary / 3
      let rem = halfRotary % 3
      mropeSection = [
        basePart + (rem >= 1 ? 1 : 0),
        basePart + (rem >= 2 ? 1 : 0),
        basePart,
      ]
    }

    let mtpConfig: Qwen4MTPConfig?
    if nextnLayers > 0 {
      let recurrent = meta["\(arch).attention.recurrent_layers"]?.boolArrayValue
      let mtpLayerTypes: [Qwen4LayerType] = (0..<nextnLayers).map { idx in
        let globalIdx = numLayers + idx
        if let recurrent, globalIdx < recurrent.count {
          return recurrent[globalIdx] ? .linearAttention : .fullAttention
        }
        return .fullAttention
      }
      mtpConfig = Qwen4MTPConfig(
        hybrid: true,
        layerTypes: mtpLayerTypes,
        numHiddenLayers: nextnLayers,
        ropeTheta: ropeTheta
      )
    } else {
      mtpConfig = nil
    }

    let payload = RawConfigPayload(
      modelType: "qwen4_moe_text",
      hiddenSize: hiddenSize,
      numHiddenLayers: numLayers,
      layerTypes: layerTypes,
      fullAttentionInterval: fullAttnInterval,
      vocabSize: vocabSize,
      maxPositionEmbeddings: maxPos,
      rmsNormEps: rmsEps,
      tieWordEmbeddings: false,
      bosTokenId: bosId,
      eosTokenId: eosId,
      padTokenId: padId,
      hcCount: hcCount,
      hcLowrank: hcLowrank,
      numAttentionHeads: numHeads,
      numKeyValueHeads: numKVHeads,
      headDim: headDim,
      partialRotaryFactor: partialRotary,
      outputGateType: "sigmoid",
      ropeParameters: Qwen4RoPEParameters(
        mropeInterleaved: true,
        mropeSection: mropeSection,
        partialRotaryFactor: partialRotary,
        ropeTheta: ropeTheta,
        ropeType: "default"
      ),
      indexerBudget: indexerBudget,
      indexerCompressRatio: indexerCompressRatio,
      indexerHeadDim: indexerHeadDim,
      indexerKVHeads: 1,
      indexerNHeads: indexerNHeads,
      linearConvKernelDim: convKernel,
      linearKeyHeadDim: linearKeyDim,
      linearNumKeyHeads: linearNumKHeads,
      linearNumValueHeads: linearNumVHeads,
      linearValueHeadDim: linearValDim,
      mambaSSMDtype: "float32",
      numExperts: numExperts,
      numExpertsPerTok: topK,
      moeIntermediateSize: moeInter,
      sharedExpertIntermediateSize: sharedInter,
      pleLayerIds: pleLayerIds,
      pleEmbedDim: pleEmbedDim,
      pleConvKernelSize: pleConvKernel,
      ngramSize: ngramSize,
      ngramVocabSizeBase: 10_000_000,
      headsPerNgram: headsPerNgram,
      splitNgramParts: 128,
      makeNgramVocabSizeDivisibleBy: 128,
      mtp: mtpConfig
    )

    let encoded = try JSONEncoder().encode(payload)
    return try Qwen4Config.decode(from: encoded)
  }
}
