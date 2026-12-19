import AmatsubameCore
import Foundation
import Testing

@Suite("Qwen4Config のデコードと不変条件検証")
struct Qwen4ConfigTests {
  // 公式 Qwen/Qwen4-35B-A3B の config.json 構造スナップショット（外部通信なしの Tier 1 検証用）
  private static let officialQwen4JSON = """
    {
      "architectures": ["Qwen4MoeForConditionalGeneration"],
      "model_type": "qwen4_moe",
      "text_config": {
        "bos_token_id": 248044,
        "eos_token_id": 248044,
        "full_attention_interval": 4,
        "hc_count": 4,
        "hc_lowrank": 256,
        "head_dim": 256,
        "heads_per_ngram": 8,
        "hidden_size": 2048,
        "indexer_budget": 2048,
        "indexer_compress_ratio": 4,
        "indexer_head_dim": 128,
        "indexer_kv_heads": 1,
        "indexer_n_heads": 4,
        "layer_types": [
          "linear_attention", "linear_attention", "linear_attention", "full_attention",
          "linear_attention", "linear_attention", "linear_attention", "full_attention",
          "linear_attention", "linear_attention", "linear_attention", "full_attention",
          "linear_attention", "linear_attention", "linear_attention", "full_attention",
          "linear_attention", "linear_attention", "linear_attention", "full_attention",
          "linear_attention", "linear_attention", "linear_attention", "full_attention",
          "linear_attention", "linear_attention", "linear_attention", "full_attention",
          "linear_attention", "linear_attention", "linear_attention", "full_attention",
          "linear_attention", "linear_attention", "linear_attention", "full_attention",
          "linear_attention", "linear_attention", "linear_attention", "full_attention"
        ],
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 128,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_value_head_dim": 128,
        "make_ngram_vocab_size_divisible_by": 512,
        "mamba_ssm_dtype": "float32",
        "max_position_embeddings": 1048576,
        "model_type": "qwen4_moe_text",
        "moe_intermediate_size": 512,
        "mtp": {
          "hybrid": true,
          "layer_types": ["full_attention"],
          "num_hidden_layers": 1,
          "rope_theta": 10000000
        },
        "ngram_size": 3,
        "ngram_vocab_size_base": 10000000,
        "num_attention_heads": 16,
        "num_experts": 256,
        "num_experts_per_tok": 8,
        "num_hidden_layers": 40,
        "num_key_value_heads": 2,
        "output_gate_type": "sigmoid",
        "pad_token_id": null,
        "partial_rotary_factor": 0.25,
        "ple_conv_kernel_size": 4,
        "ple_embed_dim": 2048,
        "ple_layer_ids": [2],
        "rms_norm_eps": 1e-06,
        "rope_parameters": {
          "mrope_interleaved": true,
          "mrope_section": [11, 11, 10],
          "partial_rotary_factor": 0.25,
          "rope_theta": 10000000,
          "rope_type": "default"
        },
        "shared_expert_intermediate_size": 512,
        "split_ngram_parts": 128,
        "tie_word_embeddings": false,
        "vocab_size": 248320
      }
    }
    """

  @Test("公式 Qwen4-35B-A3B config.json をデコードでき派生寸法が実テンソル形状と一致する")
  func decodeOfficialConfig() throws {
    let data = Data(Self.officialQwen4JSON.utf8)
    let config = try Qwen4Config.decode(from: data)

    #expect(config.hiddenSize == 2048)
    #expect(config.numHiddenLayers == 40)
    #expect(config.linearAttentionLayerIndices.count == 30)
    #expect(config.fullAttentionLayerIndices == [3, 7, 11, 15, 19, 23, 27, 31, 35, 39])
    #expect(config.hyperConnectionWidth == 8192)
    #expect(config.rotaryDim == 64)
    #expect(config.gqaGroupSize == 8)
    #expect(config.linearQKVDim == 8192)
    #expect(config.linearValueDim == 4096)
    #expect(config.indexerQKDim == 640)
    #expect(config.zeroBasedPLELayerIndices == [1])
    #expect(config.ssmStateBytesPerLayer == 2_097_152)
    #expect(config.mtp?.numHiddenLayers == 1)
  }

  @Test("Tiny Qwen4 リファレンス設定が有効で JSON 往復できる")
  func tinyReferenceRoundTrip() throws {
    let tiny = Qwen4Config.tinyReference()
    try tiny.validate()

    let encoded = try JSONEncoder().encode(tiny)
    let decoded = try Qwen4Config.decode(from: encoded)
    #expect(decoded == tiny)
    #expect(decoded.zeroBasedPLELayerIndices == [1])
    #expect(decoded.fullAttentionLayerIndices == [3])
  }

  @Test("不正な layer_types 数はバリデーションで拒否される")
  func invalidLayerTypesCountThrows() throws {
    let tiny = Qwen4Config.tinyReference()
    var jsonObject = try #require(
      try JSONSerialization.jsonObject(with: JSONEncoder().encode(tiny)) as? [String: Any]
    )
    jsonObject["num_hidden_layers"] = 5
    let mutated = try JSONSerialization.data(withJSONObject: jsonObject)

    #expect(throws: AmatsubameError.self) {
      _ = try Qwen4Config.decode(from: mutated)
    }
  }

  @Test("範囲外の ple_layer_ids や不正な GQA ヘッド比は拒否される")
  func invalidPLEAndGQAThrow() throws {
    let tiny = Qwen4Config.tinyReference()
    let baseData = try JSONEncoder().encode(tiny)

    var badPLE = try #require(
      try JSONSerialization.jsonObject(with: baseData) as? [String: Any]
    )
    badPLE["ple_layer_ids"] = [0]
    #expect(throws: AmatsubameError.self) {
      _ = try Qwen4Config.decode(from: try JSONSerialization.data(withJSONObject: badPLE))
    }

    var badGQA = try #require(
      try JSONSerialization.jsonObject(with: baseData) as? [String: Any]
    )
    badGQA["num_key_value_heads"] = 3
    #expect(throws: AmatsubameError.self) {
      _ = try Qwen4Config.decode(from: try JSONSerialization.data(withJSONObject: badGQA))
    }

    var badExperts = try #require(
      try JSONSerialization.jsonObject(with: baseData) as? [String: Any]
    )
    badExperts["num_experts_per_tok"] = 16
    #expect(throws: AmatsubameError.self) {
      _ = try Qwen4Config.decode(from: try JSONSerialization.data(withJSONObject: badExperts))
    }
  }
}
