import AmatsubameCore
import AmatsubameWeights

/// モデル読み込み前に WeightStore のメタデータのみから算出する VRAM 常駐バイト見積り。
///
/// 層ごとに量子化ビット幅が異なる動的量子化（例: UD-Q4_K_M で前半 `IQ4_XS` / 後半 `Q6_K`）や、
/// 最終ステージ GPU に集中する末尾重み（`lm_head` + `finalMixer` + `MTP`）を正確に把握し、
/// マルチ GPU の層境界決定と単一 GPU オフロードのスラブ数計算に利用する。
public struct Qwen4MemoryProfile: Sendable, Equatable {
  /// 各デコーダ層（`0 ..< numHiddenLayers`）がオーナー GPU の VRAM に常駐する重みバイト数。
  public let layerResidentBytes: [UInt64]
  /// 先頭 GPU（stage 0）に常駐する埋め込み重みバイト数（量子化埋め込みは CPU 常駐のため 0）。
  public let headResidentBytes: UInt64
  /// 最終 GPU（outputBackend）に常駐する末尾重みバイト数（`lm_head` + `finalMixer` + `MTP`）。
  public let tailResidentBytes: UInt64
  /// 1 Expert スラブの最大バイト数（オフロード時のスラブサイズ決定用）。
  public let maxExpertSlabBytes: Int
  /// 全層（MTP 含む）の Expert 重み総バイト数。
  public let totalExpertBytes: UInt64

  public var maxLayerResidentBytes: UInt64 {
    layerResidentBytes.max() ?? 0
  }

  public var totalResidentBytes: UInt64 {
    headResidentBytes + layerResidentBytes.reduce(0, +) + tailResidentBytes
  }

  public init(
    layerResidentBytes: [UInt64],
    headResidentBytes: UInt64,
    tailResidentBytes: UInt64,
    maxExpertSlabBytes: Int,
    totalExpertBytes: UInt64
  ) {
    self.layerResidentBytes = layerResidentBytes
    self.headResidentBytes = headResidentBytes
    self.tailResidentBytes = tailResidentBytes
    self.maxExpertSlabBytes = maxExpertSlabBytes
    self.totalExpertBytes = totalExpertBytes
  }

  public static func measure(config: Qwen4Config, store: any WeightStore) -> Qwen4MemoryProfile {
    measure(
      layerCount: config.numHiddenLayers,
      numExperts: config.numExperts,
      mtpLayerCount: config.mtp?.numHiddenLayers ?? 0,
      store: store
    )
  }

  public static func measure(
    layerCount rawLayerCount: Int,
    numExperts rawNumExperts: Int,
    mtpLayerCount: Int = 0,
    store: any WeightStore
  ) -> Qwen4MemoryProfile {
    let layerCount = max(0, rawLayerCount)
    var layerBytes = [UInt64](repeating: 0, count: layerCount)
    var headBytes: UInt64 = 0
    var tailBytes: UInt64 = 0

    let layerPrefix = "model.language_model.layers."
    for name in store.tensorNames {
      // Engram (PLE 埋め込みテーブル) は常にホスト RAM mmap のみで VRAM に載らない。
      // `.gguf.` は既存分割テンソルと同一データを指す結合仮想エイリアスのため二重計上を避ける。
      if name.contains(".ple.ple_embedding.") || name.contains(".gguf.") {
        continue
      }
      guard let meta = store.metadata(for: name), meta.byteLength > 0 else { continue }
      let bytes = UInt64(meta.byteLength)

      if name == "model.language_model.embed_tokens.weight" {
        // 量子化済み埋め込みは Qwen4Model.init で `.hostQuantized`（CPU 常駐）になる。
        if case .none = meta.quantFormat {
          headBytes &+= bytes
        }
      } else if name == "lm_head.weight"
        || name.hasPrefix("model.language_model.hyper_connection_mixer.")
        || name.hasPrefix("mtp.")
      {
        tailBytes &+= bytes
      } else if name.hasPrefix(layerPrefix) {
        let rest = name.dropFirst(layerPrefix.count)
        if let dot = rest.firstIndex(of: "."),
          let idx = Int(rest[..<dot]),
          idx >= 0, idx < layerCount
        {
          layerBytes[idx] &+= bytes
        }
      }
    }

    var maxSlab = 0
    var totalExperts: UInt64 = 0
    let numExperts = max(1, rawNumExperts)
    var expertPrefixes: [String] = (0..<layerCount).map {
      "model.language_model.layers.\($0).mlp.experts"
    }
    if mtpLayerCount > 0 {
      for i in 0..<mtpLayerCount {
        expertPrefixes.append("mtp.layers.\(i).mlp.experts")
      }
    }
    for prefix in expertPrefixes {
      guard let downMeta = store.metadata(for: "\(prefix).down_proj") else { continue }
      let downSlice = downMeta.byteLength / numExperts
      if let guMeta = store.metadata(for: "\(prefix).gate_up_proj") {
        let guSlice = guMeta.byteLength / numExperts
        maxSlab = max(maxSlab, guSlice + downSlice)
        totalExperts &+= UInt64(guMeta.byteLength + downMeta.byteLength)
      } else if let gMeta = store.metadata(for: "\(prefix).gate_proj"),
        let uMeta = store.metadata(for: "\(prefix).up_proj")
      {
        let gSlice = gMeta.byteLength / numExperts
        let uSlice = uMeta.byteLength / numExperts
        maxSlab = max(maxSlab, gSlice + uSlice + downSlice)
        totalExperts &+= UInt64(gMeta.byteLength + uMeta.byteLength + downMeta.byteLength)
      }
    }

    return Qwen4MemoryProfile(
      layerResidentBytes: layerBytes,
      headResidentBytes: headBytes,
      tailResidentBytes: tailBytes,
      maxExpertSlabBytes: maxSlab,
      totalExpertBytes: totalExperts
    )
  }
}
