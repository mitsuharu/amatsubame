import AmatsubameBackend

import AmatsubameCore

import AmatsubameWeights

import Foundation

// Qwen4-35B-A3B mmproj-F16.gguf（clip.projector_type = qwen3vl_merger）の実ヘッダおよび
// llama.cpp `qwen3vl.cpp` / Hugging Face Qwen3-VL ViT 仕様に厳密準拠した Vision Encoder。

#if canImport(Darwin)
  import Darwin
#elseif canImport(Glibc)
  import Glibc
#elseif canImport(ucrt)
  import ucrt
#endif

// MARK: - Qwen4 Vision Encoder (qwen3vl_merger)

public struct Qwen4VisionConfig: Sendable, Codable, Equatable {
  public let imageSize: Int
  public let patchSize: Int
  public let spatialMergeSize: Int
  public let embeddingLength: Int
  public let feedForwardLength: Int
  public let blockCount: Int
  public let headCount: Int
  public let projectionDim: Int
  public let layerNormEpsilon: Float
  public let imageMean: [Float]
  public let imageStd: [Float]
  public let useGELU: Bool
  public let ropeTheta: Float

  public var headDim: Int { embeddingLength / max(1, headCount) }
  public var mergeFactor: Int { spatialMergeSize * spatialMergeSize }
  public var alignmentFactor: Int { patchSize * spatialMergeSize }
  public var patchFeatureDim: Int { 3 * patchSize * patchSize }
  public var mergedEmbeddingLength: Int { embeddingLength * mergeFactor }

  public init(
    imageSize: Int = 768,
    patchSize: Int = 16,
    spatialMergeSize: Int = 2,
    embeddingLength: Int = 1152,
    feedForwardLength: Int = 4304,
    blockCount: Int = 27,
    headCount: Int = 16,
    projectionDim: Int = 2048,
    layerNormEpsilon: Float = 1e-6,
    imageMean: [Float] = [0.5, 0.5, 0.5],
    imageStd: [Float] = [0.5, 0.5, 0.5],
    useGELU: Bool = true,
    ropeTheta: Float = 10000.0
  ) {
    self.imageSize = imageSize
    self.patchSize = patchSize
    self.spatialMergeSize = spatialMergeSize
    self.embeddingLength = embeddingLength
    self.feedForwardLength = feedForwardLength
    self.blockCount = blockCount
    self.headCount = headCount
    self.projectionDim = projectionDim
    self.layerNormEpsilon = layerNormEpsilon
    self.imageMean = imageMean
    self.imageStd = imageStd
    self.useGELU = useGELU
    self.ropeTheta = ropeTheta
  }

  public static func fromGGUFMetadata(_ metadata: [String: GGUFMetadataValue]) throws
    -> Qwen4VisionConfig
  {
    let arch = metadata["general.architecture"]?.stringValue ?? ""
    guard arch == "clip" || metadata["clip.has_vision_encoder"]?.boolValue == true else {
      throw ModelError.invalidConfiguration(
        "GGUF is not a CLIP/Vision mmproj file (general.architecture='\(arch)')."
      )
    }

    func intMeta(_ key: String, default fallback: Int) -> Int {
      metadata[key]?.intValue ?? fallback
    }
    func floatMeta(_ key: String, default fallback: Float) -> Float {
      metadata[key]?.floatValue ?? fallback
    }
    func floatArrayMeta(_ key: String, default fallback: [Float]) -> [Float] {
      guard case .array(let items)? = metadata[key] else { return fallback }
      let vals = items.compactMap(\.floatValue)
      return vals.count == 3 ? vals : fallback
    }

    let config = Qwen4VisionConfig(
      imageSize: intMeta("clip.vision.image_size", default: 768),
      patchSize: intMeta("clip.vision.patch_size", default: 16),
      spatialMergeSize: intMeta("clip.vision.spatial_merge_size", default: 2),
      embeddingLength: intMeta("clip.vision.embedding_length", default: 1152),
      feedForwardLength: intMeta("clip.vision.feed_forward_length", default: 4304),
      blockCount: intMeta("clip.vision.block_count", default: 27),
      headCount: intMeta("clip.vision.attention.head_count", default: 16),
      projectionDim: intMeta("clip.vision.projection_dim", default: 2048),
      layerNormEpsilon: floatMeta("clip.vision.attention.layer_norm_epsilon", default: 1e-6),
      imageMean: floatArrayMeta("clip.vision.image_mean", default: [0.5, 0.5, 0.5]),
      imageStd: floatArrayMeta("clip.vision.image_std", default: [0.5, 0.5, 0.5]),
      useGELU: metadata["clip.use_gelu"]?.boolValue ?? true,
      ropeTheta: floatMeta("clip.vision.rope.freq_base", default: 10000.0)
    )

    guard config.patchSize > 0, config.spatialMergeSize > 0, config.embeddingLength > 0,
      config.headCount > 0, config.embeddingLength % config.headCount == 0,
      config.blockCount > 0, config.projectionDim > 0
    else {
      throw ModelError.invalidConfiguration(
        "Invalid Qwen4VisionConfig parsed from mmproj GGUF metadata.")
    }
    return config
  }
}
public struct PatchCoord: Sendable, Equatable {
  public let y: Int
  public let x: Int

  public init(y: Int, x: Int) {
    self.y = y
    self.x = x
  }
}
public struct PreprocessedVisionImage: Sendable, Equatable {
  public let resizedWidth: Int
  public let resizedHeight: Int
  public let gridWidth: Int
  public let gridHeight: Int
  // 2x2 空間ブロック順 (by, bx, dy, dx) で格納したパッチ特徴 [gridH * gridW, 3 * patchSize * patchSize]。
  public let patches: [Float]
  // 各パッチの 2D 座標 (row y, col x)。2D Vision RoPE の角度計算に使用する。
  public let patchCoords: [PatchCoord]

  public var patchCount: Int { gridWidth * gridHeight }
}
public enum Qwen4ImagePreprocessor {
  // アスペクト比を保ちつつ factor (= patchSize * spatialMergeSize = 32) の倍数へ動的リサイズする。
  public static func smartResizeDimensions(
    width: Int,
    height: Int,
    factor: Int = 32,
    minPixels: Int = 64 * 64,
    maxPixels: Int = 768 * 768
  ) -> (width: Int, height: Int) {
    let f = max(1, factor)
    var w = max(1, width)
    var h = max(1, height)

    var hBar = max(f, Int((Double(h) / Double(f)).rounded()) * f)
    var wBar = max(f, Int((Double(w) / Double(f)).rounded()) * f)

    let pixels = hBar * wBar
    if pixels > maxPixels {
      let beta = sqrt(Double(h * w) / Double(maxPixels))
      hBar = max(f, Int(floor(Double(h) / beta / Double(f))) * f)
      wBar = max(f, Int(floor(Double(w) / beta / Double(f))) * f)
    } else if pixels < minPixels {
      let beta = sqrt(Double(minPixels) / Double(h * w))
      hBar = max(f, Int(ceil(Double(h) * beta / Double(f))) * f)
      wBar = max(f, Int(ceil(Double(w) * beta / Double(f))) * f)
    }
    w = max(f, wBar)
    h = max(f, hBar)
    return (width: w, height: h)
  }

  public static func resizeBilinear(_ image: RGBImage, toWidth dstW: Int, height dstH: Int)
    -> RGBImage
  {
    if image.width == dstW && image.height == dstH {
      return image
    }
    let srcW = image.width
    let srcH = image.height
    var out = [UInt8](repeating: 0, count: dstW * dstH * 3)
    let scaleX = Float(srcW) / Float(dstW)
    let scaleY = Float(srcH) / Float(dstH)

    for y in 0..<dstH {
      let fy = (Float(y) + 0.5) * scaleY - 0.5
      let y0 = max(0, min(srcH - 1, Int(floorf(fy))))
      let y1 = min(srcH - 1, y0 + 1)
      let wy = max(0, min(1, fy - Float(y0)))
      let wy0 = 1.0 - wy

      for x in 0..<dstW {
        let fx = (Float(x) + 0.5) * scaleX - 0.5
        let x0 = max(0, min(srcW - 1, Int(floorf(fx))))
        let x1 = min(srcW - 1, x0 + 1)
        let wx = max(0, min(1, fx - Float(x0)))
        let wx0 = 1.0 - wx

        let p00 = (y0 * srcW + x0) * 3
        let p01 = (y0 * srcW + x1) * 3
        let p10 = (y1 * srcW + x0) * 3
        let p11 = (y1 * srcW + x1) * 3
        let dst = (y * dstW + x) * 3

        for c in 0..<3 {
          let top = Float(image.pixels[p00 + c]) * wx0 + Float(image.pixels[p01 + c]) * wx
          let bot = Float(image.pixels[p10 + c]) * wx0 + Float(image.pixels[p11 + c]) * wx
          let v = top * wy0 + bot * wy
          out[dst + c] = UInt8(max(0, min(255, v.rounded())))
        }
      }
    }
    return try! RGBImage(width: dstW, height: dstH, pixels: out)
  }

  public static func preprocess(
    image: RGBImage,
    config: Qwen4VisionConfig,
    minPixels: Int? = nil,
    maxPixels: Int? = nil
  ) -> PreprocessedVisionImage {
    let factor = config.alignmentFactor
    let defaultMin = max(factor * factor, 64 * 64)
    let defaultMax = config.imageSize * config.imageSize
    let target = smartResizeDimensions(
      width: image.width,
      height: image.height,
      factor: factor,
      minPixels: minPixels ?? defaultMin,
      maxPixels: maxPixels ?? defaultMax
    )
    let resized = resizeBilinear(image, toWidth: target.width, height: target.height)
    let ps = config.patchSize
    let merge = config.spatialMergeSize
    let gridW = target.width / ps
    let gridH = target.height / ps
    let patchFeat = config.patchFeatureDim

    let meanR = config.imageMean[0]
    let meanG = config.imageMean[1]
    let meanB = config.imageMean[2]
    let invStdR = 1.0 / (config.imageStd[0] * 255.0)
    let invStdG = 1.0 / (config.imageStd[1] * 255.0)
    let invStdB = 1.0 / (config.imageStd[2] * 255.0)
    let biasR = -meanR / config.imageStd[0]
    let biasG = -meanG / config.imageStd[1]
    let biasB = -meanB / config.imageStd[2]

    var patches = [Float](repeating: 0, count: gridH * gridW * patchFeat)
    var coords: [PatchCoord] = []
    coords.reserveCapacity(gridH * gridW)

    // qwen3vl.cpp と同一の 2x2 空間ブロック順 (by, bx, dy, dx) でパッチを並べることで、
    // 最終層の 2x2 マージをゼロコピーのリシェイプとしてそのまま実行できる。
    var patchIdx = 0
    let blocksY = gridH / merge
    let blocksX = gridW / merge
    let planeStride = ps * ps

    for by in 0..<blocksY {
      for bx in 0..<blocksX {
        for dy in 0..<merge {
          for dx in 0..<merge {
            let gy = by * merge + dy
            let gx = bx * merge + dx
            coords.append(PatchCoord(y: gy, x: gx))
            let dstBase = patchIdx * patchFeat
            let startY = gy * ps
            let startX = gx * ps

            for py in 0..<ps {
              let rowBase = (startY + py) * target.width + startX
              let patchRow = py * ps
              for px in 0..<ps {
                let p = (rowBase + px) * 3
                let off = patchRow + px
                patches[dstBase + off] = Float(resized.pixels[p]) * invStdR + biasR
                patches[dstBase + planeStride + off] =
                  Float(resized.pixels[p + 1]) * invStdG + biasG
                patches[dstBase + 2 * planeStride + off] =
                  Float(resized.pixels[p + 2]) * invStdB + biasB
              }
            }
            patchIdx += 1
          }
        }
      }
    }

    return PreprocessedVisionImage(
      resizedWidth: target.width,
      resizedHeight: target.height,
      gridWidth: gridW,
      gridHeight: gridH,
      patches: patches,
      patchCoords: coords
    )
  }
}
public struct EncodedVisionImage: Sendable, Equatable {
  public let gridWidth: Int
  public let gridHeight: Int
  public let mergedWidth: Int
  public let mergedHeight: Int
  public let tokenCount: Int
  public let hiddenSize: Int
  // [tokenCount, hiddenSize] row-major float32 embeddings projected into Qwen4 LLM space.
  public let embeddings: [Float]
}
public final class Qwen4VisionEncoder: @unchecked Sendable {
  private struct BlockWeights {
    let ln1Weight: TensorView
    let ln1Bias: TensorView
    let attnQKVWeight: MatrixWeightView
    let attnQKVBias: TensorView
    let attnOutWeight: MatrixWeightView
    let attnOutBias: TensorView
    let ln2Weight: TensorView
    let ln2Bias: TensorView
    let ffnUpWeight: MatrixWeightView
    let ffnUpBias: TensorView
    let ffnDownWeight: MatrixWeightView
    let ffnDownBias: TensorView
  }

  public let config: Qwen4VisionConfig
  public let backend: any ComputeBackend

  private let patchWeightCombined: MatrixWeightView
  private let patchBias: TensorView
  private let positionEmbedding: [Float]
  private let positionGridSize: Int
  private let blocks: [BlockWeights]
  private let postLNWeight: TensorView
  private let postLNBias: TensorView
  private let mm0Weight: MatrixWeightView
  private let mm0Bias: TensorView
  private let mm2Weight: MatrixWeightView
  private let mm2Bias: TensorView
  private let ownedBuffers: [DeviceBuffer]

  // モデルディレクトリまたは親ディレクトリから対応する mmproj*.gguf を自動検出する。
  public static func discoverMMProjURL(near modelURL: URL) -> URL? {
    let fm = FileManager.default
    var isDir: ObjCBool = false
    let baseDir: URL
    if fm.fileExists(atPath: modelURL.path, isDirectory: &isDir), isDir.boolValue {
      baseDir = modelURL
    } else {
      baseDir = modelURL.deletingLastPathComponent()
    }
    let searchDirs = [baseDir, baseDir.deletingLastPathComponent()]
    for dir in searchDirs {
      guard
        let entries = try? fm.contentsOfDirectory(
          at: dir,
          includingPropertiesForKeys: [.isRegularFileKey],
          options: [.skipsHiddenFiles]
        )
      else { continue }
      let matches =
        entries
        .filter { url in
          let lower = url.lastPathComponent.lowercased()
          return lower.hasPrefix("mmproj") && lower.hasSuffix(".gguf")
        }
        .sorted { lhs, rhs in
          let l = lhs.lastPathComponent.lowercased()
          let r = rhs.lastPathComponent.lowercased()
          // F16 / BF16 を優先的に選択する。
          let lScore = l.contains("f16") ? 0 : (l.contains("bf16") ? 1 : 2)
          let rScore = r.contains("f16") ? 0 : (r.contains("bf16") ? 1 : 2)
          return lScore != rScore ? lScore < rScore : l < r
        }
      if let first = matches.first {
        return first
      }
    }
    return nil
  }

  public convenience init(contentsOf mmprojURL: URL, backend: any ComputeBackend) throws {
    let store = try GGUFWeightStore(urls: [mmprojURL], mapQwen4Names: false)
    let config = try Qwen4VisionConfig.fromGGUFMetadata(store.metadata)
    try self.init(from: store, config: config, backend: backend)
  }

  public init(
    from store: any WeightStore,
    config: Qwen4VisionConfig,
    backend: any ComputeBackend
  ) throws {
    self.config = config
    self.backend = backend

    var allocated: [DeviceBuffer] = []
    do {
      let embd = config.embeddingLength
      let ffn = config.feedForwardLength
      let mergedDim = config.mergedEmbeddingLength
      let projDim = config.projectionDim
      let patchFeat = config.patchFeatureDim

      // 1. Patch Embedding: 静止画は時間フレーム 2 枚同一入力のため W0 + W1 を事前合算する。
      let w0 = try Self.loadFloatArray(named: "v.patch_embd.weight", from: store)
      guard w0.count == embd * patchFeat else {
        throw ModelError.unexpectedTensorShape(
          tensor: "v.patch_embd.weight",
          expected: [embd, 3, config.patchSize, config.patchSize],
          actual: [w0.count]
        )
      }
      var combinedPatch = w0
      if store.metadata(for: "v.patch_embd.weight.1") != nil {
        let w1 = try Self.loadFloatArray(named: "v.patch_embd.weight.1", from: store)
        guard w1.count == combinedPatch.count else {
          throw ModelError.unexpectedTensorShape(
            tensor: "v.patch_embd.weight.1",
            expected: [combinedPatch.count],
            actual: [w1.count]
          )
        }
        for i in 0..<combinedPatch.count {
          combinedPatch[i] += w1[i]
        }
      }
      let patchBuf = try backend.allocate(
        bytes: combinedPatch.count * MemoryLayout<Float>.size,
        usage: .weights
      )
      allocated.append(patchBuf)
      try combinedPatch.withUnsafeBytes { raw in
        try backend.upload(raw, to: patchBuf, offset: 0)
      }
      self.patchWeightCombined = try MatrixWeightView(
        buffer: patchBuf,
        outFeatures: embd,
        inFeatures: patchFeat,
        quantFormat: .none(.float32)
      )
      self.patchBias = try Self.loadVectorTensor(
        named: "v.patch_embd.bias",
        expectedCount: embd,
        from: store,
        onto: backend,
        allocated: &allocated
      )

      // 2. Absolute Position Embedding: [origGrid * origGrid, embd]
      let posArr = try Self.loadFloatArray(named: "v.position_embd.weight", from: store)
      guard posArr.count % embd == 0 else {
        throw ModelError.invalidConfiguration(
          "v.position_embd.weight size not divisible by \(embd).")
      }
      let posEntries = posArr.count / embd
      let gridSide = Int(Double(posEntries).squareRoot().rounded())
      guard gridSide * gridSide == posEntries else {
        throw ModelError.invalidConfiguration(
          "v.position_embd.weight entry count \(posEntries) is not a square grid."
        )
      }
      self.positionEmbedding = posArr
      self.positionGridSize = gridSide

      // 3. ViT Blocks（重み・LayerNorm・バイアスをすべてデバイスへ事前常駐させる）
      var loadedBlocks: [BlockWeights] = []
      loadedBlocks.reserveCapacity(config.blockCount)
      for idx in 0..<config.blockCount {
        let p = "v.blk.\(idx)"
        let qkvW = try WeightLoader.loadMatrix(
          named: "\(p).attn_qkv.weight",
          outFeatures: embd * 3,
          inFeatures: embd,
          from: store,
          onto: backend
        )
        allocated.append(qkvW.buffer)
        let outW = try WeightLoader.loadMatrix(
          named: "\(p).attn_out.weight",
          outFeatures: embd,
          inFeatures: embd,
          from: store,
          onto: backend
        )
        allocated.append(outW.buffer)
        let upW = try WeightLoader.loadMatrix(
          named: "\(p).ffn_up.weight",
          outFeatures: ffn,
          inFeatures: embd,
          from: store,
          onto: backend
        )
        allocated.append(upW.buffer)
        let downW = try WeightLoader.loadMatrix(
          named: "\(p).ffn_down.weight",
          outFeatures: embd,
          inFeatures: ffn,
          from: store,
          onto: backend
        )
        allocated.append(downW.buffer)

        loadedBlocks.append(
          BlockWeights(
            ln1Weight: try Self.loadVectorTensor(
              named: "\(p).ln1.weight", expectedCount: embd,
              from: store, onto: backend, allocated: &allocated
            ),
            ln1Bias: try Self.loadVectorTensor(
              named: "\(p).ln1.bias", expectedCount: embd,
              from: store, onto: backend, allocated: &allocated
            ),
            attnQKVWeight: qkvW,
            attnQKVBias: try Self.loadVectorTensor(
              named: "\(p).attn_qkv.bias", expectedCount: embd * 3,
              from: store, onto: backend, allocated: &allocated
            ),
            attnOutWeight: outW,
            attnOutBias: try Self.loadVectorTensor(
              named: "\(p).attn_out.bias", expectedCount: embd,
              from: store, onto: backend, allocated: &allocated
            ),
            ln2Weight: try Self.loadVectorTensor(
              named: "\(p).ln2.weight", expectedCount: embd,
              from: store, onto: backend, allocated: &allocated
            ),
            ln2Bias: try Self.loadVectorTensor(
              named: "\(p).ln2.bias", expectedCount: embd,
              from: store, onto: backend, allocated: &allocated
            ),
            ffnUpWeight: upW,
            ffnUpBias: try Self.loadVectorTensor(
              named: "\(p).ffn_up.bias", expectedCount: ffn,
              from: store, onto: backend, allocated: &allocated
            ),
            ffnDownWeight: downW,
            ffnDownBias: try Self.loadVectorTensor(
              named: "\(p).ffn_down.bias", expectedCount: embd,
              from: store, onto: backend, allocated: &allocated
            )
          )
        )
      }
      self.blocks = loadedBlocks

      // 4. Post-LN & Spatial Merger (mm.0 -> GELU -> mm.2)
      self.postLNWeight = try Self.loadVectorTensor(
        named: "v.post_ln.weight", expectedCount: embd, from: store, onto: backend,
        allocated: &allocated
      )
      self.postLNBias = try Self.loadVectorTensor(
        named: "v.post_ln.bias", expectedCount: embd, from: store, onto: backend,
        allocated: &allocated
      )
      let mm0W = try WeightLoader.loadMatrix(
        named: "mm.0.weight",
        outFeatures: mergedDim,
        inFeatures: mergedDim,
        from: store,
        onto: backend
      )
      allocated.append(mm0W.buffer)
      self.mm0Weight = mm0W
      self.mm0Bias = try Self.loadVectorTensor(
        named: "mm.0.bias", expectedCount: mergedDim, from: store, onto: backend,
        allocated: &allocated
      )

      let mm2W = try WeightLoader.loadMatrix(
        named: "mm.2.weight",
        outFeatures: projDim,
        inFeatures: mergedDim,
        from: store,
        onto: backend
      )
      allocated.append(mm2W.buffer)
      self.mm2Weight = mm2W
      self.mm2Bias = try Self.loadVectorTensor(
        named: "mm.2.bias", expectedCount: projDim, from: store, onto: backend,
        allocated: &allocated
      )

      self.ownedBuffers = allocated
    } catch {
      for buf in allocated {
        backend.release(buf)
      }
      throw error
    }
  }

  deinit {
    for buf in ownedBuffers {
      backend.release(buf)
    }
  }

  public func encode(
    image: RGBImage,
    minPixels: Int? = nil,
    maxPixels: Int? = nil,
    cancellationToken: InferenceCancellationToken? = nil
  ) throws -> EncodedVisionImage {
    try cancellationToken?.throwIfCancelled()
    let pre = Qwen4ImagePreprocessor.preprocess(
      image: image,
      config: config,
      minPixels: minPixels,
      maxPixels: maxPixels
    )
    return try encodePreprocessed(pre, cancellationToken: cancellationToken)
  }

  public func encodePreprocessed(
    _ pre: PreprocessedVisionImage,
    cancellationToken: InferenceCancellationToken? = nil
  ) throws -> EncodedVisionImage {
    try cancellationToken?.throwIfCancelled()
    let nPos = pre.patchCount
    let embd = config.embeddingLength
    let ffn = config.feedForwardLength
    let heads = config.headCount
    let headDim = config.headDim
    let eps = config.layerNormEpsilon
    let merge = config.spatialMergeSize
    let mergeFactor = config.mergeFactor
    let mergedTokens = nPos / mergeFactor
    let mergedDim = config.mergedEmbeddingLength

    // 入力パッチ・補間済み位置埋め込み・2D RoPE テーブルを最初にまとめてデバイスへ転送し、
    // 27 層 ViT + Post-LN + Spatial Merger を中間ダウンロードゼロ（100% デバイス常駐）で実行する。
    let posEmb = interpolatePositionEmbeddings(
      gridHeight: pre.gridHeight,
      gridWidth: pre.gridWidth,
      patchCoords: pre.patchCoords
    )

    let halfDim = headDim / 2
    let quarterDim = halfDim / 2
    var invFreq = [Float](repeating: 0, count: quarterDim)
    for k in 0..<quarterDim {
      invFreq[k] = powf(config.ropeTheta, -Float(2 * k) / Float(halfDim))
    }
    var cosTable = [Float](repeating: 0, count: nPos * halfDim)
    var sinTable = [Float](repeating: 0, count: nPos * halfDim)
    for t in 0..<nPos {
      let py = Float(pre.patchCoords[t].y)
      let px = Float(pre.patchCoords[t].x)
      let base = t * halfDim
      for k in 0..<quarterDim {
        let ay = py * invFreq[k]
        cosTable[base + k] = cosf(ay)
        sinTable[base + k] = sinf(ay)
        let ax = px * invFreq[k]
        cosTable[base + quarterDim + k] = cosf(ax)
        sinTable[base + quarterDim + k] = sinf(ax)
      }
    }

    return try backend.withScratchScope { scratch in
      // 1. Patch Embedding + Bias + Position Embedding Add（1 回の融合カーネルで完了）
      let patchInView = try scratch.uploadFloat32(
        pre.patches, shape: TensorShape([nPos, config.patchFeatureDim])
      )
      let hiddenView = try scratch.uploadFloat32(posEmb, shape: TensorShape([nPos, embd]))
      let cosView = try scratch.uploadFloat32(cosTable, shape: TensorShape([nPos, halfDim]))
      let sinView = try scratch.uploadFloat32(sinTable, shape: TensorShape([nPos, halfDim]))

      let normView = try scratch.allocateTensor(shape: TensorShape([nPos, embd]))
      let projOutView = try scratch.allocateTensor(shape: TensorShape([nPos, embd]))
      let qkvView = try scratch.allocateTensor(shape: TensorShape([nPos, embd * 3]))
      let ffnMidView = try scratch.allocateTensor(shape: TensorShape([nPos, ffn]))
      let projectedView = try scratch.allocateTensor(
        shape: TensorShape([mergedTokens, config.projectionDim])
      )

      try backend.linear(input: patchInView, weight: patchWeightCombined, output: normView)
      try backend.addBiasPostLinear(
        data: normView, bias: patchBias, residual: hiddenView, applyGELU: false
      )

      let attnScale: Float = 1.0 / sqrtf(Float(headDim))

      // 2. ViT Transformer Blocks（27 層すべてデバイス常駐、中間 PCIe 往復ゼロ）
      for (blockIdx, block) in blocks.enumerated() {
        try cancellationToken?.throwIfCancelled()
        try backend.layerNorm(
          input: hiddenView,
          weight: block.ln1Weight,
          bias: block.ln1Bias,
          eps: eps,
          output: normView
        )
        try backend.linear(input: normView, weight: block.attnQKVWeight, output: qkvView)
        try backend.addBiasPostLinear(
          data: qkvView, bias: block.attnQKVBias, residual: nil, applyGELU: false
        )
        try backend.visionRoPE2D(
          qkv: qkvView,
          cosTable: cosView,
          sinTable: sinView,
          numHeads: heads,
          headDim: headDim
        )
        try backend.visionBidirectionalAttention(
          qkv: qkvView,
          output: normView,
          numHeads: heads,
          headDim: headDim,
          scale: attnScale
        )
        try backend.linear(input: normView, weight: block.attnOutWeight, output: projOutView)
        try backend.addBiasPostLinear(
          data: projOutView, bias: block.attnOutBias, residual: hiddenView, applyGELU: false
        )

        try backend.layerNorm(
          input: hiddenView,
          weight: block.ln2Weight,
          bias: block.ln2Bias,
          eps: eps,
          output: normView
        )
        try backend.linear(input: normView, weight: block.ffnUpWeight, output: ffnMidView)
        try backend.addBiasPostLinear(
          data: ffnMidView, bias: block.ffnUpBias, residual: nil, applyGELU: true
        )
        try backend.linear(input: ffnMidView, weight: block.ffnDownWeight, output: projOutView)
        try backend.addBiasPostLinear(
          data: projOutView, bias: block.ffnDownBias, residual: hiddenView, applyGELU: false
        )

        // 高解像度画像（1024px / 1536px 等）で 27 層を一括 submit すると Windows WDDM の 2 秒 TDR に
        // 抵触する恐れがあるため、数ブロックごとにフェンス待ちなしの非同期フラッシュを挟む。
        if (blockIdx + 1) % 3 == 0 && (blockIdx + 1) < blocks.count {
          try backend.kickPendingWork()
        }
      }

      // 3. Post-LN + Spatial 2x2 Merger（ゼロコピーリシェイプ: [nPos, embd] -> [nPos/4, 4*embd]）
      try backend.layerNorm(
        input: hiddenView,
        weight: postLNWeight,
        bias: postLNBias,
        eps: eps,
        output: normView
      )
      let mergedInView = try TensorView(
        buffer: normView.buffer,
        shape: TensorShape([mergedTokens, mergedDim]),
        dtype: .float32,
        byteOffset: normView.byteOffset
      )
      // hiddenView は postLN 読込完了済みかつ要素数が mergedTokens * mergedDim と完全一致するため再利用する。
      let mmHiddenView = try TensorView(
        buffer: hiddenView.buffer,
        shape: TensorShape([mergedTokens, mergedDim]),
        dtype: .float32,
        byteOffset: hiddenView.byteOffset
      )
      try backend.linear(input: mergedInView, weight: mm0Weight, output: mmHiddenView)
      try backend.addBiasPostLinear(
        data: mmHiddenView, bias: mm0Bias, residual: nil, applyGELU: true
      )
      try backend.linear(input: mmHiddenView, weight: mm2Weight, output: projectedView)
      try backend.addBiasPostLinear(
        data: projectedView, bias: mm2Bias, residual: nil, applyGELU: false
      )

      // 唯一のダウンロード（最終画像トークン埋め込み [mergedTokens, projectionDim]）。
      let projected = try backend.downloadFloat32(projectedView)

      return EncodedVisionImage(
        gridWidth: pre.gridWidth,
        gridHeight: pre.gridHeight,
        mergedWidth: pre.gridWidth / merge,
        mergedHeight: pre.gridHeight / merge,
        tokenCount: mergedTokens,
        hiddenSize: config.projectionDim,
        embeddings: projected
      )
    }
  }

  // MARK: - Internal Helpers

  private static func loadVectorTensor(
    named name: String,
    expectedCount: Int,
    from store: any WeightStore,
    onto backend: any ComputeBackend,
    allocated: inout [DeviceBuffer]
  ) throws -> TensorView {
    let values = try loadFloatArray(named: name, expectedCount: expectedCount, from: store)
    let buf = try backend.allocate(
      bytes: values.count * MemoryLayout<Float>.size,
      usage: .weights
    )
    allocated.append(buf)
    try values.withUnsafeBytes { raw in
      try backend.upload(raw, to: buf, offset: 0)
    }
    return try TensorView(buffer: buf, shape: TensorShape([expectedCount]), dtype: .float32)
  }

  // Bilinear align_corners = true 位置埋め込み補間（qwen3vl.cpp `GGML_SCALE_MODE_BILINEAR | ALIGN_CORNERS` 準拠）。
  private func interpolatePositionEmbeddings(
    gridHeight: Int,
    gridWidth: Int,
    patchCoords: [PatchCoord]
  ) -> [Float] {
    let embd = config.embeddingLength
    let orig = positionGridSize
    var out = [Float](repeating: 0, count: patchCoords.count * embd)

    for (idx, coord) in patchCoords.enumerated() {
      let fy: Float =
        (gridHeight > 1) ? Float(coord.y) * Float(orig - 1) / Float(gridHeight - 1) : 0
      let fx: Float =
        (gridWidth > 1) ? Float(coord.x) * Float(orig - 1) / Float(gridWidth - 1) : 0
      let y0 = max(0, min(orig - 1, Int(floorf(fy))))
      let y1 = min(orig - 1, y0 + 1)
      let x0 = max(0, min(orig - 1, Int(floorf(fx))))
      let x1 = min(orig - 1, x0 + 1)
      let wy = fy - Float(y0)
      let wx = fx - Float(x0)

      let w00 = (1.0 - wy) * (1.0 - wx)
      let w01 = (1.0 - wy) * wx
      let w10 = wy * (1.0 - wx)
      let w11 = wy * wx

      let p00 = (y0 * orig + x0) * embd
      let p01 = (y0 * orig + x1) * embd
      let p10 = (y1 * orig + x0) * embd
      let p11 = (y1 * orig + x1) * embd
      let dst = idx * embd

      for d in 0..<embd {
        out[dst + d] =
          positionEmbedding[p00 + d] * w00
          + positionEmbedding[p01 + d] * w01
          + positionEmbedding[p10 + d] * w10
          + positionEmbedding[p11 + d] * w11
      }
    }
    return out
  }

  private static func loadFloatArray(
    named name: String,
    expectedCount: Int? = nil,
    from store: any WeightStore
  ) throws -> [Float] {
    guard let meta = store.metadata(for: name) else {
      throw ModelError.missingTensor(name)
    }
    let count = meta.shape.elementCount
    if let expectedCount, count != expectedCount {
      throw ModelError.unexpectedTensorShape(
        tensor: name,
        expected: [expectedCount],
        actual: meta.shape.dimensions
      )
    }
    return try store.withTensorBytes(for: name) { raw in
      switch meta.quantFormat {
      case .none(.float32):
        var out = [Float](repeating: 0, count: count)
        for i in 0..<count {
          let bits =
            UInt32(raw[i * 4])
            | (UInt32(raw[i * 4 + 1]) << 8)
            | (UInt32(raw[i * 4 + 2]) << 16)
            | (UInt32(raw[i * 4 + 3]) << 24)
          out[i] = Float(bitPattern: bits)
        }
        return out
      case .none(.float16):
        var out = [Float](repeating: 0, count: count)
        for i in 0..<count {
          let bits = UInt16(raw[i * 2]) | (UInt16(raw[i * 2 + 1]) << 8)
          out[i] = float16BitsToFloat32(bits)
        }
        return out
      case .none(.bfloat16):
        var out = [Float](repeating: 0, count: count)
        for i in 0..<count {
          let bits = UInt16(raw[i * 2]) | (UInt16(raw[i * 2 + 1]) << 8)
          out[i] = Float(bitPattern: UInt32(bits) << 16)
        }
        return out
      default:
        throw WeightsError.unsupportedFloatConversion(tensor: name, format: meta.quantFormat)
      }
    }
  }

  private static func float16BitsToFloat32(_ h: UInt16) -> Float {
    let sign = UInt32(h & 0x8000) << 16
    let exp = UInt32((h >> 10) & 0x1F)
    let frac = UInt32(h & 0x03FF)
    if exp == 0 {
      if frac == 0 { return Float(bitPattern: sign) }
      var f = frac
      var e: Int32 = -14
      while (f & 0x0400) == 0 {
        f <<= 1
        e -= 1
      }
      f &= 0x03FF
      let bits = sign | (UInt32(e + 127) << 23) | (f << 13)
      return Float(bitPattern: bits)
    } else if exp == 31 {
      let bits = sign | 0x7F80_0000 | (frac << 13)
      return Float(bitPattern: bits)
    } else {
      let bits = sign | ((exp + 112) << 23) | (frac << 13)
      return Float(bitPattern: bits)
    }
  }
}
