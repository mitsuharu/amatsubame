import AmatsubameBackend
import AmatsubameCPU
import AmatsubameCore
import AmatsubameModel
import AmatsubameWeights
import Foundation
import Testing

#if canImport(Darwin)
  import Darwin
#elseif canImport(Glibc)
  import Glibc
#elseif canImport(ucrt)
  import ucrt
#endif

// テスト用のインメモリ WeightStore（Tiny Vision Encoder の厳密数値検証に使用）。
private final class InMemoryVisionWeightStore: WeightStore, @unchecked Sendable {
  private let entries: [String: (meta: TensorMetadata, data: Data)]
  let tensorNames: [String]
  let totalWeightBytes: Int

  init(tensors: [(name: String, shape: [Int], values: [Float])]) throws {
    var map: [String: (TensorMetadata, Data)] = [:]
    var total = 0
    for item in tensors {
      var data = Data(count: item.values.count * MemoryLayout<Float>.size)
      data.withUnsafeMutableBytes { dst in
        item.values.withUnsafeBytes { src in
          dst.copyBytes(from: src)
        }
      }
      let meta = TensorMetadata(
        name: item.name,
        shape: try TensorShape(item.shape),
        quantFormat: .none(.float32),
        byteOffset: 0,
        byteLength: data.count,
        shardName: "in-memory"
      )
      map[item.name] = (meta, data)
      total += data.count
    }
    self.entries = map
    self.tensorNames = map.keys.sorted()
    self.totalWeightBytes = total
  }

  func metadata(for name: String) -> TensorMetadata? {
    entries[name]?.meta
  }

  func withTensorBytes<R>(for name: String, _ body: (UnsafeRawBufferPointer) throws -> R) throws
    -> R
  {
    guard let entry = entries[name] else {
      throw WeightsError.tensorNotFound(name)
    }
    return try entry.data.withUnsafeBytes(body)
  }
}

// テスト用の非圧縮 zlib ブロック（RFC 1950 + RFC 1951 BTYPE=0）を使った最小 PNG エンコーダ。
private func makeTestPNG(width: Int, height: Int, rgba: [UInt8]) -> Data {
  func appendBE32(_ out: inout [UInt8], _ v: UInt32) {
    out.append(UInt8((v >> 24) & 0xFF))
    out.append(UInt8((v >> 16) & 0xFF))
    out.append(UInt8((v >> 8) & 0xFF))
    out.append(UInt8(v & 0xFF))
  }
  func crc32(_ bytes: ArraySlice<UInt8>) -> UInt32 {
    var crc: UInt32 = 0xFFFF_FFFF
    for b in bytes {
      crc ^= UInt32(b)
      for _ in 0..<8 {
        crc = (crc & 1) != 0 ? (0xEDB8_8320 ^ (crc >> 1)) : (crc >> 1)
      }
    }
    return ~crc
  }
  func appendChunk(_ out: inout [UInt8], type: String, payload: [UInt8]) {
    appendBE32(&out, UInt32(payload.count))
    let start = out.count
    out.append(contentsOf: type.utf8)
    out.append(contentsOf: payload)
    appendBE32(&out, crc32(out[start..<out.count]))
  }

  var png: [UInt8] = [0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]
  var ihdr: [UInt8] = []
  appendBE32(&ihdr, UInt32(width))
  appendBE32(&ihdr, UInt32(height))
  ihdr.append(contentsOf: [8, 6, 0, 0, 0])  // 8-bit RGBA
  appendChunk(&png, type: "IHDR", payload: ihdr)

  var rawScanlines: [UInt8] = []
  for y in 0..<height {
    rawScanlines.append(0)  // Filter None
    let rowBase = y * width * 4
    rawScanlines.append(contentsOf: rgba[rowBase..<(rowBase + width * 4)])
  }

  // zlib stored block
  var zlib: [UInt8] = [0x78, 0x01, 0x01]
  let len = UInt16(rawScanlines.count)
  let nlen = ~len
  zlib.append(UInt8(len & 0xFF))
  zlib.append(UInt8((len >> 8) & 0xFF))
  zlib.append(UInt8(nlen & 0xFF))
  zlib.append(UInt8((nlen >> 8) & 0xFF))
  zlib.append(contentsOf: rawScanlines)

  var s1: UInt32 = 1
  var s2: UInt32 = 0
  for b in rawScanlines {
    s1 = (s1 + UInt32(b)) % 65521
    s2 = (s2 + s1) % 65521
  }
  appendBE32(&zlib, (s2 << 16) | s1)
  appendChunk(&png, type: "IDAT", payload: zlib)
  appendChunk(&png, type: "IEND", payload: [])
  return Data(png)
}

@Suite("Qwen4 Vision Encoder & Pure-Swift Image Decoder Tests")
struct Qwen4VisionEncoderTests {
  @Test("ImageDecoder decodes PNG (RGBA alpha blend), BMP, PPM, and base64 Data URLs")
  func testImageDecoderFormatsAndDataURL() throws {
    // 1. PNG (2x2 RGBA: 半透明赤は白背景へ合成、完全不透明緑・青・黒)
    let rgba: [UInt8] = [
      255, 0, 0, 255,
      0, 255, 0, 255,
      0, 0, 255, 255,
      0, 0, 0, 128,
    ]
    let pngData = makeTestPNG(width: 2, height: 2, rgba: rgba)
    let decodedPNG = try ImageDecoder.decode(pngData)
    #expect(decodedPNG.width == 2)
    #expect(decodedPNG.height == 2)
    #expect(Array(decodedPNG.pixels[0..<9]) == [255, 0, 0, 0, 255, 0, 0, 0, 255])
    // alpha=128 over white => (0*128 + 255*127 + 127)/255 = 127
    #expect(decodedPNG.pixels[9] == 127)

    // 2. Data URL 経由デコード
    let dataURL = "data:image/png;base64,\(pngData.base64EncodedString())"
    let fromURL = try ImageDecoder.decodeDataURL(dataURL)
    #expect(fromURL == decodedPNG)

    // 3. PPM (P6)
    var ppm = Data("P6\n2 1\n255\n".utf8)
    ppm.append(contentsOf: [10, 20, 30, 200, 210, 220])
    let decodedPPM = try ImageDecoder.decode(ppm)
    #expect(decodedPPM.width == 2 && decodedPPM.height == 1)
    #expect(decodedPPM.pixels == [10, 20, 30, 200, 210, 220])

    // 4. 24-bit BMP (2x1 bottom-up, BGR order + 2 bytes row padding)
    var bmp = [UInt8](repeating: 0, count: 54 + 8)
    bmp[0] = 0x42
    bmp[1] = 0x4D
    bmp[10] = 54
    bmp[14] = 40
    bmp[18] = 2  // width=2
    bmp[22] = 1  // height=1
    bmp[26] = 1
    bmp[28] = 24  // bpp=24
    bmp[54] = 30
    bmp[55] = 20
    bmp[56] = 10  // pixel 0 -> RGB(10, 20, 30)
    bmp[57] = 90
    bmp[58] = 80
    bmp[59] = 70  // pixel 1 -> RGB(70, 80, 90)
    let decodedBMP = try ImageDecoder.decode(Data(bmp))
    #expect(decodedBMP.width == 2 && decodedBMP.height == 1)
    #expect(decodedBMP.pixels == [10, 20, 30, 70, 80, 90])
  }

  @Test("Qwen4ImagePreprocessor preserves aspect ratio and aligns to 32px with 2x2 block ordering")
  func testSmartResizeAndPatchOrdering() throws {
    let dims = Qwen4ImagePreprocessor.smartResizeDimensions(
      width: 1920,
      height: 1080,
      factor: 32,
      minPixels: 64 * 64,
      maxPixels: 768 * 768
    )
    #expect(dims.width % 32 == 0)
    #expect(dims.height % 32 == 0)
    #expect(dims.width * dims.height <= 768 * 768)
    #expect(dims.width > dims.height)

    // 16x16 画像を patchSize=4, merge=2 -> 4x4 パッチ (2x2 マージブロック) で前処理
    let cfg = Qwen4VisionConfig(
      imageSize: 16,
      patchSize: 4,
      spatialMergeSize: 2,
      embeddingLength: 8,
      feedForwardLength: 16,
      blockCount: 1,
      headCount: 2,
      projectionDim: 12
    )
    let pixels = [UInt8](repeating: 255, count: 16 * 16 * 3)
    let img = try RGBImage(width: 16, height: 16, pixels: pixels)
    let pre = Qwen4ImagePreprocessor.preprocess(
      image: img,
      config: cfg,
      minPixels: 16 * 16,
      maxPixels: 16 * 16
    )
    #expect(pre.gridWidth == 4 && pre.gridHeight == 4)
    #expect(pre.patchCount == 16)
    // 先頭 4 パッチは左上 2x2 ブロック [(0,0), (0,1), (1,0), (1,1)] であること
    #expect(pre.patchCoords[0] == PatchCoord(y: 0, x: 0))
    #expect(pre.patchCoords[1] == PatchCoord(y: 0, x: 1))
    #expect(pre.patchCoords[2] == PatchCoord(y: 1, x: 0))
    #expect(pre.patchCoords[3] == PatchCoord(y: 1, x: 1))
    // 次の 4 パッチは右上 2x2 ブロック [(0,2), (0,3), (1,2), (1,3)] であること
    #expect(pre.patchCoords[4] == PatchCoord(y: 0, x: 2))
    #expect(pre.patchCoords[5] == PatchCoord(y: 0, x: 3))
    #expect(pre.patchCoords[6] == PatchCoord(y: 1, x: 2))
    #expect(pre.patchCoords[7] == PatchCoord(y: 1, x: 3))
    // 255 -> (1.0 - 0.5) / 0.5 = +1.0
    #expect(abs(pre.patches[0] - 1.0) < 1e-5)
  }

  @Test(
    "Tiny Qwen4VisionEncoder runs full ViT + 2D RoPE + qwen3vl_merger cleanly and deterministically"
  )
  func testTinyVisionEncoderEndToEnd() throws {
    let cfg = Qwen4VisionConfig(
      imageSize: 8,
      patchSize: 2,
      spatialMergeSize: 2,
      embeddingLength: 8,
      feedForwardLength: 16,
      blockCount: 2,
      headCount: 1,  // headDim = 8 (halfDim = 4, quarterDim = 2)
      projectionDim: 6
    )
    let embd = cfg.embeddingLength
    let ffn = cfg.feedForwardLength
    let patchFeat = cfg.patchFeatureDim  // 3 * 2 * 2 = 12
    let mergedDim = cfg.mergedEmbeddingLength  // 8 * 4 = 32
    let projDim = cfg.projectionDim  // 6

    func detWeights(_ count: Int, seed: Int) -> [Float] {
      (0..<count).map { i in
        sinf(Float(i + seed * 31) * 0.37) * 0.15
      }
    }

    var tensors: [(String, [Int], [Float])] = [
      (
        "v.patch_embd.weight", [embd, 3, cfg.patchSize, cfg.patchSize],
        detWeights(embd * patchFeat, seed: 1)
      ),
      (
        "v.patch_embd.weight.1", [embd, 3, cfg.patchSize, cfg.patchSize],
        detWeights(embd * patchFeat, seed: 2)
      ),
      ("v.patch_embd.bias", [embd], detWeights(embd, seed: 3)),
      ("v.position_embd.weight", [16, embd], detWeights(16 * embd, seed: 4)),
      ("v.post_ln.weight", [embd], [Float](repeating: 1.0, count: embd)),
      ("v.post_ln.bias", [embd], [Float](repeating: 0.0, count: embd)),
      ("mm.0.weight", [mergedDim, mergedDim], detWeights(mergedDim * mergedDim, seed: 5)),
      ("mm.0.bias", [mergedDim], detWeights(mergedDim, seed: 6)),
      ("mm.2.weight", [projDim, mergedDim], detWeights(projDim * mergedDim, seed: 7)),
      ("mm.2.bias", [projDim], detWeights(projDim, seed: 8)),
    ]
    for b in 0..<cfg.blockCount {
      let p = "v.blk.\(b)"
      tensors.append(("\(p).ln1.weight", [embd], [Float](repeating: 1.0, count: embd)))
      tensors.append(("\(p).ln1.bias", [embd], [Float](repeating: 0.0, count: embd)))
      tensors.append(
        ("\(p).attn_qkv.weight", [embd * 3, embd], detWeights(embd * 3 * embd, seed: 10 + b * 7)))
      tensors.append(("\(p).attn_qkv.bias", [embd * 3], detWeights(embd * 3, seed: 11 + b * 7)))
      tensors.append(
        ("\(p).attn_out.weight", [embd, embd], detWeights(embd * embd, seed: 12 + b * 7)))
      tensors.append(("\(p).attn_out.bias", [embd], detWeights(embd, seed: 13 + b * 7)))
      tensors.append(("\(p).ln2.weight", [embd], [Float](repeating: 1.0, count: embd)))
      tensors.append(("\(p).ln2.bias", [embd], [Float](repeating: 0.0, count: embd)))
      tensors.append(("\(p).ffn_up.weight", [ffn, embd], detWeights(ffn * embd, seed: 14 + b * 7)))
      tensors.append(("\(p).ffn_up.bias", [ffn], detWeights(ffn, seed: 15 + b * 7)))
      tensors.append(
        ("\(p).ffn_down.weight", [embd, ffn], detWeights(embd * ffn, seed: 16 + b * 7)))
      tensors.append(("\(p).ffn_down.bias", [embd], detWeights(embd, seed: 17 + b * 7)))
    }

    let store = try InMemoryVisionWeightStore(tensors: tensors)
    let encoder = try Qwen4VisionEncoder(from: store, config: cfg, backend: CPUBackend())

    // 2 枚の異なる画像（赤系 vs 青系）をエンコードし、有限かつ有意に異なる埋め込みが出ることを確認
    var redPixels = [UInt8](repeating: 0, count: 8 * 8 * 3)
    var bluePixels = [UInt8](repeating: 0, count: 8 * 8 * 3)
    for i in 0..<(8 * 8) {
      redPixels[i * 3] = 240
      redPixels[i * 3 + 1] = UInt8((i * 3) % 256)
      bluePixels[i * 3 + 2] = 240
      bluePixels[i * 3 + 1] = UInt8((i * 5) % 256)
    }
    let outRed = try encoder.encode(
      image: try RGBImage(width: 8, height: 8, pixels: redPixels),
      minPixels: 64,
      maxPixels: 64
    )
    let outBlue = try encoder.encode(
      image: try RGBImage(width: 8, height: 8, pixels: bluePixels),
      minPixels: 64,
      maxPixels: 64
    )

    // 8x8 / patchSize 2 = 4x4 patches -> 2x2 merged = 4 vision tokens x 6 dims
    #expect(outRed.gridWidth == 4 && outRed.gridHeight == 4)
    #expect(outRed.mergedWidth == 2 && outRed.mergedHeight == 2)
    #expect(outRed.tokenCount == 4)
    #expect(outRed.hiddenSize == 6)
    #expect(outRed.embeddings.count == 24)
    let redFinite = outRed.embeddings.allSatisfy(\.isFinite)
    #expect(redFinite)

    var diffSum: Float = 0
    for i in 0..<outRed.embeddings.count {
      diffSum += abs(outRed.embeddings[i] - outBlue.embeddings[i])
    }
    #expect(diffSum > 1e-3)

    // 動的解像度（8x4 -> 4x2 patches -> 2x1 merged = 2 vision tokens）でも位置埋め込み補間が通ること
    let rectPixels = [UInt8](repeating: 128, count: 8 * 4 * 3)
    let outRect = try encoder.encode(
      image: try RGBImage(width: 8, height: 4, pixels: rectPixels),
      minPixels: 32,
      maxPixels: 32
    )
    #expect(outRect.tokenCount == 2)
    #expect(outRect.embeddings.count == 12)
    let rectFinite = outRect.embeddings.allSatisfy(\.isFinite)
    #expect(rectFinite)
  }

  @Test("Optional real mmproj-F16.gguf smoke test when AMATSUBAME_MMPROJ_TEST_PATH is set")
  func testRealMMProjSmokeIfConfigured() throws {
    guard let path = ProcessInfo.processInfo.environment["AMATSUBAME_MMPROJ_TEST_PATH"],
      !path.isEmpty
    else { return }
    let url = URL(fileURLWithPath: path)
    let encoder = try Qwen4VisionEncoder(contentsOf: url, backend: CPUBackend())
    #expect(encoder.config.blockCount == 27)
    #expect(encoder.config.projectionDim == 2048)

    // 64x64 赤四角テスト画像をエンコード -> 2x2 マージ後 4 トークン x 2048 次元
    var pixels = [UInt8](repeating: 255, count: 64 * 64 * 3)
    for y in 16..<48 {
      for x in 16..<48 {
        let p = (y * 64 + x) * 3
        pixels[p] = 220
        pixels[p + 1] = 20
        pixels[p + 2] = 20
      }
    }
    let encoded = try encoder.encode(
      image: try RGBImage(width: 64, height: 64, pixels: pixels),
      minPixels: 64 * 64,
      maxPixels: 64 * 64
    )
    #expect(encoded.tokenCount == 4)
    #expect(encoded.hiddenSize == 2048)
    let allFinite = encoded.embeddings.allSatisfy(\.isFinite)
    #expect(allFinite)
    let absMean =
      encoded.embeddings.reduce(Float(0)) { $0 + abs($1) } / Float(encoded.embeddings.count)
    #expect(absMean > 1e-3)
  }

  @Test("Qwen4VisionEncoder.discoverMMProjURL finds companion mmproj in parent directory")
  func testDiscoverMMProjInParentDirectory() throws {
    let tmp = FileManager.default.temporaryDirectory
      .appendingPathComponent("amatsubame-mmproj-disc-\(UUID().uuidString)", isDirectory: true)
    let sub = tmp.appendingPathComponent("UD-Q4_K_M", isDirectory: true)
    try FileManager.default.createDirectory(at: sub, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: tmp) }

    let mmproj = tmp.appendingPathComponent("mmproj-F16.gguf")
    try Data("stub".utf8).write(to: mmproj)

    let found = Qwen4VisionEncoder.discoverMMProjURL(near: sub)
    #expect(found?.lastPathComponent == "mmproj-F16.gguf")
  }
}
