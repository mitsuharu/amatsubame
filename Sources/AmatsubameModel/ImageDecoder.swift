import Foundation

#if canImport(Darwin)
  import Darwin
#elseif canImport(Glibc)
  import Glibc
#elseif canImport(ucrt)
  import ucrt
#endif

// 外部画像ライブラリへ依存せず、Linux / Windows / macOS すべてで同一動作する
// 純 Swift 画像デコーダ（PNG / Baseline JPEG / BMP / PPM）および前処理ユーティリティ。

public enum ImageDecodeError: Error, Sendable, Equatable, CustomStringConvertible {
  case unsupportedFormat(String)
  case invalidData(String)
  case invalidDataURL(String)

  public var description: String {
    switch self {
    case .unsupportedFormat(let msg): return "Unsupported image format: \(msg)"
    case .invalidData(let msg): return "Invalid image data: \(msg)"
    case .invalidDataURL(let msg): return "Invalid image data URL: \(msg)"
    }
  }
}

public struct RGBImage: Sendable, Equatable {
  public let width: Int
  public let height: Int
  // Interleaved RGB8 (3 * width * height bytes, row-major top-to-bottom).
  public let pixels: [UInt8]

  public init(width: Int, height: Int, pixels: [UInt8]) throws {
    guard width > 0, height > 0 else {
      throw ImageDecodeError.invalidData("Image dimensions must be positive (\(width)x\(height)).")
    }
    guard pixels.count == width * height * 3 else {
      throw ImageDecodeError.invalidData(
        "Expected \(width * height * 3) RGB bytes, got \(pixels.count)."
      )
    }
    self.width = width
    self.height = height
    self.pixels = pixels
  }
}

public enum ImageDecoder {
  public static let maxDimension = 16384

  public static func decodeDataURL(_ urlString: String) throws -> RGBImage {
    let trimmed = urlString.trimmingCharacters(in: .whitespacesAndNewlines)
    guard trimmed.lowercased().hasPrefix("data:"),
      let commaIdx = trimmed.firstIndex(of: ",")
    else {
      throw ImageDecodeError.invalidDataURL("Expected 'data:image/...;base64,...' URI.")
    }
    let header = trimmed[..<commaIdx].lowercased()
    guard header.contains(";base64") else {
      throw ImageDecodeError.invalidDataURL("Only base64-encoded image data URLs are supported.")
    }
    let payload = String(trimmed[trimmed.index(after: commaIdx)...])
    guard let data = Data(base64Encoded: payload, options: .ignoreUnknownCharacters) else {
      throw ImageDecodeError.invalidDataURL("Failed to decode base64 image payload.")
    }
    return try decode(data)
  }

  public static func decode(_ data: Data) throws -> RGBImage {
    let bytes = [UInt8](data)
    guard bytes.count >= 8 else {
      throw ImageDecodeError.invalidData("Image payload too small (\(bytes.count) bytes).")
    }
    // PNG: 89 50 4E 47 0D 0A 1A 0A
    if bytes[0] == 0x89 && bytes[1] == 0x50 && bytes[2] == 0x4E && bytes[3] == 0x47
      && bytes[4] == 0x0D && bytes[5] == 0x0A && bytes[6] == 0x1A && bytes[7] == 0x0A
    {
      return try decodePNG(bytes)
    }
    // JPEG: FF D8
    if bytes[0] == 0xFF && bytes[1] == 0xD8 {
      return try decodeBaselineJPEG(bytes)
    }
    // BMP: 'B' 'M'
    if bytes[0] == 0x42 && bytes[1] == 0x4D {
      return try decodeBMP(bytes)
    }
    // Binary PPM: 'P' '6'
    if bytes[0] == 0x50 && bytes[1] == 0x36 {
      return try decodePPM(bytes)
    }
    throw ImageDecodeError.unsupportedFormat(
      "Unrecognized image header (supported: PNG, Baseline JPEG, BMP, PPM)."
    )
  }

  // MARK: - PPM (P6)

  private static func decodePPM(_ bytes: [UInt8]) throws -> RGBImage {
    var idx = 2
    func readToken() -> String? {
      while idx < bytes.count {
        let b = bytes[idx]
        if b == 0x23 {
          while idx < bytes.count && bytes[idx] != 0x0A { idx += 1 }
        } else if b == 0x20 || b == 0x09 || b == 0x0D || b == 0x0A {
          idx += 1
        } else {
          break
        }
      }
      let start = idx
      while idx < bytes.count {
        let b = bytes[idx]
        if b == 0x20 || b == 0x09 || b == 0x0D || b == 0x0A || b == 0x23 { break }
        idx += 1
      }
      guard idx > start else { return nil }
      return String(bytes: bytes[start..<idx], encoding: .ascii)
    }

    guard let wStr = readToken(), let hStr = readToken(), let maxStr = readToken(),
      let w = Int(wStr), let h = Int(hStr), let maxVal = Int(maxStr),
      w > 0, h > 0, w <= maxDimension, h <= maxDimension, maxVal == 255
    else {
      throw ImageDecodeError.invalidData("Malformed PPM P6 header.")
    }
    if idx < bytes.count { idx += 1 }
    let needed = w * h * 3
    guard idx + needed <= bytes.count else {
      throw ImageDecodeError.invalidData("Truncated PPM P6 pixel data.")
    }
    return try RGBImage(width: w, height: h, pixels: Array(bytes[idx..<(idx + needed)]))
  }

  // MARK: - BMP (24-bit / 32-bit uncompressed)

  private static func decodeBMP(_ bytes: [UInt8]) throws -> RGBImage {
    guard bytes.count >= 54 else {
      throw ImageDecodeError.invalidData("Truncated BMP header.")
    }
    func u16(_ off: Int) -> Int {
      Int(bytes[off]) | (Int(bytes[off + 1]) << 8)
    }
    func u32(_ off: Int) -> Int {
      Int(bytes[off]) | (Int(bytes[off + 1]) << 8)
        | (Int(bytes[off + 2]) << 16) | (Int(bytes[off + 3]) << 24)
    }
    func i32(_ off: Int) -> Int {
      Int(Int32(bitPattern: UInt32(truncatingIfNeeded: u32(off))))
    }

    let pixelOffset = u32(10)
    let width = i32(18)
    let rawHeight = i32(22)
    let bpp = u16(28)
    let compression = u32(30)
    guard width > 0, rawHeight != 0, width <= maxDimension, abs(rawHeight) <= maxDimension else {
      throw ImageDecodeError.invalidData("Invalid BMP dimensions.")
    }
    guard compression == 0, bpp == 24 || bpp == 32 else {
      throw ImageDecodeError.unsupportedFormat(
        "Only uncompressed 24/32-bit BMP is supported (bpp=\(bpp), compression=\(compression))."
      )
    }
    let height = abs(rawHeight)
    let topDown = rawHeight < 0
    let bytesPerPixel = bpp / 8
    let rowStride = ((width * bytesPerPixel + 3) / 4) * 4
    guard pixelOffset + rowStride * height <= bytes.count else {
      throw ImageDecodeError.invalidData("Truncated BMP pixel array.")
    }
    var rgb = [UInt8](repeating: 0, count: width * height * 3)
    for y in 0..<height {
      let srcY = topDown ? y : (height - 1 - y)
      let rowBase = pixelOffset + srcY * rowStride
      for x in 0..<width {
        let p = rowBase + x * bytesPerPixel
        let dst = (y * width + x) * 3
        rgb[dst] = bytes[p + 2]
        rgb[dst + 1] = bytes[p + 1]
        rgb[dst + 2] = bytes[p]
      }
    }
    return try RGBImage(width: width, height: height, pixels: rgb)
  }

  // MARK: - PNG (RFC 2083 + RFC 1950/1951 Deflate)

  private static func decodePNG(_ bytes: [UInt8]) throws -> RGBImage {
    func be32(_ off: Int) -> Int {
      (Int(bytes[off]) << 24) | (Int(bytes[off + 1]) << 16)
        | (Int(bytes[off + 2]) << 8) | Int(bytes[off + 3])
    }

    var offset = 8
    var width = 0
    var height = 0
    var bitDepth = 0
    var colorType = 0
    var interlace = 0
    var palette: [UInt8] = []
    var idatBytes: [UInt8] = []

    while offset + 12 <= bytes.count {
      let chunkLen = be32(offset)
      let typeStart = offset + 4
      let dataStart = offset + 8
      let dataEnd = dataStart + chunkLen
      guard chunkLen >= 0, dataEnd + 4 <= bytes.count else {
        throw ImageDecodeError.invalidData("Truncated PNG chunk.")
      }
      let chunkType = String(bytes: bytes[typeStart..<(typeStart + 4)], encoding: .ascii) ?? ""
      switch chunkType {
      case "IHDR":
        guard chunkLen >= 13 else {
          throw ImageDecodeError.invalidData("Invalid PNG IHDR chunk.")
        }
        width = be32(dataStart)
        height = be32(dataStart + 4)
        bitDepth = Int(bytes[dataStart + 8])
        colorType = Int(bytes[dataStart + 9])
        let compression = Int(bytes[dataStart + 10])
        let filterMethod = Int(bytes[dataStart + 11])
        interlace = Int(bytes[dataStart + 12])
        guard compression == 0, filterMethod == 0 else {
          throw ImageDecodeError.unsupportedFormat("Unsupported PNG compression/filter method.")
        }
      case "PLTE":
        palette = Array(bytes[dataStart..<dataEnd])
      case "IDAT":
        idatBytes.append(contentsOf: bytes[dataStart..<dataEnd])
      case "IEND":
        offset = bytes.count
        continue
      default:
        break
      }
      offset = dataEnd + 4
    }

    guard width > 0, height > 0, width <= maxDimension, height <= maxDimension else {
      throw ImageDecodeError.invalidData("Invalid PNG dimensions (\(width)x\(height)).")
    }
    guard interlace == 0 else {
      throw ImageDecodeError.unsupportedFormat("Interlaced (Adam7) PNG is not supported.")
    }
    guard bitDepth == 8 || bitDepth == 16 else {
      throw ImageDecodeError.unsupportedFormat("PNG bit depth \(bitDepth) is not supported.")
    }

    let samplesPerPixel: Int
    switch colorType {
    case 0: samplesPerPixel = 1
    case 2: samplesPerPixel = 3
    case 3: samplesPerPixel = 1
    case 4: samplesPerPixel = 2
    case 6: samplesPerPixel = 4
    default:
      throw ImageDecodeError.unsupportedFormat("Unsupported PNG color type \(colorType).")
    }

    let raw = try inflateZlib(idatBytes)
    let bytesPerSample = bitDepth / 8
    let bpp = samplesPerPixel * bytesPerSample
    let stride = width * bpp
    let expectedRawLen = height * (1 + stride)
    guard raw.count >= expectedRawLen else {
      throw ImageDecodeError.invalidData(
        "Inflated PNG data shorter than expected (\(raw.count) < \(expectedRawLen))."
      )
    }

    var recon = [UInt8](repeating: 0, count: height * stride)
    for y in 0..<height {
      let filterType = raw[y * (1 + stride)]
      let srcRow = y * (1 + stride) + 1
      let dstRow = y * stride
      let prevRow = (y - 1) * stride
      for x in 0..<stride {
        let cur = Int(raw[srcRow + x])
        let a = (x >= bpp) ? Int(recon[dstRow + x - bpp]) : 0
        let b = (y > 0) ? Int(recon[prevRow + x]) : 0
        let c = (x >= bpp && y > 0) ? Int(recon[prevRow + x - bpp]) : 0
        let val: Int
        switch filterType {
        case 0: val = cur
        case 1: val = (cur + a) & 0xFF
        case 2: val = (cur + b) & 0xFF
        case 3: val = (cur + ((a + b) >> 1)) & 0xFF
        case 4: val = (cur + paethPredictor(a, b, c)) & 0xFF
        default:
          throw ImageDecodeError.invalidData("Unknown PNG filter type \(filterType).")
        }
        recon[dstRow + x] = UInt8(val)
      }
    }

    var rgb = [UInt8](repeating: 0, count: width * height * 3)
    for y in 0..<height {
      let rowBase = y * stride
      for x in 0..<width {
        let src = rowBase + x * bpp
        let dst = (y * width + x) * 3
        switch colorType {
        case 0:
          let g = recon[src]
          rgb[dst] = g
          rgb[dst + 1] = g
          rgb[dst + 2] = g
        case 2:
          rgb[dst] = recon[src]
          rgb[dst + 1] = recon[src + bytesPerSample]
          rgb[dst + 2] = recon[src + 2 * bytesPerSample]
        case 3:
          let pi = Int(recon[src]) * 3
          guard pi + 2 < palette.count else {
            throw ImageDecodeError.invalidData("PNG palette index out of bounds.")
          }
          rgb[dst] = palette[pi]
          rgb[dst + 1] = palette[pi + 1]
          rgb[dst + 2] = palette[pi + 2]
        case 4:
          let g = Int(recon[src])
          let alpha = Int(recon[src + bytesPerSample])
          let blended = UInt8((g * alpha + 255 * (255 - alpha) + 127) / 255)
          rgb[dst] = blended
          rgb[dst + 1] = blended
          rgb[dst + 2] = blended
        case 6:
          let r = Int(recon[src])
          let g = Int(recon[src + bytesPerSample])
          let b = Int(recon[src + 2 * bytesPerSample])
          let alpha = Int(recon[src + 3 * bytesPerSample])
          let inv = 255 - alpha
          rgb[dst] = UInt8((r * alpha + 255 * inv + 127) / 255)
          rgb[dst + 1] = UInt8((g * alpha + 255 * inv + 127) / 255)
          rgb[dst + 2] = UInt8((b * alpha + 255 * inv + 127) / 255)
        default:
          break
        }
      }
    }
    return try RGBImage(width: width, height: height, pixels: rgb)
  }

  private static func paethPredictor(_ a: Int, _ b: Int, _ c: Int) -> Int {
    let p = a + b - c
    let pa = abs(p - a)
    let pb = abs(p - b)
    let pc = abs(p - c)
    if pa <= pb && pa <= pc { return a }
    if pb <= pc { return b }
    return c
  }

  // RFC 1950 zlib + RFC 1951 deflate インフレータ（外部ライブラリ依存ゼロ）。
  private static func inflateZlib(_ data: [UInt8]) throws -> [UInt8] {
    guard data.count >= 6 else {
      throw ImageDecodeError.invalidData("Truncated zlib stream.")
    }
    let cmf = data[0]
    let flg = data[1]
    guard (cmf & 0x0F) == 8, ((Int(cmf) << 8) | Int(flg)) % 31 == 0 else {
      throw ImageDecodeError.invalidData("Invalid zlib header.")
    }
    var bytePos = 2
    if (flg & 0x20) != 0 {
      bytePos += 4
    }
    guard bytePos < data.count else {
      throw ImageDecodeError.invalidData("Truncated zlib stream after header.")
    }

    var bitPos = bytePos * 8
    let totalBits = data.count * 8

    func readBits(_ count: Int) throws -> Int {
      guard count >= 0, bitPos + count <= totalBits else {
        throw ImageDecodeError.invalidData("Unexpected EOF in deflate stream.")
      }
      var result = 0
      for i in 0..<count {
        let b = Int((data[bitPos >> 3] >> (bitPos & 7)) & 1)
        result |= (b << i)
        bitPos += 1
      }
      return result
    }

    func alignToByte() {
      let rem = bitPos & 7
      if rem != 0 { bitPos += (8 - rem) }
    }

    struct HuffmanTree {
      let counts: [Int]
      let symbols: [Int]
      let maxBits: Int

      init(lengths: [Int]) throws {
        var maxLen = 0
        for l in lengths where l > maxLen { maxLen = l }
        var blCount = [Int](repeating: 0, count: maxLen + 1)
        for l in lengths where l > 0 { blCount[l] += 1 }
        var offsets = [Int](repeating: 0, count: maxLen + 1)
        var sum = 0
        for bits in 1...max(1, maxLen) {
          offsets[bits] = sum
          if bits <= maxLen { sum += blCount[bits] }
        }
        var syms = [Int](repeating: 0, count: sum)
        for (sym, len) in lengths.enumerated() where len > 0 {
          syms[offsets[len]] = sym
          offsets[len] += 1
        }
        self.counts = blCount
        self.symbols = syms
        self.maxBits = maxLen
      }

      func decode(nextBit: () throws -> Int) throws -> Int {
        var code = 0
        var first = 0
        var index = 0
        for len in 1...max(1, maxBits) {
          code |= try nextBit()
          let count = len < counts.count ? counts[len] : 0
          if code - count < first {
            return symbols[index + (code - first)]
          }
          index += count
          first += count
          first <<= 1
          code <<= 1
        }
        throw ImageDecodeError.invalidData("Invalid Huffman code in deflate stream.")
      }
    }

    let lengthBase = [
      3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
      35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258,
    ]
    let lengthExtra = [
      0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
      3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ]
    let distBase = [
      1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
      257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
    ]
    let distExtra = [
      0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6,
      7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13,
    ]
    let codeLenOrder = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15]

    var output: [UInt8] = []
    output.reserveCapacity(data.count * 4)

    var isFinal = false
    while !isFinal {
      isFinal = (try readBits(1)) != 0
      let btype = try readBits(2)
      if btype == 0 {
        alignToByte()
        let byteIdx = bitPos >> 3
        guard byteIdx + 4 <= data.count else {
          throw ImageDecodeError.invalidData("Truncated stored deflate block.")
        }
        let len = Int(data[byteIdx]) | (Int(data[byteIdx + 1]) << 8)
        let nlen = Int(data[byteIdx + 2]) | (Int(data[byteIdx + 3]) << 8)
        guard (len ^ 0xFFFF) == nlen, byteIdx + 4 + len <= data.count else {
          throw ImageDecodeError.invalidData("Corrupted stored deflate block length.")
        }
        output.append(contentsOf: data[(byteIdx + 4)..<(byteIdx + 4 + len)])
        bitPos = (byteIdx + 4 + len) * 8
      } else if btype == 1 || btype == 2 {
        let litLenTree: HuffmanTree
        let distTree: HuffmanTree
        if btype == 1 {
          var ll = [Int](repeating: 8, count: 288)
          for i in 144..<256 { ll[i] = 9 }
          for i in 256..<280 { ll[i] = 7 }
          litLenTree = try HuffmanTree(lengths: ll)
          distTree = try HuffmanTree(lengths: [Int](repeating: 5, count: 32))
        } else {
          let hlit = try readBits(5) + 257
          let hdist = try readBits(5) + 1
          let hclen = try readBits(4) + 4
          var clLens = [Int](repeating: 0, count: 19)
          for i in 0..<hclen {
            clLens[codeLenOrder[i]] = try readBits(3)
          }
          let clTree = try HuffmanTree(lengths: clLens)
          var allLens: [Int] = []
          allLens.reserveCapacity(hlit + hdist)
          while allLens.count < hlit + hdist {
            let sym = try clTree.decode { try readBits(1) }
            if sym < 16 {
              allLens.append(sym)
            } else if sym == 16 {
              guard let prev = allLens.last else {
                throw ImageDecodeError.invalidData("Invalid repeat code in dynamic Huffman table.")
              }
              let rep = try readBits(2) + 3
              allLens.append(contentsOf: repeatElement(prev, count: rep))
            } else if sym == 17 {
              let rep = try readBits(3) + 3
              allLens.append(contentsOf: repeatElement(0, count: rep))
            } else if sym == 18 {
              let rep = try readBits(7) + 11
              allLens.append(contentsOf: repeatElement(0, count: rep))
            }
          }
          litLenTree = try HuffmanTree(lengths: Array(allLens[0..<hlit]))
          distTree = try HuffmanTree(lengths: Array(allLens[hlit..<(hlit + hdist)]))
        }

        while true {
          let sym = try litLenTree.decode { try readBits(1) }
          if sym < 256 {
            output.append(UInt8(sym))
          } else if sym == 256 {
            break
          } else {
            let lenIdx = sym - 257
            guard lenIdx >= 0 && lenIdx < lengthBase.count else {
              throw ImageDecodeError.invalidData("Invalid deflate length symbol \(sym).")
            }
            let length = lengthBase[lenIdx] + (try readBits(lengthExtra[lenIdx]))
            let distSym = try distTree.decode { try readBits(1) }
            guard distSym >= 0 && distSym < distBase.count else {
              throw ImageDecodeError.invalidData("Invalid deflate distance symbol \(distSym).")
            }
            let distance = distBase[distSym] + (try readBits(distExtra[distSym]))
            guard distance > 0 && distance <= output.count else {
              throw ImageDecodeError.invalidData("Invalid deflate back-reference distance.")
            }
            for _ in 0..<length {
              output.append(output[output.count - distance])
            }
          }
        }
      } else {
        throw ImageDecodeError.invalidData("Reserved deflate block type 3.")
      }
    }
    return output
  }

  // MARK: - Baseline JPEG (SOF0) Decoder

  private static let jpegZigzag: [Int] = [
    0, 1, 8, 16, 9, 2, 3, 10,
    17, 24, 32, 25, 18, 11, 4, 5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13, 6, 7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63,
  ]

  private static func decodeBaselineJPEG(_ bytes: [UInt8]) throws -> RGBImage {
    struct HuffTable {
      var minCode = [Int](repeating: 0, count: 17)
      var maxCode = [Int](repeating: -1, count: 17)
      var valPtr = [Int](repeating: 0, count: 17)
      var values: [UInt8] = []
    }
    struct Component {
      let id: Int
      let hSamp: Int
      let vSamp: Int
      let qTableId: Int
      var dcTableId: Int = 0
      var acTableId: Int = 0
      var dcPred: Int = 0
    }

    var quantTables = [[Int]](repeating: [Int](repeating: 1, count: 64), count: 4)
    var dcTables = [HuffTable](repeating: HuffTable(), count: 4)
    var acTables = [HuffTable](repeating: HuffTable(), count: 4)
    var width = 0
    var height = 0
    var components: [Component] = []
    var restartInterval = 0
    var scanStart = -1

    var pos = 2
    while pos + 1 < bytes.count {
      guard bytes[pos] == 0xFF else {
        pos += 1
        continue
      }
      while pos < bytes.count && bytes[pos] == 0xFF { pos += 1 }
      guard pos < bytes.count else { break }
      let marker = bytes[pos]
      pos += 1
      if marker == 0xD9 { break }
      if marker == 0x01 || (marker >= 0xD0 && marker <= 0xD7) { continue }
      guard pos + 2 <= bytes.count else {
        throw ImageDecodeError.invalidData("Truncated JPEG marker length.")
      }
      let segLen = (Int(bytes[pos]) << 8) | Int(bytes[pos + 1])
      guard segLen >= 2, pos + segLen <= bytes.count else {
        throw ImageDecodeError.invalidData("Invalid JPEG marker segment length.")
      }
      let segStart = pos + 2
      let segEnd = pos + segLen

      switch marker {
      case 0xDB:
        var p = segStart
        while p < segEnd {
          let pqTq = bytes[p]
          p += 1
          let precision = Int(pqTq >> 4)
          let tq = Int(pqTq & 0x0F)
          guard tq < 4 else { throw ImageDecodeError.invalidData("Invalid JPEG DQT index.") }
          let elemBytes = (precision == 0) ? 1 : 2
          guard p + 64 * elemBytes <= segEnd else {
            throw ImageDecodeError.invalidData("Truncated JPEG DQT table.")
          }
          for i in 0..<64 {
            let v =
              (precision == 0)
              ? Int(bytes[p + i])
              : ((Int(bytes[p + i * 2]) << 8) | Int(bytes[p + i * 2 + 1]))
            quantTables[tq][jpegZigzag[i]] = v
          }
          p += 64 * elemBytes
        }

      case 0xC4:
        var p = segStart
        while p < segEnd {
          guard p + 17 <= segEnd else {
            throw ImageDecodeError.invalidData("Truncated JPEG DHT segment.")
          }
          let tcTh = bytes[p]
          p += 1
          let tableClass = Int(tcTh >> 4)
          let tableId = Int(tcTh & 0x0F)
          guard tableId < 4 else { throw ImageDecodeError.invalidData("Invalid JPEG DHT index.") }
          var counts = [Int](repeating: 0, count: 17)
          var totalVals = 0
          for i in 1...16 {
            counts[i] = Int(bytes[p + i - 1])
            totalVals += counts[i]
          }
          p += 16
          guard p + totalVals <= segEnd else {
            throw ImageDecodeError.invalidData("Truncated JPEG DHT symbol values.")
          }
          var table = HuffTable()
          table.values = Array(bytes[p..<(p + totalVals)])
          p += totalVals
          var code = 0
          var valIdx = 0
          for bits in 1...16 {
            if counts[bits] > 0 {
              table.valPtr[bits] = valIdx
              table.minCode[bits] = code
              table.maxCode[bits] = code + counts[bits] - 1
              valIdx += counts[bits]
              code += counts[bits]
            } else {
              table.maxCode[bits] = -1
            }
            code <<= 1
          }
          if tableClass == 0 {
            dcTables[tableId] = table
          } else {
            acTables[tableId] = table
          }
        }

      case 0xDD:
        if segLen >= 4 {
          restartInterval = (Int(bytes[segStart]) << 8) | Int(bytes[segStart + 1])
        }

      case 0xC0:
        guard segLen >= 8 else { throw ImageDecodeError.invalidData("Truncated JPEG SOF0.") }
        let precision = bytes[segStart]
        guard precision == 8 else {
          throw ImageDecodeError.unsupportedFormat("JPEG bit precision \(precision) not supported.")
        }
        height = (Int(bytes[segStart + 1]) << 8) | Int(bytes[segStart + 2])
        width = (Int(bytes[segStart + 3]) << 8) | Int(bytes[segStart + 4])
        let numComp = Int(bytes[segStart + 5])
        guard width > 0, height > 0, width <= maxDimension, height <= maxDimension,
          numComp == 1 || numComp == 3, segStart + 6 + numComp * 3 <= segEnd
        else {
          throw ImageDecodeError.unsupportedFormat("Unsupported JPEG SOF0 geometry.")
        }
        components = []
        for c in 0..<numComp {
          let base = segStart + 6 + c * 3
          let cid = Int(bytes[base])
          let hv = bytes[base + 1]
          let qid = Int(bytes[base + 2])
          components.append(
            Component(id: cid, hSamp: Int(hv >> 4), vSamp: Int(hv & 0x0F), qTableId: qid)
          )
        }

      case 0xC2:
        throw ImageDecodeError.unsupportedFormat(
          "Progressive JPEG (SOF2) is not supported directly; convert to PNG or Baseline JPEG."
        )

      case 0xDA:
        let ns = Int(bytes[segStart])
        guard ns == components.count, segStart + 1 + ns * 2 <= segEnd else {
          throw ImageDecodeError.invalidData("Malformed JPEG SOS header.")
        }
        for i in 0..<ns {
          let cs = Int(bytes[segStart + 1 + i * 2])
          let tdTa = bytes[segStart + 2 + i * 2]
          if let ci = components.firstIndex(where: { $0.id == cs }) {
            components[ci].dcTableId = Int(tdTa >> 4)
            components[ci].acTableId = Int(tdTa & 0x0F)
          }
        }
        scanStart = segEnd
        pos = bytes.count
        continue

      default:
        break
      }
      pos = segEnd
    }

    guard scanStart >= 0, width > 0, height > 0, !components.isEmpty else {
      throw ImageDecodeError.invalidData("JPEG missing SOF0 or SOS scan data.")
    }

    var maxH = 1
    var maxV = 1
    for comp in components {
      maxH = max(maxH, comp.hSamp)
      maxV = max(maxV, comp.vSamp)
    }

    var scanIdx = scanStart
    var bitBuf = 0
    var bitCount = 0

    func nextBit() throws -> Int {
      if bitCount == 0 {
        guard scanIdx < bytes.count else {
          throw ImageDecodeError.invalidData("Unexpected EOF in JPEG entropy stream.")
        }
        var b = Int(bytes[scanIdx])
        scanIdx += 1
        if b == 0xFF {
          guard scanIdx < bytes.count else {
            throw ImageDecodeError.invalidData("Unexpected EOF after 0xFF in JPEG stream.")
          }
          let next = bytes[scanIdx]
          scanIdx += 1
          if next != 0x00 {
            if next >= 0xD0 && next <= 0xD7 {
              b = Int(bytes[min(scanIdx, bytes.count - 1)])
              scanIdx += 1
            } else {
              b = 0
            }
          }
        }
        bitBuf = b
        bitCount = 8
      }
      bitCount -= 1
      return (bitBuf >> bitCount) & 1
    }

    func receiveBits(_ n: Int) throws -> Int {
      guard n > 0 else { return 0 }
      var v = 0
      for _ in 0..<n {
        v = (v << 1) | (try nextBit())
      }
      if v < (1 << (n - 1)) {
        v -= (1 << n) - 1
      }
      return v
    }

    func decodeHuff(_ table: HuffTable) throws -> Int {
      var code = 0
      for bits in 1...16 {
        code = (code << 1) | (try nextBit())
        if table.maxCode[bits] >= 0 && code <= table.maxCode[bits] {
          let idx = table.valPtr[bits] + (code - table.minCode[bits])
          return Int(table.values[idx])
        }
      }
      throw ImageDecodeError.invalidData("Invalid JPEG Huffman code.")
    }

    // 8x8 2D IDCT cosine table
    var cosTable = [Float](repeating: 0, count: 64)
    for u in 0..<8 {
      for x in 0..<8 {
        cosTable[u * 8 + x] = cosf(Float(2 * x + 1) * Float(u) * Float.pi / 16.0)
      }
    }
    let invSqrt2: Float = 1.0 / sqrtf(2.0)

    func idct8x8(_ coeffs: [Float]) -> [Float] {
      var tmp = [Float](repeating: 0, count: 64)
      for y in 0..<8 {
        for x in 0..<8 {
          var sum: Float = 0
          for u in 0..<8 {
            let cu: Float = (u == 0) ? invSqrt2 : 1.0
            sum += cu * coeffs[y * 8 + u] * cosTable[u * 8 + x]
          }
          tmp[y * 8 + x] = sum * 0.5
        }
      }
      var out = [Float](repeating: 0, count: 64)
      for y in 0..<8 {
        for x in 0..<8 {
          var sum: Float = 0
          for v in 0..<8 {
            let cv: Float = (v == 0) ? invSqrt2 : 1.0
            sum += cv * tmp[v * 8 + x] * cosTable[v * 8 + y]
          }
          out[y * 8 + x] = sum * 0.5 + 128.0
        }
      }
      return out
    }

    let mcuW = maxH * 8
    let mcuH = maxV * 8
    let mcusX = (width + mcuW - 1) / mcuW
    let mcusY = (height + mcuH - 1) / mcuH

    var rgb = [UInt8](repeating: 0, count: width * height * 3)
    var mcuCount = 0

    for my in 0..<mcusY {
      for mx in 0..<mcusX {
        if restartInterval > 0 && mcuCount > 0 && (mcuCount % restartInterval) == 0 {
          bitCount = 0
          if scanIdx + 1 < bytes.count && bytes[scanIdx] == 0xFF
            && bytes[scanIdx + 1] >= 0xD0 && bytes[scanIdx + 1] <= 0xD7
          {
            scanIdx += 2
          }
          for ci in 0..<components.count { components[ci].dcPred = 0 }
        }

        var compBlocks = [[[Float]]](repeating: [], count: components.count)
        for ci in 0..<components.count {
          let hSamp = components[ci].hSamp
          let vSamp = components[ci].vSamp
          let qTable = quantTables[components[ci].qTableId]
          let dcTable = dcTables[components[ci].dcTableId]
          let acTable = acTables[components[ci].acTableId]
          var blocks: [[Float]] = []
          blocks.reserveCapacity(hSamp * vSamp)

          for _ in 0..<(hSamp * vSamp) {
            var coeffs = [Float](repeating: 0, count: 64)
            let s = try decodeHuff(dcTable)
            let diff = try receiveBits(s)
            components[ci].dcPred += diff
            coeffs[0] = Float(components[ci].dcPred * qTable[0])

            var k = 1
            while k < 64 {
              let rs = try decodeHuff(acTable)
              if rs == 0 { break }
              let run = rs >> 4
              let size = rs & 0x0F
              if size == 0 {
                if run == 15 { k += 16 } else { break }
              } else {
                k += run
                guard k < 64 else { break }
                let val = try receiveBits(size)
                let zz = jpegZigzag[k]
                coeffs[zz] = Float(val * qTable[zz])
                k += 1
              }
            }
            blocks.append(idct8x8(coeffs))
          }
          compBlocks[ci] = blocks
        }

        for py in 0..<mcuH {
          let imgY = my * mcuH + py
          if imgY >= height { break }
          for px in 0..<mcuW {
            let imgX = mx * mcuW + px
            if imgX >= width { break }

            func sample(_ ci: Int) -> Float {
              let comp = components[ci]
              let sy = (py * comp.vSamp) / maxV
              let sx = (px * comp.hSamp) / maxH
              let blkIdx = (sy / 8) * comp.hSamp + (sx / 8)
              return compBlocks[ci][blkIdx][(sy % 8) * 8 + (sx % 8)]
            }

            let dst = (imgY * width + imgX) * 3
            if components.count == 1 {
              let v = clampU8(sample(0))
              rgb[dst] = v
              rgb[dst + 1] = v
              rgb[dst + 2] = v
            } else {
              let yVal = sample(0)
              let cb = sample(1) - 128.0
              let cr = sample(2) - 128.0
              rgb[dst] = clampU8(yVal + 1.402 * cr)
              rgb[dst + 1] = clampU8(yVal - 0.344136 * cb - 0.714136 * cr)
              rgb[dst + 2] = clampU8(yVal + 1.772 * cb)
            }
          }
        }
        mcuCount += 1
      }
    }

    return try RGBImage(width: width, height: height, pixels: rgb)
  }

  private static func clampU8(_ v: Float) -> UInt8 {
    if v <= 0 { return 0 }
    if v >= 255 { return 255 }
    return UInt8(v.rounded())
  }
}
