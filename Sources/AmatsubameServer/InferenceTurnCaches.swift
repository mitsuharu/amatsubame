import AmatsubameCore
import AmatsubameModel
import Foundation

// 画像データ URL およびデコード済み RGB ピクセル列の高速 128-bit ダイジェスト。
// 2 系統の独立 64-bit アキュムレータ + SplitMix64 最終撹拌により衝突耐性を確保し、
// Prompt Cache 用の Int32 互換な負の仮想画像トークン ID（-2_147_483_647 ... -1）を導出する。
internal struct VisionDigest128: Hashable, Sendable {
  let hi: UInt64
  let lo: UInt64

  static func splitMix64(_ value: UInt64) -> UInt64 {
    var z = value &+ 0x9E37_79B9_7F4A_7C15
    z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
    z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
    return z ^ (z >> 31)
  }

  static func digest(bytes: UnsafeRawBufferPointer, seedHi: UInt64 = 0, seedLo: UInt64 = 0)
    -> VisionDigest128
  {
    let count = bytes.count
    var h1 = seedHi ^ 0xCBF2_9CE4_8422_2325 ^ UInt64(count)
    var h2 = seedLo ^ 0x8422_2325_CBF2_9CE4 ^ (UInt64(count) &* 0x9E37_79B9_7F4A_7C15)
    guard let base = bytes.baseAddress, count > 0 else {
      return VisionDigest128(hi: splitMix64(h1), lo: splitMix64(h2))
    }

    let ptr = base.assumingMemoryBound(to: UInt8.self)
    var i = 0
    while i + 8 <= count {
      var word: UInt64 = 0
      withUnsafeMutableBytes(of: &word) { dst in
        dst.copyBytes(from: UnsafeRawBufferPointer(start: ptr.advanced(by: i), count: 8))
      }
      let le = UInt64(littleEndian: word)
      h1 = (h1 ^ le) &* 0x9E37_79B9_7F4A_7C15
      h1 = (h1 << 27) | (h1 >> 37)
      h2 = (h2 &+ (le ^ 0xA5A5_5A5A_F0F0_0F0F)) &* 0xBF58_476D_1CE4_E5B9
      h2 = (h2 << 31) | (h2 >> 33)
      i += 8
    }

    if i < count {
      var tail: UInt64 = 0
      var shift: UInt64 = 0
      while i < count {
        tail |= UInt64(ptr[i]) << shift
        shift += 8
        i += 1
      }
      h1 = (h1 ^ tail) &* 0x9E37_79B9_7F4A_7C15
      h2 = (h2 &+ tail) &* 0xBF58_476D_1CE4_E5B9
    }

    return VisionDigest128(
      hi: splitMix64(h1 ^ (h2 >> 29)),
      lo: splitMix64(h2 ^ (h1 >> 31))
    )
  }

  static func digest(utf8 text: String) -> VisionDigest128 {
    var copy = text
    return copy.withUTF8 { buf in
      digest(bytes: UnsafeRawBufferPointer(buf))
    }
  }

  static func digest(image: RGBImage) -> VisionDigest128 {
    let seedHi = splitMix64(UInt64(bitPattern: Int64(image.width)))
    let seedLo = splitMix64(UInt64(bitPattern: Int64(image.height)) ^ 0x517C_C1B7_2722_0A95)
    return image.pixels.withUnsafeBytes { raw in
      digest(bytes: raw, seedHi: seedHi, seedLo: seedLo)
    }
  }

  // PromptCacheDiskStore.makeDiskKey は Int32 単位でシリアライズするため、
  // 実語彙 ID（>= 0）と絶対に衝突せず Int32 で無損失な負整数（-2_147_483_647 ... -1）へ写像する。
  static func virtualVisionCacheTokenId(pixelDigest: VisionDigest128, tokenOffset: Int) -> Int {
    let offsetMix = splitMix64(
      pixelDigest.lo &+ UInt64(bitPattern: Int64(tokenOffset)) &* 0x9E37_79B9_7F4A_7C15
    )
    let mixed = splitMix64(pixelDigest.hi ^ offsetMix)
    let magnitude = Int(mixed & 0x7FFF_FFFE) + 1
    return -magnitude
  }
}

// アシスタント応答ターンで実際にモデルが出力したトークン ID 列（`<think>...`〜本文〜ツール呼び出し）を
// レンダリング後本文文字列と対応付けて LRU 保持するキャッシュ。
// 次ターンでの BPE 再トークナイズ揺れ（`\n`+`\n` [198, 198] vs `\n\n` [271] 等）を完全に排除し、
// マルチターン会話での `live_exact` / MTP ライブ KV 引き継ぎを 100% 維持する。
internal final class AssistantTurnTokenCache: @unchecked Sendable {
  private struct Entry {
    let tokenIds: [Int]
    var lastAccess: UInt64
  }

  private let lock = NSLock()
  private let maxEntries: Int
  private let maxTotalTokens: Int
  private var entries: [String: Entry] = [:]
  private var totalTokens = 0
  private var clock: UInt64 = 0

  init(maxEntries: Int = 128, maxTotalTokens: Int = 262_144) {
    self.maxEntries = max(1, maxEntries)
    self.maxTotalTokens = max(1024, maxTotalTokens)
  }

  func lookup(_ bodyText: String) -> [Int]? {
    lock.lock()
    defer { lock.unlock() }
    guard var entry = entries[bodyText] else { return nil }
    clock &+= 1
    entry.lastAccess = clock
    entries[bodyText] = entry
    return entry.tokenIds
  }

  func store(bodyText: String, tokenIds: [Int]) {
    guard !tokenIds.isEmpty, tokenIds.count <= maxTotalTokens else { return }
    lock.lock()
    defer { lock.unlock() }
    if let old = entries.removeValue(forKey: bodyText) {
      totalTokens = max(0, totalTokens - old.tokenIds.count)
    }
    clock &+= 1
    entries[bodyText] = Entry(tokenIds: tokenIds, lastAccess: clock)
    totalTokens += tokenIds.count
    evictIfNeededLocked(preserving: bodyText)
  }

  func clear() {
    lock.lock()
    entries.removeAll(keepingCapacity: false)
    totalTokens = 0
    lock.unlock()
  }

  private func evictIfNeededLocked(preserving protectedKey: String) {
    while entries.count > maxEntries || totalTokens > maxTotalTokens {
      guard
        let victimKey =
          entries
          .filter({ $0.key != protectedKey })
          .min(by: { $0.value.lastAccess < $1.value.lastAccess })?
          .key,
        let removed = entries.removeValue(forKey: victimKey)
      else {
        break
      }
      totalTokens = max(0, totalTokens - removed.tokenIds.count)
    }
  }
}

// マルチモーダル入力向けの 2 段 LRU キャッシュ:
// 1. 事前検証（validateChatRequest）から本実行（streamChatCompletion）への Base64/PNG 二重デコード回避
// 2. マルチターン Turn 2 以降での 27 層 Vision Encoder（ViT）再実行ゼロ化
internal final class VisionInputCache: @unchecked Sendable {
  enum PreparedImage: Sendable {
    case cached(pixelDigest: VisionDigest128, encoded: EncodedVisionImage)
    case needsEncode(urlDigest: VisionDigest128, pixelDigest: VisionDigest128, image: RGBImage)
  }

  private struct DecodedEntry {
    let pixelDigest: VisionDigest128
    let image: RGBImage
    var lastAccess: UInt64

    var byteSize: Int { image.pixels.count }
  }

  private struct EncodedEntry {
    let encoded: EncodedVisionImage
    var lastAccess: UInt64

    var byteSize: Int { encoded.embeddings.count * MemoryLayout<Float>.size }
  }

  private let lock = NSLock()
  private let maxDecodedEntries: Int
  private let maxDecodedBytes: Int
  private let maxEncodedEntries: Int
  private let maxEncodedBytes: Int

  private var decodedByURL: [VisionDigest128: DecodedEntry] = [:]
  private var decodedBytes = 0
  private var encodedByPixel: [VisionDigest128: EncodedEntry] = [:]
  private var urlToPixelDigest: [VisionDigest128: VisionDigest128] = [:]
  private var encodedBytes = 0
  private var clock: UInt64 = 0
  private var hits: UInt64 = 0
  private var misses: UInt64 = 0

  init(
    maxDecodedEntries: Int = 8,
    maxDecodedBytes: Int = 64 * 1024 * 1024,
    maxEncodedEntries: Int = 16,
    maxEncodedBytes: Int = 128 * 1024 * 1024
  ) {
    self.maxDecodedEntries = max(1, maxDecodedEntries)
    self.maxDecodedBytes = max(1024 * 1024, maxDecodedBytes)
    self.maxEncodedEntries = max(1, maxEncodedEntries)
    self.maxEncodedBytes = max(1024 * 1024, maxEncodedBytes)
  }

  static func estimateMergedTokenCount(
    width: Int,
    height: Int,
    config: Qwen4VisionConfig
  ) -> Int {
    let factor = config.alignmentFactor
    let defaultMin = max(factor * factor, 64 * 64)
    let defaultMax = config.imageSize * config.imageSize
    let target = Qwen4ImagePreprocessor.smartResizeDimensions(
      width: width,
      height: height,
      factor: factor,
      minPixels: defaultMin,
      maxPixels: defaultMax
    )
    let gridW = target.width / max(1, config.patchSize)
    let gridH = target.height / max(1, config.patchSize)
    return (gridW * gridH) / max(1, config.mergeFactor)
  }

  private static func validatedTrimmedDataURL(_ rawURL: String) throws -> String {
    let trimmed = rawURL.trimmingCharacters(in: .whitespacesAndNewlines)
    guard trimmed.lowercased().hasPrefix("data:") else {
      throw ModelError.invalidSamplingParameter(
        "Only base64 data URLs (data:image/...;base64,...) are supported for image_url in local offline mode."
      )
    }
    return trimmed
  }

  func validateAndEstimateTokenCount(
    dataURL rawURL: String,
    config: Qwen4VisionConfig
  ) throws -> Int {
    let trimmed = try Self.validatedTrimmedDataURL(rawURL)
    let urlDigest = VisionDigest128.digest(utf8: trimmed)

    lock.lock()
    if let pDigest = urlToPixelDigest[urlDigest], var enc = encodedByPixel[pDigest] {
      clock &+= 1
      enc.lastAccess = clock
      encodedByPixel[pDigest] = enc
      lock.unlock()
      return enc.encoded.tokenCount
    }
    if var dec = decodedByURL[urlDigest] {
      clock &+= 1
      dec.lastAccess = clock
      decodedByURL[urlDigest] = dec
      let width = dec.image.width
      let height = dec.image.height
      lock.unlock()
      return Self.estimateMergedTokenCount(width: width, height: height, config: config)
    }
    lock.unlock()

    let image = try ImageDecoder.decodeDataURL(trimmed)
    let pixelDigest = VisionDigest128.digest(image: image)

    lock.lock()
    storeDecodedLocked(urlDigest: urlDigest, pixelDigest: pixelDigest, image: image)
    lock.unlock()
    return Self.estimateMergedTokenCount(width: image.width, height: image.height, config: config)
  }

  func prepareForStream(dataURL rawURL: String) throws -> PreparedImage {
    let trimmed = try Self.validatedTrimmedDataURL(rawURL)
    let urlDigest = VisionDigest128.digest(utf8: trimmed)

    lock.lock()
    if let pDigest = urlToPixelDigest[urlDigest], var enc = encodedByPixel[pDigest] {
      clock &+= 1
      enc.lastAccess = clock
      encodedByPixel[pDigest] = enc
      hits &+= 1
      lock.unlock()
      return .cached(pixelDigest: pDigest, encoded: enc.encoded)
    }
    if var dec = decodedByURL[urlDigest] {
      if var enc = encodedByPixel[dec.pixelDigest] {
        clock &+= 1
        enc.lastAccess = clock
        encodedByPixel[dec.pixelDigest] = enc
        urlToPixelDigest[urlDigest] = dec.pixelDigest
        removeDecodedLocked(urlDigest: urlDigest)
        hits &+= 1
        lock.unlock()
        return .cached(pixelDigest: dec.pixelDigest, encoded: enc.encoded)
      }
      clock &+= 1
      dec.lastAccess = clock
      decodedByURL[urlDigest] = dec
      lock.unlock()
      return .needsEncode(urlDigest: urlDigest, pixelDigest: dec.pixelDigest, image: dec.image)
    }
    lock.unlock()

    let image = try ImageDecoder.decodeDataURL(trimmed)
    let pixelDigest = VisionDigest128.digest(image: image)

    lock.lock()
    if var enc = encodedByPixel[pixelDigest] {
      clock &+= 1
      enc.lastAccess = clock
      encodedByPixel[pixelDigest] = enc
      urlToPixelDigest[urlDigest] = pixelDigest
      hits &+= 1
      lock.unlock()
      return .cached(pixelDigest: pixelDigest, encoded: enc.encoded)
    }
    storeDecodedLocked(urlDigest: urlDigest, pixelDigest: pixelDigest, image: image)
    lock.unlock()
    return .needsEncode(urlDigest: urlDigest, pixelDigest: pixelDigest, image: image)
  }

  func lookupEncodedByPixel(_ pixelDigest: VisionDigest128, urlDigest: VisionDigest128)
    -> EncodedVisionImage?
  {
    lock.lock()
    defer { lock.unlock() }
    guard var enc = encodedByPixel[pixelDigest] else { return nil }
    clock &+= 1
    enc.lastAccess = clock
    encodedByPixel[pixelDigest] = enc
    urlToPixelDigest[urlDigest] = pixelDigest
    removeDecodedLocked(urlDigest: urlDigest)
    hits &+= 1
    return enc.encoded
  }

  func recordEncoded(
    urlDigest: VisionDigest128,
    pixelDigest: VisionDigest128,
    encoded: EncodedVisionImage
  ) {
    let entryBytes = encoded.embeddings.count * MemoryLayout<Float>.size
    lock.lock()
    defer { lock.unlock() }
    misses &+= 1
    removeDecodedLocked(urlDigest: urlDigest)
    guard entryBytes <= maxEncodedBytes else { return }

    if let old = encodedByPixel.removeValue(forKey: pixelDigest) {
      encodedBytes = max(0, encodedBytes - old.byteSize)
    }
    clock &+= 1
    encodedByPixel[pixelDigest] = EncodedEntry(encoded: encoded, lastAccess: clock)
    urlToPixelDigest[urlDigest] = pixelDigest
    encodedBytes += entryBytes

    while encodedByPixel.count > maxEncodedEntries || encodedBytes > maxEncodedBytes {
      guard
        let victimKey =
          encodedByPixel
          .filter({ $0.key != pixelDigest })
          .min(by: { $0.value.lastAccess < $1.value.lastAccess })?
          .key,
        let removed = encodedByPixel.removeValue(forKey: victimKey)
      else {
        break
      }
      encodedBytes = max(0, encodedBytes - removed.byteSize)
      urlToPixelDigest = urlToPixelDigest.filter { $0.value != victimKey }
    }
  }

  func stats() -> (hits: UInt64, misses: UInt64, entryCount: Int, byteCount: Int) {
    lock.lock()
    defer { lock.unlock() }
    return (hits, misses, encodedByPixel.count, encodedBytes)
  }

  func clear() {
    lock.lock()
    decodedByURL.removeAll(keepingCapacity: false)
    decodedBytes = 0
    encodedByPixel.removeAll(keepingCapacity: false)
    urlToPixelDigest.removeAll(keepingCapacity: false)
    encodedBytes = 0
    hits = 0
    misses = 0
    lock.unlock()
  }

  private func removeDecodedLocked(urlDigest: VisionDigest128) {
    if let removed = decodedByURL.removeValue(forKey: urlDigest) {
      decodedBytes = max(0, decodedBytes - removed.byteSize)
    }
  }

  private func storeDecodedLocked(
    urlDigest: VisionDigest128,
    pixelDigest: VisionDigest128,
    image: RGBImage
  ) {
    let bytes = image.pixels.count
    guard bytes <= maxDecodedBytes else { return }
    removeDecodedLocked(urlDigest: urlDigest)
    clock &+= 1
    decodedByURL[urlDigest] = DecodedEntry(
      pixelDigest: pixelDigest,
      image: image,
      lastAccess: clock
    )
    decodedBytes += bytes

    while decodedByURL.count > maxDecodedEntries || decodedBytes > maxDecodedBytes {
      guard
        let victimKey =
          decodedByURL
          .filter({ $0.key != urlDigest })
          .min(by: { $0.value.lastAccess < $1.value.lastAccess })?
          .key
      else {
        break
      }
      removeDecodedLocked(urlDigest: victimKey)
    }
  }
}
