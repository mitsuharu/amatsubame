import AmatsubameCore
import Foundation

// ディスク永続 Prompt Cache の軽量インデックスレコード（起動時は JSON のみ読み込み、
// 重いテンソル本体 `.kvsnap` はヒット時にのみ遅延ロードする）。
public struct PromptCacheDiskIndexEntry: Sendable, Codable, Equatable {
  public let diskKey: String
  public let modelFingerprint: String
  public let tokenIds: [Int]
  public let tokenCount: Int
  public let byteSize: UInt64
  public var lastAccessEpochSec: Double
  public var isPinned: Bool

  public init(
    diskKey: String,
    modelFingerprint: String,
    tokenIds: [Int],
    tokenCount: Int,
    byteSize: UInt64,
    lastAccessEpochSec: Double,
    isPinned: Bool
  ) {
    self.diskKey = diskKey
    self.modelFingerprint = modelFingerprint
    self.tokenIds = tokenIds
    self.tokenCount = tokenCount
    self.byteSize = byteSize
    self.lastAccessEpochSec = lastAccessEpochSec
    self.isPinned = isPinned
  }
}

// Qwen4FullPrefixSnapshot のゼロ依存バイナリ永続化ストア。
// - ファイル構造: Magic("AMPC0001") + version + ヘッダ + KV 層生バイト + GDN 層 + PLE 層 + 末尾 FNV-1a 64-bit チェックサム
// - 書き込みは `.tmp` -> 置換のアトミック更新で行い、強制終了・クラッシュ時も壊れたキャッシュを残さない。
// - 非同期シリアルキューでディスクへ書き出すため、推論リクエスト応答レイテンシに一切影響しない。
public final class PromptCacheDiskStore: @unchecked Sendable {
  private static let magic: [UInt8] = Array("AMPC0001".utf8)
  private static let formatVersion: UInt32 = 1

  public let directoryURL: URL
  public let maxBytes: UInt64

  private let lock = NSLock()
  private let writeQueue = DispatchQueue(
    label: "amatsubame.prompt-cache.disk-writer", qos: .utility)
  private var entriesByKey: [String: PromptCacheDiskIndexEntry] = [:]
  private var totalBytesStored: UInt64 = 0

  public init(directoryURL: URL, maxBytes: UInt64) throws {
    self.directoryURL = directoryURL
    self.maxBytes = maxBytes
    try FileManager.default.createDirectory(
      at: directoryURL, withIntermediateDirectories: true)
    loadIndexFromDisk()
  }

  public static func defaultCacheDirectory() -> URL {
    FileManager.default.homeDirectoryForCurrentUser
      .appendingPathComponent(".amatsubame", isDirectory: true)
      .appendingPathComponent("prompt-cache", isDirectory: true)
  }

  // モデル構成・KV 精度・ページサイズから衝突しない決定論的フィンガープリントを生成する。
  public static func makeModelFingerprint(
    modelId: String,
    config: Qwen4Config,
    kvPrecision: KVStoragePrecision,
    kvPageSize: Int
  ) -> String {
    let raw =
      "\(modelId)|L\(config.numHiddenLayers)|H\(config.hiddenSize)|V\(config.vocabSize)"
      + "|AH\(config.numAttentionHeads)|KV\(config.numKeyValueHeads)|HD\(config.headDim)"
      + "|E\(config.numExperts)|K\(config.numExpertsPerTok)|P\(kvPrecision.rawValue)|PS\(kvPageSize)"
    return hexDigest128(Array(raw.utf8))
  }

  public static func makeDiskKey(modelFingerprint: String, tokenIds: [Int]) -> String {
    var bytes: [UInt8] = Array(modelFingerprint.utf8)
    bytes.append(0x3A)  // ':'
    bytes.reserveCapacity(bytes.count + tokenIds.count * 4)
    for tok in tokenIds {
      var v = UInt32(bitPattern: Int32(truncatingIfNeeded: tok)).littleEndian
      withUnsafeBytes(of: &v) { bytes.append(contentsOf: $0) }
    }
    return hexDigest128(bytes)
  }

  public func entries(for modelFingerprint: String) -> [PromptCacheDiskIndexEntry] {
    lock.lock()
    defer { lock.unlock() }
    return entriesByKey.values.filter { $0.modelFingerprint == modelFingerprint }
  }

  public func summary(for modelFingerprint: String) -> (count: Int, bytes: UInt64) {
    lock.lock()
    defer { lock.unlock() }
    var count = 0
    var bytes: UInt64 = 0
    for entry in entriesByKey.values where entry.modelFingerprint == modelFingerprint {
      count += 1
      bytes += entry.byteSize
    }
    return (count, bytes)
  }

  public func contains(diskKey: String) -> Bool {
    lock.lock()
    defer { lock.unlock() }
    return entriesByKey[diskKey] != nil
  }

  public func saveAsync(
    diskKey: String,
    modelFingerprint: String,
    tokenIds: [Int],
    snapshot: Qwen4FullPrefixSnapshot,
    isPinned: Bool
  ) {
    guard maxBytes > 0 else { return }
    writeQueue.async { [weak self] in
      self?.saveSyncInternal(
        diskKey: diskKey,
        modelFingerprint: modelFingerprint,
        tokenIds: tokenIds,
        snapshot: snapshot,
        isPinned: isPinned
      )
    }
  }

  public func flushPendingWrites() {
    writeQueue.sync {}
  }

  public func load(diskKey: String) -> Qwen4FullPrefixSnapshot? {
    // まだ非同期書込中なら完了を待つ（通常 RAM ヒットが先行するため稀）。
    writeQueue.sync {}
    let fileURL = blobURL(for: diskKey)
    guard let data = try? Data(contentsOf: fileURL),
      let decoded = Self.decodeSnapshot(from: data)
    else {
      // 破損または消失していたファイルはインデックスから自動除去する。
      removeEntry(diskKey: diskKey)
      return nil
    }
    lock.lock()
    if var entry = entriesByKey[diskKey] {
      entry.lastAccessEpochSec = Date().timeIntervalSince1970
      entriesByKey[diskKey] = entry
      persistIndexLocked()
    }
    lock.unlock()
    return decoded
  }

  public func clearAll() {
    writeQueue.sync {}
    lock.lock()
    let keys = Array(entriesByKey.keys)
    entriesByKey.removeAll()
    totalBytesStored = 0
    persistIndexLocked()
    lock.unlock()
    for key in keys {
      try? FileManager.default.removeItem(at: blobURL(for: key))
    }
  }

  public func clear(modelFingerprint: String) {
    writeQueue.sync {}
    lock.lock()
    let victims = entriesByKey.values.filter { $0.modelFingerprint == modelFingerprint }.map(
      \.diskKey)
    for key in victims {
      if let removed = entriesByKey.removeValue(forKey: key) {
        totalBytesStored =
          totalBytesStored >= removed.byteSize
          ? totalBytesStored - removed.byteSize : 0
      }
    }
    persistIndexLocked()
    lock.unlock()
    for key in victims {
      try? FileManager.default.removeItem(at: blobURL(for: key))
    }
  }

  // MARK: - 内部永続化・LRU 退避

  private var indexURL: URL {
    directoryURL.appendingPathComponent("index.json")
  }

  private func blobURL(for diskKey: String) -> URL {
    directoryURL.appendingPathComponent("\(diskKey).kvsnap")
  }

  private func saveSyncInternal(
    diskKey: String,
    modelFingerprint: String,
    tokenIds: [Int],
    snapshot: Qwen4FullPrefixSnapshot,
    isPinned: Bool
  ) {
    let payload = Self.encodeSnapshot(snapshot)
    let byteSize = UInt64(payload.count)
    guard byteSize <= maxBytes else { return }

    let targetURL = blobURL(for: diskKey)
    let tmpURL = directoryURL.appendingPathComponent("\(diskKey).kvsnap.tmp")
    do {
      try payload.write(to: tmpURL, options: [])
      let fm = FileManager.default
      if fm.fileExists(atPath: targetURL.path) {
        try fm.removeItem(at: targetURL)
      }
      try fm.moveItem(at: tmpURL, to: targetURL)
    } catch {
      try? FileManager.default.removeItem(at: tmpURL)
      return
    }

    lock.lock()
    if let old = entriesByKey[diskKey] {
      totalBytesStored = totalBytesStored >= old.byteSize ? totalBytesStored - old.byteSize : 0
    }
    let entry = PromptCacheDiskIndexEntry(
      diskKey: diskKey,
      modelFingerprint: modelFingerprint,
      tokenIds: tokenIds,
      tokenCount: snapshot.tokenCount,
      byteSize: byteSize,
      lastAccessEpochSec: Date().timeIntervalSince1970,
      isPinned: isPinned || (entriesByKey[diskKey]?.isPinned ?? false)
    )
    entriesByKey[diskKey] = entry
    totalBytesStored += byteSize

    var evictedKeys: [String] = []
    if totalBytesStored > maxBytes {
      // 未ピン留めの古いエントリから優先的に LRU 追い出しし、それでも溢れる場合はピン留め最古を追い出す。
      let candidates = entriesByKey.values
        .filter { $0.diskKey != diskKey }
        .sorted { lhs, rhs in
          if lhs.isPinned != rhs.isPinned { return !lhs.isPinned }
          return lhs.lastAccessEpochSec < rhs.lastAccessEpochSec
        }
      for victim in candidates {
        guard totalBytesStored > maxBytes else { break }
        if let removed = entriesByKey.removeValue(forKey: victim.diskKey) {
          totalBytesStored =
            totalBytesStored >= removed.byteSize
            ? totalBytesStored - removed.byteSize : 0
          evictedKeys.append(removed.diskKey)
        }
      }
    }
    persistIndexLocked()
    lock.unlock()

    for key in evictedKeys {
      try? FileManager.default.removeItem(at: blobURL(for: key))
    }
  }

  private func removeEntry(diskKey: String) {
    lock.lock()
    if let removed = entriesByKey.removeValue(forKey: diskKey) {
      totalBytesStored =
        totalBytesStored >= removed.byteSize
        ? totalBytesStored - removed.byteSize : 0
      persistIndexLocked()
    }
    lock.unlock()
    try? FileManager.default.removeItem(at: blobURL(for: diskKey))
  }

  private func loadIndexFromDisk() {
    guard let data = try? Data(contentsOf: indexURL),
      let list = try? JSONDecoder().decode([PromptCacheDiskIndexEntry].self, from: data)
    else {
      return
    }
    let fm = FileManager.default
    var map: [String: PromptCacheDiskIndexEntry] = [:]
    var total: UInt64 = 0
    for entry in list {
      let path = blobURL(for: entry.diskKey).path
      guard fm.fileExists(atPath: path) else { continue }
      map[entry.diskKey] = entry
      total += entry.byteSize
    }
    lock.lock()
    entriesByKey = map
    totalBytesStored = total
    lock.unlock()
  }

  private func persistIndexLocked() {
    let list = Array(entriesByKey.values)
    guard let encoded = try? JSONEncoder().encode(list) else { return }
    let tmpURL = directoryURL.appendingPathComponent("index.json.tmp")
    do {
      try encoded.write(to: tmpURL, options: [])
      let fm = FileManager.default
      if fm.fileExists(atPath: indexURL.path) {
        try fm.removeItem(at: indexURL)
      }
      try fm.moveItem(at: tmpURL, to: indexURL)
    } catch {
      try? FileManager.default.removeItem(at: tmpURL)
    }
  }

  // MARK: - 高速バイナリエンコード / デコード（ゼロ外部依存 + FNV-1a 64-bit チェックサム）

  public static func encodeSnapshot(_ snap: Qwen4FullPrefixSnapshot) -> Data {
    var buf = Data()
    buf.reserveCapacity(snap.estimatedBytes + 1024)

    func appendU32(_ v: UInt32) {
      var le = v.littleEndian
      withUnsafeBytes(of: &le) { buf.append(contentsOf: $0) }
    }
    func appendI64(_ v: Int64) {
      var le = v.littleEndian
      withUnsafeBytes(of: &le) { buf.append(contentsOf: $0) }
    }
    func appendFloats(_ arr: [Float]) {
      appendU32(UInt32(arr.count))
      arr.withUnsafeBytes { buf.append(contentsOf: $0) }
    }

    buf.append(contentsOf: magic)
    appendU32(formatVersion)
    appendU32(UInt32(snap.tokenCount))
    let precCode: UInt32
    switch snap.kvPrecision {
    case .float32: precCode = 0
    case .float16: precCode = 1
    case .int8Block32: precCode = 2
    }
    appendU32(precCode)

    let sortedKV = snap.kvLayers.keys.sorted()
    let sortedGDN = snap.stepState.deltaNetStates.keys.sorted()
    let sortedPLE = snap.stepState.pleStates.keys.sorted()
    appendU32(UInt32(sortedKV.count))
    appendU32(UInt32(sortedGDN.count))
    appendU32(UInt32(sortedPLE.count))

    for layerIdx in sortedKV {
      let kv = snap.kvLayers[layerIdx]!
      appendU32(UInt32(layerIdx))
      appendU32(UInt32(kv.seqLen))
      appendU32(UInt32(kv.numKVHeads))
      appendU32(UInt32(kv.headDim))
      let dtypeCode: UInt32
      switch kv.storageDType {
      case .float16: dtypeCode = 1
      case .int8: dtypeCode = 2
      default: dtypeCode = 0
      }
      appendU32(dtypeCode)
      appendU32(UInt32(kv.kRawBytes.count))
      buf.append(kv.kRawBytes)
      appendU32(UInt32(kv.vRawBytes.count))
      buf.append(kv.vRawBytes)
      appendU32(UInt32(kv.indexerSeqLen))
      appendU32(UInt32(kv.indexerRowDim))
      appendU32(UInt32(kv.indexerCompressRatio))
      appendU32(UInt32(kv.indexerRawBytes.count))
      buf.append(kv.indexerRawBytes)
    }

    for layerIdx in sortedGDN {
      let st = snap.stepState.deltaNetStates[layerIdx]!
      appendU32(UInt32(layerIdx))
      appendU32(UInt32(st.convDim))
      appendU32(UInt32(st.convHistoryLength))
      appendU32(UInt32(st.numVHeads))
      appendU32(UInt32(st.headKDim))
      appendU32(UInt32(st.headVDim))
      appendFloats(st.convHistory)
      appendFloats(st.recurrentState)
    }

    for layerIdx in sortedPLE {
      let st = snap.stepState.pleStates[layerIdx]!
      appendU32(UInt32(layerIdx))
      appendU32(UInt32(st.contextLength))
      appendI64(Int64(st.eosTokenId))
      appendU32(UInt32(st.hcWidth))
      appendU32(UInt32(st.convHistoryLength))
      appendU32(UInt32(st.previousTokens.count))
      for tok in st.previousTokens {
        appendI64(Int64(tok))
      }
      appendFloats(st.convHistory)
    }

    let checksum = fnv1a64(buf)
    var leSum = checksum.littleEndian
    withUnsafeBytes(of: &leSum) { buf.append(contentsOf: $0) }
    return buf
  }

  public static func decodeSnapshot(from data: Data) -> Qwen4FullPrefixSnapshot? {
    guard data.count >= magic.count + 8 + 24 else { return nil }
    let payloadEnd = data.count - 8
    let payload = data.prefix(payloadEnd)
    let storedChecksum: UInt64 = data.suffix(8).withUnsafeBytes { raw in
      UInt64(littleEndian: raw.loadUnaligned(as: UInt64.self))
    }
    guard fnv1a64(payload) == storedChecksum else { return nil }

    var cursor = 0
    func readBytes(_ n: Int) -> Data? {
      guard n >= 0, cursor + n <= payloadEnd else { return nil }
      let sub = Data(data[cursor..<(cursor + n)])
      cursor += n
      return sub
    }
    func readU32() -> UInt32? {
      guard cursor + 4 <= payloadEnd else { return nil }
      let v = data[cursor..<(cursor + 4)].withUnsafeBytes {
        UInt32(littleEndian: $0.loadUnaligned(as: UInt32.self))
      }
      cursor += 4
      return v
    }
    func readI64() -> Int64? {
      guard cursor + 8 <= payloadEnd else { return nil }
      let v = data[cursor..<(cursor + 8)].withUnsafeBytes {
        Int64(littleEndian: $0.loadUnaligned(as: Int64.self))
      }
      cursor += 8
      return v
    }
    func readFloats() -> [Float]? {
      guard let countU32 = readU32() else { return nil }
      let count = Int(countU32)
      let byteCount = count * 4
      guard cursor + byteCount <= payloadEnd else { return nil }
      var out = [Float](repeating: 0, count: count)
      if byteCount > 0 {
        out.withUnsafeMutableBytes { dst in
          data.copyBytes(to: dst.bindMemory(to: UInt8.self), from: cursor..<(cursor + byteCount))
        }
      }
      cursor += byteCount
      return out
    }

    guard let m = readBytes(magic.count), Array(m) == magic else { return nil }
    guard let ver = readU32(), ver == formatVersion else { return nil }
    guard let tokCountU32 = readU32(),
      let precCode = readU32(),
      let kvCount = readU32(),
      let gdnCount = readU32(),
      let pleCount = readU32()
    else { return nil }

    let kvPrecision: KVStoragePrecision
    switch precCode {
    case 0: kvPrecision = .float32
    case 1: kvPrecision = .float16
    case 2: kvPrecision = .int8Block32
    default: return nil
    }

    var kvLayers: [Int: LayerKVSnapshot] = [:]
    kvLayers.reserveCapacity(Int(kvCount))
    for _ in 0..<Int(kvCount) {
      guard let layerIdx = readU32(),
        let seqLen = readU32(),
        let numKVHeads = readU32(),
        let headDim = readU32(),
        let dtypeCode = readU32(),
        let kLen = readU32(),
        let kRaw = readBytes(Int(kLen)),
        let vLen = readU32(),
        let vRaw = readBytes(Int(vLen)),
        let idxSeq = readU32(),
        let idxRow = readU32(),
        let idxRatio = readU32(),
        let idxLen = readU32(),
        let idxRaw = readBytes(Int(idxLen))
      else { return nil }
      let storageDType: DType
      switch dtypeCode {
      case 1: storageDType = .float16
      case 2: storageDType = .int8
      default: storageDType = .float32
      }
      kvLayers[Int(layerIdx)] = LayerKVSnapshot(
        seqLen: Int(seqLen),
        numKVHeads: Int(numKVHeads),
        headDim: Int(headDim),
        storageDType: storageDType,
        kRawBytes: kRaw,
        vRawBytes: vRaw,
        indexerSeqLen: Int(idxSeq),
        indexerRowDim: Int(idxRow),
        indexerCompressRatio: Int(idxRatio),
        indexerRawBytes: idxRaw
      )
    }

    var gdnStates: [Int: GatedDeltaNetState] = [:]
    gdnStates.reserveCapacity(Int(gdnCount))
    for _ in 0..<Int(gdnCount) {
      guard let layerIdx = readU32(),
        let convDim = readU32(),
        let convHistLen = readU32(),
        let numVHeads = readU32(),
        let headKDim = readU32(),
        let headVDim = readU32(),
        let convHist = readFloats(),
        let recState = readFloats()
      else { return nil }
      var st = GatedDeltaNetState(
        convDim: Int(convDim),
        convKernelDim: Int(convHistLen) + 1,
        numVHeads: Int(numVHeads),
        headKDim: Int(headKDim),
        headVDim: Int(headVDim)
      )
      st.convHistory = convHist
      st.recurrentState = recState
      gdnStates[Int(layerIdx)] = st
    }

    var pleStates: [Int: PLEState] = [:]
    pleStates.reserveCapacity(Int(pleCount))
    for _ in 0..<Int(pleCount) {
      guard let layerIdx = readU32(),
        let ctxLen = readU32(),
        let eosId = readI64(),
        let hcWidth = readU32(),
        let convHistLen = readU32(),
        let prevCount = readU32()
      else { return nil }
      var prevToks: [Int] = []
      prevToks.reserveCapacity(Int(prevCount))
      for _ in 0..<Int(prevCount) {
        guard let t = readI64() else { return nil }
        prevToks.append(Int(t))
      }
      guard let convHist = readFloats() else { return nil }
      let ngramSize = Int(ctxLen) + 1
      let convKernelSize = ngramSize > 0 ? (Int(convHistLen) / ngramSize) + 1 : 1
      var st = PLEState(
        ngramSize: ngramSize,
        eosTokenId: Int(eosId),
        hcWidth: Int(hcWidth),
        convKernelSize: convKernelSize
      )
      st.previousTokens = prevToks
      st.convHistory = convHist
      pleStates[Int(layerIdx)] = st
    }

    guard cursor == payloadEnd else { return nil }
    return Qwen4FullPrefixSnapshot(
      tokenCount: Int(tokCountU32),
      kvPrecision: kvPrecision,
      kvLayers: kvLayers,
      stepState: Qwen4StepStateSnapshot(deltaNetStates: gdnStates, pleStates: pleStates)
    )
  }

  // MARK: - ハッシュヘルパ（純 Swift・ゼロ依存）

  private static func fnv1a64(_ data: Data) -> UInt64 {
    var h: UInt64 = 0xcbf2_9ce4_8422_2325
    data.withUnsafeBytes { raw in
      let ptr = raw.bindMemory(to: UInt8.self)
      for i in 0..<ptr.count {
        h ^= UInt64(ptr[i])
        h = h &* 0x0000_0100_0000_01b3
      }
    }
    return h
  }

  private static func hexDigest128(_ bytes: [UInt8]) -> String {
    // 2 本の独立シード FNV-1a 64-bit で 128-bit ダイジェスト（32 桁 hex）を生成。
    var h1: UInt64 = 0xcbf2_9ce4_8422_2325
    var h2: UInt64 = 0x8422_2325_cbf2_9ce4
    for (idx, b) in bytes.enumerated() {
      h1 ^= UInt64(b)
      h1 = h1 &* 0x0000_0100_0000_01b3
      h2 ^= UInt64(b) ^ UInt64((idx &* 131) & 0xFF)
      h2 = h2 &* 0x0000_0100_0000_01b3
      h2 = (h2 << 7) | (h2 >> 57)
    }
    return String(format: "%016llx%016llx", h1, h2)
  }
}
