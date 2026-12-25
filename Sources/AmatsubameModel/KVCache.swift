import AmatsubameCore
import Foundation

// KV キャッシュのページ内格納精度。
// 長コンテキスト（32K〜128K+）で VRAM 使用量を FP16 で 2x、Q8（32 要素対称 Int8 ブロック）で約 3.76x 圧縮する。
public enum KVStoragePrecision: String, Sendable, Hashable, Codable, CaseIterable {
  case float32 = "f32"
  case float16 = "f16"
  case int8Block32 = "q8"

  // 1 トークン（K と V の両方、要素数 = 2 * numKVHeads * headDim）あたりの格納バイト数。
  public func bytesPerToken(numKVHeads: Int, headDim: Int) -> Int {
    let elementsPerTensor = numKVHeads * headDim
    switch self {
    case .float32:
      return elementsPerTensor * 4 * 2
    case .float16:
      return elementsPerTensor * 2 * 2
    case .int8Block32:
      if headDim > 0 && headDim.isMultiple(of: 32) {
        return numKVHeads * Q8KVBlockLayout.headRowBytes(headDim: headDim) * 2
      }
      let blocks = (elementsPerTensor + 31) / 32
      return blocks * 34 * 2
    }
  }

  // GPU 常駐 KV キャッシュ（AttentionDeviceKVBox）で使用する格納 DType を決定する。
  // headDim が 32 の倍数であれば Q8_0（.int8）を有効化し、極小テスト等で非 32 倍数の場合のみ FP16 へ安全フォールバックする。
  public func deviceStorageDType(headDim: Int) -> DType {
    switch self {
    case .float32:
      return .float32
    case .float16:
      return .float16
    case .int8Block32:
      return (headDim > 0 && headDim.isMultiple(of: 32)) ? .int8 : .float16
    }
  }

  public static func estimatedTotalBytes(
    numFullAttentionLayers: Int,
    numKVHeads: Int,
    headDim: Int,
    tokens: Int,
    precision: KVStoragePrecision
  ) -> Int {
    numFullAttentionLayers * tokens
      * precision.bytesPerToken(numKVHeads: numKVHeads, headDim: headDim)
  }
}

// Lightning Indexer が計算したスパース選択の統計情報。
public struct SparseAttentionStats: Sendable, Equatable {
  public var denseQueries: Int
  public var sparseQueries: Int
  public var totalCandidateKVTokens: Int
  public var totalSelectedKVTokens: Int

  public init(
    denseQueries: Int = 0,
    sparseQueries: Int = 0,
    totalCandidateKVTokens: Int = 0,
    totalSelectedKVTokens: Int = 0
  ) {
    self.denseQueries = denseQueries
    self.sparseQueries = sparseQueries
    self.totalCandidateKVTokens = totalCandidateKVTokens
    self.totalSelectedKVTokens = totalSelectedKVTokens
  }

  public var kvReadRatio: Double {
    guard totalCandidateKVTokens > 0 else { return 1.0 }
    return Double(totalSelectedKVTokens) / Double(totalCandidateKVTokens)
  }

  public mutating func merge(_ other: SparseAttentionStats) {
    denseQueries += other.denseQueries
    sparseQueries += other.sparseQueries
    totalCandidateKVTokens += other.totalCandidateKVTokens
    totalSelectedKVTokens += other.totalSelectedKVTokens
  }
}

// Lightning Indexer の圧縮済みグループキーキャッシュ（compressRatio トークンごとに平均プーリング）。
// 投機的デコードのロールバック（truncate）にも正確に追従するため、完了グループと未完末尾を整合管理する。
public struct IndexerKeyCache: Sendable {
  public let numKVHeads: Int
  public let headDim: Int
  public let compressRatio: Int
  public private(set) var seqLen: Int

  // 完了済みグループの圧縮キー: [completeGroupCount, numKVHeads, headDim]
  public private(set) var groupKeys: [Float]
  // 生トークンキー（truncate 時に未完グループの再構築や境界巻き戻しを正確に行うため最新ページ分を含め保持）
  // 1 トークンあたり numKVHeads(1) * headDim(128) = 128 要素（FP16 相当で 256B）と軽量。
  private var rawKeys: [Float]

  public var tokenStride: Int {
    numKVHeads * headDim
  }

  public var completeGroupCount: Int {
    guard compressRatio > 0 else { return 0 }
    return seqLen / compressRatio
  }

  // スナップショット永続化用の生トークンキー参照（[seqLen * numKVHeads * headDim]）。
  public var rawKeyValues: [Float] {
    rawKeys
  }

  public init(numKVHeads: Int, headDim: Int, compressRatio: Int) {
    self.numKVHeads = numKVHeads
    self.headDim = headDim
    self.compressRatio = max(1, compressRatio)
    self.seqLen = 0
    self.groupKeys = []
    self.rawKeys = []
  }

  public mutating func append(keys newKeys: [Float], tokenCount: Int) throws {
    let stride = tokenStride
    let expected = tokenCount * stride
    guard newKeys.count == expected else {
      throw ModelError.invalidCacheState(
        "IndexerKeyCache append mismatch: expected \(expected), got \(newKeys.count)."
      )
    }
    let prevComplete = completeGroupCount
    rawKeys.append(contentsOf: newKeys)
    seqLen += tokenCount
    let nextComplete = completeGroupCount

    if nextComplete > prevComplete {
      let invR = 1.0 / Float(compressRatio)
      groupKeys.reserveCapacity(nextComplete * stride)
      for g in prevComplete..<nextComplete {
        let tokenStart = g * compressRatio
        for d in 0..<stride {
          var sum: Float = 0
          for offset in 0..<compressRatio {
            sum += rawKeys[(tokenStart + offset) * stride + d]
          }
          groupKeys.append(sum * invR)
        }
      }
    }
  }

  public mutating func truncate(to newSeqLen: Int) throws {
    guard newSeqLen >= 0 && newSeqLen <= seqLen else {
      throw ModelError.invalidCacheState(
        "Cannot truncate IndexerKeyCache from \(seqLen) to \(newSeqLen)."
      )
    }
    let stride = tokenStride
    let keepRaw = newSeqLen * stride
    if keepRaw < rawKeys.count {
      rawKeys.removeSubrange(keepRaw..<rawKeys.count)
    }
    seqLen = newSeqLen
    let keepGroups = completeGroupCount * stride
    if keepGroups < groupKeys.count {
      groupKeys.removeSubrange(keepGroups..<groupKeys.count)
    }
  }

  public mutating func reset() {
    rawKeys.removeAll(keepingCapacity: true)
    groupKeys.removeAll(keepingCapacity: true)
    seqLen = 0
  }
}

// 固定トークン数（pageSize）単位で KV を保持するページ。
// ページプールから再利用されるため、長コンテキストでも連続配列の再確保・断片化を起こさない。
private struct KVPage: Sendable {
  enum Storage: Sendable {
    case float32(keys: [Float], values: [Float])
    case float16(keys: [UInt16], values: [UInt16])
    case int8Block32(
      keyQuants: [Int8],
      keyScales: [UInt16],
      valueQuants: [Int8],
      valueScales: [UInt16]
    )
  }

  let pageSize: Int
  let tokenElements: Int
  var storage: Storage

  init(pageSize: Int, tokenElements: Int, precision: KVStoragePrecision) {
    self.pageSize = pageSize
    self.tokenElements = tokenElements
    let totalElements = pageSize * tokenElements
    switch precision {
    case .float32:
      self.storage = .float32(
        keys: [Float](repeating: 0, count: totalElements),
        values: [Float](repeating: 0, count: totalElements)
      )
    case .float16:
      self.storage = .float16(
        keys: [UInt16](repeating: 0, count: totalElements),
        values: [UInt16](repeating: 0, count: totalElements)
      )
    case .int8Block32:
      let blocksPerToken = (tokenElements + 31) / 32
      let totalQuants = pageSize * blocksPerToken * 32
      let totalScales = pageSize * blocksPerToken
      self.storage = .int8Block32(
        keyQuants: [Int8](repeating: 0, count: totalQuants),
        keyScales: [UInt16](repeating: 0, count: totalScales),
        valueQuants: [Int8](repeating: 0, count: totalQuants),
        valueScales: [UInt16](repeating: 0, count: totalScales)
      )
    }
  }

  var byteCount: Int {
    switch storage {
    case .float32(let k, let v):
      return (k.count + v.count) * 4
    case .float16(let k, let v):
      return (k.count + v.count) * 2
    case .int8Block32(let kq, let ks, let vq, let vs):
      return kq.count + vq.count + (ks.count + vs.count) * 2
    }
  }

  mutating func writeToken(
    slot: Int,
    keys: [Float],
    values: [Float],
    srcOffset: Int
  ) {
    switch storage {
    case .float32(var kBuf, var vBuf):
      storage = .float32(keys: [], values: [])
      let dstBase = slot * tokenElements
      for i in 0..<tokenElements {
        kBuf[dstBase + i] = keys[srcOffset + i]
        vBuf[dstBase + i] = values[srcOffset + i]
      }
      storage = .float32(keys: kBuf, values: vBuf)

    case .float16(var kBuf, var vBuf):
      storage = .float16(keys: [], values: [])
      let dstBase = slot * tokenElements
      for i in 0..<tokenElements {
        kBuf[dstBase + i] = Float16Bits(keys[srcOffset + i]).bitPattern
        vBuf[dstBase + i] = Float16Bits(values[srcOffset + i]).bitPattern
      }
      storage = .float16(keys: kBuf, values: vBuf)

    case .int8Block32(var kq, var ks, var vq, var vs):
      storage = .int8Block32(keyQuants: [], keyScales: [], valueQuants: [], valueScales: [])
      let blocksPerToken = (tokenElements + 31) / 32
      let scaleBase = slot * blocksPerToken
      let quantBase = scaleBase * 32
      Self.quantizeToken(
        src: keys,
        srcOffset: srcOffset,
        count: tokenElements,
        blocksPerToken: blocksPerToken,
        quants: &kq,
        quantBase: quantBase,
        scales: &ks,
        scaleBase: scaleBase
      )
      Self.quantizeToken(
        src: values,
        srcOffset: srcOffset,
        count: tokenElements,
        blocksPerToken: blocksPerToken,
        quants: &vq,
        quantBase: quantBase,
        scales: &vs,
        scaleBase: scaleBase
      )
      storage = .int8Block32(keyQuants: kq, keyScales: ks, valueQuants: vq, valueScales: vs)
    }
  }

  func readToken(
    slot: Int,
    intoKeys destKeys: inout [Float],
    intoValues destValues: inout [Float],
    dstOffset: Int
  ) {
    switch storage {
    case .float32(let kBuf, let vBuf):
      let srcBase = slot * tokenElements
      for i in 0..<tokenElements {
        destKeys[dstOffset + i] = kBuf[srcBase + i]
        destValues[dstOffset + i] = vBuf[srcBase + i]
      }

    case .float16(let kBuf, let vBuf):
      let srcBase = slot * tokenElements
      for i in 0..<tokenElements {
        destKeys[dstOffset + i] = Float16Bits(bitPattern: kBuf[srcBase + i]).floatValue
        destValues[dstOffset + i] = Float16Bits(bitPattern: vBuf[srcBase + i]).floatValue
      }

    case .int8Block32(let kq, let ks, let vq, let vs):
      let blocksPerToken = (tokenElements + 31) / 32
      let scaleBase = slot * blocksPerToken
      let quantBase = scaleBase * 32
      Self.dequantizeToken(
        quants: kq,
        quantBase: quantBase,
        scales: ks,
        scaleBase: scaleBase,
        count: tokenElements,
        dest: &destKeys,
        dstOffset: dstOffset
      )
      Self.dequantizeToken(
        quants: vq,
        quantBase: quantBase,
        scales: vs,
        scaleBase: scaleBase,
        count: tokenElements,
        dest: &destValues,
        dstOffset: dstOffset
      )
    }
  }

  private static func quantizeToken(
    src: [Float],
    srcOffset: Int,
    count: Int,
    blocksPerToken: Int,
    quants: inout [Int8],
    quantBase: Int,
    scales: inout [UInt16],
    scaleBase: Int
  ) {
    for b in 0..<blocksPerToken {
      let elemStart = b * 32
      let elemEnd = min(elemStart + 32, count)
      var maxAbs: Float = 0
      for i in elemStart..<elemEnd {
        let a = abs(src[srcOffset + i])
        if a > maxAbs { maxAbs = a }
      }
      let scale: Float = maxAbs > 0 ? maxAbs / 127.0 : 0
      let scaleBits = Float16Bits(scale).bitPattern
      scales[scaleBase + b] = scaleBits
      let actualScale = Float16Bits(bitPattern: scaleBits).floatValue
      let invScale: Float = actualScale > 0 ? 1.0 / actualScale : 0

      let qBlockBase = quantBase + b * 32
      for i in elemStart..<elemEnd {
        let scaled = (src[srcOffset + i] * invScale).rounded()
        let clamped = max(-127.0 as Float, min(127.0 as Float, scaled))
        quants[qBlockBase + (i - elemStart)] = Int8(clamped)
      }
      for rem in (elemEnd - elemStart)..<32 {
        quants[qBlockBase + rem] = 0
      }
    }
  }

  private static func dequantizeToken(
    quants: [Int8],
    quantBase: Int,
    scales: [UInt16],
    scaleBase: Int,
    count: Int,
    dest: inout [Float],
    dstOffset: Int
  ) {
    let blocksPerToken = (count + 31) / 32
    for b in 0..<blocksPerToken {
      let elemStart = b * 32
      let elemEnd = min(elemStart + 32, count)
      let scale = Float16Bits(bitPattern: scales[scaleBase + b]).floatValue
      let qBlockBase = quantBase + b * 32
      for i in elemStart..<elemEnd {
        dest[dstOffset + i] = Float(quants[qBlockBase + (i - elemStart)]) * scale
      }
    }
  }
}

// full_attention 層 1 層分のページ化・量子化対応因果 KV キャッシュ。
// 固定サイズページプール（pageTable + freePageIndices）で管理し、
// FP32 / FP16 / Q8（ブロック 32 対称 Int8）切替、スパースインデックス gather、
// Lightning Indexer グループキーキャッシュ、および O(1) ページ回収付き truncate を統合提供する。
public struct LayerKVCache: Sendable {
  public let numKVHeads: Int
  public let headDim: Int
  public let pageSize: Int
  public let precision: KVStoragePrecision
  public private(set) var seqLen: Int

  // ページプール本体と、論理ページ番号 -> 物理ページ ID のページテーブル
  private var pagePool: [KVPage]
  private var pageTable: [Int]
  private var freePageIndices: [Int]
  public private(set) var reusedPageCount: Int

  // Lightning Indexer の圧縮済みグループキーキャッシュ（full_attention 層で Indexer 利用時に有効化）
  public var indexerKeyCache: IndexerKeyCache?
  // スパース選択の観測統計
  public var sparseStats: SparseAttentionStats

  public var tokenElements: Int {
    numKVHeads * headDim
  }

  public var activePageCount: Int {
    pageTable.count
  }

  public var allocatedPageCount: Int {
    pagePool.count
  }

  // アクティブページが実際に占有している KV ストレージバイト数（FP16 / Q8 圧縮効果を反映）。
  public var activeStorageBytes: Int {
    guard let first = pagePool.first else { return 0 }
    return activePageCount * first.byteCount
  }

  public var theoreticalUncompressedBytes: Int {
    seqLen * KVStoragePrecision.float32.bytesPerToken(numKVHeads: numKVHeads, headDim: headDim)
  }

  // 既存テスト・密アテンション経路向けの連続 FP32 ビュー（ページから必要時に展開する）。
  public var keys: [Float] {
    guard seqLen > 0 else { return [] }
    return gather(indices: Array(0..<seqLen)).keys
  }

  public var values: [Float] {
    guard seqLen > 0 else { return [] }
    return gather(indices: Array(0..<seqLen)).values
  }

  public init(
    numKVHeads: Int,
    headDim: Int,
    initialCapacityTokens: Int = 64,
    pageSize: Int = 16,
    precision: KVStoragePrecision = .float32,
    indexerKVHeads: Int? = nil,
    indexerHeadDim: Int? = nil,
    indexerCompressRatio: Int? = nil
  ) {
    self.numKVHeads = numKVHeads
    self.headDim = headDim
    self.pageSize = max(1, pageSize)
    self.precision = precision
    self.seqLen = 0
    self.pagePool = []
    self.pageTable = []
    self.freePageIndices = []
    self.reusedPageCount = 0
    self.sparseStats = SparseAttentionStats()

    let reservePages = max(0, (initialCapacityTokens + self.pageSize - 1) / self.pageSize)
    self.pagePool.reserveCapacity(reservePages)
    self.pageTable.reserveCapacity(reservePages)

    if let idxKV = indexerKVHeads, let idxDim = indexerHeadDim, let ratio = indexerCompressRatio {
      self.indexerKeyCache = IndexerKeyCache(
        numKVHeads: idxKV,
        headDim: idxDim,
        compressRatio: ratio
      )
    } else {
      self.indexerKeyCache = nil
    }
  }

  private mutating func acquirePage() -> Int {
    if let reused = freePageIndices.popLast() {
      reusedPageCount += 1
      return reused
    }
    let newId = pagePool.count
    pagePool.append(KVPage(pageSize: pageSize, tokenElements: tokenElements, precision: precision))
    return newId
  }

  public mutating func append(
    keys newKeys: [Float],
    values newValues: [Float],
    tokenCount: Int
  ) throws {
    let stride = tokenElements
    let expectedCount = tokenCount * stride
    guard newKeys.count == expectedCount, newValues.count == expectedCount else {
      throw ModelError.invalidCacheState(
        "KV append element count mismatch: expected \(expectedCount), "
          + "got keys=\(newKeys.count), values=\(newValues.count)."
      )
    }
    guard tokenCount > 0 else { return }

    for t in 0..<tokenCount {
      let absPos = seqLen + t
      let logicalPage = absPos / pageSize
      let slot = absPos % pageSize
      if logicalPage >= pageTable.count {
        let physicalPage = acquirePage()
        pageTable.append(physicalPage)
      }
      let physicalPage = pageTable[logicalPage]
      pagePool[physicalPage].writeToken(
        slot: slot,
        keys: newKeys,
        values: newValues,
        srcOffset: t * stride
      )
    }
    seqLen += tokenCount
  }

  // Lightning Indexer が選択したトークン位置だけをページテーブル経由で直接デクォンタイズ取得する。
  // 128K コンテキストでも上位 2,048 トークンしか展開しないため、メモリ帯域を大幅に削減できる。
  public func gather(indices: [Int]) -> (keys: [Float], values: [Float]) {
    let stride = tokenElements
    guard !indices.isEmpty else { return ([], []) }
    var outKeys = [Float](repeating: 0, count: indices.count * stride)
    var outValues = [Float](repeating: 0, count: indices.count * stride)
    for (outIdx, tokenPos) in indices.enumerated() {
      let logicalPage = tokenPos / pageSize
      let slot = tokenPos % pageSize
      let physicalPage = pageTable[logicalPage]
      pagePool[physicalPage].readToken(
        slot: slot,
        intoKeys: &outKeys,
        intoValues: &outValues,
        dstOffset: outIdx * stride
      )
    }
    return (outKeys, outValues)
  }

  public mutating func truncate(to newSeqLen: Int) throws {
    guard newSeqLen >= 0 && newSeqLen <= seqLen else {
      throw ModelError.invalidCacheState(
        "Cannot truncate LayerKVCache of length \(seqLen) to \(newSeqLen)."
      )
    }
    let requiredPages = newSeqLen == 0 ? 0 : ((newSeqLen - 1) / pageSize) + 1
    while pageTable.count > requiredPages {
      let freed = pageTable.removeLast()
      freePageIndices.append(freed)
    }
    seqLen = newSeqLen
    if let currentIdxLen = indexerKeyCache?.seqLen {
      try indexerKeyCache?.truncate(to: min(newSeqLen, currentIdxLen))
    }
  }

  public mutating func reset() {
    while let freed = pageTable.popLast() {
      freePageIndices.append(freed)
    }
    seqLen = 0
    indexerKeyCache?.reset()
    sparseStats = SparseAttentionStats()
  }
}
