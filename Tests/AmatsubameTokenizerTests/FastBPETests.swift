import AmatsubameTokenizer
import Foundation
import Testing

@Suite("Phase 17-4: O(N log N) Zero-Allocation BPE Parity & Performance Tests")
struct FastBPETests {
  // 元の O(N^2) アルゴリズムと厳密に同じ参照実装（同ランク時は最左優先）。
  private func referenceEncodeChunk(_ bytes: [UInt8], ranks: [[UInt8]: Int]) -> [Int] {
    guard !bytes.isEmpty else { return [] }
    if let direct = ranks[bytes] { return [direct] }
    var boundaries = Array(0...bytes.count)
    while boundaries.count > 2 {
      var bestRank = Int.max
      var bestIdx = -1
      for i in 0..<(boundaries.count - 2) {
        let cand = Array(bytes[boundaries[i]..<boundaries[i + 2]])
        if let r = ranks[cand], r < bestRank {
          bestRank = r
          bestIdx = i
        }
      }
      if bestIdx < 0 { break }
      boundaries.remove(at: bestIdx + 1)
    }
    var out: [Int] = []
    for i in 0..<(boundaries.count - 1) {
      if let r = ranks[Array(bytes[boundaries[i]..<boundaries[i + 1]])] {
        out.append(r)
      }
    }
    return out
  }

  private func makeRichMergeVocab() -> [[UInt8]: Int] {
    var ranks: [[UInt8]: Int] = [:]
    for b in 0..<256 {
      ranks[[UInt8(b)]] = b
    }
    var nextRank = 256
    let merges: [String] = [
      "aa", "ab", "ba", "bb", "aaa", "aaaa", "abab", "baba",
      "th", "he", "the", "in", "er", "on", "re", "ed", "ing", "tion",
      "  ", "    ", "        ", "00", "0000", "ff", "ffff",
      "日本", "東京", "推論", "速度", "🚀",
    ]
    for m in merges {
      let b = Array(m.utf8)
      if ranks[b] == nil {
        ranks[b] = nextRank
        nextRank += 1
      }
    }
    return ranks
  }

  @Test("短・中・長チャンクおよび同ランク重複パターンで O(N log N) BPE が参照実装と 100% 一致する")
  func fastBPEParityWithReference() throws {
    let ranks = makeRichMergeVocab()
    let tokenizer = try BPETokenizer(mergeableRanks: ranks, preTokenizationPattern: nil)

    let samples: [String] = [
      "",
      "a",
      "aa",
      "aaa",
      "aaaa",
      "aaaaa",
      "aaabaaabaaabaaabaaabaaabaaabaaab",
      String(repeating: "a", count: 24),
      String(repeating: "a", count: 25),
      String(repeating: "a", count: 129),
      String(repeating: "ababbaaa", count: 40),
      "the quick brown fox jumped over the sleeping dog in the station "
        + String(repeating: "        ", count: 10)
        + "東京の推論速度は高速です🚀"
        + String(repeating: "00ff", count: 32),
    ]

    for sample in samples {
      let bytes = Array(sample.utf8)
      let expected = referenceEncodeChunk(bytes, ranks: ranks)
      let actual = tokenizer.encode(sample)
      #expect(actual == expected, "Mismatch for sample length \(bytes.count)")
      #expect(tokenizer.decode(actual) == sample)
    }
  }

  @Test("64 KiB の単一長大チャンクでも O(N log N) BPE が高速に完了しラウンドトリップ一致する")
  func largeSingleChunkPerformanceAndRoundtrip() throws {
    let ranks = makeRichMergeVocab()
    let tokenizer = try BPETokenizer(mergeableRanks: ranks, preTokenizationPattern: nil)

    // 64 KiB の単一チャンク（従来の O(N^2) では数秒〜数十秒掛かる入力）
    let chunk = String(repeating: "the_station_0000_aaaa_abab_東京_", count: 1600)
    let start = ProcessInfo.processInfo.systemUptime
    let ids = tokenizer.encode(chunk)
    let elapsed = ProcessInfo.processInfo.systemUptime - start

    #expect(!ids.isEmpty)
    #expect(tokenizer.decode(ids) == chunk)
    #expect(elapsed < 5.0, "64 KiB single chunk took unexpectedly long: \(elapsed)s")
  }
}
