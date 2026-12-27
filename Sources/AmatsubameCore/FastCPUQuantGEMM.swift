// ゼロコピー・ゼロアロケーション・ゼロ ARC 競合の SIMD8 融合量子化デクォンタイズ＋内積エンジン。
// 静的 LUT を非管理生ポインタ（UnsafePointer<Float>）として保持し、並列ワーカー内で一切の
// Swift Array retain/release（コア間キャッシュライン競合）を発生させずに DDR 帯域を引き出す。

import CAmatsubameSIMD

import Foundation

public enum FastCPUQuantGEMM {
  // 永久確保の非管理 LUT アドレス（UInt は Sendable かつ ARC 参照カウントゼロ -> 8 コア同時読み取りで競合ゼロ）。
  private static let f16LUTAddr: UInt = {
    let ptr = UnsafeMutablePointer<Float>.allocate(capacity: 65536)
    for bits in 0..<65536 {
      ptr[bits] = Float16Bits(bitPattern: UInt16(bits)).floatValue
    }
    return UInt(bitPattern: ptr)
  }()

  private static let iq4nlLUTAddr: UInt = {
    let ptr = UnsafeMutablePointer<Float>.allocate(capacity: 16)
    for i in 0..<16 {
      ptr[i] = Float(GGMLDequantizer.iq4nlValues[i])
    }
    return UInt(bitPattern: ptr)
  }()

  // 1 出力行分の重み（weightsRow）と 1..4 本の入力ベクトル（xBase + r * inFeatures）の融合内積を計算する。
  @inline(__always)
  public static func dotRowChunk(
    weightsRow: UnsafePointer<UInt8>,
    format: QuantFormat,
    inFeatures: Int,
    xPtr: UnsafePointer<Float>,
    rows: Int,
    outPtr: UnsafeMutablePointer<Float>,
    outStride: Int,
    outCol: Int,
    f16: UnsafePointer<Float>,
    iq4nl: UnsafePointer<Float>
  ) -> Bool {
    switch format {
    case .ggmlIQ4XS:
      if rows == 1 {
        outPtr[outCol] = dotIQ4XS1(
          w: weightsRow, inFeatures: inFeatures, x: xPtr, f16: f16, lut: iq4nl)
      } else {
        dotIQ4XSMulti(
          w: weightsRow, inFeatures: inFeatures, x: xPtr, rows: rows,
          out: outPtr, outStride: outStride, outCol: outCol, f16: f16, lut: iq4nl
        )
      }
      return true
    case .ggmlQ2K:
      dotQ2K(
        w: weightsRow, inFeatures: inFeatures, x: xPtr, rows: rows,
        out: outPtr, outStride: outStride, outCol: outCol, f16: f16
      )
      return true
    case .ggmlQ3K:
      dotQ3K(
        w: weightsRow, inFeatures: inFeatures, x: xPtr, rows: rows,
        out: outPtr, outStride: outStride, outCol: outCol, f16: f16
      )
      return true
    case .ggmlQ4K:
      dotQ4K(
        w: weightsRow, inFeatures: inFeatures, x: xPtr, rows: rows,
        out: outPtr, outStride: outStride, outCol: outCol, f16: f16
      )
      return true
    case .ggmlQ5K:
      if rows == 1 {
        outPtr[outCol] = dotQ5K1(w: weightsRow, inFeatures: inFeatures, x: xPtr, f16: f16)
      } else {
        dotQ5KMulti(
          w: weightsRow, inFeatures: inFeatures, x: xPtr, rows: rows,
          out: outPtr, outStride: outStride, outCol: outCol, f16: f16
        )
      }
      return true
    case .ggmlQ6K:
      dotQ6K(
        w: weightsRow, inFeatures: inFeatures, x: xPtr, rows: rows,
        out: outPtr, outStride: outStride, outCol: outCol, f16: f16
      )
      return true
    case .ggmlQ80:
      dotQ80(
        w: weightsRow, inFeatures: inFeatures, x: xPtr, rows: rows,
        out: outPtr, outStride: outStride, outCol: outCol, f16: f16
      )
      return true
    case .ggmlIQ4NL:
      dotIQ4NL(
        w: weightsRow, inFeatures: inFeatures, x: xPtr, rows: rows,
        out: outPtr, outStride: outStride, outCol: outCol, f16: f16, lut: iq4nl
      )
      return true
    case .ggmlIQ2XXS, .ggmlIQ2XS, .ggmlIQ2S, .ggmlIQ3XXS, .ggmlIQ3S:
      dotIQ23(
        format: format, w: weightsRow, inFeatures: inFeatures, x: xPtr, rows: rows,
        out: outPtr, outStride: outStride, outCol: outCol, f16: f16
      )
      return true
    case .ggmlQ8K, .ggmlIQ1S, .ggmlIQ1M, .ggmlTQ10, .ggmlTQ20:
      dotUltraLowOrQ8K(
        format: format, w: weightsRow, inFeatures: inFeatures, x: xPtr, rows: rows,
        out: outPtr, outStride: outStride, outCol: outCol, f16: f16
      )
      return true
    case .ggmlMXFP4, .ggmlNVFP4:
      dotFP4(
        format: format, w: weightsRow, inFeatures: inFeatures, x: xPtr, rows: rows,
        out: outPtr, outStride: outStride, outCol: outCol
      )
      return true
    case .none(.float32):
      dotF32(
        w: weightsRow, inFeatures: inFeatures, x: xPtr, rows: rows,
        out: outPtr, outStride: outStride, outCol: outCol
      )
      return true
    case .none(.float16):
      dotF16(
        w: weightsRow, inFeatures: inFeatures, x: xPtr, rows: rows,
        out: outPtr, outStride: outStride, outCol: outCol, f16: f16
      )
      return true
    case .none(.bfloat16):
      dotBF16(
        w: weightsRow, inFeatures: inFeatures, x: xPtr, rows: rows,
        out: outPtr, outStride: outStride, outCol: outCol
      )
      return true
    default:
      return false
    }
  }

  // 単一量子化行列 Y[rows, outFeatures] = X[rows, inFeatures] * W^T を並列実行する。
  public static func matmul(
    x: UnsafePointer<Float>,
    rows: Int,
    inFeatures: Int,
    weights: UnsafePointer<UInt8>,
    outFeatures: Int,
    format: QuantFormat,
    rowWeightBytes: Int,
    output: UnsafeMutablePointer<Float>,
    pool: CPUWorkerPool = .shared
  ) -> Bool {
    guard rows > 0, outFeatures > 0, inFeatures > 0 else { return true }
    guard isSupported(format) else { return false }

    let wAddr = UInt(bitPattern: weights)
    let xAddr = UInt(bitPattern: x)
    let yAddr = UInt(bitPattern: output)
    let f16Addr = f16LUTAddr
    let lutAddr = iq4nlLUTAddr

    pool.parallelFor(count: outFeatures, minChunkPerThread: 16) { o in
      let wRow = UnsafePointer<UInt8>(bitPattern: wAddr)!.advanced(by: o * rowWeightBytes)
      let xBase = UnsafePointer<Float>(bitPattern: xAddr)!
      let yBase = UnsafeMutablePointer<Float>(bitPattern: yAddr)!
      let f16 = UnsafePointer<Float>(bitPattern: f16Addr)!
      let lut = UnsafePointer<Float>(bitPattern: lutAddr)!
      var r = 0
      while r < rows {
        let chunk = min(4, rows - r)
        _ = dotRowChunk(
          weightsRow: wRow,
          format: format,
          inFeatures: inFeatures,
          xPtr: xBase.advanced(by: r * inFeatures),
          rows: chunk,
          outPtr: yBase.advanced(by: r * outFeatures),
          outStride: outFeatures,
          outCol: o,
          f16: f16,
          iq4nl: lut
        )
        r += chunk
      }
    }
    return true
  }

  public struct ExpertJob: @unchecked Sendable {
    public let gatePtr: UnsafePointer<UInt8>
    public let upPtr: UnsafePointer<UInt8>
    public let downPtr: UnsafePointer<UInt8>
    public let gateFormat: QuantFormat
    public let upFormat: QuantFormat
    public let downFormat: QuantFormat
    public let gateRowBytes: Int
    public let upRowBytes: Int
    public let downRowBytes: Int
    public let tokenIndices: [Int]
    public let tokenWeights: [Float]

    public init(
      gatePtr: UnsafePointer<UInt8>,
      upPtr: UnsafePointer<UInt8>,
      downPtr: UnsafePointer<UInt8>,
      gateFormat: QuantFormat,
      upFormat: QuantFormat,
      downFormat: QuantFormat,
      gateRowBytes: Int,
      upRowBytes: Int,
      downRowBytes: Int,
      tokenIndices: [Int],
      tokenWeights: [Float]
    ) {
      self.gatePtr = gatePtr
      self.upPtr = upPtr
      self.downPtr = downPtr
      self.gateFormat = gateFormat
      self.upFormat = upFormat
      self.downFormat = downFormat
      self.gateRowBytes = gateRowBytes
      self.upRowBytes = upRowBytes
      self.downRowBytes = downRowBytes
      self.tokenIndices = tokenIndices
      self.tokenWeights = tokenWeights
    }
  }

  // 並列ループ内で ARC（retain/release）を一切発生させない POD 構造体。
  private struct FlatExpertJob {
    let gateAddr: UInt
    let upAddr: UInt
    let downAddr: UInt
    let gateFormat: QuantFormat
    let upFormat: QuantFormat
    let downFormat: QuantFormat
    let gateRowBytes: Int
    let upRowBytes: Int
    let downRowBytes: Int
    let tokenOffset: Int
    let tokenCount: Int
    let singleTokenIndex: Int
    let singleTokenWeight: Float
    let actOffset: Int
    let gatherOffset: Int
  }

  @inline(__always)
  private static func avx2FormatId(_ format: QuantFormat) -> Int32 {
    switch format {
    case .ggmlIQ4XS: return 1
    case .ggmlQ4K: return 2
    case .ggmlQ5K: return 3
    case .ggmlQ6K: return 4
    case .ggmlQ80: return 5
    case .ggmlQ2K: return 6
    case .ggmlQ3K: return 7
    case .ggmlIQ2XXS: return 8
    case .ggmlIQ2XS: return 9
    case .ggmlIQ2S: return 10
    case .ggmlIQ3XXS: return 11
    case .ggmlIQ3S: return 12
    case .ggmlQ8K: return 13
    case .ggmlIQ1S: return 14
    case .ggmlIQ1M: return 15
    case .ggmlTQ10: return 16
    case .ggmlTQ20: return 17
    case .ggmlMXFP4: return 18
    case .ggmlNVFP4: return 19
    default: return 0
    }
  }

  // 層ごとのヒープ確保・ゼロ初期化（1 トークンあたり ~400 回）をゼロにする再利用スクラッチプール。
  private final class MoEScratch: @unchecked Sendable {
    var flatJobs: [FlatExpertJob] = []
    var cJobs: [amatsubame_moe_job_c] = []
    var flatTokenIndices: [Int] = []
    var flatTokenIndices32: [Int32] = []
    var flatTokenWeights: [Float] = []
    var gatheredInputs: [Float] = []
    var acts: [Float] = []
    var hiddenQ8K: [amatsubame_q8_k_block] = []
    var actsQ8K: [amatsubame_q8_k_block] = []
  }

  private final class ScratchPool: @unchecked Sendable {
    private let lock = NSLock()
    private var pool: [MoEScratch] = []

    func acquire() -> MoEScratch {
      lock.lock()
      let item = pool.popLast()
      lock.unlock()
      return item ?? MoEScratch()
    }

    func release(_ item: MoEScratch) {
      lock.lock()
      if pool.count < 8 {
        pool.append(item)
      }
      lock.unlock()
    }
  }

  private static let scratchPool = ScratchPool()

  public static var isAVX2Enabled: Bool {
    amatsubame_simd_has_avx2() != 0
  }

  // 同一層内の全ミスエキスパートを 2 回の並列ディスパッチ（ゼロ ARC 競合）で完結する。
  // x86_64 AVX2+FMA+F16C 環境では入力ベクトルを Q8_K 化して vpshufb + vpmaddubsw で実行する。
  public static func runMoEExpertsBatch(
    jobs: [ExpertJob],
    hiddenStates: [Float],
    seqLen: Int,
    hiddenSize: Int,
    moeIntermediateSize: Int,
    accum: inout [Float],
    pool: CPUWorkerPool = .shared
  ) -> Bool {
    guard !jobs.isEmpty else { return true }
    let expertCount = jobs.count
    var allAVX2Formats =
      amatsubame_simd_has_avx2() != 0 && (hiddenSize % 256 == 0) && (moeIntermediateSize % 256 == 0)
    for i in 0..<expertCount {
      let j = jobs[i]
      guard isSupported(j.gateFormat), isSupported(j.upFormat), isSupported(j.downFormat) else {
        return false
      }
      if allAVX2Formats {
        if avx2FormatId(j.gateFormat) == 0 || avx2FormatId(j.upFormat) == 0
          || avx2FormatId(j.downFormat) == 0
        {
          allAVX2Formats = false
        }
      }
    }

    let scratch = scratchPool.acquire()
    defer { scratchPool.release(scratch) }

    scratch.flatJobs.removeAll(keepingCapacity: true)
    scratch.flatTokenIndices.removeAll(keepingCapacity: true)
    scratch.flatTokenWeights.removeAll(keepingCapacity: true)
    var totalActElems = 0
    var totalActRows = 0
    var totalGatherElems = 0

    for i in 0..<expertCount {
      let j = jobs[i]
      let bCount = j.tokenIndices.count
      let tokOff = scratch.flatTokenIndices.count
      scratch.flatTokenIndices.append(contentsOf: j.tokenIndices)
      scratch.flatTokenWeights.append(contentsOf: j.tokenWeights)
      let gOff = bCount > 1 ? totalGatherElems : -1
      if bCount > 1 {
        totalGatherElems += bCount * hiddenSize
      }
      scratch.flatJobs.append(
        FlatExpertJob(
          gateAddr: UInt(bitPattern: j.gatePtr),
          upAddr: UInt(bitPattern: j.upPtr),
          downAddr: UInt(bitPattern: j.downPtr),
          gateFormat: j.gateFormat,
          upFormat: j.upFormat,
          downFormat: j.downFormat,
          gateRowBytes: j.gateRowBytes,
          upRowBytes: j.upRowBytes,
          downRowBytes: j.downRowBytes,
          tokenOffset: tokOff,
          tokenCount: bCount,
          singleTokenIndex: j.tokenIndices[0],
          singleTokenWeight: j.tokenWeights[0],
          actOffset: totalActElems,
          gatherOffset: gOff
        )
      )
      totalActElems += bCount * moeIntermediateSize
      totalActRows += bCount
    }

    let needActs = max(1, totalActElems)
    if scratch.acts.count < needActs {
      scratch.acts = [Float](repeating: 0, count: needActs)
    }

    // AVX2 + FMA + F16C 高速経路（Q8_K 整数内積: 重み 1 回展開＋4 行アンロールバッチ GEMM）
    // hiddenQ8K を 1 回だけ並列量子化し、token_indices 経由で直接参照することで
    // gatheredInputs / gatheredQ8K の重複コピー・重複量子化を完全に排除する。
    if allAVX2Formats {
      let hBlocksPerRow = hiddenSize / 256
      let iBlocksPerRow = moeIntermediateSize / 256
      let needHQ = max(1, seqLen * hBlocksPerRow)
      if scratch.hiddenQ8K.count < needHQ {
        scratch.hiddenQ8K = [amatsubame_q8_k_block](
          repeating: amatsubame_q8_k_block(), count: needHQ)
      }
      hiddenStates.withUnsafeBufferPointer { hBuf in
        scratch.hiddenQ8K.withUnsafeMutableBufferPointer { qBuf in
          let hAddr = UInt(bitPattern: hBuf.baseAddress!)
          let qAddr = UInt(bitPattern: qBuf.baseAddress!)
          if seqLen >= 16 {
            pool.parallelForRange(count: seqLen, minChunkPerThread: 2) { start, end in
              let hp = UnsafePointer<Float>(bitPattern: hAddr)!
              let qp = UnsafeMutablePointer<amatsubame_q8_k_block>(bitPattern: qAddr)!
              for t in start..<end {
                amatsubame_quantize_row_q8_k(
                  hp.advanced(by: t * hiddenSize),
                  qp.advanced(by: t * hBlocksPerRow),
                  Int32(hiddenSize)
                )
              }
            }
          } else {
            for t in 0..<seqLen {
              amatsubame_quantize_row_q8_k(
                hBuf.baseAddress!.advanced(by: t * hiddenSize),
                qBuf.baseAddress!.advanced(by: t * hBlocksPerRow),
                Int32(hiddenSize)
              )
            }
          }
        }
      }

      // C 側へ一括投入するための POD 配列を再利用バッファ上で構築（1 スレッド 1 回の C 呼び出し）
      scratch.cJobs.removeAll(keepingCapacity: true)
      for i in 0..<expertCount {
        let fj = scratch.flatJobs[i]
        scratch.cJobs.append(
          amatsubame_moe_job_c(
            gate_ptr: UnsafePointer<UInt8>(bitPattern: fj.gateAddr),
            up_ptr: UnsafePointer<UInt8>(bitPattern: fj.upAddr),
            down_ptr: UnsafePointer<UInt8>(bitPattern: fj.downAddr),
            gate_fmt: avx2FormatId(fj.gateFormat),
            up_fmt: avx2FormatId(fj.upFormat),
            down_fmt: avx2FormatId(fj.downFormat),
            gate_row_bytes: Int32(fj.gateRowBytes),
            up_row_bytes: Int32(fj.upRowBytes),
            down_row_bytes: Int32(fj.downRowBytes),
            token_offset: Int32(fj.tokenOffset),
            token_count: Int32(fj.tokenCount),
            single_token_index: Int32(fj.singleTokenIndex),
            single_token_weight: fj.singleTokenWeight,
            act_offset: Int32(fj.actOffset),
            gather_row_start: -1
          )
        )
      }
      scratch.flatTokenIndices32.removeAll(keepingCapacity: true)
      for idx in scratch.flatTokenIndices {
        scratch.flatTokenIndices32.append(Int32(idx))
      }

      scratch.cJobs.withUnsafeBufferPointer { cjBuf in
        scratch.flatTokenIndices32.withUnsafeBufferPointer { tiBuf in
          scratch.flatTokenWeights.withUnsafeBufferPointer { twBuf in
            let cjAddr = UInt(bitPattern: cjBuf.baseAddress!)
            let tiAddr = UInt(bitPattern: tiBuf.baseAddress!)
            let twAddr = UInt(bitPattern: twBuf.baseAddress!)

            // Wave 1 (AVX2): 32 行単位の動的ワークスティーリングで偏りの大きい MoE ルーティングでも
            // 全コア負荷を均一化し、各重み行を 1 回だけ展開して担当全トークンをバッチ内積する。
            let chunksPerExpert = (moeIntermediateSize + 31) / 32
            let totalChunks = expertCount * chunksPerExpert
            var nextChunk: Int32 = 0
            scratch.hiddenQ8K.withUnsafeBufferPointer { hqBuf in
              scratch.acts.withUnsafeMutableBufferPointer { actBuf in
                withUnsafeMutablePointer(to: &nextChunk) { counterPtr in
                  let hqAddr = UInt(bitPattern: hqBuf.baseAddress!)
                  let aAddr = UInt(bitPattern: actBuf.baseAddress!)
                  let cntAddr = UInt(bitPattern: counterPtr)

                  pool.parallelForRange(
                    count: min(pool.threadCount, max(1, totalChunks)),
                    minChunkPerThread: 1
                  ) { _, _ in
                    amatsubame_avx2_moe_wave1_dynamic(
                      UnsafePointer<amatsubame_moe_job_c>(bitPattern: cjAddr)!,
                      Int32(expertCount),
                      UnsafePointer<Int32>(bitPattern: tiAddr)!,
                      UnsafePointer<amatsubame_q8_k_block>(bitPattern: hqAddr)!,
                      UnsafeMutablePointer<Float>(bitPattern: aAddr)!,
                      Int32(moeIntermediateSize),
                      Int32(hBlocksPerRow),
                      UnsafeMutablePointer<Int32>(bitPattern: cntAddr)!
                    )
                  }
                }
              }
            }

            // 中間活性 acts を一括 Q8_K 量子化（AVX2 並列・再利用バッファ使用）
            let needAQ = max(1, totalActRows * iBlocksPerRow)
            if scratch.actsQ8K.count < needAQ {
              scratch.actsQ8K = [amatsubame_q8_k_block](
                repeating: amatsubame_q8_k_block(), count: needAQ)
            }
            scratch.acts.withUnsafeBufferPointer { actBuf in
              scratch.actsQ8K.withUnsafeMutableBufferPointer { aqBuf in
                let aAddr = UInt(bitPattern: actBuf.baseAddress!)
                let qAddr = UInt(bitPattern: aqBuf.baseAddress!)
                if totalActRows >= 16 {
                  pool.parallelForRange(count: totalActRows, minChunkPerThread: 4) { start, end in
                    let ap = UnsafePointer<Float>(bitPattern: aAddr)!
                    let qp = UnsafeMutablePointer<amatsubame_q8_k_block>(bitPattern: qAddr)!
                    for r in start..<end {
                      amatsubame_quantize_row_q8_k(
                        ap.advanced(by: r * moeIntermediateSize),
                        qp.advanced(by: r * iBlocksPerRow),
                        Int32(moeIntermediateSize)
                      )
                    }
                  }
                } else {
                  for r in 0..<totalActRows {
                    amatsubame_quantize_row_q8_k(
                      actBuf.baseAddress!.advanced(by: r * moeIntermediateSize),
                      aqBuf.baseAddress!.advanced(by: r * iBlocksPerRow),
                      Int32(moeIntermediateSize)
                    )
                  }
                }
              }
            }

            // Wave 2 (AVX2): Down 射影＋重み付き累算を C 内で連続実行（重み 1 回展開＋4 行アンロール）
            scratch.actsQ8K.withUnsafeBufferPointer { aqBuf in
              accum.withUnsafeMutableBufferPointer { accBuf in
                let aqAddr = UInt(bitPattern: aqBuf.baseAddress!)
                let accAddr = UInt(bitPattern: accBuf.baseAddress!)

                pool.parallelForRange(count: hiddenSize, minChunkPerThread: 16) { start, end in
                  amatsubame_avx2_moe_wave2_range(
                    UnsafePointer<amatsubame_moe_job_c>(bitPattern: cjAddr)!,
                    Int32(expertCount),
                    UnsafePointer<Int32>(bitPattern: tiAddr)!,
                    UnsafePointer<Float>(bitPattern: twAddr)!,
                    UnsafePointer<amatsubame_q8_k_block>(bitPattern: aqAddr)!,
                    UnsafeMutablePointer<Float>(bitPattern: accAddr)!,
                    Int32(hiddenSize),
                    Int32(moeIntermediateSize),
                    Int32(iBlocksPerRow),
                    Int32(start),
                    Int32(end)
                  )
                }
              }
            }
          }
        }
      }
      return true
    }

    // 非 AVX2 フォールバック（ARM64 / 非対応フォーマット）のみ gatheredInputs を構築する。
    let needGather = max(1, totalGatherElems)
    if scratch.gatheredInputs.count < needGather {
      scratch.gatheredInputs = [Float](repeating: 0, count: needGather)
    }
    if totalGatherElems > 0 {
      hiddenStates.withUnsafeBufferPointer { hBuf in
        scratch.gatheredInputs.withUnsafeMutableBufferPointer { gBuf in
          for i in 0..<expertCount {
            let fj = scratch.flatJobs[i]
            guard fj.gatherOffset >= 0 else { continue }
            for localRow in 0..<fj.tokenCount {
              let tokIdx = scratch.flatTokenIndices[fj.tokenOffset + localRow]
              gBuf.baseAddress!.advanced(by: fj.gatherOffset + localRow * hiddenSize).update(
                from: hBuf.baseAddress!.advanced(by: tokIdx * hiddenSize),
                count: hiddenSize
              )
            }
          }
        }
      }
    }

    let f16Addr = f16LUTAddr
    let lutAddr = iq4nlLUTAddr

    scratch.flatJobs.withUnsafeBufferPointer { fjBuf in
      scratch.flatTokenIndices.withUnsafeBufferPointer { tiBuf in
        scratch.flatTokenWeights.withUnsafeBufferPointer { twBuf in
          let fjAddr = UInt(bitPattern: fjBuf.baseAddress!)
          let tiAddr = UInt(bitPattern: tiBuf.baseAddress!)
          let twAddr = UInt(bitPattern: twBuf.baseAddress!)

          // Wave 1: 全ミスエキスパートの Gate + Up + SiLU*Mul（1 バリア、ゼロ ARC）
          let totalInterRows = expertCount * moeIntermediateSize
          hiddenStates.withUnsafeBufferPointer { hBuf in
            scratch.gatheredInputs.withUnsafeBufferPointer { gBuf in
              scratch.acts.withUnsafeMutableBufferPointer { actBuf in
                let hAddr = UInt(bitPattern: hBuf.baseAddress!)
                let gAddr = UInt(bitPattern: gBuf.baseAddress!)
                let aAddr = UInt(bitPattern: actBuf.baseAddress!)

                pool.parallelFor(count: totalInterRows, minChunkPerThread: 8) { taskIdx in
                  let f16 = UnsafePointer<Float>(bitPattern: f16Addr)!
                  let lut = UnsafePointer<Float>(bitPattern: lutAddr)!
                  let eIdx = taskIdx / moeIntermediateSize
                  let o = taskIdx - eIdx * moeIntermediateSize
                  let fj = UnsafePointer<FlatExpertJob>(bitPattern: fjAddr)![eIdx]
                  let bCount = fj.tokenCount
                  let gateRow = UnsafePointer<UInt8>(bitPattern: fj.gateAddr)!
                    .advanced(by: o * fj.gateRowBytes)
                  let upRow = UnsafePointer<UInt8>(bitPattern: fj.upAddr)!
                    .advanced(by: o * fj.upRowBytes)
                  let actDst = UnsafeMutablePointer<Float>(bitPattern: aAddr)!
                    .advanced(by: fj.actOffset)

                  if bCount == 1 {
                    let xPtr = UnsafePointer<Float>(bitPattern: hAddr)!
                      .advanced(by: fj.singleTokenIndex * hiddenSize)
                    var gv: Float = 0
                    var uv: Float = 0
                    _ = dotRowChunk(
                      weightsRow: gateRow, format: fj.gateFormat, inFeatures: hiddenSize,
                      xPtr: xPtr, rows: 1, outPtr: &gv, outStride: 1, outCol: 0,
                      f16: f16, iq4nl: lut
                    )
                    _ = dotRowChunk(
                      weightsRow: upRow, format: fj.upFormat, inFeatures: hiddenSize,
                      xPtr: xPtr, rows: 1, outPtr: &uv, outStride: 1, outCol: 0,
                      f16: f16, iq4nl: lut
                    )
                    actDst[o] = (gv / (1.0 + expf(-gv))) * uv
                  } else {
                    let xPtr = UnsafePointer<Float>(bitPattern: gAddr)!
                      .advanced(by: fj.gatherOffset)
                    var gTmp: (Float, Float, Float, Float) = (0, 0, 0, 0)
                    var uTmp: (Float, Float, Float, Float) = (0, 0, 0, 0)
                    var r = 0
                    while r < bCount {
                      let chunk = min(4, bCount - r)
                      withUnsafeMutablePointer(to: &gTmp) { gPtr in
                        withUnsafeMutablePointer(to: &uTmp) { uPtr in
                          let gF = UnsafeMutableRawPointer(gPtr).assumingMemoryBound(to: Float.self)
                          let uF = UnsafeMutableRawPointer(uPtr).assumingMemoryBound(to: Float.self)
                          _ = dotRowChunk(
                            weightsRow: gateRow, format: fj.gateFormat, inFeatures: hiddenSize,
                            xPtr: xPtr.advanced(by: r * hiddenSize), rows: chunk,
                            outPtr: gF, outStride: 1, outCol: 0, f16: f16, iq4nl: lut
                          )
                          _ = dotRowChunk(
                            weightsRow: upRow, format: fj.upFormat, inFeatures: hiddenSize,
                            xPtr: xPtr.advanced(by: r * hiddenSize), rows: chunk,
                            outPtr: uF, outStride: 1, outCol: 0, f16: f16, iq4nl: lut
                          )
                          for c in 0..<chunk {
                            let gv = gF[c]
                            actDst[(r + c) * moeIntermediateSize + o] =
                              (gv / (1.0 + expf(-gv))) * uF[c]
                          }
                        }
                      }
                      r += chunk
                    }
                  }
                }
              }
            }
          }

          // Wave 2: 全ミスエキスパートの Down 射影＋重み付き累算（1 バリア、ゼロ ARC）
          scratch.acts.withUnsafeBufferPointer { actBuf in
            accum.withUnsafeMutableBufferPointer { accBuf in
              let aAddr = UInt(bitPattern: actBuf.baseAddress!)
              let accAddr = UInt(bitPattern: accBuf.baseAddress!)

              pool.parallelFor(count: hiddenSize, minChunkPerThread: 16) { d in
                let f16 = UnsafePointer<Float>(bitPattern: f16Addr)!
                let lut = UnsafePointer<Float>(bitPattern: lutAddr)!
                let fjPtr = UnsafePointer<FlatExpertJob>(bitPattern: fjAddr)!
                let tiPtr = UnsafePointer<Int>(bitPattern: tiAddr)!
                let twPtr = UnsafePointer<Float>(bitPattern: twAddr)!
                let actBase = UnsafePointer<Float>(bitPattern: aAddr)!
                let accBase = UnsafeMutablePointer<Float>(bitPattern: accAddr)!

                var outTmp: (Float, Float, Float, Float) = (0, 0, 0, 0)
                var eIdx = 0
                while eIdx < expertCount {
                  let fj = fjPtr[eIdx]
                  let bCount = fj.tokenCount
                  let downRow = UnsafePointer<UInt8>(bitPattern: fj.downAddr)!
                    .advanced(by: d * fj.downRowBytes)
                  let expertAct = actBase.advanced(by: fj.actOffset)

                  if bCount == 1 {
                    var val: Float = 0
                    _ = dotRowChunk(
                      weightsRow: downRow, format: fj.downFormat,
                      inFeatures: moeIntermediateSize,
                      xPtr: expertAct, rows: 1, outPtr: &val, outStride: 1, outCol: 0,
                      f16: f16, iq4nl: lut
                    )
                    accBase[fj.singleTokenIndex * hiddenSize + d] += val * fj.singleTokenWeight
                  } else {
                    var r = 0
                    while r < bCount {
                      let chunk = min(4, bCount - r)
                      withUnsafeMutablePointer(to: &outTmp) { oPtr in
                        let oF = UnsafeMutableRawPointer(oPtr).assumingMemoryBound(to: Float.self)
                        _ = dotRowChunk(
                          weightsRow: downRow, format: fj.downFormat,
                          inFeatures: moeIntermediateSize,
                          xPtr: expertAct.advanced(by: r * moeIntermediateSize),
                          rows: chunk, outPtr: oF, outStride: 1, outCol: 0,
                          f16: f16, iq4nl: lut
                        )
                        for c in 0..<chunk {
                          let tok = tiPtr[fj.tokenOffset + r + c]
                          accBase[tok * hiddenSize + d] +=
                            oF[c] * twPtr[fj.tokenOffset + r + c]
                        }
                      }
                      r += chunk
                    }
                  }
                  eIdx += 1
                }
              }
            }
          }
        }
      }
    }

    return true
  }

  private static func isSupported(_ format: QuantFormat) -> Bool {
    switch format {
    case .ggmlIQ4XS, .ggmlQ2K, .ggmlQ3K, .ggmlQ4K, .ggmlQ5K, .ggmlQ6K, .ggmlQ80, .ggmlQ8K,
      .ggmlIQ4NL, .ggmlIQ2XXS, .ggmlIQ2XS, .ggmlIQ2S, .ggmlIQ3XXS, .ggmlIQ3S,
      .ggmlIQ1S, .ggmlIQ1M, .ggmlTQ10, .ggmlTQ20, .ggmlMXFP4, .ggmlNVFP4,
      .none(.float32), .none(.float16), .none(.bfloat16):
      return true
    default:
      return false
    }
  }

  // MARK: - ヘルパ

  @inline(__always)
  private static func loadSIMD8(_ ptr: UnsafePointer<Float>) -> SIMD8<Float> {
    SIMD8<Float>(
      ptr[0], ptr[1], ptr[2], ptr[3],
      ptr[4], ptr[5], ptr[6], ptr[7]
    )
  }

  @inline(__always)
  private static func readU16(_ ptr: UnsafePointer<UInt8>, at offset: Int) -> Int {
    Int(ptr[offset]) | (Int(ptr[offset + 1]) << 8)
  }

  @inline(__always)
  private static func readU32(_ ptr: UnsafePointer<UInt8>, at offset: Int) -> UInt32 {
    UInt32(ptr[offset])
      | (UInt32(ptr[offset + 1]) << 8)
      | (UInt32(ptr[offset + 2]) << 16)
      | (UInt32(ptr[offset + 3]) << 24)
  }

  @inline(__always)
  private static func decodeSignedGrid8(_ g64: UInt64, signs: UInt8) -> SIMD8<Float> {
    @inline(__always)
    func lane(_ j: Int) -> Float {
      let mag = Float((g64 >> (j * 8)) & 0xFF)
      return (signs & UInt8(1 << j)) != 0 ? -mag : mag
    }
    return SIMD8<Float>(
      lane(0), lane(1), lane(2), lane(3),
      lane(4), lane(5), lane(6), lane(7)
    )
  }

  private static func dotIQ23(
    format: QuantFormat,
    w: UnsafePointer<UInt8>,
    inFeatures: Int,
    x: UnsafePointer<Float>,
    rows: Int,
    out: UnsafeMutablePointer<Float>,
    outStride: Int,
    outCol: Int,
    f16: UnsafePointer<Float>
  ) {
    let nb = inFeatures / 256
    let ksigns = amatsubame_ksigns_iq2xs_ptr()!
    let g2xxs = amatsubame_iq2xxs_grid_ptr()!
    let g2xs = amatsubame_iq2xs_grid_ptr()!
    let g2s = amatsubame_iq2s_grid_ptr()!
    let g3xxs = amatsubame_iq3xxs_grid_ptr()!
    let g3s = amatsubame_iq3s_grid_ptr()!

    let x1 = rows > 1 ? x.advanced(by: inFeatures) : x
    let x2 = rows > 2 ? x.advanced(by: 2 * inFeatures) : x
    let x3 = rows > 3 ? x.advanced(by: 3 * inFeatures) : x
    var a0: Float = 0
    var a1: Float = 0
    var a2: Float = 0
    var a3: Float = 0

    @inline(__always)
    func accum8(_ wv: SIMD8<Float>, _ scale: Float, _ kOff: Int) {
      let ws = wv * scale
      a0 += (ws * loadSIMD8(x.advanced(by: kOff))).sum()
      if rows > 1 { a1 += (ws * loadSIMD8(x1.advanced(by: kOff))).sum() }
      if rows > 2 { a2 += (ws * loadSIMD8(x2.advanced(by: kOff))).sum() }
      if rows > 3 { a3 += (ws * loadSIMD8(x3.advanced(by: kOff))).sum() }
    }

    for b in 0..<nb {
      let kBlock = b * 256
      switch format {
      case .ggmlIQ2XXS:
        let blk = w.advanced(by: b * 66)
        let d = f16[readU16(blk, at: 0)]
        for ib32 in 0..<8 {
          let aux0 = readU32(blk, at: 2 + ib32 * 8)
          let aux1 = readU32(blk, at: 6 + ib32 * 8)
          let db = d * (0.5 + Float(aux1 >> 28)) * 0.25
          for l in 0..<4 {
            let g64 = g2xxs[Int((aux0 >> (l * 8)) & 0xFF)]
            let signs = ksigns[Int((aux1 >> (7 * l)) & 127)]
            accum8(decodeSignedGrid8(g64, signs: signs), db, kBlock + ib32 * 32 + l * 8)
          }
        }
      case .ggmlIQ2XS:
        let blk = w.advanced(by: b * 74)
        let d = f16[readU16(blk, at: 0)]
        for ib32 in 0..<8 {
          let scb = blk[66 + ib32]
          let db0 = d * (0.5 + Float(scb & 0x0F)) * 0.25
          let db1 = d * (0.5 + Float(scb >> 4)) * 0.25
          for l in 0..<4 {
            let q16 = readU16(blk, at: 2 + (4 * ib32 + l) * 2)
            let g64 = g2xs[q16 & 511]
            let signs = ksigns[q16 >> 9]
            accum8(
              decodeSignedGrid8(g64, signs: signs),
              l < 2 ? db0 : db1,
              kBlock + ib32 * 32 + l * 8
            )
          }
        }
      case .ggmlIQ2S:
        let blk = w.advanced(by: b * 82)
        let d = f16[readU16(blk, at: 0)]
        for ib32 in 0..<8 {
          let scb = blk[74 + ib32]
          let db0 = d * (0.5 + Float(scb & 0x0F)) * 0.25
          let db1 = d * (0.5 + Float(scb >> 4)) * 0.25
          let qh = UInt32(blk[66 + ib32])
          for l in 0..<4 {
            let qLo = UInt32(blk[2 + ib32 * 4 + l])
            let g64 = g2s[Int(qLo | ((qh << (8 - 2 * l)) & 0x300))]
            let signs = blk[34 + ib32 * 4 + l]
            accum8(
              decodeSignedGrid8(g64, signs: signs),
              l < 2 ? db0 : db1,
              kBlock + ib32 * 32 + l * 8
            )
          }
        }
      case .ggmlIQ3XXS:
        let blk = w.advanced(by: b * 98)
        let d = f16[readU16(blk, at: 0)]
        for ib32 in 0..<8 {
          let aux32 = readU32(blk, at: 66 + ib32 * 4)
          let db = d * (0.5 + Float(aux32 >> 28)) * 0.5
          for l in 0..<4 {
            let g1 = UInt64(g3xxs[Int(blk[2 + ib32 * 8 + 2 * l + 0])])
            let g2 = UInt64(g3xxs[Int(blk[2 + ib32 * 8 + 2 * l + 1])])
            let signs = ksigns[Int((aux32 >> (7 * l)) & 127)]
            accum8(decodeSignedGrid8(g1 | (g2 << 32), signs: signs), db, kBlock + ib32 * 32 + l * 8)
          }
        }
      case .ggmlIQ3S:
        let blk = w.advanced(by: b * 110)
        let d = f16[readU16(blk, at: 0)]
        for ib32 in 0..<8 {
          let scb = blk[106 + (ib32 >> 1)]
          let db = d * Float(1 + 2 * Int((ib32 & 1) != 0 ? (scb >> 4) : (scb & 0x0F)))
          let qh = UInt32(blk[66 + ib32])
          for l in 0..<4 {
            let q0 = UInt32(blk[2 + ib32 * 8 + 2 * l + 0])
            let q1 = UInt32(blk[2 + ib32 * 8 + 2 * l + 1])
            let g1 = UInt64(g3s[Int(q0 | ((qh << (8 - 2 * l)) & 256))])
            let g2 = UInt64(g3s[Int(q1 | ((qh << (7 - 2 * l)) & 256))])
            let signs = blk[74 + ib32 * 4 + l]
            accum8(decodeSignedGrid8(g1 | (g2 << 32), signs: signs), db, kBlock + ib32 * 32 + l * 8)
          }
        }
      default:
        break
      }
    }
    storeAccum(rows: rows, out: out, outStride: outStride, outCol: outCol, a0, a1, a2, a3)
  }

  private static func dotUltraLowOrQ8K(
    format: QuantFormat,
    w: UnsafePointer<UInt8>,
    inFeatures: Int,
    x: UnsafePointer<Float>,
    rows: Int,
    out: UnsafeMutablePointer<Float>,
    outStride: Int,
    outCol: Int,
    f16: UnsafePointer<Float>
  ) {
    let nb = inFeatures / 256
    let g1s = amatsubame_iq1s_grid_ptr()!
    let x1 = rows > 1 ? x.advanced(by: inFeatures) : x
    let x2 = rows > 2 ? x.advanced(by: 2 * inFeatures) : x
    let x3 = rows > 3 ? x.advanced(by: 3 * inFeatures) : x
    var a0: Float = 0
    var a1: Float = 0
    var a2: Float = 0
    var a3: Float = 0

    @inline(__always)
    func accum8(_ wv: SIMD8<Float>, _ scale: Float, _ kOff: Int) {
      let ws = wv * scale
      a0 += (ws * loadSIMD8(x.advanced(by: kOff))).sum()
      if rows > 1 { a1 += (ws * loadSIMD8(x1.advanced(by: kOff))).sum() }
      if rows > 2 { a2 += (ws * loadSIMD8(x2.advanced(by: kOff))).sum() }
      if rows > 3 { a3 += (ws * loadSIMD8(x3.advanced(by: kOff))).sum() }
    }

    @inline(__always)
    func decodeIQ1Grid8(_ g64: UInt64, delta: Float) -> SIMD8<Float> {
      @inline(__always)
      func lane(_ j: Int) -> Float {
        Float(Int8(bitPattern: UInt8(truncatingIfNeeded: g64 >> (j * 8)))) + delta
      }
      return SIMD8<Float>(
        lane(0), lane(1), lane(2), lane(3),
        lane(4), lane(5), lane(6), lane(7)
      )
    }

    let pow3: (UInt8, UInt8, UInt8, UInt8, UInt8) = (1, 3, 9, 27, 81)

    for b in 0..<nb {
      let kBlock = b * 256
      switch format {
      case .ggmlQ8K:
        let blk = w.advanced(by: b * 292)
        let d = Float(bitPattern: readU32(blk, at: 0))
        let qs = blk.advanced(by: 4)
        var j = 0
        while j < 256 {
          let wv = SIMD8<Float>(
            Float(Int8(bitPattern: qs[j + 0])), Float(Int8(bitPattern: qs[j + 1])),
            Float(Int8(bitPattern: qs[j + 2])), Float(Int8(bitPattern: qs[j + 3])),
            Float(Int8(bitPattern: qs[j + 4])), Float(Int8(bitPattern: qs[j + 5])),
            Float(Int8(bitPattern: qs[j + 6])), Float(Int8(bitPattern: qs[j + 7]))
          )
          accum8(wv, d, kBlock + j)
          j += 8
        }

      case .ggmlIQ1S:
        let blk = w.advanced(by: b * 50)
        let d = f16[readU16(blk, at: 0)]
        for ib in 0..<8 {
          let qh = readU16(blk, at: 34 + ib * 2)
          let dl = d * Float(2 * ((qh >> 12) & 7) + 1)
          let delta: Float = (qh & 0x8000) != 0 ? -0.125 : 0.125
          for l in 0..<4 {
            let idx = Int(blk[2 + ib * 4 + l]) | (((qh >> (3 * l)) & 7) << 8)
            accum8(decodeIQ1Grid8(g1s[idx], delta: delta), dl, kBlock + ib * 32 + l * 8)
          }
        }

      case .ggmlIQ1M:
        let blk = w.advanced(by: b * 56)
        let sc0 = readU16(blk, at: 48)
        let sc1 = readU16(blk, at: 50)
        let sc2 = readU16(blk, at: 52)
        let sc3 = readU16(blk, at: 54)
        let scaleBits =
          (sc0 >> 12) | ((sc1 >> 8) & 0x00F0) | ((sc2 >> 4) & 0x0F00) | (sc3 & 0xF000)
        let d = f16[scaleBits]
        let scArr: (Int, Int, Int, Int) = (sc0, sc1, sc2, sc3)
        for ib in 0..<8 {
          let scWord: Int
          switch ib >> 1 {
          case 0: scWord = scArr.0
          case 1: scWord = scArr.1
          case 2: scWord = scArr.2
          default: scWord = scArr.3
          }
          let shiftBase = 6 * (ib & 1)
          let dl1 = d * Float(2 * ((scWord >> shiftBase) & 7) + 1)
          let dl2 = d * Float(2 * ((scWord >> (shiftBase + 3)) & 7) + 1)
          let qh0 = Int(blk[32 + ib * 2])
          let qh1 = Int(blk[32 + ib * 2 + 1])
          let i0 = Int(blk[ib * 4 + 0]) | ((qh0 & 7) << 8)
          let i1 = Int(blk[ib * 4 + 1]) | (((qh0 >> 4) & 7) << 8)
          let i2 = Int(blk[ib * 4 + 2]) | ((qh1 & 7) << 8)
          let i3 = Int(blk[ib * 4 + 3]) | (((qh1 >> 4) & 7) << 8)
          let d0: Float = (qh0 & 0x08) != 0 ? -0.125 : 0.125
          let d1: Float = (qh0 & 0x80) != 0 ? -0.125 : 0.125
          let d2: Float = (qh1 & 0x08) != 0 ? -0.125 : 0.125
          let d3: Float = (qh1 & 0x80) != 0 ? -0.125 : 0.125
          accum8(decodeIQ1Grid8(g1s[i0], delta: d0), dl1, kBlock + ib * 32 + 0)
          accum8(decodeIQ1Grid8(g1s[i1], delta: d1), dl1, kBlock + ib * 32 + 8)
          accum8(decodeIQ1Grid8(g1s[i2], delta: d2), dl2, kBlock + ib * 32 + 16)
          accum8(decodeIQ1Grid8(g1s[i3], delta: d3), dl2, kBlock + ib * 32 + 24)
        }

      case .ggmlTQ10:
        let blk = w.advanced(by: b * 54)
        let d = f16[readU16(blk, at: 52)]
        var outIdx = kBlock
        @inline(__always)
        func tq1Val(_ byte: UInt8, _ mul: UInt8) -> Float {
          let q = byte &* mul
          let xi = (UInt16(q) * 3) >> 8
          return Float(Int(xi) - 1)
        }
        for n in 0..<5 {
          let mul: UInt8 =
            n == 0 ? pow3.0 : (n == 1 ? pow3.1 : (n == 2 ? pow3.2 : (n == 3 ? pow3.3 : pow3.4)))
          var m = 0
          while m < 32 {
            let wv = SIMD8<Float>(
              tq1Val(blk[m + 0], mul), tq1Val(blk[m + 1], mul),
              tq1Val(blk[m + 2], mul), tq1Val(blk[m + 3], mul),
              tq1Val(blk[m + 4], mul), tq1Val(blk[m + 5], mul),
              tq1Val(blk[m + 6], mul), tq1Val(blk[m + 7], mul)
            )
            accum8(wv, d, outIdx)
            outIdx += 8
            m += 8
          }
        }
        for n in 0..<5 {
          let mul: UInt8 =
            n == 0 ? pow3.0 : (n == 1 ? pow3.1 : (n == 2 ? pow3.2 : (n == 3 ? pow3.3 : pow3.4)))
          var m = 0
          while m < 16 {
            let wv = SIMD8<Float>(
              tq1Val(blk[32 + m + 0], mul), tq1Val(blk[32 + m + 1], mul),
              tq1Val(blk[32 + m + 2], mul), tq1Val(blk[32 + m + 3], mul),
              tq1Val(blk[32 + m + 4], mul), tq1Val(blk[32 + m + 5], mul),
              tq1Val(blk[32 + m + 6], mul), tq1Val(blk[32 + m + 7], mul)
            )
            accum8(wv, d, outIdx)
            outIdx += 8
            m += 8
          }
        }
        let qh = blk.advanced(by: 48)
        let wv0 = SIMD8<Float>(
          tq1Val(qh[0], pow3.0), tq1Val(qh[1], pow3.0), tq1Val(qh[2], pow3.0),
          tq1Val(qh[3], pow3.0),
          tq1Val(qh[0], pow3.1), tq1Val(qh[1], pow3.1), tq1Val(qh[2], pow3.1), tq1Val(qh[3], pow3.1)
        )
        accum8(wv0, d, outIdx)
        let wv1 = SIMD8<Float>(
          tq1Val(qh[0], pow3.2), tq1Val(qh[1], pow3.2), tq1Val(qh[2], pow3.2),
          tq1Val(qh[3], pow3.2),
          tq1Val(qh[0], pow3.3), tq1Val(qh[1], pow3.3), tq1Val(qh[2], pow3.3), tq1Val(qh[3], pow3.3)
        )
        accum8(wv1, d, outIdx + 8)

      case .ggmlTQ20:
        let blk = w.advanced(by: b * 66)
        let d = f16[readU16(blk, at: 64)]
        var outIdx = kBlock
        for half in 0..<2 {
          let base = half * 32
          for l in 0..<4 {
            let shift = l * 2
            var m = 0
            while m < 32 {
              let wv = SIMD8<Float>(
                Float(Int((blk[base + m + 0] >> shift) & 3) - 1),
                Float(Int((blk[base + m + 1] >> shift) & 3) - 1),
                Float(Int((blk[base + m + 2] >> shift) & 3) - 1),
                Float(Int((blk[base + m + 3] >> shift) & 3) - 1),
                Float(Int((blk[base + m + 4] >> shift) & 3) - 1),
                Float(Int((blk[base + m + 5] >> shift) & 3) - 1),
                Float(Int((blk[base + m + 6] >> shift) & 3) - 1),
                Float(Int((blk[base + m + 7] >> shift) & 3) - 1)
              )
              accum8(wv, d, outIdx)
              outIdx += 8
              m += 8
            }
          }
        }

      default:
        break
      }
    }
    storeAccum(rows: rows, out: out, outStride: outStride, outCol: outCol, a0, a1, a2, a3)
  }

  private static let fp4LUTAddr: UInt = {
    let ptr = UnsafeMutablePointer<Float>.allocate(capacity: 16)
    for i in 0..<16 {
      ptr[i] = Float(GGMLDequantizer.fp4Values[i])
    }
    return UInt(bitPattern: ptr)
  }()

  private static func dotFP4(
    format: QuantFormat,
    w: UnsafePointer<UInt8>,
    inFeatures: Int,
    x: UnsafePointer<Float>,
    rows: Int,
    out: UnsafeMutablePointer<Float>,
    outStride: Int,
    outCol: Int
  ) {
    let lut = UnsafePointer<Float>(bitPattern: fp4LUTAddr)!
    let x1 = rows > 1 ? x.advanced(by: inFeatures) : x
    let x2 = rows > 2 ? x.advanced(by: 2 * inFeatures) : x
    let x3 = rows > 3 ? x.advanced(by: 3 * inFeatures) : x
    var a0: Float = 0
    var a1: Float = 0
    var a2: Float = 0
    var a3: Float = 0

    @inline(__always)
    func accum8(_ wv: SIMD8<Float>, _ scale: Float, _ kOff: Int) {
      let ws = wv * scale
      a0 += (ws * loadSIMD8(x.advanced(by: kOff))).sum()
      if rows > 1 { a1 += (ws * loadSIMD8(x1.advanced(by: kOff))).sum() }
      if rows > 2 { a2 += (ws * loadSIMD8(x2.advanced(by: kOff))).sum() }
      if rows > 3 { a3 += (ws * loadSIMD8(x3.advanced(by: kOff))).sum() }
    }

    if format == .ggmlMXFP4 {
      let nb = inFeatures / 32
      for b in 0..<nb {
        let blk = w.advanced(by: b * 17)
        let d = GGMLDequantizer.e8m0ToFP32Half(blk[0])
        let q = blk.advanced(by: 1)
        let kBase = b * 32
        let lo0 = SIMD8<Float>(
          lut[Int(q[0] & 0x0F)], lut[Int(q[1] & 0x0F)], lut[Int(q[2] & 0x0F)],
          lut[Int(q[3] & 0x0F)],
          lut[Int(q[4] & 0x0F)], lut[Int(q[5] & 0x0F)], lut[Int(q[6] & 0x0F)], lut[Int(q[7] & 0x0F)]
        )
        let lo1 = SIMD8<Float>(
          lut[Int(q[8] & 0x0F)], lut[Int(q[9] & 0x0F)], lut[Int(q[10] & 0x0F)],
          lut[Int(q[11] & 0x0F)],
          lut[Int(q[12] & 0x0F)], lut[Int(q[13] & 0x0F)], lut[Int(q[14] & 0x0F)],
          lut[Int(q[15] & 0x0F)]
        )
        let hi0 = SIMD8<Float>(
          lut[Int(q[0] >> 4)], lut[Int(q[1] >> 4)], lut[Int(q[2] >> 4)], lut[Int(q[3] >> 4)],
          lut[Int(q[4] >> 4)], lut[Int(q[5] >> 4)], lut[Int(q[6] >> 4)], lut[Int(q[7] >> 4)]
        )
        let hi1 = SIMD8<Float>(
          lut[Int(q[8] >> 4)], lut[Int(q[9] >> 4)], lut[Int(q[10] >> 4)], lut[Int(q[11] >> 4)],
          lut[Int(q[12] >> 4)], lut[Int(q[13] >> 4)], lut[Int(q[14] >> 4)], lut[Int(q[15] >> 4)]
        )
        accum8(lo0, d, kBase + 0)
        accum8(lo1, d, kBase + 8)
        accum8(hi0, d, kBase + 16)
        accum8(hi1, d, kBase + 24)
      }
    } else {
      let nb = inFeatures / 64
      for b in 0..<nb {
        let blk = w.advanced(by: b * 36)
        let kBase = b * 64
        for s in 0..<4 {
          let d = GGMLDequantizer.ue4m3ToFP32Half(blk[s])
          let q = blk.advanced(by: 4 + s * 8)
          let lo = SIMD8<Float>(
            lut[Int(q[0] & 0x0F)], lut[Int(q[1] & 0x0F)], lut[Int(q[2] & 0x0F)],
            lut[Int(q[3] & 0x0F)],
            lut[Int(q[4] & 0x0F)], lut[Int(q[5] & 0x0F)], lut[Int(q[6] & 0x0F)],
            lut[Int(q[7] & 0x0F)]
          )
          let hi = SIMD8<Float>(
            lut[Int(q[0] >> 4)], lut[Int(q[1] >> 4)], lut[Int(q[2] >> 4)], lut[Int(q[3] >> 4)],
            lut[Int(q[4] >> 4)], lut[Int(q[5] >> 4)], lut[Int(q[6] >> 4)], lut[Int(q[7] >> 4)]
          )
          accum8(lo, d, kBase + s * 16 + 0)
          accum8(hi, d, kBase + s * 16 + 8)
        }
      }
    }
    storeAccum(rows: rows, out: out, outStride: outStride, outCol: outCol, a0, a1, a2, a3)
  }

  @inline(__always)
  private static func storeAccum(
    rows: Int,
    out: UnsafeMutablePointer<Float>,
    outStride: Int,
    outCol: Int,
    _ a0: Float,
    _ a1: Float,
    _ a2: Float,
    _ a3: Float
  ) {
    out[outCol] = a0
    if rows > 1 { out[outStride + outCol] = a1 }
    if rows > 2 { out[2 * outStride + outCol] = a2 }
    if rows > 3 { out[3 * outStride + outCol] = a3 }
  }

  // MARK: - IQ4_XS（256 要素 = 136 バイト）SIMD8 融合内積

  @inline(__always)
  private static func dotIQ4XS1(
    w: UnsafePointer<UInt8>,
    inFeatures: Int,
    x: UnsafePointer<Float>,
    f16: UnsafePointer<Float>,
    lut: UnsafePointer<Float>
  ) -> Float {
    let blockCount = inFeatures >> 8
    var acc: Float = 0
    var blk = w
    var xPtr = x

    for _ in 0..<blockCount {
      let d = f16[readU16(blk, at: 0)]
      let scalesH = readU16(blk, at: 2)
      let scalesL = blk.advanced(by: 4)
      var q = blk.advanced(by: 8)

      for ib in 0..<8 {
        let lowNib = Int((scalesL[ib >> 1] >> (4 * (ib & 1))) & 0x0F)
        let highBits = ((scalesH >> (2 * ib)) & 0x03) << 4
        let dl = d * Float((lowNib | highBits) - 32)

        let p0 = q[0]
        let p1 = q[1]
        let p2 = q[2]
        let p3 = q[3]
        let p4 = q[4]
        let p5 = q[5]
        let p6 = q[6]
        let p7 = q[7]
        let p8 = q[8]
        let p9 = q[9]
        let p10 = q[10]
        let p11 = q[11]
        let p12 = q[12]
        let p13 = q[13]
        let p14 = q[14]
        let p15 = q[15]

        var s =
          SIMD8<Float>(
            lut[Int(p0 & 0x0F)], lut[Int(p1 & 0x0F)], lut[Int(p2 & 0x0F)], lut[Int(p3 & 0x0F)],
            lut[Int(p4 & 0x0F)], lut[Int(p5 & 0x0F)], lut[Int(p6 & 0x0F)], lut[Int(p7 & 0x0F)]
          ) * loadSIMD8(xPtr)
        s +=
          SIMD8<Float>(
            lut[Int(p8 & 0x0F)], lut[Int(p9 & 0x0F)], lut[Int(p10 & 0x0F)], lut[Int(p11 & 0x0F)],
            lut[Int(p12 & 0x0F)], lut[Int(p13 & 0x0F)], lut[Int(p14 & 0x0F)], lut[Int(p15 & 0x0F)]
          ) * loadSIMD8(xPtr.advanced(by: 8))
        s +=
          SIMD8<Float>(
            lut[Int(p0 >> 4)], lut[Int(p1 >> 4)], lut[Int(p2 >> 4)], lut[Int(p3 >> 4)],
            lut[Int(p4 >> 4)], lut[Int(p5 >> 4)], lut[Int(p6 >> 4)], lut[Int(p7 >> 4)]
          ) * loadSIMD8(xPtr.advanced(by: 16))
        s +=
          SIMD8<Float>(
            lut[Int(p8 >> 4)], lut[Int(p9 >> 4)], lut[Int(p10 >> 4)], lut[Int(p11 >> 4)],
            lut[Int(p12 >> 4)], lut[Int(p13 >> 4)], lut[Int(p14 >> 4)], lut[Int(p15 >> 4)]
          ) * loadSIMD8(xPtr.advanced(by: 24))
        acc += dl * s.sum()
        q = q.advanced(by: 16)
        xPtr = xPtr.advanced(by: 32)
      }
      blk = blk.advanced(by: 136)
    }
    return acc
  }

  private static func dotIQ4XSMulti(
    w: UnsafePointer<UInt8>,
    inFeatures: Int,
    x: UnsafePointer<Float>,
    rows: Int,
    out: UnsafeMutablePointer<Float>,
    outStride: Int,
    outCol: Int,
    f16: UnsafePointer<Float>,
    lut: UnsafePointer<Float>
  ) {
    let blockCount = inFeatures >> 8
    var acc0: Float = 0
    var acc1: Float = 0
    var acc2: Float = 0
    var acc3: Float = 0

    let x1 = x.advanced(by: inFeatures)
    let x2 = x.advanced(by: inFeatures * 2)
    let x3 = x.advanced(by: inFeatures * 3)

    for b in 0..<blockCount {
      let blk = w.advanced(by: b * 136)
      let d = f16[readU16(blk, at: 0)]
      let scalesH = readU16(blk, at: 2)
      let scalesL = blk.advanced(by: 4)
      let qs = blk.advanced(by: 8)
      let xBlk = b << 8

      for ib in 0..<8 {
        let lowNib = Int((scalesL[ib >> 1] >> (4 * (ib & 1))) & 0x0F)
        let highBits = ((scalesH >> (2 * ib)) & 0x03) << 4
        let dl = d * Float((lowNib | highBits) - 32)

        let q = qs.advanced(by: ib << 4)
        let xOff = xBlk + (ib << 5)

        let p0 = q[0]
        let p1 = q[1]
        let p2 = q[2]
        let p3 = q[3]
        let p4 = q[4]
        let p5 = q[5]
        let p6 = q[6]
        let p7 = q[7]
        let p8 = q[8]
        let p9 = q[9]
        let p10 = q[10]
        let p11 = q[11]
        let p12 = q[12]
        let p13 = q[13]
        let p14 = q[14]
        let p15 = q[15]

        let wLo0 = SIMD8<Float>(
          lut[Int(p0 & 0x0F)], lut[Int(p1 & 0x0F)], lut[Int(p2 & 0x0F)], lut[Int(p3 & 0x0F)],
          lut[Int(p4 & 0x0F)], lut[Int(p5 & 0x0F)], lut[Int(p6 & 0x0F)], lut[Int(p7 & 0x0F)]
        )
        let wLo1 = SIMD8<Float>(
          lut[Int(p8 & 0x0F)], lut[Int(p9 & 0x0F)], lut[Int(p10 & 0x0F)], lut[Int(p11 & 0x0F)],
          lut[Int(p12 & 0x0F)], lut[Int(p13 & 0x0F)], lut[Int(p14 & 0x0F)], lut[Int(p15 & 0x0F)]
        )
        let wHi0 = SIMD8<Float>(
          lut[Int(p0 >> 4)], lut[Int(p1 >> 4)], lut[Int(p2 >> 4)], lut[Int(p3 >> 4)],
          lut[Int(p4 >> 4)], lut[Int(p5 >> 4)], lut[Int(p6 >> 4)], lut[Int(p7 >> 4)]
        )
        let wHi1 = SIMD8<Float>(
          lut[Int(p8 >> 4)], lut[Int(p9 >> 4)], lut[Int(p10 >> 4)], lut[Int(p11 >> 4)],
          lut[Int(p12 >> 4)], lut[Int(p13 >> 4)], lut[Int(p14 >> 4)], lut[Int(p15 >> 4)]
        )

        var s0 = wLo0 * loadSIMD8(x.advanced(by: xOff))
        s0 += wLo1 * loadSIMD8(x.advanced(by: xOff + 8))
        s0 += wHi0 * loadSIMD8(x.advanced(by: xOff + 16))
        s0 += wHi1 * loadSIMD8(x.advanced(by: xOff + 24))
        acc0 += dl * s0.sum()

        var s1 = wLo0 * loadSIMD8(x1.advanced(by: xOff))
        s1 += wLo1 * loadSIMD8(x1.advanced(by: xOff + 8))
        s1 += wHi0 * loadSIMD8(x1.advanced(by: xOff + 16))
        s1 += wHi1 * loadSIMD8(x1.advanced(by: xOff + 24))
        acc1 += dl * s1.sum()

        if rows > 2 {
          var s2 = wLo0 * loadSIMD8(x2.advanced(by: xOff))
          s2 += wLo1 * loadSIMD8(x2.advanced(by: xOff + 8))
          s2 += wHi0 * loadSIMD8(x2.advanced(by: xOff + 16))
          s2 += wHi1 * loadSIMD8(x2.advanced(by: xOff + 24))
          acc2 += dl * s2.sum()
        }
        if rows > 3 {
          var s3 = wLo0 * loadSIMD8(x3.advanced(by: xOff))
          s3 += wLo1 * loadSIMD8(x3.advanced(by: xOff + 8))
          s3 += wHi0 * loadSIMD8(x3.advanced(by: xOff + 16))
          s3 += wHi1 * loadSIMD8(x3.advanced(by: xOff + 24))
          acc3 += dl * s3.sum()
        }
      }
    }

    storeAccum(rows: rows, out: out, outStride: outStride, outCol: outCol, acc0, acc1, acc2, acc3)
  }

  // MARK: - Q2_K（256 要素 = 84 バイト）SIMD8 融合内積

  private static func dotQ2K(
    w: UnsafePointer<UInt8>,
    inFeatures: Int,
    x: UnsafePointer<Float>,
    rows: Int,
    out: UnsafeMutablePointer<Float>,
    outStride: Int,
    outCol: Int,
    f16: UnsafePointer<Float>
  ) {
    let nb = inFeatures >> 8
    let x1 = x.advanced(by: inFeatures)
    let x2 = x.advanced(by: inFeatures * 2)
    let x3 = x.advanced(by: inFeatures * 3)

    var acc0: Float = 0
    var acc1: Float = 0
    var acc2: Float = 0
    var acc3: Float = 0

    for b in 0..<nb {
      let blk = w.advanced(by: b * 84)
      let scales = blk
      let qs = blk.advanced(by: 16)
      let d = f16[readU16(blk, at: 80)]
      let dmin = f16[readU16(blk, at: 82)]
      var isIdx = 0

      for half in 0..<2 {
        let qHalf = qs.advanced(by: half * 32)
        for j in 0..<4 {
          let shift = j * 2
          for sub in 0..<2 {
            let scByte = scales[isIdx]
            let dl = d * Float(scByte & 0x0F)
            let ml = dmin * Float(scByte >> 4)
            let qPtr = qHalf.advanced(by: sub * 16)
            let xOff = (b << 8) + isIdx * 16
            isIdx += 1

            let w0 = SIMD8<Float>(
              Float((qPtr[0] >> shift) & 3), Float((qPtr[1] >> shift) & 3),
              Float((qPtr[2] >> shift) & 3), Float((qPtr[3] >> shift) & 3),
              Float((qPtr[4] >> shift) & 3), Float((qPtr[5] >> shift) & 3),
              Float((qPtr[6] >> shift) & 3), Float((qPtr[7] >> shift) & 3)
            )
            let w1 = SIMD8<Float>(
              Float((qPtr[8] >> shift) & 3), Float((qPtr[9] >> shift) & 3),
              Float((qPtr[10] >> shift) & 3), Float((qPtr[11] >> shift) & 3),
              Float((qPtr[12] >> shift) & 3), Float((qPtr[13] >> shift) & 3),
              Float((qPtr[14] >> shift) & 3), Float((qPtr[15] >> shift) & 3)
            )

            let xv00 = loadSIMD8(x.advanced(by: xOff))
            let xv01 = loadSIMD8(x.advanced(by: xOff + 8))
            acc0 += dl * (w0 * xv00 + w1 * xv01).sum() - ml * (xv00 + xv01).sum()

            if rows > 1 {
              let xv10 = loadSIMD8(x1.advanced(by: xOff))
              let xv11 = loadSIMD8(x1.advanced(by: xOff + 8))
              acc1 += dl * (w0 * xv10 + w1 * xv11).sum() - ml * (xv10 + xv11).sum()
            }
            if rows > 2 {
              let xv20 = loadSIMD8(x2.advanced(by: xOff))
              let xv21 = loadSIMD8(x2.advanced(by: xOff + 8))
              acc2 += dl * (w0 * xv20 + w1 * xv21).sum() - ml * (xv20 + xv21).sum()
            }
            if rows > 3 {
              let xv30 = loadSIMD8(x3.advanced(by: xOff))
              let xv31 = loadSIMD8(x3.advanced(by: xOff + 8))
              acc3 += dl * (w0 * xv30 + w1 * xv31).sum() - ml * (xv30 + xv31).sum()
            }
          }
        }
      }
    }

    storeAccum(rows: rows, out: out, outStride: outStride, outCol: outCol, acc0, acc1, acc2, acc3)
  }

  // MARK: - Q3_K（256 要素 = 110 バイト）SIMD8 融合内積

  private static func dotQ3K(
    w: UnsafePointer<UInt8>,
    inFeatures: Int,
    x: UnsafePointer<Float>,
    rows: Int,
    out: UnsafeMutablePointer<Float>,
    outStride: Int,
    outCol: Int,
    f16: UnsafePointer<Float>
  ) {
    let nb = inFeatures >> 8
    let x1 = x.advanced(by: inFeatures)
    let x2 = x.advanced(by: inFeatures * 2)
    let x3 = x.advanced(by: inFeatures * 3)
    let kmask1: UInt32 = 0x0303_0303
    let kmask2: UInt32 = 0x0F0F_0F0F

    var acc0: Float = 0
    var acc1: Float = 0
    var acc2: Float = 0
    var acc3: Float = 0

    for b in 0..<nb {
      let blk = w.advanced(by: b * 110)
      let hm = blk
      let qs = blk.advanced(by: 32)
      let scPtr = blk.advanced(by: 96)
      let dAll = f16[readU16(blk, at: 108)]

      let raw0 =
        UInt32(scPtr[0]) | (UInt32(scPtr[1]) << 8)
        | (UInt32(scPtr[2]) << 16) | (UInt32(scPtr[3]) << 24)
      let raw1 =
        UInt32(scPtr[4]) | (UInt32(scPtr[5]) << 8)
        | (UInt32(scPtr[6]) << 16) | (UInt32(scPtr[7]) << 24)
      let tmp =
        UInt32(scPtr[8]) | (UInt32(scPtr[9]) << 8)
        | (UInt32(scPtr[10]) << 16) | (UInt32(scPtr[11]) << 24)
      let aux0 = (raw0 & kmask2) | (((tmp >> 0) & kmask1) << 4)
      let aux1 = (raw1 & kmask2) | (((tmp >> 2) & kmask1) << 4)
      let aux2 = ((raw0 >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4)
      let aux3 = ((raw1 >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4)

      var isIdx = 0
      var m: UInt8 = 1
      for half in 0..<2 {
        let qHalf = qs.advanced(by: half * 32)
        for j in 0..<4 {
          let shift = j * 2
          for sub in 0..<2 {
            let word: UInt32
            switch isIdx >> 2 {
            case 0: word = aux0
            case 1: word = aux1
            case 2: word = aux2
            default: word = aux3
            }
            let scByte = UInt8(truncatingIfNeeded: word >> ((isIdx & 3) * 8))
            let dl = dAll * Float(Int(Int8(bitPattern: scByte)) - 32)
            let qPtr = qHalf.advanced(by: sub * 16)
            let hPtr = hm.advanced(by: sub * 16)
            let xOff = (b << 8) + isIdx * 16
            isIdx += 1

            @inline(__always)
            func q3Val(_ k: Int) -> Float {
              Float(Int((qPtr[k] >> shift) & 3) - ((hPtr[k] & m) != 0 ? 0 : 4))
            }
            let w0 = SIMD8<Float>(
              q3Val(0), q3Val(1), q3Val(2), q3Val(3),
              q3Val(4), q3Val(5), q3Val(6), q3Val(7)
            )
            let w1 = SIMD8<Float>(
              q3Val(8), q3Val(9), q3Val(10), q3Val(11),
              q3Val(12), q3Val(13), q3Val(14), q3Val(15)
            )

            acc0 +=
              dl
              * (w0 * loadSIMD8(x.advanced(by: xOff)) + w1 * loadSIMD8(x.advanced(by: xOff + 8)))
              .sum()
            if rows > 1 {
              acc1 +=
                dl
                * (w0 * loadSIMD8(x1.advanced(by: xOff)) + w1 * loadSIMD8(x1.advanced(by: xOff + 8)))
                .sum()
            }
            if rows > 2 {
              acc2 +=
                dl
                * (w0 * loadSIMD8(x2.advanced(by: xOff)) + w1 * loadSIMD8(x2.advanced(by: xOff + 8)))
                .sum()
            }
            if rows > 3 {
              acc3 +=
                dl
                * (w0 * loadSIMD8(x3.advanced(by: xOff)) + w1 * loadSIMD8(x3.advanced(by: xOff + 8)))
                .sum()
            }
          }
          m <<= 1
        }
      }
    }

    storeAccum(rows: rows, out: out, outStride: outStride, outCol: outCol, acc0, acc1, acc2, acc3)
  }

  // MARK: - Q4_K（256 要素 = 144 バイト）SIMD8 融合内積

  @inline(__always)
  private static func scaleMinK4(_ j: Int, _ scales: UnsafePointer<UInt8>) -> (Float, Float) {
    if j < 4 {
      return (Float(scales[j] & 63), Float(scales[j + 4] & 63))
    }
    let sc = (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4)
    let m = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4)
    return (Float(sc), Float(m))
  }

  private static func dotQ4K(
    w: UnsafePointer<UInt8>,
    inFeatures: Int,
    x: UnsafePointer<Float>,
    rows: Int,
    out: UnsafeMutablePointer<Float>,
    outStride: Int,
    outCol: Int,
    f16: UnsafePointer<Float>
  ) {
    let blockCount = inFeatures >> 8
    var acc0: Float = 0
    var acc1: Float = 0
    var acc2: Float = 0
    var acc3: Float = 0

    let x1 = x.advanced(by: inFeatures)
    let x2 = x.advanced(by: inFeatures * 2)
    let x3 = x.advanced(by: inFeatures * 3)

    for b in 0..<blockCount {
      let blk = w.advanced(by: b * 144)
      let d = f16[readU16(blk, at: 0)]
      let dmin = f16[readU16(blk, at: 2)]
      let scales = blk.advanced(by: 4)
      var q = blk.advanced(by: 16)
      var xOff = b << 8

      for subPair in 0..<4 {
        let (sc1, m1Raw) = scaleMinK4(subPair * 2, scales)
        let (sc2, m2Raw) = scaleMinK4(subPair * 2 + 1, scales)
        let d1 = d * sc1
        let m1 = dmin * m1Raw
        let d2 = d * sc2
        let m2 = dmin * m2Raw

        var qx0Lo = SIMD8<Float>.zero
        var xs0Lo = SIMD8<Float>.zero
        var qx0Hi = SIMD8<Float>.zero
        var xs0Hi = SIMD8<Float>.zero

        var qx1Lo = SIMD8<Float>.zero
        var xs1Lo = SIMD8<Float>.zero
        var qx1Hi = SIMD8<Float>.zero
        var xs1Hi = SIMD8<Float>.zero

        var qx2Lo = SIMD8<Float>.zero
        var xs2Lo = SIMD8<Float>.zero
        var qx2Hi = SIMD8<Float>.zero
        var xs2Hi = SIMD8<Float>.zero

        var qx3Lo = SIMD8<Float>.zero
        var xs3Lo = SIMD8<Float>.zero
        var qx3Hi = SIMD8<Float>.zero
        var xs3Hi = SIMD8<Float>.zero

        var l = 0
        while l < 32 {
          let p0 = q[l]
          let p1 = q[l + 1]
          let p2 = q[l + 2]
          let p3 = q[l + 3]
          let p4 = q[l + 4]
          let p5 = q[l + 5]
          let p6 = q[l + 6]
          let p7 = q[l + 7]
          let vLo = SIMD8<Float>(
            Float(p0 & 0x0F), Float(p1 & 0x0F), Float(p2 & 0x0F), Float(p3 & 0x0F),
            Float(p4 & 0x0F), Float(p5 & 0x0F), Float(p6 & 0x0F), Float(p7 & 0x0F)
          )
          let vHi = SIMD8<Float>(
            Float(p0 >> 4), Float(p1 >> 4), Float(p2 >> 4), Float(p3 >> 4),
            Float(p4 >> 4), Float(p5 >> 4), Float(p6 >> 4), Float(p7 >> 4)
          )

          let xv0Lo = loadSIMD8(x.advanced(by: xOff + l))
          let xv0Hi = loadSIMD8(x.advanced(by: xOff + 32 + l))
          qx0Lo += vLo * xv0Lo
          xs0Lo += xv0Lo
          qx0Hi += vHi * xv0Hi
          xs0Hi += xv0Hi

          if rows > 1 {
            let xv1Lo = loadSIMD8(x1.advanced(by: xOff + l))
            let xv1Hi = loadSIMD8(x1.advanced(by: xOff + 32 + l))
            qx1Lo += vLo * xv1Lo
            xs1Lo += xv1Lo
            qx1Hi += vHi * xv1Hi
            xs1Hi += xv1Hi
          }
          if rows > 2 {
            let xv2Lo = loadSIMD8(x2.advanced(by: xOff + l))
            let xv2Hi = loadSIMD8(x2.advanced(by: xOff + 32 + l))
            qx2Lo += vLo * xv2Lo
            xs2Lo += xv2Lo
            qx2Hi += vHi * xv2Hi
            xs2Hi += xv2Hi
          }
          if rows > 3 {
            let xv3Lo = loadSIMD8(x3.advanced(by: xOff + l))
            let xv3Hi = loadSIMD8(x3.advanced(by: xOff + 32 + l))
            qx3Lo += vLo * xv3Lo
            xs3Lo += xv3Lo
            qx3Hi += vHi * xv3Hi
            xs3Hi += xv3Hi
          }
          l += 8
        }

        acc0 += d1 * qx0Lo.sum() - m1 * xs0Lo.sum() + d2 * qx0Hi.sum() - m2 * xs0Hi.sum()
        if rows > 1 {
          acc1 += d1 * qx1Lo.sum() - m1 * xs1Lo.sum() + d2 * qx1Hi.sum() - m2 * xs1Hi.sum()
        }
        if rows > 2 {
          acc2 += d1 * qx2Lo.sum() - m1 * xs2Lo.sum() + d2 * qx2Hi.sum() - m2 * xs2Hi.sum()
        }
        if rows > 3 {
          acc3 += d1 * qx3Lo.sum() - m1 * xs3Lo.sum() + d2 * qx3Hi.sum() - m2 * xs3Hi.sum()
        }

        q = q.advanced(by: 32)
        xOff += 64
      }
    }

    storeAccum(rows: rows, out: out, outStride: outStride, outCol: outCol, acc0, acc1, acc2, acc3)
  }

  // MARK: - Q5_K（256 要素 = 176 バイト）SIMD8 融合内積

  @inline(__always)
  private static func dotQ5K1(
    w: UnsafePointer<UInt8>,
    inFeatures: Int,
    x: UnsafePointer<Float>,
    f16: UnsafePointer<Float>
  ) -> Float {
    let blockCount = inFeatures >> 8
    var acc: Float = 0
    var blk = w
    var xPtr = x

    for _ in 0..<blockCount {
      let d = f16[readU16(blk, at: 0)]
      let dmin = f16[readU16(blk, at: 2)]
      let scales = blk.advanced(by: 4)
      let qh = blk.advanced(by: 16)
      var ql = blk.advanced(by: 48)
      var u1: UInt8 = 1
      var u2: UInt8 = 2

      for subPair in 0..<4 {
        let (sc1, m1Raw) = scaleMinK4(subPair * 2, scales)
        let (sc2, m2Raw) = scaleMinK4(subPair * 2 + 1, scales)
        let d1 = d * sc1
        let m1 = dmin * m1Raw
        let d2 = d * sc2
        let m2 = dmin * m2Raw

        var qxLo = SIMD8<Float>.zero
        var xsLo = SIMD8<Float>.zero
        var qxHi = SIMD8<Float>.zero
        var xsHi = SIMD8<Float>.zero

        var l = 0
        while l < 32 {
          let p0 = ql[l]
          let p1 = ql[l + 1]
          let p2 = ql[l + 2]
          let p3 = ql[l + 3]
          let p4 = ql[l + 4]
          let p5 = ql[l + 5]
          let p6 = ql[l + 6]
          let p7 = ql[l + 7]

          let h0 = qh[l]
          let h1 = qh[l + 1]
          let h2 = qh[l + 2]
          let h3 = qh[l + 3]
          let h4 = qh[l + 4]
          let h5 = qh[l + 5]
          let h6 = qh[l + 6]
          let h7 = qh[l + 7]

          let vLo = SIMD8<Float>(
            Float(Int(p0 & 0x0F) + ((h0 & u1) != 0 ? 16 : 0)),
            Float(Int(p1 & 0x0F) + ((h1 & u1) != 0 ? 16 : 0)),
            Float(Int(p2 & 0x0F) + ((h2 & u1) != 0 ? 16 : 0)),
            Float(Int(p3 & 0x0F) + ((h3 & u1) != 0 ? 16 : 0)),
            Float(Int(p4 & 0x0F) + ((h4 & u1) != 0 ? 16 : 0)),
            Float(Int(p5 & 0x0F) + ((h5 & u1) != 0 ? 16 : 0)),
            Float(Int(p6 & 0x0F) + ((h6 & u1) != 0 ? 16 : 0)),
            Float(Int(p7 & 0x0F) + ((h7 & u1) != 0 ? 16 : 0))
          )
          let vHi = SIMD8<Float>(
            Float(Int(p0 >> 4) + ((h0 & u2) != 0 ? 16 : 0)),
            Float(Int(p1 >> 4) + ((h1 & u2) != 0 ? 16 : 0)),
            Float(Int(p2 >> 4) + ((h2 & u2) != 0 ? 16 : 0)),
            Float(Int(p3 >> 4) + ((h3 & u2) != 0 ? 16 : 0)),
            Float(Int(p4 >> 4) + ((h4 & u2) != 0 ? 16 : 0)),
            Float(Int(p5 >> 4) + ((h5 & u2) != 0 ? 16 : 0)),
            Float(Int(p6 >> 4) + ((h6 & u2) != 0 ? 16 : 0)),
            Float(Int(p7 >> 4) + ((h7 & u2) != 0 ? 16 : 0))
          )

          let xvLo = loadSIMD8(xPtr.advanced(by: l))
          let xvHi = loadSIMD8(xPtr.advanced(by: 32 + l))
          qxLo += vLo * xvLo
          xsLo += xvLo
          qxHi += vHi * xvHi
          xsHi += xvHi
          l += 8
        }

        acc += d1 * qxLo.sum() - m1 * xsLo.sum() + d2 * qxHi.sum() - m2 * xsHi.sum()
        ql = ql.advanced(by: 32)
        xPtr = xPtr.advanced(by: 64)
        u1 <<= 2
        u2 <<= 2
      }
      blk = blk.advanced(by: 176)
    }
    return acc
  }

  private static func dotQ5KMulti(
    w: UnsafePointer<UInt8>,
    inFeatures: Int,
    x: UnsafePointer<Float>,
    rows: Int,
    out: UnsafeMutablePointer<Float>,
    outStride: Int,
    outCol: Int,
    f16: UnsafePointer<Float>
  ) {
    let blockCount = inFeatures >> 8
    var acc0: Float = 0
    var acc1: Float = 0
    var acc2: Float = 0
    var acc3: Float = 0

    let x1 = x.advanced(by: inFeatures)
    let x2 = x.advanced(by: inFeatures * 2)
    let x3 = x.advanced(by: inFeatures * 3)

    for b in 0..<blockCount {
      let blk = w.advanced(by: b * 176)
      let d = f16[readU16(blk, at: 0)]
      let dmin = f16[readU16(blk, at: 2)]
      let scales = blk.advanced(by: 4)
      let qh = blk.advanced(by: 16)
      var ql = blk.advanced(by: 48)
      var xOff = b << 8
      var u1: UInt8 = 1
      var u2: UInt8 = 2

      for subPair in 0..<4 {
        let (sc1, m1Raw) = scaleMinK4(subPair * 2, scales)
        let (sc2, m2Raw) = scaleMinK4(subPair * 2 + 1, scales)
        let d1 = d * sc1
        let m1 = dmin * m1Raw
        let d2 = d * sc2
        let m2 = dmin * m2Raw

        var qx0Lo = SIMD8<Float>.zero
        var xs0Lo = SIMD8<Float>.zero
        var qx0Hi = SIMD8<Float>.zero
        var xs0Hi = SIMD8<Float>.zero

        var qx1Lo = SIMD8<Float>.zero
        var xs1Lo = SIMD8<Float>.zero
        var qx1Hi = SIMD8<Float>.zero
        var xs1Hi = SIMD8<Float>.zero

        var qx2Lo = SIMD8<Float>.zero
        var xs2Lo = SIMD8<Float>.zero
        var qx2Hi = SIMD8<Float>.zero
        var xs2Hi = SIMD8<Float>.zero

        var qx3Lo = SIMD8<Float>.zero
        var xs3Lo = SIMD8<Float>.zero
        var qx3Hi = SIMD8<Float>.zero
        var xs3Hi = SIMD8<Float>.zero

        var l = 0
        while l < 32 {
          let p0 = ql[l]
          let p1 = ql[l + 1]
          let p2 = ql[l + 2]
          let p3 = ql[l + 3]
          let p4 = ql[l + 4]
          let p5 = ql[l + 5]
          let p6 = ql[l + 6]
          let p7 = ql[l + 7]

          let h0 = qh[l]
          let h1 = qh[l + 1]
          let h2 = qh[l + 2]
          let h3 = qh[l + 3]
          let h4 = qh[l + 4]
          let h5 = qh[l + 5]
          let h6 = qh[l + 6]
          let h7 = qh[l + 7]

          let vLo = SIMD8<Float>(
            Float(Int(p0 & 0x0F) + ((h0 & u1) != 0 ? 16 : 0)),
            Float(Int(p1 & 0x0F) + ((h1 & u1) != 0 ? 16 : 0)),
            Float(Int(p2 & 0x0F) + ((h2 & u1) != 0 ? 16 : 0)),
            Float(Int(p3 & 0x0F) + ((h3 & u1) != 0 ? 16 : 0)),
            Float(Int(p4 & 0x0F) + ((h4 & u1) != 0 ? 16 : 0)),
            Float(Int(p5 & 0x0F) + ((h5 & u1) != 0 ? 16 : 0)),
            Float(Int(p6 & 0x0F) + ((h6 & u1) != 0 ? 16 : 0)),
            Float(Int(p7 & 0x0F) + ((h7 & u1) != 0 ? 16 : 0))
          )
          let vHi = SIMD8<Float>(
            Float(Int(p0 >> 4) + ((h0 & u2) != 0 ? 16 : 0)),
            Float(Int(p1 >> 4) + ((h1 & u2) != 0 ? 16 : 0)),
            Float(Int(p2 >> 4) + ((h2 & u2) != 0 ? 16 : 0)),
            Float(Int(p3 >> 4) + ((h3 & u2) != 0 ? 16 : 0)),
            Float(Int(p4 >> 4) + ((h4 & u2) != 0 ? 16 : 0)),
            Float(Int(p5 >> 4) + ((h5 & u2) != 0 ? 16 : 0)),
            Float(Int(p6 >> 4) + ((h6 & u2) != 0 ? 16 : 0)),
            Float(Int(p7 >> 4) + ((h7 & u2) != 0 ? 16 : 0))
          )

          let xv0Lo = loadSIMD8(x.advanced(by: xOff + l))
          let xv0Hi = loadSIMD8(x.advanced(by: xOff + 32 + l))
          qx0Lo += vLo * xv0Lo
          xs0Lo += xv0Lo
          qx0Hi += vHi * xv0Hi
          xs0Hi += xv0Hi

          let xv1Lo = loadSIMD8(x1.advanced(by: xOff + l))
          let xv1Hi = loadSIMD8(x1.advanced(by: xOff + 32 + l))
          qx1Lo += vLo * xv1Lo
          xs1Lo += xv1Lo
          qx1Hi += vHi * xv1Hi
          xs1Hi += xv1Hi

          if rows > 2 {
            let xv2Lo = loadSIMD8(x2.advanced(by: xOff + l))
            let xv2Hi = loadSIMD8(x2.advanced(by: xOff + 32 + l))
            qx2Lo += vLo * xv2Lo
            xs2Lo += xv2Lo
            qx2Hi += vHi * xv2Hi
            xs2Hi += xv2Hi
          }
          if rows > 3 {
            let xv3Lo = loadSIMD8(x3.advanced(by: xOff + l))
            let xv3Hi = loadSIMD8(x3.advanced(by: xOff + 32 + l))
            qx3Lo += vLo * xv3Lo
            xs3Lo += xv3Lo
            qx3Hi += vHi * xv3Hi
            xs3Hi += xv3Hi
          }
          l += 8
        }

        acc0 += d1 * qx0Lo.sum() - m1 * xs0Lo.sum() + d2 * qx0Hi.sum() - m2 * xs0Hi.sum()
        acc1 += d1 * qx1Lo.sum() - m1 * xs1Lo.sum() + d2 * qx1Hi.sum() - m2 * xs1Hi.sum()
        if rows > 2 {
          acc2 += d1 * qx2Lo.sum() - m1 * xs2Lo.sum() + d2 * qx2Hi.sum() - m2 * xs2Hi.sum()
        }
        if rows > 3 {
          acc3 += d1 * qx3Lo.sum() - m1 * xs3Lo.sum() + d2 * qx3Hi.sum() - m2 * xs3Hi.sum()
        }

        ql = ql.advanced(by: 32)
        xOff += 64
        u1 <<= 2
        u2 <<= 2
      }
    }

    storeAccum(rows: rows, out: out, outStride: outStride, outCol: outCol, acc0, acc1, acc2, acc3)
  }

  // MARK: - Q6_K（256 要素 = 210 バイト）SIMD8 融合内積

  private static func dotQ6K(
    w: UnsafePointer<UInt8>,
    inFeatures: Int,
    x: UnsafePointer<Float>,
    rows: Int,
    out: UnsafeMutablePointer<Float>,
    outStride: Int,
    outCol: Int,
    f16: UnsafePointer<Float>
  ) {
    let blockCount = inFeatures >> 8
    var acc0: Float = 0
    var acc1: Float = 0
    var acc2: Float = 0
    var acc3: Float = 0

    let x1 = x.advanced(by: inFeatures)
    let x2 = x.advanced(by: inFeatures * 2)
    let x3 = x.advanced(by: inFeatures * 3)

    for b in 0..<blockCount {
      let blk = w.advanced(by: b * 210)
      var ql = blk
      var qh = blk.advanced(by: 128)
      var sc = blk.advanced(by: 192)
      let d = f16[readU16(blk, at: 208)]
      var xOff = b << 8

      for _ in 0..<2 {
        for halfGroup in 0..<2 {
          let lStart = halfGroup * 16
          let ds0 = d * Float(Int8(bitPattern: sc[halfGroup]))
          let ds2 = d * Float(Int8(bitPattern: sc[halfGroup + 2]))
          let ds4 = d * Float(Int8(bitPattern: sc[halfGroup + 4]))
          let ds6 = d * Float(Int8(bitPattern: sc[halfGroup + 6]))

          var s0a = SIMD8<Float>.zero
          var s0b = SIMD8<Float>.zero
          var s0c = SIMD8<Float>.zero
          var s0d = SIMD8<Float>.zero

          var s1a = SIMD8<Float>.zero
          var s1b = SIMD8<Float>.zero
          var s1c = SIMD8<Float>.zero
          var s1d = SIMD8<Float>.zero

          var s2a = SIMD8<Float>.zero
          var s2b = SIMD8<Float>.zero
          var s2c = SIMD8<Float>.zero
          var s2d = SIMD8<Float>.zero

          var s3a = SIMD8<Float>.zero
          var s3b = SIMD8<Float>.zero
          var s3c = SIMD8<Float>.zero
          var s3d = SIMD8<Float>.zero

          var l = lStart
          while l < lStart + 16 {
            var q1 = SIMD8<Float>.zero
            var q2 = SIMD8<Float>.zero
            var q3 = SIMD8<Float>.zero
            var q4 = SIMD8<Float>.zero
            for k in 0..<8 {
              let idx = l + k
              let ql0 = ql[idx]
              let ql32 = ql[idx + 32]
              let qhv = qh[idx]
              q1[k] = Float(Int((ql0 & 0x0F) | (((qhv >> 0) & 3) << 4)) - 32)
              q2[k] = Float(Int((ql32 & 0x0F) | (((qhv >> 2) & 3) << 4)) - 32)
              q3[k] = Float(Int((ql0 >> 4) | (((qhv >> 4) & 3) << 4)) - 32)
              q4[k] = Float(Int((ql32 >> 4) | (((qhv >> 6) & 3) << 4)) - 32)
            }

            s0a += q1 * loadSIMD8(x.advanced(by: xOff + l))
            s0b += q2 * loadSIMD8(x.advanced(by: xOff + l + 32))
            s0c += q3 * loadSIMD8(x.advanced(by: xOff + l + 64))
            s0d += q4 * loadSIMD8(x.advanced(by: xOff + l + 96))

            if rows > 1 {
              s1a += q1 * loadSIMD8(x1.advanced(by: xOff + l))
              s1b += q2 * loadSIMD8(x1.advanced(by: xOff + l + 32))
              s1c += q3 * loadSIMD8(x1.advanced(by: xOff + l + 64))
              s1d += q4 * loadSIMD8(x1.advanced(by: xOff + l + 96))
            }
            if rows > 2 {
              s2a += q1 * loadSIMD8(x2.advanced(by: xOff + l))
              s2b += q2 * loadSIMD8(x2.advanced(by: xOff + l + 32))
              s2c += q3 * loadSIMD8(x2.advanced(by: xOff + l + 64))
              s2d += q4 * loadSIMD8(x2.advanced(by: xOff + l + 96))
            }
            if rows > 3 {
              s3a += q1 * loadSIMD8(x3.advanced(by: xOff + l))
              s3b += q2 * loadSIMD8(x3.advanced(by: xOff + l + 32))
              s3c += q3 * loadSIMD8(x3.advanced(by: xOff + l + 64))
              s3d += q4 * loadSIMD8(x3.advanced(by: xOff + l + 96))
            }
            l += 8
          }

          acc0 += ds0 * s0a.sum() + ds2 * s0b.sum() + ds4 * s0c.sum() + ds6 * s0d.sum()
          if rows > 1 {
            acc1 += ds0 * s1a.sum() + ds2 * s1b.sum() + ds4 * s1c.sum() + ds6 * s1d.sum()
          }
          if rows > 2 {
            acc2 += ds0 * s2a.sum() + ds2 * s2b.sum() + ds4 * s2c.sum() + ds6 * s2d.sum()
          }
          if rows > 3 {
            acc3 += ds0 * s3a.sum() + ds2 * s3b.sum() + ds4 * s3c.sum() + ds6 * s3d.sum()
          }
        }

        xOff += 128
        ql = ql.advanced(by: 64)
        qh = qh.advanced(by: 32)
        sc = sc.advanced(by: 8)
      }
    }

    storeAccum(rows: rows, out: out, outStride: outStride, outCol: outCol, acc0, acc1, acc2, acc3)
  }

  // MARK: - Q8_0（32 要素 = 34 バイト）SIMD8 融合内積

  private static func dotQ80(
    w: UnsafePointer<UInt8>,
    inFeatures: Int,
    x: UnsafePointer<Float>,
    rows: Int,
    out: UnsafeMutablePointer<Float>,
    outStride: Int,
    outCol: Int,
    f16: UnsafePointer<Float>
  ) {
    let blockCount = inFeatures >> 5
    var acc0: Float = 0
    var acc1: Float = 0
    var acc2: Float = 0
    var acc3: Float = 0

    let x1 = x.advanced(by: inFeatures)
    let x2 = x.advanced(by: inFeatures * 2)
    let x3 = x.advanced(by: inFeatures * 3)

    for b in 0..<blockCount {
      let blk = w.advanced(by: b * 34)
      let d = f16[readU16(blk, at: 0)]
      let q = blk.advanced(by: 2)
      let xOff = b << 5

      var s0 = SIMD8<Float>.zero
      var s1 = SIMD8<Float>.zero
      var s2 = SIMD8<Float>.zero
      var s3 = SIMD8<Float>.zero

      var i = 0
      while i < 32 {
        let wv = SIMD8<Float>(
          Float(Int8(bitPattern: q[i])), Float(Int8(bitPattern: q[i + 1])),
          Float(Int8(bitPattern: q[i + 2])), Float(Int8(bitPattern: q[i + 3])),
          Float(Int8(bitPattern: q[i + 4])), Float(Int8(bitPattern: q[i + 5])),
          Float(Int8(bitPattern: q[i + 6])), Float(Int8(bitPattern: q[i + 7]))
        )
        s0 += wv * loadSIMD8(x.advanced(by: xOff + i))
        if rows > 1 { s1 += wv * loadSIMD8(x1.advanced(by: xOff + i)) }
        if rows > 2 { s2 += wv * loadSIMD8(x2.advanced(by: xOff + i)) }
        if rows > 3 { s3 += wv * loadSIMD8(x3.advanced(by: xOff + i)) }
        i += 8
      }

      acc0 += d * s0.sum()
      if rows > 1 { acc1 += d * s1.sum() }
      if rows > 2 { acc2 += d * s2.sum() }
      if rows > 3 { acc3 += d * s3.sum() }
    }

    storeAccum(rows: rows, out: out, outStride: outStride, outCol: outCol, acc0, acc1, acc2, acc3)
  }

  // MARK: - IQ4_NL（32 要素 = 18 バイト）SIMD8 融合内積

  private static func dotIQ4NL(
    w: UnsafePointer<UInt8>,
    inFeatures: Int,
    x: UnsafePointer<Float>,
    rows: Int,
    out: UnsafeMutablePointer<Float>,
    outStride: Int,
    outCol: Int,
    f16: UnsafePointer<Float>,
    lut: UnsafePointer<Float>
  ) {
    let blockCount = inFeatures >> 5
    var acc0: Float = 0
    var acc1: Float = 0
    var acc2: Float = 0
    var acc3: Float = 0

    let x1 = x.advanced(by: inFeatures)
    let x2 = x.advanced(by: inFeatures * 2)
    let x3 = x.advanced(by: inFeatures * 3)

    for b in 0..<blockCount {
      let blk = w.advanced(by: b * 18)
      let d = f16[readU16(blk, at: 0)]
      let q = blk.advanced(by: 2)
      let xOff = b << 5

      var s0 = SIMD8<Float>.zero
      var s1 = SIMD8<Float>.zero
      var s2 = SIMD8<Float>.zero
      var s3 = SIMD8<Float>.zero

      for half in 0..<2 {
        let jBase = half * 8
        let wLo = SIMD8<Float>(
          lut[Int(q[jBase] & 0x0F)], lut[Int(q[jBase + 1] & 0x0F)],
          lut[Int(q[jBase + 2] & 0x0F)], lut[Int(q[jBase + 3] & 0x0F)],
          lut[Int(q[jBase + 4] & 0x0F)], lut[Int(q[jBase + 5] & 0x0F)],
          lut[Int(q[jBase + 6] & 0x0F)], lut[Int(q[jBase + 7] & 0x0F)]
        )
        let wHi = SIMD8<Float>(
          lut[Int(q[jBase] >> 4)], lut[Int(q[jBase + 1] >> 4)],
          lut[Int(q[jBase + 2] >> 4)], lut[Int(q[jBase + 3] >> 4)],
          lut[Int(q[jBase + 4] >> 4)], lut[Int(q[jBase + 5] >> 4)],
          lut[Int(q[jBase + 6] >> 4)], lut[Int(q[jBase + 7] >> 4)]
        )
        s0 += wLo * loadSIMD8(x.advanced(by: xOff + jBase))
        s0 += wHi * loadSIMD8(x.advanced(by: xOff + 16 + jBase))
        if rows > 1 {
          s1 += wLo * loadSIMD8(x1.advanced(by: xOff + jBase))
          s1 += wHi * loadSIMD8(x1.advanced(by: xOff + 16 + jBase))
        }
        if rows > 2 {
          s2 += wLo * loadSIMD8(x2.advanced(by: xOff + jBase))
          s2 += wHi * loadSIMD8(x2.advanced(by: xOff + 16 + jBase))
        }
        if rows > 3 {
          s3 += wLo * loadSIMD8(x3.advanced(by: xOff + jBase))
          s3 += wHi * loadSIMD8(x3.advanced(by: xOff + 16 + jBase))
        }
      }

      acc0 += d * s0.sum()
      if rows > 1 { acc1 += d * s1.sum() }
      if rows > 2 { acc2 += d * s2.sum() }
      if rows > 3 { acc3 += d * s3.sum() }
    }

    storeAccum(rows: rows, out: out, outStride: outStride, outCol: outCol, acc0, acc1, acc2, acc3)
  }

  // MARK: - 非量子化（F32 / F16 / BF16）SIMD8 内積

  private static func dotF32(
    w: UnsafePointer<UInt8>,
    inFeatures: Int,
    x: UnsafePointer<Float>,
    rows: Int,
    out: UnsafeMutablePointer<Float>,
    outStride: Int,
    outCol: Int
  ) {
    let wf = UnsafeRawPointer(w).assumingMemoryBound(to: Float.self)
    let x1 = x.advanced(by: inFeatures)
    let x2 = x.advanced(by: inFeatures * 2)
    let x3 = x.advanced(by: inFeatures * 3)

    var s0 = SIMD8<Float>.zero
    var s1 = SIMD8<Float>.zero
    var s2 = SIMD8<Float>.zero
    var s3 = SIMD8<Float>.zero
    var k = 0
    while k + 8 <= inFeatures {
      let wv = loadSIMD8(wf.advanced(by: k))
      s0 += wv * loadSIMD8(x.advanced(by: k))
      if rows > 1 { s1 += wv * loadSIMD8(x1.advanced(by: k)) }
      if rows > 2 { s2 += wv * loadSIMD8(x2.advanced(by: k)) }
      if rows > 3 { s3 += wv * loadSIMD8(x3.advanced(by: k)) }
      k += 8
    }
    var a0 = s0.sum()
    var a1 = s1.sum()
    var a2 = s2.sum()
    var a3 = s3.sum()
    while k < inFeatures {
      let wv = wf[k]
      a0 += wv * x[k]
      if rows > 1 { a1 += wv * x1[k] }
      if rows > 2 { a2 += wv * x2[k] }
      if rows > 3 { a3 += wv * x3[k] }
      k += 1
    }
    storeAccum(rows: rows, out: out, outStride: outStride, outCol: outCol, a0, a1, a2, a3)
  }

  private static func dotF16(
    w: UnsafePointer<UInt8>,
    inFeatures: Int,
    x: UnsafePointer<Float>,
    rows: Int,
    out: UnsafeMutablePointer<Float>,
    outStride: Int,
    outCol: Int,
    f16: UnsafePointer<Float>
  ) {
    let x1 = x.advanced(by: inFeatures)
    let x2 = x.advanced(by: inFeatures * 2)
    let x3 = x.advanced(by: inFeatures * 3)

    var s0 = SIMD8<Float>.zero
    var s1 = SIMD8<Float>.zero
    var s2 = SIMD8<Float>.zero
    var s3 = SIMD8<Float>.zero
    var k = 0
    while k + 8 <= inFeatures {
      let base = k * 2
      let wv = SIMD8<Float>(
        f16[readU16(w, at: base)], f16[readU16(w, at: base + 2)],
        f16[readU16(w, at: base + 4)], f16[readU16(w, at: base + 6)],
        f16[readU16(w, at: base + 8)], f16[readU16(w, at: base + 10)],
        f16[readU16(w, at: base + 12)], f16[readU16(w, at: base + 14)]
      )
      s0 += wv * loadSIMD8(x.advanced(by: k))
      if rows > 1 { s1 += wv * loadSIMD8(x1.advanced(by: k)) }
      if rows > 2 { s2 += wv * loadSIMD8(x2.advanced(by: k)) }
      if rows > 3 { s3 += wv * loadSIMD8(x3.advanced(by: k)) }
      k += 8
    }
    var a0 = s0.sum()
    var a1 = s1.sum()
    var a2 = s2.sum()
    var a3 = s3.sum()
    while k < inFeatures {
      let wv = f16[readU16(w, at: k * 2)]
      a0 += wv * x[k]
      if rows > 1 { a1 += wv * x1[k] }
      if rows > 2 { a2 += wv * x2[k] }
      if rows > 3 { a3 += wv * x3[k] }
      k += 1
    }
    storeAccum(rows: rows, out: out, outStride: outStride, outCol: outCol, a0, a1, a2, a3)
  }

  private static func dotBF16(
    w: UnsafePointer<UInt8>,
    inFeatures: Int,
    x: UnsafePointer<Float>,
    rows: Int,
    out: UnsafeMutablePointer<Float>,
    outStride: Int,
    outCol: Int
  ) {
    let x1 = x.advanced(by: inFeatures)
    let x2 = x.advanced(by: inFeatures * 2)
    let x3 = x.advanced(by: inFeatures * 3)

    var s0 = SIMD8<Float>.zero
    var s1 = SIMD8<Float>.zero
    var s2 = SIMD8<Float>.zero
    var s3 = SIMD8<Float>.zero
    var k = 0
    while k + 8 <= inFeatures {
      let base = k * 2
      let wv = SIMD8<Float>(
        Float(bitPattern: UInt32(readU16(w, at: base)) << 16),
        Float(bitPattern: UInt32(readU16(w, at: base + 2)) << 16),
        Float(bitPattern: UInt32(readU16(w, at: base + 4)) << 16),
        Float(bitPattern: UInt32(readU16(w, at: base + 6)) << 16),
        Float(bitPattern: UInt32(readU16(w, at: base + 8)) << 16),
        Float(bitPattern: UInt32(readU16(w, at: base + 10)) << 16),
        Float(bitPattern: UInt32(readU16(w, at: base + 12)) << 16),
        Float(bitPattern: UInt32(readU16(w, at: base + 14)) << 16)
      )
      s0 += wv * loadSIMD8(x.advanced(by: k))
      if rows > 1 { s1 += wv * loadSIMD8(x1.advanced(by: k)) }
      if rows > 2 { s2 += wv * loadSIMD8(x2.advanced(by: k)) }
      if rows > 3 { s3 += wv * loadSIMD8(x3.advanced(by: k)) }
      k += 8
    }
    var a0 = s0.sum()
    var a1 = s1.sum()
    var a2 = s2.sum()
    var a3 = s3.sum()
    while k < inFeatures {
      let wv = Float(bitPattern: UInt32(readU16(w, at: k * 2)) << 16)
      a0 += wv * x[k]
      if rows > 1 { a1 += wv * x1[k] }
      if rows > 2 { a2 += wv * x2[k] }
      if rows > 3 { a3 += wv * x3[k] }
      k += 1
    }
    storeAccum(rows: rows, out: out, outStride: outStride, outCol: outCol, a0, a1, a2, a3)
  }
}
