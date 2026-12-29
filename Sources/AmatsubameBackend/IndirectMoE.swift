// 全 Expert の先頭行列とバイト間隔。融合 gate/up は同じストライドの別ビューになる。

// 単 GPU ハイブリッドオフロード時に同一 VRAM アリーナバッファへ常駐しているスラブヒット群を
// 1 本の規則ストライド ExpertMatrix としてまとめた間接バッチ記述子。

// ルーティング結果は同じデバイス、同じ Expert 数で生成したものを渡す。

import AmatsubameCore

public struct ExpertMatrix: Sendable {
  public let first: MatrixWeightView
  public let stride: Int
  public let count: Int

  public init?(_ views: [MatrixWeightView], half: Int? = nil) {
    guard let base = views.first, base.byteLength > 0,
      base.byteOffset >= 0, base.byteOffset <= Int(UInt32.max),
      views.count <= (Int(UInt32.max) - base.byteOffset) / base.byteLength
    else { return nil }
    switch base.quantFormat {
    case .none(.float32): guard base.byteOffset.isMultiple(of: 4) else { return nil }
    case .ggmlQ80, .ggmlQ8K, .ggmlIQ4NL, .ggmlIQ4XS, .ggmlQ2K, .ggmlQ3K, .ggmlQ4K, .ggmlQ5K,
      .ggmlQ6K, .ggmlIQ2XXS, .ggmlIQ2XS, .ggmlIQ2S, .ggmlIQ3XXS, .ggmlIQ3S,
      .ggmlIQ1S, .ggmlIQ1M, .ggmlTQ10, .ggmlTQ20, .ggmlMXFP4, .ggmlNVFP4:
      break
    default: return nil
    }
    for (i, v) in views.enumerated() {
      guard v.buffer == base.buffer, v.quantFormat == base.quantFormat,
        v.inFeatures == base.inFeatures, v.outFeatures == base.outFeatures,
        v.byteOffset == base.byteOffset + i * base.byteLength
      else { return nil }
    }
    if let half {
      guard (0...1).contains(half), base.outFeatures.isMultiple(of: 2),
        let slice = try? MatrixWeightView(
          buffer: base.buffer, outFeatures: base.outFeatures / 2,
          inFeatures: base.inFeatures, quantFormat: base.quantFormat,
          byteOffset: base.byteOffset + half * (base.byteLength / 2)),
        slice.byteLength * 2 == base.byteLength
      else { return nil }
      first = slice
    } else {
      first = base
    }
    stride = base.byteLength
    count = views.count
  }

  public init?(first: MatrixWeightView, stride: Int, count: Int) {
    guard count > 0, first.byteLength > 0, stride >= first.byteLength,
      first.byteOffset >= 0, first.byteOffset <= Int(UInt32.max),
      count <= (Int(UInt32.max) - first.byteOffset) / stride
    else { return nil }
    switch first.quantFormat {
    case .none(.float32): guard first.byteOffset.isMultiple(of: 4) else { return nil }
    case .ggmlQ80, .ggmlQ8K, .ggmlIQ4NL, .ggmlIQ4XS, .ggmlQ2K, .ggmlQ3K, .ggmlQ4K, .ggmlQ5K,
      .ggmlQ6K, .ggmlIQ2XXS, .ggmlIQ2XS, .ggmlIQ2S, .ggmlIQ3XXS, .ggmlIQ3S,
      .ggmlIQ1S, .ggmlIQ1M, .ggmlTQ10, .ggmlTQ20, .ggmlMXFP4, .ggmlNVFP4:
      break
    default: return nil
    }
    self.first = first
    self.stride = stride
    self.count = count
  }
}
public struct OffloadedArenaMoEGroup: Sendable {
  public let gate: ExpertMatrix
  public let up: ExpertMatrix
  public let down: ExpertMatrix
  public let localExpertIndices: [Int]
  public let weights: [Float]

  public init(
    gate: ExpertMatrix,
    up: ExpertMatrix,
    down: ExpertMatrix,
    localExpertIndices: [Int],
    weights: [Float]
  ) {
    self.gate = gate
    self.up = up
    self.down = down
    self.localExpertIndices = localExpertIndices
    self.weights = weights
  }
}
public protocol IndirectMoEBackend: ComputeBackend {
  func moeRouterTopKDevice(
    logits: TensorView, topK: Int, normalizeWeights: Bool, outPacked: DeviceBuffer) throws
  func linearIndirectExperts(
    input: TensorView, perSlotInput: Bool, matrix: ExpertMatrix, topkPacked: DeviceBuffer,
    topK: Int, output: TensorView) throws
  func linearIndirectGateUpSiLU(
    input: TensorView, gate: ExpertMatrix, up: ExpertMatrix, topkPacked: DeviceBuffer,
    topK: Int, output: TensorView) throws
  func moeReduceWeightedDevice(
    accum: TensorView, expertOutputs: TensorView, topkPacked: DeviceBuffer, topK: Int) throws
  // Prefill（seqLen >= 2）向けの間接 Routed MoE 一括実行。
  // gate+up+SiLU と down 射影で Expert グルーピングタイル記述子（tilesBuf）を 1 回だけ生成して共有し、
  // 層あたり moe_group_tiles ディスパッチ・バッファ確保・フルバリアを半減する。
  func forwardIndirectMoERoutedPrefill(
    input: TensorView,
    gate: ExpertMatrix,
    up: ExpertMatrix,
    down: ExpertMatrix,
    topkPacked: DeviceBuffer,
    topK: Int,
    accum: TensorView
  ) throws
  // オフロード層の長文 Prefill で、コールド Expert を一時 VRAM バッファへ動的ストリーミングして
  // CoopMat Tensor Core 実行するだけのハードウェア性能を備えるか。
  var supportsFastMoEStreaming: Bool { get }
  var supportsOffloadedMoEDecodeBatch: Bool { get }
  // 複数のホスト側メモリ領域を 1 本の連続デバイス領域（offset ..< offset + sum）へ
  // 1 回の vkCmdCopyBuffer（スライス間バリアなし）で一括転送する。
  func uploadContiguousSegments(
    _ segments: [UnsafeRawBufferPointer],
    to buffer: DeviceBuffer,
    offset: Int
  ) throws
  // 事前グループ化済みのローカル Expert ミニバッチ（0 ..< gate.count）を一時 GPU 重みバッファ上で
  // Gate+Up+SiLU (CoopMat) -> Down (CoopMat) -> moe_reduce_weighted_id として実行し accum へ加算する。
  // タイル記述子を CPU で直接構築するため moe_group_tiles ディスパッチ・gatherRows・LRU 追い出しが不要。
  // 非対応フォーマット・アライメント・サイズ超過時は false を返し呼び出し元が CPU へフォールバックする。
  func forwardStreamedMoEMiniBatch(
    input: TensorView,
    gate: ExpertMatrix,
    up: ExpertMatrix,
    down: ExpertMatrix,
    assignmentsByLocalExpert: [[(token: Int, weight: Float)]],
    accum: TensorView
  ) throws -> Bool
  // Decode（seqLen == 1）向け 5 ウェーブ並列 MoE 実行（Shared Expert と Routed Expert をオーバーラップし、
  // gate_up 直接 Q8_1 出力＋既存高並列 dp4a_id down 射影でバリア数を 8 → 4 へ半減する）。非対応時は nil。
  func forwardIndirectMoEDecode(
    hiddenStates: TensorView,
    routerGate: MatrixWeightView,
    sharedGateProj: MatrixWeightView,
    sharedUpProj: MatrixWeightView,
    sharedDownProj: MatrixWeightView,
    sharedExpertGate: MatrixWeightView,
    routedGate: ExpertMatrix,
    routedUp: ExpertMatrix,
    routedDown: ExpertMatrix,
    topK: Int,
    normalizeWeights: Bool,
    preQuantizedInputQ81: DeviceBuffer?
  ) throws -> TensorView?

  // MTP 検証バッチ（seqLen = 2..4）向け並列 MoE 実行。
  // Dual Router（routerGate + sharedExpertGate）・融合 Shared Gate+Up+SiLU（4 行重み共有）・
  // vkCmdDispatchIndirect 4 行グルーピング dp4a をウェーブ並列化する。非対応時は nil。
  func forwardIndirectMoEBatch4(
    hiddenStates: TensorView,
    routerGate: MatrixWeightView,
    sharedGateProj: MatrixWeightView,
    sharedUpProj: MatrixWeightView,
    sharedDownProj: MatrixWeightView,
    sharedExpertGate: MatrixWeightView,
    routedGate: ExpertMatrix,
    routedUp: ExpertMatrix,
    routedDown: ExpertMatrix,
    topK: Int,
    normalizeWeights: Bool,
    preQuantizedInputQ81: DeviceBuffer?
  ) throws -> TensorView?

  // 単 GPU ハイブリッドオフロード層の Decode（seqLen == 1）向けに、
  // 融合 Shared Expert（linear_q8_0_gate_up_silu_vec4）と単一 quantize_q8_1(hiddenStates) および
  // アリーナ単位の間接スラブヒット Expert（moe_gate_up_q81_dp4a + moe_down_reduce_dp4a）を一括記録する。
  func forwardOffloadedMoEDecode(
    hiddenStates: TensorView,
    sharedGateProj: MatrixWeightView,
    sharedUpProj: MatrixWeightView,
    sharedDownProj: MatrixWeightView,
    sharedExpertGate: MatrixWeightView,
    arenaGroups: [OffloadedArenaMoEGroup]
  ) throws -> TensorView?
}
extension IndirectMoEBackend {
  public func forwardIndirectMoERoutedPrefill(
    input: TensorView,
    gate: ExpertMatrix,
    up: ExpertMatrix,
    down: ExpertMatrix,
    topkPacked: DeviceBuffer,
    topK: Int,
    accum: TensorView
  ) throws {
    let seqLen = input.shape.dimensions[0]
    let totalSlots = seqLen * topK
    let act = try allocateTensor(shape: try TensorShape([totalSlots, gate.first.outFeatures]))
    defer { release(act.buffer) }
    let out = try allocateTensor(shape: try TensorShape([totalSlots, down.first.outFeatures]))
    defer { release(out.buffer) }
    try linearIndirectGateUpSiLU(
      input: input, gate: gate, up: up, topkPacked: topkPacked, topK: topK, output: act)
    try linearIndirectExperts(
      input: act, perSlotInput: true, matrix: down, topkPacked: topkPacked, topK: topK, output: out
    )
    try moeReduceWeightedDevice(
      accum: accum, expertOutputs: out, topkPacked: topkPacked, topK: topK)
  }

  public var supportsFastMoEStreaming: Bool { false }
  public var supportsOffloadedMoEDecodeBatch: Bool { false }

  public func uploadContiguousSegments(
    _ segments: [UnsafeRawBufferPointer],
    to buffer: DeviceBuffer,
    offset: Int
  ) throws {
    var cursor = offset
    for seg in segments {
      if !seg.isEmpty {
        try upload(seg, to: buffer, offset: cursor)
        cursor += seg.count
      }
    }
  }

  public func forwardStreamedMoEMiniBatch(
    input: TensorView,
    gate: ExpertMatrix,
    up: ExpertMatrix,
    down: ExpertMatrix,
    assignmentsByLocalExpert: [[(token: Int, weight: Float)]],
    accum: TensorView
  ) throws -> Bool {
    false
  }

  public func forwardIndirectMoEDecode(
    hiddenStates: TensorView,
    routerGate: MatrixWeightView,
    sharedGateProj: MatrixWeightView,
    sharedUpProj: MatrixWeightView,
    sharedDownProj: MatrixWeightView,
    sharedExpertGate: MatrixWeightView,
    routedGate: ExpertMatrix,
    routedUp: ExpertMatrix,
    routedDown: ExpertMatrix,
    topK: Int,
    normalizeWeights: Bool,
    preQuantizedInputQ81: DeviceBuffer?
  ) throws -> TensorView? {
    nil
  }

  public func forwardIndirectMoEDecode(
    hiddenStates: TensorView,
    routerGate: MatrixWeightView,
    sharedGateProj: MatrixWeightView,
    sharedUpProj: MatrixWeightView,
    sharedDownProj: MatrixWeightView,
    sharedExpertGate: MatrixWeightView,
    routedGate: ExpertMatrix,
    routedUp: ExpertMatrix,
    routedDown: ExpertMatrix,
    topK: Int,
    normalizeWeights: Bool
  ) throws -> TensorView? {
    try forwardIndirectMoEDecode(
      hiddenStates: hiddenStates,
      routerGate: routerGate,
      sharedGateProj: sharedGateProj,
      sharedUpProj: sharedUpProj,
      sharedDownProj: sharedDownProj,
      sharedExpertGate: sharedExpertGate,
      routedGate: routedGate,
      routedUp: routedUp,
      routedDown: routedDown,
      topK: topK,
      normalizeWeights: normalizeWeights,
      preQuantizedInputQ81: nil
    )
  }

  public func forwardIndirectMoEBatch4(
    hiddenStates: TensorView,
    routerGate: MatrixWeightView,
    sharedGateProj: MatrixWeightView,
    sharedUpProj: MatrixWeightView,
    sharedDownProj: MatrixWeightView,
    sharedExpertGate: MatrixWeightView,
    routedGate: ExpertMatrix,
    routedUp: ExpertMatrix,
    routedDown: ExpertMatrix,
    topK: Int,
    normalizeWeights: Bool,
    preQuantizedInputQ81: DeviceBuffer?
  ) throws -> TensorView? {
    nil
  }

  public func forwardIndirectMoEBatch4(
    hiddenStates: TensorView,
    routerGate: MatrixWeightView,
    sharedGateProj: MatrixWeightView,
    sharedUpProj: MatrixWeightView,
    sharedDownProj: MatrixWeightView,
    sharedExpertGate: MatrixWeightView,
    routedGate: ExpertMatrix,
    routedUp: ExpertMatrix,
    routedDown: ExpertMatrix,
    topK: Int,
    normalizeWeights: Bool
  ) throws -> TensorView? {
    try forwardIndirectMoEBatch4(
      hiddenStates: hiddenStates,
      routerGate: routerGate,
      sharedGateProj: sharedGateProj,
      sharedUpProj: sharedUpProj,
      sharedDownProj: sharedDownProj,
      sharedExpertGate: sharedExpertGate,
      routedGate: routedGate,
      routedUp: routedUp,
      routedDown: routedDown,
      topK: topK,
      normalizeWeights: normalizeWeights,
      preQuantizedInputQ81: nil
    )
  }

  public func forwardOffloadedMoEDecode(
    hiddenStates: TensorView,
    sharedGateProj: MatrixWeightView,
    sharedUpProj: MatrixWeightView,
    sharedDownProj: MatrixWeightView,
    sharedExpertGate: MatrixWeightView,
    arenaGroups: [OffloadedArenaMoEGroup]
  ) throws -> TensorView? {
    nil
  }
  public func linearIndirectGateUpSiLU(
    input: TensorView, gate: ExpertMatrix, up: ExpertMatrix, topkPacked: DeviceBuffer,
    topK: Int, output: TensorView
  ) throws {
    let shape = output.shape
    let gBuf = try allocateTensor(shape: shape)
    defer { release(gBuf.buffer) }
    let uBuf = try allocateTensor(shape: shape)
    defer { release(uBuf.buffer) }
    try linearIndirectExperts(
      input: input, perSlotInput: false, matrix: gate, topkPacked: topkPacked,
      topK: topK, output: gBuf)
    try linearIndirectExperts(
      input: input, perSlotInput: false, matrix: up, topkPacked: topkPacked,
      topK: topK, output: uBuf)
    try siluMul(gate: gBuf, up: uBuf, output: output)
  }
}
extension ComputeBackend {
  public var supportsGPUIndirectMoE: Bool { self is any IndirectMoEBackend }
}
