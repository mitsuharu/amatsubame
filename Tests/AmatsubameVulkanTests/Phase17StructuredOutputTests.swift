import AmatsubameBackend
import AmatsubameCPU
import AmatsubameCore
import AmatsubameVulkan
import Foundation
import Testing

private func isPhase17StructuredVulkanEnabled() -> Bool {
  ProcessInfo.processInfo.environment["AMATSUBAME_RUN_VULKAN_TESTS"] == "1"
    && VulkanDevice.isSupportedPlatform
}

@Suite("Phase 17-3: GPU Logit Bitmask & Top-K / Argmax Parity Tests")
struct Phase17StructuredOutputTests {
  @Test("CPU applyLogitBitmask が未許可ロジットを -1e30 へ落とし Top-K で NaN を生じない")
  func cpuBitmaskAndTopK() throws {
    let cpu = CPUBackend()
    let vocab = 1024
    let logits: [Float] = (0..<vocab).map { Float($0) * 0.01 }
    let view = try cpu.uploadFloat32(logits, shape: try TensorShape([1, vocab]))
    defer { cpu.release(view.buffer) }

    // ただ 1 トークン（id = 7）のみ許可する極端な疎マスク
    var mask = [UInt32](repeating: 0, count: (vocab + 31) / 32)
    mask[0] |= (1 << 7)

    try cpu.applyLogitBitmask(logits: view, allowedBitmask: mask)

    let argmax = try cpu.argmaxRows(logits: view)
    #expect(argmax == [7])

    let topK = try cpu.topKRows(logits: view, k: 20, temperature: 0.6)
    #expect(topK.count == 1)
    #expect(topK[0].tokenIds.first == 7)
    #expect(topK[0].sumExp.isFinite && topK[0].sumExp > 0)
    #expect(!topK[0].maxScaled.isNaN)
  }

  #if canImport(CVulkan)
    @Test(
      "Vulkan applyLogitBitmask + argmaxRows / topKRows が 248K 語彙・疎マスクで CPU と一致する",
      .enabled(if: isPhase17StructuredVulkanEnabled())
    )
    func vulkanBitmaskParityFullVocab() throws {
      let cpu = CPUBackend()
      let gpu = try VulkanBackend(enableValidation: true)

      let vocab = 248_320
      let rows = 2
      var hostLogits = [Float](repeating: 0, count: rows * vocab)
      for r in 0..<rows {
        for v in 0..<vocab {
          hostLogits[r * vocab + v] = Float((v * 31 + r * 997) % 1000) * 0.01 - 5.0
        }
      }
      // 高いロジットをわざと不許可位置に置き、許可位置には低いロジットを置く
      hostLogits[100] = 50.0
      hostLogits[vocab + 200] = 50.0

      // ケース 1: 248,320 語彙中 1 トークンのみ許可（NaN 耐性・端境界確認）
      let singleAllowed = 248_319
      var singleMask = [UInt32](repeating: 0, count: (vocab + 31) / 32)
      singleMask[singleAllowed >> 5] |= (1 << UInt32(singleAllowed & 31))

      let cpuSingle = try cpu.uploadFloat32(hostLogits, shape: try TensorShape([rows, vocab]))
      let gpuSingle = try gpu.uploadFloat32(hostLogits, shape: try TensorShape([rows, vocab]))
      defer {
        cpu.release(cpuSingle.buffer)
        gpu.release(gpuSingle.buffer)
      }
      try cpu.applyLogitBitmask(logits: cpuSingle, allowedBitmask: singleMask)
      try gpu.applyLogitBitmask(logits: gpuSingle, allowedBitmask: singleMask)

      #expect(try gpu.argmaxRows(logits: gpuSingle) == [singleAllowed, singleAllowed])
      let gpuSingleTopK = try gpu.topKRows(logits: gpuSingle, k: 20, temperature: 0.6)
      for row in gpuSingleTopK {
        #expect(row.tokenIds.first == singleAllowed)
        #expect(row.sumExp.isFinite && row.sumExp > 0)
        #expect(row.maxScaled.isFinite)
      }

      // ケース 2: 複数トークン許可時の Top-K 順序と確率分布が CPU と一致
      let allowedIds = [3, 33, 512, 100_007, 248_318]
      var multiMask = [UInt32](repeating: 0, count: (vocab + 31) / 32)
      for id in allowedIds {
        multiMask[id >> 5] |= (1 << UInt32(id & 31))
      }
      hostLogits[512] = 4.2
      hostLogits[100_007] = 3.8
      hostLogits[vocab + 33] = 4.9
      hostLogits[vocab + 248_318] = 4.5

      let cpuMulti = try cpu.uploadFloat32(hostLogits, shape: try TensorShape([rows, vocab]))
      let gpuMulti = try gpu.uploadFloat32(hostLogits, shape: try TensorShape([rows, vocab]))
      defer {
        cpu.release(cpuMulti.buffer)
        gpu.release(gpuMulti.buffer)
      }
      try cpu.applyLogitBitmask(logits: cpuMulti, allowedBitmask: multiMask)
      try gpu.applyLogitBitmask(logits: gpuMulti, allowedBitmask: multiMask)

      let cpuArgmax = try cpu.argmaxRows(logits: cpuMulti)
      let gpuArgmax = try gpu.argmaxRows(logits: gpuMulti)
      #expect(gpuArgmax == cpuArgmax)
      #expect(gpuArgmax == [512, 33])

      let cpuTopK = try cpu.topKRows(logits: cpuMulti, k: 10, temperature: 0.7)
      let gpuTopK = try gpu.topKRows(logits: gpuMulti, k: 10, temperature: 0.7)
      #expect(gpuTopK.count == cpuTopK.count)
      for r in 0..<rows {
        #expect(
          Array(gpuTopK[r].tokenIds.prefix(allowedIds.count))
            == Array(cpuTopK[r].tokenIds.prefix(allowedIds.count)))
        #expect(abs(gpuTopK[r].maxScaled - cpuTopK[r].maxScaled) < 1e-4)
        #expect(abs(gpuTopK[r].sumExp - cpuTopK[r].sumExp) / max(cpuTopK[r].sumExp, 1e-6) < 1e-4)
      }
    }
  #endif
}
