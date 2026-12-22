import AmatsubameBackend
import AmatsubameCore
import Foundation

// 実行時の DeviceCapabilities と行列形状から最適な Linear カーネル経路を選択するディスパッチャ。
public enum SelectedLinearKernel: String, Sendable, Hashable, CaseIterable {
  case baselineF32 = "linear_f32"
  case baselineHalf = "linear_bf16_f16"
  case baselineQ80 = "linear_q8_0"
  case baselineIQ4NL = "linear_iq4_nl"
  case baselineIQ4XS = "linear_iq4_xs"
  case baselineQ4K = "linear_q4_k"
  case baselineQ5K = "linear_q5_k"
  case baselineQ6K = "linear_q6_k"
  // Tier 1: VK_KHR_cooperative_matrix（Tensor Core 16x16x16 FP16 -> FP32 GEMM）
  case cooperativeMatrixF16 = "linear_f16_coopmat"
  case cooperativeMatrixQ80 = "linear_q8_0_coopmat"
  case cooperativeMatrixBF16 = "linear_bf16_coopmat"
  // Tier 2: FP8 E4M3 128x128 ブロック量子化カーネル
  case fp8Block128 = "linear_fp8_block128"
  // Tier 3: 将来のネイティブ FP4（Blackwell 世代等）向け拡張予約スロット
  case nativeFP4Reserved = "linear_fp4_reserved"
}

public final class VulkanKernelDispatcher: @unchecked Sendable {
  public let capabilities: DeviceCapabilities
  public let cooperativeMatrixTile16Enabled: Bool

  private let lock = NSLock()
  private var counts: [UInt64] = Array(repeating: 0, count: SelectedLinearKernel.allCases.count)

  private static func kernelIndex(_ kernel: SelectedLinearKernel) -> Int {
    switch kernel {
    case .baselineF32: return 0
    case .baselineHalf: return 1
    case .baselineQ80: return 2
    case .baselineIQ4NL: return 3
    case .baselineIQ4XS: return 4
    case .baselineQ4K: return 5
    case .baselineQ5K: return 6
    case .baselineQ6K: return 7
    case .cooperativeMatrixF16: return 8
    case .cooperativeMatrixQ80: return 9
    case .cooperativeMatrixBF16: return 10
    case .fp8Block128: return 11
    case .nativeFP4Reserved: return 12
    }
  }

  public init(
    capabilities: DeviceCapabilities,
    cooperativeMatrixTile16Enabled: Bool
  ) {
    self.capabilities = capabilities
    self.cooperativeMatrixTile16Enabled = cooperativeMatrixTile16Enabled
  }

  // デバイス能力とテンソル形状・量子化形式から最適なカーネル経路を決定する。
  public func selectLinearKernel(
    rows: Int,
    outFeatures: Int,
    inFeatures: Int,
    format: QuantFormat,
    byteOffset: Int
  ) throws -> SelectedLinearKernel {
    switch format {
    case .none(.float32):
      return .baselineF32

    case .none(.bfloat16):
      // Prefill GEMM かつ Cooperative Matrix 有効時は 4-warp 64x64x32 Tensor Core 経路を選択する。
      if cooperativeMatrixTile16Enabled,
        rows >= 16,
        inFeatures >= 2,
        inFeatures % 2 == 0,
        byteOffset % 4 == 0
      {
        return .cooperativeMatrixBF16
      }
      return .baselineHalf

    case .none(.float16):
      // Prefill GEMM 等の 16 倍数タイルかつ Cooperative Matrix 有効時は Tensor Core 経路を選択する。
      if cooperativeMatrixTile16Enabled,
        rows >= 16,
        rows % 16 == 0,
        outFeatures % 16 == 0,
        inFeatures % 16 == 0,
        byteOffset % 2 == 0
      {
        return .cooperativeMatrixF16
      }
      return .baselineHalf

    case .ggmlQ80:
      // Prefill GEMM（rows >= 16）では quantize_q8_1 + dp4a を回避し、
      // Q8_0 ブロックを共有メモリ上で FP16 展開して Tensor Core へ流す方が高スループットかつ高精度。
      // ただし 64x64 タイルで WG 数が極端に少ない形状（例: [256x8192] の 4 WG 等）は
      // SM 占有率が下がるため、十分な並列度（32 タイル以上）を確保できる形状に限定する。
      let tileCount = ((rows + 63) / 64) * ((outFeatures + 63) / 64)
      if cooperativeMatrixTile16Enabled,
        rows >= 16,
        tileCount >= 32,
        inFeatures >= 32,
        inFeatures % 32 == 0,
        byteOffset % 2 == 0
      {
        return .cooperativeMatrixQ80
      }
      return .baselineQ80

    case .ggmlIQ4NL:
      return .baselineIQ4NL

    case .ggmlIQ4XS:
      return .baselineIQ4XS

    case .ggmlQ4K:
      return .baselineQ4K

    case .ggmlQ5K:
      return .baselineQ5K

    case .ggmlQ6K:
      return .baselineQ6K

    case .fp8Block128:
      return .fp8Block128

    default:
      throw BackendError.unsupportedQuantFormat(operation: "linear", format: format)
    }
  }

  // 将来のネイティブ FP4（RTX 5000 Blackwell 等）拡張判定スロット。
  public var supportsNativeFP4Path: Bool {
    capabilities.supportsFloat4 && capabilities.maxKernelTier >= .nativeFP4
  }

  public func recordDispatch(_ kernel: SelectedLinearKernel) {
    let idx = Self.kernelIndex(kernel)
    lock.lock()
    counts[idx] &+= 1
    lock.unlock()
  }

  public func dispatchStats() -> [SelectedLinearKernel: UInt64] {
    lock.lock()
    let snapshot = counts
    lock.unlock()
    var result: [SelectedLinearKernel: UInt64] = [:]
    for kernel in SelectedLinearKernel.allCases {
      let c = snapshot[Self.kernelIndex(kernel)]
      if c > 0 {
        result[kernel] = c
      }
    }
    return result
  }
}
