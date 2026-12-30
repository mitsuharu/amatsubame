// 実行時の DeviceCapabilities と行列形状から最適な Linear カーネル経路を選択するディスパッチャ。

import AmatsubameBackend

import AmatsubameCore

import Foundation

public enum SelectedLinearKernel: String, Sendable, Hashable, CaseIterable {
  case baselineF32 = "linear_f32"
  case baselineHalf = "linear_bf16_f16"
  case baselineQ80 = "linear_q8_0"
  case baselineQ8K = "linear_q8_k"
  case baselineIQ4NL = "linear_iq4_nl"
  case baselineIQ4XS = "linear_iq4_xs"
  case baselineIQ1S = "linear_iq1_s"
  case baselineIQ1M = "linear_iq1_m"
  case baselineTQ10 = "linear_tq1_0"
  case baselineTQ20 = "linear_tq2_0"
  case baselineMXFP4 = "linear_mxfp4"
  case baselineNVFP4 = "linear_nvfp4"
  case baselineIQ2XXS = "linear_iq2_xxs"
  case baselineIQ2XS = "linear_iq2_xs"
  case baselineIQ2S = "linear_iq2_s"
  case baselineIQ3XXS = "linear_iq3_xxs"
  case baselineIQ3S = "linear_iq3_s"
  case baselineQ2K = "linear_q2_k"
  case baselineQ3K = "linear_q3_k"
  case baselineQ4K = "linear_q4_k"
  case baselineQ5K = "linear_q5_k"
  case baselineQ6K = "linear_q6_k"
  // Tier 1: VK_KHR_cooperative_matrix（Tensor Core 16x16x16 FP16 -> FP32 GEMM）
  case cooperativeMatrixF16 = "linear_f16_coopmat"
  case cooperativeMatrixF32 = "linear_f32_coopmat"
  case cooperativeMatrixQ80 = "linear_q8_0_coopmat"
  case cooperativeMatrixQ80Tile64x32 = "linear_q8_0_coopmat32_m64"
  case cooperativeMatrixQ80Tile32 = "linear_q8_0_coopmat32"
  case cooperativeMatrixQ4K = "linear_q4_k_coopmat"
  case cooperativeMatrixQ4KTile64x32 = "linear_q4_k_coopmat_m64n32"
  case cooperativeMatrixQ5K = "linear_q5_k_coopmat"
  case cooperativeMatrixQ5KTile64x32 = "linear_q5_k_coopmat_m64n32"
  case cooperativeMatrixQ6K = "linear_q6_k_coopmat"
  case cooperativeMatrixQ6KTile64x32 = "linear_q6_k_coopmat_m64n32"
  case cooperativeMatrixBF16 = "linear_bf16_coopmat"
  // Tier 2: FP8 E4M3 128x128 ブロック量子化カーネル
  case fp8Block128 = "linear_fp8_block128"
  // Tier 3: OCP Microscaling FP4 (MXFP4 / NVFP4) Tensor Core CoopMat GEMM（Blackwell 世代含む全 CoopMat 環境）
  case cooperativeMatrixMXFP4 = "linear_mxfp4_coopmat"
  case cooperativeMatrixMXFP4Tile64x32 = "linear_mxfp4_coopmat_m64n32"
  case cooperativeMatrixNVFP4 = "linear_nvfp4_coopmat"
  case cooperativeMatrixNVFP4Tile64x32 = "linear_nvfp4_coopmat_m64n32"

  public var usesIQGridBuffer: Bool {
    switch self {
    case .baselineIQ1S, .baselineIQ1M,
      .baselineIQ2XXS, .baselineIQ2XS, .baselineIQ2S, .baselineIQ3XXS, .baselineIQ3S:
      return true
    default:
      return false
    }
  }
}
public final class VulkanKernelDispatcher: @unchecked Sendable {
  public let capabilities: DeviceCapabilities
  public let cooperativeMatrixTile16Enabled: Bool

  private let lock = VulkanFastLock()
  private var counts: [UInt64] = Array(repeating: 0, count: SelectedLinearKernel.allCases.count)

  private static func kernelIndex(_ kernel: SelectedLinearKernel) -> Int {
    switch kernel {
    case .baselineF32: return 0
    case .baselineHalf: return 1
    case .baselineQ80: return 2
    case .baselineQ8K: return 3
    case .baselineIQ4NL: return 4
    case .baselineIQ4XS: return 5
    case .baselineIQ1S: return 6
    case .baselineIQ1M: return 7
    case .baselineTQ10: return 8
    case .baselineTQ20: return 9
    case .baselineMXFP4: return 10
    case .baselineNVFP4: return 11
    case .baselineIQ2XXS: return 12
    case .baselineIQ2XS: return 13
    case .baselineIQ2S: return 14
    case .baselineIQ3XXS: return 15
    case .baselineIQ3S: return 16
    case .baselineQ2K: return 17
    case .baselineQ3K: return 18
    case .baselineQ4K: return 19
    case .baselineQ5K: return 20
    case .baselineQ6K: return 21
    case .cooperativeMatrixF16: return 22
    case .cooperativeMatrixF32: return 23
    case .cooperativeMatrixQ80: return 24
    case .cooperativeMatrixQ80Tile64x32: return 25
    case .cooperativeMatrixQ80Tile32: return 26
    case .cooperativeMatrixQ4K: return 27
    case .cooperativeMatrixQ4KTile64x32: return 28
    case .cooperativeMatrixQ5K: return 29
    case .cooperativeMatrixQ5KTile64x32: return 30
    case .cooperativeMatrixQ6K: return 31
    case .cooperativeMatrixQ6KTile64x32: return 32
    case .cooperativeMatrixBF16: return 33
    case .fp8Block128: return 34
    case .cooperativeMatrixMXFP4: return 35
    case .cooperativeMatrixMXFP4Tile64x32: return 36
    case .cooperativeMatrixNVFP4: return 37
    case .cooperativeMatrixNVFP4Tile64x32: return 38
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
      // Prefill の FP32 重み（MoE routerGate [256x2048] 等）は 64x32x32 Split-K CoopMat 経路で高速化する。
      if cooperativeMatrixTile16Enabled,
        rows >= 16,
        outFeatures >= 32,
        inFeatures >= 32,
        inFeatures % 32 == 0,
        byteOffset % 4 == 0
      {
        return .cooperativeMatrixF32
      }
      return .baselineF32

    case .none(.bfloat16):
      // Prefill GEMM かつ Cooperative Matrix 有効時は 4-warp 64x64x32 Tensor Core 経路を選択する。
      // ただしタイル数が極端に少ない細長行列（例: LightningIndexer [128x2048] は pp64 で 2 WG・pp256 で 8 WG のみ）は
      // SM 遊休が大きくなるため、Wave32 4-warp 128-bit vec4 経路（512〜2048 WG）へフォールバックする。
      if cooperativeMatrixTile16Enabled,
        rows >= 16,
        inFeatures >= 2,
        inFeatures % 2 == 0,
        byteOffset % 4 == 0
      {
        let tileCount64 = ((rows + 63) / 64) * ((outFeatures + 63) / 64)
        if tileCount64 >= 8 {
          return .cooperativeMatrixBF16
        }
      }
      return .baselineHalf

    case .none(.float16):
      // Prefill / Vision GEMM かつ Cooperative Matrix 有効時は 4-warp 64x64x32 Tensor Core 経路を選択する。
      if cooperativeMatrixTile16Enabled,
        rows >= 16,
        byteOffset % 2 == 0
      {
        return .cooperativeMatrixF16
      }
      return .baselineHalf

    case .ggmlQ80:
      // Prefill GEMM（rows >= 16）では quantize_q8_1 + dp4a を回避し、
      // Q8_0 ブロックを共有メモリ上で FP16 展開して Tensor Core へ流す方が高スループットかつ高精度。
      // 36〜46 SM 環境でレイテンシ隠蔽に必要な 2 ウェーブ（64 WG）を基準に 3 段階タイルを切り替える:
      // 1) 64x64 >= 64 WG: 64x64 経路（最大演算密度）
      // 2) 64x32 >= 64 WG: 64x32 経路（pp64 [2048x4096] や pp256 [512x2048] の 32 WG 遊休を解消しつつ TILE_M=64 重み再利用維持）
      // 3) それ以外（pp256 [260x8192] = 72 WG 等）: 32x32 経路で 2 ウェーブ占有率を確保
      if cooperativeMatrixTile16Enabled,
        rows >= 16,
        outFeatures >= 64,
        inFeatures >= 32,
        inFeatures % 32 == 0,
        byteOffset % 2 == 0
      {
        let tileCount64 = ((rows + 63) / 64) * ((outFeatures + 63) / 64)
        if tileCount64 >= 64 {
          return .cooperativeMatrixQ80
        }
        // 高 K 細長射影（例: pp256 の HC [260x8192]）は入力 X（8.4 MiB）の再読込が支配的なため、
        // TILE_N=64 + Split-K（64x64 タイル）で X 読込回数を 9->5 回（約 -44%）へ圧縮しつつ全 SM を飽和させる。
        if rows >= 128, outFeatures >= 192, inFeatures >= 4096, rows * outFeatures <= 262_144 {
          return .cooperativeMatrixQ80
        }
        let tileCount64x32 = ((rows + 63) / 64) * ((outFeatures + 31) / 32)
        if tileCount64x32 >= 64 {
          return .cooperativeMatrixQ80Tile64x32
        }
        // 細長・高 K 射影（pp64/pp256 の HC [260x8192]、Shared Expert [512x2048]、GDN inProjBA [64x2048] 等）は
        // 64x32 タイル（重み再利用 2x）＋ Z 軸 Split-K（2..8 分割）で 64〜144 WG へ引き上げて全 SM/CU を飽和させ、
        // quantize_q8_1 + dp4a へのフォールバックと K=8192 の 256 反復直列ループを同時に解消する。
        if rows >= 32, inFeatures >= 2048, rows * outFeatures <= 262_144 {
          return .cooperativeMatrixQ80Tile64x32
        }
        let tileCount32 = ((rows + 31) / 32) * ((outFeatures + 31) / 32)
        if tileCount32 >= 32 || (rows >= 128 && tileCount32 >= 16 && inFeatures >= 2048) {
          return .cooperativeMatrixQ80Tile32
        }
      }
      return .baselineQ80

    case .ggmlIQ4NL:
      return .baselineIQ4NL

    case .ggmlIQ4XS:
      return .baselineIQ4XS

    case .ggmlQ8K:
      return .baselineQ8K

    case .ggmlIQ1S:
      return .baselineIQ1S

    case .ggmlIQ1M:
      return .baselineIQ1M

    case .ggmlTQ10:
      return .baselineTQ10

    case .ggmlTQ20:
      return .baselineTQ20

    case .ggmlMXFP4:
      if cooperativeMatrixTile16Enabled,
        rows >= 16,
        outFeatures >= 32,
        inFeatures >= 32,
        inFeatures % 32 == 0
      {
        let tileCount64 = ((rows + 63) / 64) * ((outFeatures + 63) / 64)
        return tileCount64 >= 64 ? .cooperativeMatrixMXFP4 : .cooperativeMatrixMXFP4Tile64x32
      }
      return .baselineMXFP4

    case .ggmlNVFP4:
      if cooperativeMatrixTile16Enabled,
        rows >= 16,
        outFeatures >= 32,
        inFeatures >= 64,
        inFeatures % 64 == 0
      {
        let tileCount64 = ((rows + 63) / 64) * ((outFeatures + 63) / 64)
        return tileCount64 >= 64 ? .cooperativeMatrixNVFP4 : .cooperativeMatrixNVFP4Tile64x32
      }
      return .baselineNVFP4

    case .ggmlIQ2XXS:
      return .baselineIQ2XXS

    case .ggmlIQ2XS:
      return .baselineIQ2XS

    case .ggmlIQ2S:
      return .baselineIQ2S

    case .ggmlIQ3XXS:
      return .baselineIQ3XXS

    case .ggmlIQ3S:
      return .baselineIQ3S

    case .ggmlQ2K:
      return .baselineQ2K

    case .ggmlQ3K:
      return .baselineQ3K

    case .ggmlQ4K:
      if cooperativeMatrixTile16Enabled,
        rows >= 16,
        outFeatures >= 32,
        inFeatures >= 256,
        inFeatures % 256 == 0,
        byteOffset % 16 == 0
      {
        let tileCount64 = ((rows + 63) / 64) * ((outFeatures + 63) / 64)
        return tileCount64 >= 64 ? .cooperativeMatrixQ4K : .cooperativeMatrixQ4KTile64x32
      }
      return .baselineQ4K

    case .ggmlQ5K:
      if cooperativeMatrixTile16Enabled,
        rows >= 16,
        outFeatures >= 32,
        inFeatures >= 256,
        inFeatures % 256 == 0,
        byteOffset % 16 == 0
      {
        let tileCount64 = ((rows + 63) / 64) * ((outFeatures + 63) / 64)
        return tileCount64 >= 64 ? .cooperativeMatrixQ5K : .cooperativeMatrixQ5KTile64x32
      }
      return .baselineQ5K

    case .ggmlQ6K:
      if cooperativeMatrixTile16Enabled,
        rows >= 16,
        outFeatures >= 32,
        inFeatures >= 256,
        inFeatures % 256 == 0,
        byteOffset % 2 == 0
      {
        let tileCount64 = ((rows + 63) / 64) * ((outFeatures + 63) / 64)
        return tileCount64 >= 64 ? .cooperativeMatrixQ6K : .cooperativeMatrixQ6KTile64x32
      }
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
