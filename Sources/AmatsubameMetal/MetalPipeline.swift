import Foundation

#if os(macOS) && canImport(Metal)
  import Metal

  internal final class MetalPipelineCache: @unchecked Sendable {
    private let device: MetalDevice
    private let lock = NSLock()
    private var libraries: [MTLLibrary] = []
    private var pipelines: [String: MTLComputePipelineState] = [:]
    internal let hasMetal4TensorKernels: Bool

    private static let shaderFiles: [String] = [
      "metal_core.metal",
      "metal_linear.metal",
      "metal_gemm.metal",
      "metal_qwen4.metal",
      "metal_attention.metal",
      "metal_moe.metal",
      "metal_sampling_vision.metal",
    ]

    init(device: MetalDevice) throws {
      self.device = device
      let commonSource = try Self.loadShaderSource(named: "metal_common.h")
      let options = MTLCompileOptions()
      if #available(macOS 15.0, *) {
        options.mathMode = .fast
      } else {
        options.fastMathEnabled = true
      }
      var compiled: [MTLLibrary] = []
      compiled.reserveCapacity(Self.shaderFiles.count)
      for file in Self.shaderFiles {
        let body = try Self.loadShaderSource(named: file)
        let fullSource = commonSource + "\n// --- \(file) ---\n" + body
        do {
          let lib = try device.mtlDevice.makeLibrary(source: fullSource, options: options)
          compiled.append(lib)
        } catch {
          throw MetalError.shaderCompilationFailed(
            name: file,
            reason: error.localizedDescription
          )
        }
      }

      // Apple M5+ (Metal 4) ハードウェア Neural Accelerator (`mpp::tensor_ops::matmul2d`) シェーダを
      // 実行時 Capability 判定で追加コンパイルする。未対応環境や失敗時は Metal 3 経路へ自動フォールバック。
      var m4Ready = false
      if #available(macOS 26.0, *), device.supportsMetal4TensorOps {
        let m4Options = MTLCompileOptions()
        m4Options.languageVersion = .version4_0
        m4Options.mathMode = .fast
        let m4Body = try Self.loadShaderSource(named: "metal_gemm_m4.metal")
        let m4Full = commonSource + "\n// --- metal_gemm_m4.metal ---\n" + m4Body
        do {
          let m4Lib = try device.mtlDevice.makeLibrary(source: m4Full, options: m4Options)
          compiled.append(m4Lib)
          m4Ready = true
        } catch {
          throw MetalError.shaderCompilationFailed(
            name: "metal_gemm_m4.metal",
            reason: error.localizedDescription
          )
        }
      }
      self.hasMetal4TensorKernels = m4Ready
      self.libraries = compiled
    }

    private static func loadShaderSource(named name: String) throws -> String {
      guard let dir = Bundle.module.url(forResource: "Shaders", withExtension: nil) else {
        throw MetalError.shaderSourceMissing(name: name)
      }
      let url = dir.appendingPathComponent(name)
      guard FileManager.default.fileExists(atPath: url.path) else {
        throw MetalError.shaderSourceMissing(name: name)
      }
      return try String(contentsOf: url, encoding: .utf8)
    }

    func pipeline(named name: String) throws -> MTLComputePipelineState {
      lock.lock()
      if let cached = pipelines[name] {
        lock.unlock()
        return cached
      }
      lock.unlock()

      var foundFunction: MTLFunction?
      for lib in libraries {
        if let fn = lib.makeFunction(name: name) {
          foundFunction = fn
          break
        }
      }
      guard let fn = foundFunction else {
        throw MetalError.functionNotFound(name: name)
      }
      let pso: MTLComputePipelineState
      do {
        pso = try device.mtlDevice.makeComputePipelineState(function: fn)
      } catch {
        throw MetalError.pipelineCreationFailed(name: name, reason: error.localizedDescription)
      }

      lock.lock()
      pipelines[name] = pso
      lock.unlock()
      return pso
    }
  }
#endif
