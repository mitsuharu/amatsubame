import AmatsubameVulkan
import Foundation
import Testing

@Suite("Vulkan Shader Bundle Locator Tests")
struct VulkanShaderBundleLocatorTests {
  @Test("配置済み .resources および .bundle ディレクトリから SPIR-V シェーダーを解決できる")
  func resolvesBundledSPIRVDirectories() throws {
    let fm = FileManager.default
    let work = fm.temporaryDirectory.appendingPathComponent(
      "amatsubame-vk-locator-\(UUID().uuidString)",
      isDirectory: true
    )
    defer { try? fm.removeItem(at: work) }

    // 1. .resources/Shaders 形式（Linux .deb / SwiftPM 出力）
    let resourcesRoot = work.appendingPathComponent("linux-opt", isDirectory: true)
    let resourcesShaders =
      resourcesRoot
      .appendingPathComponent("amatsubame_AmatsubameVulkan.resources", isDirectory: true)
      .appendingPathComponent("Shaders", isDirectory: true)
    try fm.createDirectory(at: resourcesShaders, withIntermediateDirectories: true)
    try Data([0x03, 0x02, 0x23, 0x07]).write(
      to: resourcesShaders.appendingPathComponent("rmsnorm.spv")
    )

    let resolvedResourcesDir = VulkanShaderBundleLocator.resolveShaderDirectoryURL(
      searchRoots: [resourcesRoot],
      allowModuleBundleFallback: false
    )
    #expect(resolvedResourcesDir?.standardizedFileURL == resourcesShaders.standardizedFileURL)
    let resolvedFile = VulkanShaderBundleLocator.shaderFileURL(
      named: "rmsnorm",
      searchRoots: [resourcesRoot],
      allowModuleBundleFallback: false
    )
    #expect(
      resolvedFile?.standardizedFileURL
        == resourcesShaders.appendingPathComponent("rmsnorm.spv").standardizedFileURL
    )

    // 2. .bundle/Shaders 形式（Windows プリビルド ZIP / インストーラー）
    let bundleRoot = work.appendingPathComponent("windows-bin", isDirectory: true)
    let bundleShaders =
      bundleRoot
      .appendingPathComponent("amatsubame_AmatsubameVulkan.bundle", isDirectory: true)
      .appendingPathComponent("Shaders", isDirectory: true)
    try fm.createDirectory(at: bundleShaders, withIntermediateDirectories: true)
    try Data([0x03, 0x02, 0x23, 0x07]).write(
      to: bundleShaders.appendingPathComponent("custom_kernel.spv")
    )

    let resolvedBundleDir = VulkanShaderBundleLocator.resolveShaderDirectoryURL(
      searchRoots: [bundleRoot],
      allowModuleBundleFallback: false
    )
    #expect(resolvedBundleDir?.standardizedFileURL == bundleShaders.standardizedFileURL)
    #expect(
      VulkanShaderBundleLocator.shaderFileURL(
        named: "custom_kernel",
        searchRoots: [bundleRoot],
        allowModuleBundleFallback: false
      )?.lastPathComponent == "custom_kernel.spv"
    )
  }

  @Test("SPIR-V シェーダーが存在しないルートではフォールバック無効時に nil を返す")
  func returnsNilWhenShadersAreMissing() throws {
    let fm = FileManager.default
    let emptyDir = fm.temporaryDirectory.appendingPathComponent(
      "amatsubame-vk-empty-\(UUID().uuidString)",
      isDirectory: true
    )
    try fm.createDirectory(at: emptyDir, withIntermediateDirectories: true)
    defer { try? fm.removeItem(at: emptyDir) }

    #expect(
      VulkanShaderBundleLocator.resolveShaderDirectoryURL(
        searchRoots: [emptyDir],
        allowModuleBundleFallback: false
      ) == nil
    )
    #expect(
      VulkanShaderBundleLocator.shaderFileURL(
        named: "rmsnorm",
        searchRoots: [emptyDir],
        allowModuleBundleFallback: false
      ) == nil
    )
  }
}
